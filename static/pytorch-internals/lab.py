"""Companion lab for "PyTorch Internals: What Happens When You Run F.silu(g) * v".

Tested with PyTorch 2.15.0 and NumPy 2.5 on CPU (macOS arm64 and Linux). Run one task at a time:

    python lab.py tensor      # strides, views, and the version counter views share
    python lab.py dispatch    # which operators reach the dispatcher, forward and backward
    python lab.py graphs      # the eager autograd graph and Dynamo's FX graph per implementation
    python lab.py trace       # one training step's saves, operators, nodes and unpacks, in order
    python lab.py hooks       # every backward hook on one small graph, in firing order
    python lab.py saved       # saved-tensor hooks and the in-place error they protect against
    python lab.py compile     # AOTAutograd's forward/backward split and Inductor's kernels
    python lab.py breaks      # a graph break, a guard failure, and automatic dynamic shapes
    python lab.py mistakes    # three custom-op registration mistakes and the errors they cause
    python lab.py check --backend inductor   # gradcheck, opcheck, eager + compiled parity
"""

import argparse
import contextlib
import re
import sys
import threading

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

# ---------------------------------------------------------------------------
# Three implementations of the same operation
# ---------------------------------------------------------------------------


def swiglu(gate: Tensor, value: Tensor) -> Tensor:
    """A. Composition of native ops: autograd and the compiler see every op."""
    return F.silu(gate) * value


# B. A hand-written VJP. Dynamo traces forward and backward as long as both are traceable.
class SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(gate, value):
        return F.silu(gate) * value

    @staticmethod
    def setup_context(ctx, inputs, output):
        gate, value = inputs
        ctx.save_for_backward(gate, value)

    @staticmethod
    def backward(ctx, grad_output):
        gate, value = ctx.saved_tensors
        s = gate.sigmoid()
        grad_gate = grad_output * value * s * (1 + gate * (1 - s))
        grad_value = grad_output * (gate * s)
        # A broadcast input receives the sum of the gradients of all its copies.
        return grad_gate.sum_to_size(gate.shape), grad_value.sum_to_size(value.shape)


def cpu_output(gate, value):
    """The output contract, shared by the real kernel and the fake (metadata-only) kernel."""
    if gate.layout != torch.strided or value.layout != torch.strided:
        raise ValueError("Expected two strided tensors")
    if gate.device.type != "cpu" or value.device != gate.device:
        raise ValueError("Expected two CPU tensors")
    if gate.dtype not in (torch.float32, torch.float64) or value.dtype != gate.dtype:
        raise ValueError("Expected matching float32 or float64 inputs")
    return gate.new_empty(torch.broadcast_shapes(gate.shape, value.shape))


# C. A black-box kernel behind an operator. NumPy stands in for a C library here.
@torch.library.custom_op("internals_lab::swiglu", mutates_args=(), device_types="cpu")
def numpy_swiglu(gate: Tensor, value: Tensor) -> Tensor:
    out = cpu_output(gate, value)
    g = gate.detach().resolve_neg().numpy()
    v = value.detach().resolve_neg().numpy()
    # logaddexp evaluates the sigmoid without overflowing exp for a large negative gate.
    sigmoid = np.exp(-np.logaddexp(np.zeros((), dtype=g.dtype), -g))
    np.multiply(g * sigmoid, v, out=out.numpy())
    return out


@numpy_swiglu.register_fake
def _(gate, value):
    return cpu_output(gate, value)


numpy_swiglu.register_autograd(SwiGLUFunction.backward, setup_context=SwiGLUFunction.setup_context)


# Give each implementation its own Python entry point: Dynamo caches compiled code per
# code object, and compiling `SwiGLUFunction.apply` and `numpy_swiglu` directly would
# make them share one wrapper's cache (see the "breaks" task and Section 7).
def swiglu_with_vjp(gate, value):
    return SwiGLUFunction.apply(gate, value)


def swiglu_external(gate, value):
    return numpy_swiglu(gate, value)


IMPLEMENTATIONS = (
    ("composition", swiglu),
    ("autograd.Function", swiglu_with_vjp),
    ("custom op (NumPy)", swiglu_external),
)

# ---------------------------------------------------------------------------
# Section 2: a tensor is a strided view over storage
# ---------------------------------------------------------------------------


def tensor_demo():
    base = torch.arange(12.0).reshape(3, 4)
    view = base[1:, ::2]
    print("base  sizes", tuple(base.shape), "strides", base.stride(), "offset", base.storage_offset())
    print("view  sizes", tuple(view.shape), "strides", view.stride(), "offset", view.storage_offset())
    print("view[1, 1] =", view[1, 1].item(), "= storage[4 + 1*4 + 1*2]")
    print("same storage:", view.untyped_storage().data_ptr() == base.untyped_storage().data_ptr())
    # reshape() returned a view of arange's tensor, so both views point at that root.
    print("view._base:", tuple(view._base.shape), "| base._base is view._base:", base._base is view._base)
    print("view is contiguous:", view.is_contiguous())

    before = (base._version, view._version)
    view.mul_(10)  # writes through the view into the shared storage
    print("versions before/after view.mul_:", before, "->", (base._version, view._version))
    print("base after the write:\n", base)

    t = torch.randn(5, 3).T
    print("transpose sizes", tuple(t.shape), "strides", t.stride(), "contiguous:", t.is_contiguous())
    print("dispatch keys of a CPU float tensor:", torch._C._dispatch_keys(t))


# ---------------------------------------------------------------------------
# Section 3: one call through the dispatcher
# ---------------------------------------------------------------------------


class PrintOps(TorchDispatchMode):
    """Print every ATen operator that reaches the Python dispatch key, below autograd, except those in `ignore`."""

    def __init__(self, ignore=()):
        super().__init__()
        self.ignore = frozenset(ignore)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func not in self.ignore:
            print("  torch_dispatch:", func)
        return func(*args, **(kwargs or {}))


def dispatch_demo():
    from torch.overrides import TorchFunctionMode

    class PrintFunctions(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            print("  torch_function:", getattr(func, "__name__", func))
            return func(*args, **(kwargs or {}))

    gate, value = (torch.randn(2, 3, requires_grad=True) for _ in range(2))
    print("forward of F.silu(gate) * value")
    with PrintFunctions(), PrintOps():
        out = swiglu(gate, value)
    print("backward of out.sum()")
    with PrintOps():
        out.sum().backward()

    print("backward of out.sum() with create_graph=True (a differentiable formula)")
    out = swiglu(gate, value)
    with PrintOps():
        torch.autograd.grad(out.sum(), gate, create_graph=True)

    weight = torch.randn(4, 3, requires_grad=True)
    print("forward of F.linear(gate, weight), a CompositeImplicitAutograd operator")
    with PrintFunctions(), PrintOps():
        F.linear(gate, weight)

    C = torch._C

    def first_key(t):  # (tensor keys | thread-local include) - thread-local exclude
        keys = (C._dispatch_keys(t) | C._dispatch_tls_local_include_set()) - C._dispatch_tls_local_exclude_set()
        return keys.highestPriorityTypeId()

    print("highest-priority dispatch key for gate")
    modes = {
        "default": contextlib.nullcontext,
        "no_grad": torch.no_grad,
        "inference_mode": torch.inference_mode,
        "autocast(cpu)": lambda: torch.autocast("cpu", dtype=torch.bfloat16),
    }
    for label, mode in modes.items():
        with mode():
            print(f"  {label:15s} -> {first_key(gate)}")
    print("aten::silu dispatch table, selected rows")
    rows = ("CPU", "Python", "ADInplaceOrView", "AutogradCPU", "AutocastCPU")
    for line in C._dispatch_dump_table("aten::silu").splitlines():
        if line.split(":")[0].strip() in rows:
            print("  ", line.strip())


# ---------------------------------------------------------------------------
# Section 4 and 6: the eager autograd graph, and what Dynamo captures
# ---------------------------------------------------------------------------


def graph_demo():
    gate, value = (torch.randn(2, 3, requires_grad=True) for _ in range(2))
    out = swiglu(gate, value)
    root = out.grad_fn
    print("eager backward root:", type(root).__name__)
    print("its next_functions:", [type(node).__name__ for node, _ in root.next_functions])
    silu_node = root.next_functions[0][0]
    print("SiluBackward0 next_functions:", [type(node).__name__ for node, _ in silu_node.next_functions])
    print("gate.grad_fn:", gate.grad_fn, "| gate.is_leaf:", gate.is_leaf)

    def show_fx(gm, example_inputs):
        print(gm.code.strip())
        return gm.forward

    for name, fn in IMPLEMENTATIONS:
        print(f"\nDynamo FX graph for the {name}")
        torch._dynamo.reset()
        result = torch.compile(fn, backend=show_fx, fullgraph=True)(gate, value)
        torch.testing.assert_close(result, swiglu(gate, value))


def trace_demo():
    """Print the events of one training step in the order they happen: saves, operators, nodes, unpacks."""
    gate, value = (torch.randn(2, 3, requires_grad=True) for _ in range(2))
    names = {"g": gate, "v": value}  # grows as the forward creates tensors

    def name_of(t):
        return next((name for name, ref in names.items() if t is ref), "?")

    # pack may return any object. Returning a name lets unpack say which tensor it restores.
    saved = {}

    def pack(t):
        print("  pack:", name_of(t))
        saved[name_of(t)] = t
        return name_of(t)

    def unpack(name):
        print("  unpack:", name)
        return saved[name]

    print("forward of s = F.silu(g); out = s * v; loss = out.sum()")
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack), PrintOps():
        s = F.silu(gate)
        names["s"] = s
        print("  s.grad_fn:", s.grad_fn.name())
        out = s * value
        print("  out.grad_fn:", out.grad_fn.name())
        loss = out.sum()
        print("  loss.grad_fn:", loss.grad_fn.name())

    def label(node):
        if type(node).__name__ == "AccumulateGrad":  # it holds the leaf it accumulates into
            return f"AccumulateGrad({name_of(node.variable)})"
        return type(node).__name__

    caller, threads = threading.get_ident(), set()

    def announce(node_label):
        def prehook(grad_outputs):
            threads.add(threading.get_ident())
            print("  run:", node_label)

        return prehook

    nodes, stack = [], [loss.grad_fn]
    while stack:
        node = stack.pop()
        if node is not None and not any(node is seen for seen in nodes):
            nodes.append(node)
            stack.extend(next_node for next_node, _ in node.next_functions)
    handles = [node.register_prehook(announce(label(node))) for node in nodes]
    # Skip detach: AccumulateGrad detaches the gradient it stores, and while a dispatch mode is active,
    # rewrapping an unpacked tensor (TensorImpl::shallow_copy_and_detach) also reports as aten.detach.
    try:
        print("backward of loss.backward()")
        with PrintOps(ignore={torch.ops.aten.detach.default}):
            loss.backward()
    finally:
        for handle in handles:
            handle.remove()

    print("after backward")
    try:
        out.grad_fn._saved_self
    except RuntimeError as error:
        print("  MulBackward0._saved_self: RuntimeError:", str(error).split(" (or")[0])
    print("  every node ran on the calling thread:", threads == {caller})
    g, sig = gate.detach(), gate.detach().sigmoid()
    torch.testing.assert_close(value.grad, F.silu(g))
    torch.testing.assert_close(gate.grad, value.detach() * sig * (1 + g * (1 - sig)))


# ---------------------------------------------------------------------------
# Section 5: hooks
# ---------------------------------------------------------------------------


def hook_demo():
    x = torch.tensor(2.0, requires_grad=True)
    x.grad = torch.tensor(10.0)  # pretend an earlier backward already accumulated 10
    h = x.square()
    h.retain_grad()

    def halve(grad):
        print("1. tensor hook on h, incoming:", grad.item(), "-> returns half")
        return grad * 0.5

    def node_pre(grad_outputs):
        print(f"2. pre-hook on h.grad_fn ({type(h.grad_fn).__name__}), sees:", grad_outputs[0].item(), "-> returns triple")
        return (grad_outputs[0] * 3,)

    def node_post(grad_inputs, grad_outputs):
        print("3. post-hook on h.grad_fn, gradient for x:", grad_inputs[0].item())

    handles = [
        h.register_hook(halve),
        h.grad_fn.register_prehook(node_pre),
        h.grad_fn.register_hook(node_post),
        x.register_hook(lambda g: print("4. tensor hook on leaf x, incoming:", g.item())),
        x.register_post_accumulate_grad_hook(lambda p: print("5. x after accumulation:", p.grad.item())),
    ]
    try:
        (h + h).backward()
        print("h.grad (retained):", h.grad.item(), "| x.grad:", x.grad.item())
        assert (h.grad.item(), x.grad.item()) == (1.0, 22.0)
    finally:
        for handle in handles:
            handle.remove()


def saved_demo():
    def pack(t):
        print("  pack:", tuple(t.shape), t.dtype)
        return t.detach()

    def unpack(packed):
        print("  unpack:", tuple(packed.shape), packed.dtype)
        return packed

    z = torch.tensor([0.0, 1.0], requires_grad=True)
    print("forward of z.sigmoid() inside saved_tensors_hooks")
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        loss = z.sigmoid().sum()
    print("backward")
    loss.backward()
    sig = z.detach().sigmoid()
    torch.testing.assert_close(z.grad, sig * (1 - sig))

    expected = (sig * (1 - sig)).tolist()
    print("modify a saved tensor in place, then call backward")
    z.grad = None
    y = z.sigmoid()  # SigmoidBackward0 saves its output y
    y.mul_(2)
    try:
        y.sum().backward()
    except RuntimeError as error:
        print("  RuntimeError:", str(error).split(". Hint")[0])

    print("the same mutation while saved-tensor hooks are active")
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
        y = z.sigmoid()
    y.mul_(2)
    y.sum().backward()  # the version check is skipped when hooks pack the tensor
    print("  no error; z.grad =", [round(g, 4) for g in z.grad.tolist()],
          "| correct =", [round(g, 4) for g in expected])


# ---------------------------------------------------------------------------
# Section 6: what AOTAutograd and Inductor produce
# ---------------------------------------------------------------------------


def compile_demo():
    from functorch.compile import default_partition, make_boxed_func, min_cut_rematerialization_partition
    from torch._dynamo.backends.common import aot_autograd
    from torch._inductor.utils import run_and_get_code

    def printer(label):
        def compiler(gm, example_inputs):
            print(f"--- AOT {label} graph")
            print(gm.code.strip())
            return make_boxed_func(gm.forward)

        return compiler

    # The same AOTAutograd pipeline with two partitioners. aot_eager and Inductor use min-cut;
    # Inductor also decomposes silu into primitives first (see TORCH_LOGS=aot_graphs).
    runs = (
        ("composition, default partitioner", swiglu, default_partition),
        ("composition, min-cut partitioner", swiglu, min_cut_rematerialization_partition),
        ("custom op (NumPy), min-cut partitioner", swiglu_external, min_cut_rematerialization_partition),
    )
    gate, value = (torch.randn(2, 3, requires_grad=True) for _ in range(2))
    for label, fn, partition_fn in runs:
        print(f"\n===== {label}")
        backend = aot_autograd(
            fw_compiler=printer("forward"), bw_compiler=printer("backward"), partition_fn=partition_fn
        )
        torch._dynamo.reset()
        torch.compile(fn, backend=backend, fullgraph=True)(gate, value).sum().backward()

    print("\n===== what Inductor generates (CPU)")
    for name, fn in (IMPLEMENTATIONS[0], IMPLEMENTATIONS[2]):
        torch._dynamo.reset()
        compiled = torch.compile(fn, fullgraph=True)
        _, sources = run_and_get_code(lambda: compiled(gate, value).sum().backward())
        for label, src in zip(("forward", "backward"), sources):
            kernels = sorted(set(re.findall(r"\b(cpp_fused_\w+)\b", src)))
            ops = sorted(set(re.findall(r"torch\.ops\.(\w+\.\w+)", src)) - {"inductor._alloc_from_pool"})
            print(f"{name:18s} {label:8s}: generated kernels {kernels}, calls ops {ops}")


# ---------------------------------------------------------------------------
# Section 7: graph breaks, guards, and recompiles
# ---------------------------------------------------------------------------


def _recording_backend(graphs):
    """A Dynamo backend that prints each captured FX graph's signature and ops, then runs it."""

    def backend(gm, example_inputs):
        signature = gm.code.strip().splitlines()[0]
        ops = [getattr(n.target, "__name__", str(n.target)) for n in gm.graph.nodes if n.op in ("call_function", "call_method")]
        print(f"  captured graph {len(graphs)}: {signature}\n    ops: {ops}")
        graphs.append(gm)
        return gm.forward

    return backend


def breaks_demo():
    def gated(gate, value):
        if gate.sum() > 0:  # data-dependent Python control flow
            return swiglu(gate, value)
        return value

    gate, value = torch.ones(3, 5), torch.randn(3, 5)
    print("compile a function with a data-dependent branch (TORCH_LOGS=graph_breaks)")
    graphs = []
    torch._logging.set_logs(graph_breaks=True)
    try:
        torch.compile(gated, backend=_recording_backend(graphs))(gate, value)
        try:
            torch._dynamo.reset()
            torch.compile(gated, fullgraph=True)(gate, value)
        except torch._dynamo.exc.Unsupported as error:
            print("with fullgraph=True:", type(error).__name__, "-", str(error).splitlines()[0])
    finally:
        torch._logging.set_logs()

    print("\nrecompiles of one compiled function (TORCH_LOGS=recompiles)")
    torch._dynamo.reset()
    graphs = []
    torch._logging.set_logs(recompiles=True)
    compiled = torch.compile(swiglu, backend=_recording_backend(graphs), fullgraph=True)
    try:
        for shape, dtype in (((3, 5), torch.float32), ((3, 5), torch.float64), ((4, 5), torch.float32), ((6, 5), torch.float32)):
            print(f"call with {dtype} {shape}")
            compiled(torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=dtype))
    finally:
        torch._logging.set_logs()
    print(f"{len(graphs)} graphs for 4 calls | recompile_limit = {torch._dynamo.config.recompile_limit}")

    print("\ncompile SwiGLUFunction.apply and the op object directly, then run the parity cases")
    for isolate in (False, True):
        torch._dynamo.reset()
        direct = [
            torch.compile(fn, backend="eager", fullgraph=True, isolate_recompiles=isolate)
            for fn in (SwiGLUFunction.apply, numpy_swiglu)
        ]
        try:
            for label, gate, value in parity_cases():
                for fn in direct:
                    fn(gate, value)
            print(f"  isolate_recompiles={isolate}: all cases compiled")
        except torch._dynamo.exc.FailOnRecompileLimitHit as error:
            print(f"  isolate_recompiles={isolate}: {type(error).__name__} on case {label!r}")


# ---------------------------------------------------------------------------
# Section 8: three registration mistakes and the errors they produce
# ---------------------------------------------------------------------------


def _summary(error):
    """The most informative sentence of a long PyTorch error message."""
    text = str(error)
    patterns = (
        r"found mismatched tensor metadata: [^\n]*",
        r"expected size [^\n]*",
        r"There was no fake impl registered for [^.']*",
        r"Trying to backward through [^\n]*?registered\.",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(0)
    return text.strip().splitlines()[0][:240]


def mistakes_demo():
    def numpy_kernel(gate, value):
        g, v = np.broadcast_arrays(gate.detach().numpy(), value.detach().numpy())
        return torch.from_numpy(np.ascontiguousarray(g / (1 + np.exp(-g)) * v))

    gate, value = torch.randn(2, 1), torch.randn(1, 3)

    print("1. a fake kernel that ignores broadcasting: return torch.empty_like(gate)")

    @torch.library.custom_op("internals_lab_mistakes::wrong_fake", mutates_args=(), device_types="cpu")
    def wrong_fake(gate: Tensor, value: Tensor) -> Tensor:
        return numpy_kernel(gate, value)

    @wrong_fake.register_fake
    def _(gate, value):
        return torch.empty_like(gate)

    for test, result in torch.library.opcheck(wrong_fake, (gate, value), raise_exception=False).items():
        print(f"   opcheck {test}: {result if isinstance(result, str) else _summary(result)}")
    for backend in ("aot_eager", "inductor"):
        torch._dynamo.reset()
        try:
            out = torch.compile(lambda g, v: wrong_fake(g, v) + 1, backend=backend, fullgraph=True)(gate, value)
            print(f"   compiled with {backend}: no error, output shape {tuple(out.shape)}")
        except Exception as error:
            print(f"   compiled with {backend}: {type(error).__name__}: {_summary(error)}")

    print("2. no fake kernel")

    @torch.library.custom_op("internals_lab_mistakes::no_fake", mutates_args=(), device_types="cpu")
    def no_fake(gate: Tensor, value: Tensor) -> Tensor:
        return numpy_kernel(gate, value)

    torch._dynamo.reset()
    try:
        torch.compile(lambda g, v: no_fake(g, v), backend="eager", fullgraph=True)(gate, value)
    except Exception as error:
        print(f"   compiled with eager: {type(error).__name__}: {_summary(error)}")

    print("3. no autograd registration")

    @torch.library.custom_op("internals_lab_mistakes::no_autograd", mutates_args=(), device_types="cpu")
    def no_autograd(gate: Tensor, value: Tensor) -> Tensor:
        return numpy_kernel(gate, value)

    no_autograd.register_fake(cpu_output)
    g, v = gate.requires_grad_(), value.requires_grad_()
    out = no_autograd(g, v)
    print(f"   forward works: requires_grad={out.requires_grad}, grad_fn={type(out.grad_fn).__name__}")
    try:
        out.sum().backward()
    except RuntimeError as error:
        print(f"   backward: RuntimeError: {_summary(error)}")
    for test, result in torch.library.opcheck(no_autograd, (g, v), raise_exception=False).items():
        print(f"   opcheck {test}: {result if isinstance(result, str) else _summary(result)}")


# ---------------------------------------------------------------------------
# Sections 8-9: prove each implementation matches the native composition
# ---------------------------------------------------------------------------


def parity_cases(device="cpu"):
    f64 = torch.float64
    small = (torch.randn(2, 1, dtype=f64), torch.randn(1, 3, dtype=f64))
    cases = [
        ("contiguous", torch.randn(3, 5), torch.randn(3, 5)),
        ("transposed", torch.randn(5, 3, dtype=f64).T, torch.randn(1, 5, dtype=f64)),
        ("broadcast both inputs", *small),
        ("scalar gate", torch.randn(()), torch.randn(2, 3)),
        ("empty batch", torch.empty(0, 1), torch.randn(1, 4)),
    ]
    return [(label, gate.to(device), value.to(device)) for label, gate, value in cases]


def values_and_vjp(fn, gate, value, cotangent):
    inputs = (gate.detach().requires_grad_(), value.detach().requires_grad_())
    output = fn(*inputs)
    return (output.detach(), *torch.autograd.grad(output, inputs, cotangent))


def check_parity(implementations, backend, device="cpu", op=None, extra_cases=()):
    """Compare value and both input VJPs of every implementation, eager and compiled,
    against the native composition run eagerly."""
    compiled = [
        (name, fn, torch.compile(fn, backend=backend, fullgraph=True)) for name, fn in implementations
    ]
    cases = parity_cases(device) + [(l, g.to(device), v.to(device)) for l, g, v in extra_cases]
    for label, gate, value in cases:
        if op is not None:
            torch.library.opcheck(op, (gate.detach().requires_grad_(), value.detach().requires_grad_()))
        cotangent = torch.randn_like(swiglu(gate, value))
        expected = values_and_vjp(swiglu, gate, value, cotangent)
        for name, eager_fn, compiled_fn in compiled:
            for mode, fn in (("eager", eager_fn), (f"compiled/{backend}", compiled_fn)):
                actual = values_and_vjp(fn, gate, value, cotangent)
                for quantity, observed, reference in zip(("output", "d_gate", "d_value"), actual, expected):
                    context = f"{label}, {name}, {mode}, {quantity}"
                    torch.testing.assert_close(
                        observed, reference, msg=lambda details: f"{context}: {details}"
                    )
        print(f"{label}: {'opcheck, ' if op is not None else ''}outputs and both input gradients match")


def check(backend):
    torch.manual_seed(17)
    small = tuple(torch.randn(s, dtype=torch.float64, requires_grad=True) for s in ((2, 1), (1, 3)))
    for name, fn in IMPLEMENTATIONS[1:]:
        assert torch.autograd.gradcheck(fn, small)
        assert torch.autograd.gradgradcheck(fn, small)
        print(f"{name}: gradcheck and gradgradcheck passed")
    check_parity(IMPLEMENTATIONS, backend, op=numpy_swiglu)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tasks = {
        "tensor": tensor_demo,
        "dispatch": dispatch_demo,
        "graphs": graph_demo,
        "trace": trace_demo,
        "hooks": hook_demo,
        "saved": saved_demo,
        "compile": compile_demo,
        "breaks": breaks_demo,
        "mistakes": mistakes_demo,
        "check": None,
    }
    parser.add_argument("task", choices=tasks)
    parser.add_argument("--backend", choices=("eager", "aot_eager", "inductor"), default="inductor")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # keep prints in order with PyTorch's log lines
    print(f"PyTorch {torch.__version__} | NumPy {np.__version__} | CPU")
    if args.task == "check":
        check(args.backend)
    else:
        tasks[args.task]()


if __name__ == "__main__":
    main()
