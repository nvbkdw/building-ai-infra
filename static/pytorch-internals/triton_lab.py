"""GPU half of the PyTorch internals lab: SwiGLU as a Triton kernel the compiler can see.

Needs an NVIDIA GPU, PyTorch 2.15 and the Triton it ships with. Keep lab.py next to this file.

    python triton_lab.py check     # gradcheck, opcheck, eager + compiled parity on three backends
    python triton_lab.py code      # which kernels Inductor generates or calls, forward and backward
    python triton_lab.py kernels   # kernel launches and time per training step, eager vs compiled
"""

import argparse
import re

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

from lab import check_parity, swiglu, swiglu_with_vjp

BLOCK = 1024


@triton.jit
def _fwd(g_ptr, v_ptr, out_ptr, n, BLOCK: tl.constexpr, ACC: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(g_ptr + offs, mask=mask).to(ACC)
    v = tl.load(v_ptr + offs, mask=mask).to(ACC)
    s = 1 / (1 + tl.exp(-g))
    tl.store(out_ptr + offs, (g * s * v).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _bwd(u_ptr, g_ptr, v_ptr, dg_ptr, dv_ptr, n, BLOCK: tl.constexpr, ACC: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    u = tl.load(u_ptr + offs, mask=mask).to(ACC)
    g = tl.load(g_ptr + offs, mask=mask).to(ACC)
    v = tl.load(v_ptr + offs, mask=mask).to(ACC)
    s = 1 / (1 + tl.exp(-g))
    tl.store(dg_ptr + offs, (u * v * s * (1 + g * (1 - s))).to(dg_ptr.dtype.element_ty), mask=mask)
    tl.store(dv_ptr + offs, (u * g * s).to(dv_ptr.dtype.element_ty), mask=mask)


def _accumulator(t: Tensor):
    # Compute in float32 for 16- and 32-bit inputs; keep float64 so gradcheck stays exact.
    return tl.float64 if t.dtype == torch.float64 else tl.float32


@triton_op("internals_lab::swiglu_triton", mutates_args=())
def swiglu_triton(gate: Tensor, value: Tensor) -> Tensor:
    # The kernels index flat memory, so materialize broadcasting and strides first.
    # For contiguous inputs of equal shape, both calls return their inputs unchanged.
    g, v = (t.contiguous() for t in torch.broadcast_tensors(gate, value))
    out = torch.empty_like(g)
    n = out.numel()
    wrap_triton(_fwd)[(triton.cdiv(n, BLOCK),)](g, v, out, n, BLOCK=BLOCK, ACC=_accumulator(g))
    return out


@triton_op("internals_lab::swiglu_triton_backward", mutates_args=())
def swiglu_triton_backward(grad: Tensor, gate: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
    u, g, v = (t.contiguous() for t in torch.broadcast_tensors(grad, gate, value))
    grad_gate, grad_value = torch.empty_like(g), torch.empty_like(g)
    n = g.numel()
    wrap_triton(_bwd)[(triton.cdiv(n, BLOCK),)](
        u, g, v, grad_gate, grad_value, n, BLOCK=BLOCK, ACC=_accumulator(g)
    )
    return grad_gate.sum_to_size(gate.shape), grad_value.sum_to_size(value.shape)


def _save_inputs(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad):
    gate, value = ctx.saved_tensors
    return swiglu_triton_backward(grad, gate, value)


# The backward op has no derivative of its own, so this op is once-differentiable.
swiglu_triton.register_autograd(_backward, setup_context=_save_inputs)


def swiglu_gpu(gate, value):
    return swiglu_triton(gate, value)


def check():
    torch.manual_seed(17)
    small = tuple(
        torch.randn(shape, dtype=torch.float64, device="cuda", requires_grad=True)
        for shape in ((2, 1), (1, 3))
    )
    assert torch.autograd.gradcheck(swiglu_gpu, small)
    print("triton op: gradcheck passed")
    try:
        torch.autograd.gradgradcheck(swiglu_gpu, small)
    except RuntimeError as error:
        print("triton op: gradgradcheck raised as expected:", str(error).splitlines()[0])

    bf16 = ("bfloat16 (64, 256)", *(torch.randn(64, 256, dtype=torch.bfloat16) for _ in range(2)))
    implementations = (("composition", swiglu), ("triton op", swiglu_gpu))
    for backend in ("eager", "aot_eager", "inductor"):
        torch.compiler.reset()  # each backend starts with an empty Dynamo cache
        print(f"--- backend={backend}")
        check_parity(implementations, backend, device="cuda", op=swiglu_triton, extra_cases=[bf16])


def _kernel_names(source: str):
    user = re.findall(r"^\s*(\w+)\.run\(", source, flags=re.M)
    return sorted(set(user))


def code():
    from torch._inductor.utils import run_and_get_code

    gate, value = (torch.randn(64, 256, device="cuda", requires_grad=True) for _ in range(2))
    for name, fn in (("composition", swiglu), ("autograd.Function", swiglu_with_vjp), ("triton op", swiglu_gpu)):
        torch.compiler.reset()
        compiled = torch.compile(fn, fullgraph=True)

        def step():
            compiled(gate, value).sum().backward()

        _, sources = run_and_get_code(step)
        launched = [_kernel_names(src) for src in sources]
        print(f"{name:18s} forward launches {launched[0]}, backward launches {launched[1]}")


def _kernel_label(name: str) -> str:
    """Shorten a CUDA kernel name: ATen's templated elementwise kernels to their functor."""
    candidates = re.findall(r"(\w+_kernel|\w+Functor\w*)", name)
    candidates = [c for c in candidates if c not in ("vectorized_elementwise_kernel", "BinaryFunctor")]
    return candidates[0] if candidates else name.split("(")[0]


def kernels():
    from torch.profiler import ProfilerActivity, profile

    shape, dtype = (8192, 8192), torch.bfloat16
    gate, value = (torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True) for _ in range(2))
    cotangent = torch.randn(shape, device="cuda", dtype=dtype)
    variants = {
        "eager composition": swiglu,
        "compiled composition": torch.compile(swiglu, fullgraph=True),
        "eager triton op": swiglu_gpu,
        "compiled triton op": torch.compile(swiglu_gpu, fullgraph=True),
    }
    mib = gate.numel() * gate.element_size() / 2**20
    print(f"inputs: two {shape} {dtype} tensors of {mib:.0f} MiB; each step runs forward + backward")
    print(f"{'variant':22s} {'kernels':>7s} {'MiB held':>9s} {'ms/step':>8s}  kernel names")
    for name, fn in variants.items():

        def step():
            gate.grad = value.grad = None
            fn(gate, value).backward(cotangent)

        for _ in range(3):
            step()
        torch.cuda.synchronize()

        # Memory allocated between forward and backward: the output plus what autograd saved.
        before = torch.cuda.memory_allocated()
        out = fn(gate, value)
        held = (torch.cuda.memory_allocated() - before) / 2**20
        del out

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            step()
            torch.cuda.synchronize()
        launches = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            step()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / 20
        names = ", ".join(_kernel_label(n) for n in launches)
        print(f"{name:22s} {len(launches):7d} {held:9.0f} {ms:8.2f}  {names}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("check", "code", "kernels"))
    args = parser.parse_args()
    assert torch.cuda.is_available(), "triton_lab.py needs a CUDA GPU"
    print(f"PyTorch {torch.__version__} | Triton {triton.__version__} | {torch.cuda.get_device_name()}")
    {"check": check, "code": code, "kernels": kernels}[args.task]()


if __name__ == "__main__":
    main()
