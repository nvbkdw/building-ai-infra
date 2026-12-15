"""PyTorch 2.7.1 CPU lab. Run with 'hooks', 'graphs', or 'check --backend inductor'."""

import argparse

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def swiglu(gate: Tensor, value: Tensor) -> Tensor:
    """SwiGLU on two already-projected inputs."""
    return F.silu(gate) * value


def save_inputs(ctx, inputs, output):
    gate, value = inputs
    ctx.save_for_backward(gate, value)


def swiglu_backward(ctx, grad_output):
    gate, value = ctx.saved_tensors
    s = gate.sigmoid()
    grad_gate = grad_output * value * s * (1 + gate * (1 - s))
    grad_value = grad_output * (gate * s)
    # Each broadcast input receives the sum of its contributions.
    return grad_gate.sum_to_size(gate.shape), grad_value.sum_to_size(value.shape)


class SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(gate, value):
        return swiglu(gate, value)

    setup_context = staticmethod(save_inputs)
    backward = staticmethod(swiglu_backward)


def cpu_output(gate, value):
    if gate.layout != torch.strided or value.layout != torch.strided:
        raise ValueError("Expected two strided tensors")
    if gate.device.type != "cpu" or value.device != gate.device:
        raise ValueError("Expected two CPU tensors")
    if gate.dtype not in (torch.float32, torch.float64) or value.dtype != gate.dtype:
        raise ValueError("Expected matching float32 or float64 inputs")
    shape = torch.broadcast_shapes(gate.shape, value.shape)
    return gate.new_empty(shape)  # Real and fake outputs have identical layout rules.


@torch.library.custom_op("internals_lab::swiglu", mutates_args=(), device_types="cpu")
def numpy_swiglu(gate: Tensor, value: Tensor) -> Tensor:
    out = cpu_output(gate, value)
    g = gate.detach().resolve_neg().numpy()
    v = value.detach().resolve_neg().numpy()
    # logaddexp computes the sigmoid without overflowing exp for a large negative gate.
    sigmoid = np.exp(-np.logaddexp(np.zeros((), dtype=g.dtype), -g))
    np.multiply(g * sigmoid, v, out=out.numpy())
    return out


@numpy_swiglu.register_fake
def fake_swiglu(gate, value):
    return cpu_output(gate, value)


numpy_swiglu.register_autograd(swiglu_backward, setup_context=save_inputs)


def swiglu_with_vjp(gate, value):
    return SwiGLUFunction.apply(gate, value)


def swiglu_external(gate, value):
    return numpy_swiglu(gate, value)


def implementations():
    return (
        ("composition", swiglu),
        ("autograd.Function", swiglu_with_vjp),
        ("registered operator", swiglu_external),
    )


def hook_demo():
    x = torch.tensor(2.0, requires_grad=True)
    x.grad = torch.tensor(10.0)
    h = x.square()
    h.retain_grad()

    def halve(grad):
        print("h tensor hook, incoming:", grad.item())
        return grad * 0.5

    def node_pre(grad_outputs):
        print("square node pre-hook:", grad_outputs[0].item())

    def node_post(grad_inputs, grad_outputs):
        print("square node post-hook, gradient for x:", grad_inputs[0].item())

    handles = [
        h.register_hook(halve),
        h.grad_fn.register_prehook(node_pre),
        h.grad_fn.register_hook(node_post),
        x.register_hook(lambda g: print("x tensor hook, incoming:", g.item())),
        x.register_post_accumulate_grad_hook(lambda p: print("x after accumulation:", p.grad.item())),
    ]
    try:
        (h + h).backward()
        assert (h.grad.item(), x.grad.item()) == (1.0, 14.0)
    finally:
        for handle in handles:
            handle.remove()

    # A separate graph shows the save/load events for a forward activation.
    def pack(t):
        print("pack:", tuple(t.shape), t.dtype)
        return t.detach()

    def unpack(packed):
        print("unpack:", tuple(packed.shape), packed.dtype)
        return packed

    z = torch.tensor([0.0, 1.0], requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        loss = z.sigmoid().sum()
    loss.backward()
    torch.testing.assert_close(z.grad, z.detach().sigmoid() * (1 - z.detach().sigmoid()))


def graph_demo():
    from torch.utils._python_dispatch import TorchDispatchMode

    class PrintOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            print("  ", func)
            return func(*args, **(kwargs or {}))

    def show_fx(gm, example_inputs):
        print(gm.code)
        return gm.forward

    gate = torch.randn(2, 3, requires_grad=True)
    value = torch.randn(2, 3, requires_grad=True)
    print("Eager dispatcher calls for the composition")
    with PrintOps():
        output = swiglu(gate, value)
    root = output.grad_fn
    print("Eager backward root:", type(root).__name__)
    print("Next backward nodes:", [type(node).__name__ for node, _ in root.next_functions])
    for name, fn in implementations():
        print(f"\nDynamo FX for {name}")
        result = torch.compile(fn, backend=show_fx, fullgraph=True)(gate, value)
        torch.testing.assert_close(result, swiglu(gate, value))


def values_and_vjp(fn, gate, value, cotangent):
    inputs = (gate.detach().requires_grad_(), value.detach().requires_grad_())
    output = fn(*inputs)
    return (output.detach(), *torch.autograd.grad(output, inputs, cotangent))


def check(backend):
    torch.manual_seed(17)
    dtype = torch.float64
    small = (
        torch.randn(2, 1, dtype=dtype, requires_grad=True),
        torch.randn(1, 3, dtype=dtype, requires_grad=True),
    )
    for name, fn in implementations()[1:]:
        assert torch.autograd.gradcheck(fn, small)
        assert torch.autograd.gradgradcheck(fn, small)
        print(f"{name}: eager gradcheck and gradgradcheck passed")

    cases = [
        ("contiguous", torch.randn(3, 5), torch.randn(3, 5)),
        ("transposed", torch.randn(5, 3, dtype=dtype).T, torch.randn(1, 5, dtype=dtype)),
        ("broadcast both inputs", *small),
        ("scalar gate", torch.randn(()), torch.randn(2, 3)),
        ("empty batch", torch.empty(0, 1), torch.randn(1, 4)),
    ]
    compiled = [
        (name, fn, torch.compile(fn, backend=backend, fullgraph=True))
        for name, fn in implementations()
    ]
    for label, gate, value in cases:
        sample = (gate.detach().requires_grad_(), value.detach().requires_grad_())
        torch.library.opcheck(numpy_swiglu, sample)
        cotangent = torch.randn_like(swiglu(gate, value))
        expected = values_and_vjp(swiglu, gate, value, cotangent)
        for name, eager_fn, compiled_fn in compiled:
            for mode, fn in (("uncompiled", eager_fn), (f"torch.compile/{backend}", compiled_fn)):
                actual = values_and_vjp(fn, gate, value, cotangent)
                comparisons = zip(("output", "d_gate", "d_value"), actual, expected)
                for quantity, observed, reference in comparisons:
                    context = f"{label}, {name}, {mode}, {quantity}"
                    torch.testing.assert_close(
                        observed, reference, msg=lambda details: f"{context}: {details}"
                    )
        print(f"{label}: opcheck, outputs and both input gradients passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=("hooks", "graphs", "check"), default="check")
    parser.add_argument("--backend", choices=("eager", "aot_eager", "inductor"), default="inductor")
    args = parser.parse_args()
    print(f"PyTorch {torch.__version__} | NumPy {np.__version__} | CPU")
    if args.task == "hooks":
        hook_demo()
    elif args.task == "graphs":
        graph_demo()
    else:
        check(args.backend)


if __name__ == "__main__":
    main()
