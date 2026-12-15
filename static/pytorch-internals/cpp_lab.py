"""C++ half of the PyTorch internals lab: SwiGLU as a TORCH_LIBRARY operator.

The kernel is C++; the fake (metadata) kernel and the derivative are registered from Python.
Needs a C++ compiler and ninja (`pip install ninja`). Keep lab.py next to this file.

    python cpp_lab.py check   # gradcheck, opcheck, eager + compiled parity on three backends
    python cpp_lab.py code    # what Inductor generates around the C++ operator
"""

import argparse
import re

import torch
from torch.utils.cpp_extension import load_inline

from lab import SwiGLUFunction, check_parity, cpu_output, swiglu

CPP_SOURCE = r"""
#include <ATen/ATen.h>
#include <torch/library.h>
#include <cmath>

// y = silu(gate) * value for float32/float64 CPU tensors, broadcasting like the reference.
at::Tensor swiglu_cpu(const at::Tensor& gate, const at::Tensor& value) {
  TORCH_CHECK(gate.scalar_type() == value.scalar_type(), "gate and value must have one dtype");
  auto inputs = at::broadcast_tensors({gate, value});
  at::Tensor g = inputs[0].contiguous(), v = inputs[1].contiguous();
  at::Tensor out = at::empty_like(g);
  AT_DISPATCH_FLOATING_TYPES(g.scalar_type(), "swiglu_cpu", [&] {
    const scalar_t* gp = g.const_data_ptr<scalar_t>();
    const scalar_t* vp = v.const_data_ptr<scalar_t>();
    scalar_t* op = out.mutable_data_ptr<scalar_t>();
    for (int64_t i = 0; i < out.numel(); ++i) {
      op[i] = gp[i] / (scalar_t(1) + std::exp(-gp[i])) * vp[i];
    }
  });
  return out;
}

TORCH_LIBRARY(internals_lab_cpp, m) {
  m.def("swiglu(Tensor gate, Tensor value) -> Tensor");  // the schema: functional, no aliasing
}

TORCH_LIBRARY_IMPL(internals_lab_cpp, CPU, m) {
  m.impl("swiglu", &swiglu_cpu);  // the kernel for the CPU dispatch key
}
"""

# Compiling the extension runs TORCH_LIBRARY's static initializers, which register the operator.
load_inline(name="internals_lab_cpp", cpp_sources=CPP_SOURCE, is_python_module=False)


# The same output contract and VJP as the NumPy op in lab.py, registered by operator name.
@torch.library.register_fake("internals_lab_cpp::swiglu")
def _(gate, value):
    return cpu_output(gate, value)


torch.library.register_autograd(
    "internals_lab_cpp::swiglu", SwiGLUFunction.backward, setup_context=SwiGLUFunction.setup_context
)


def swiglu_cpp(gate, value):
    return torch.ops.internals_lab_cpp.swiglu(gate, value)


def check():
    torch.manual_seed(17)
    small = tuple(torch.randn(s, dtype=torch.float64, requires_grad=True) for s in ((2, 1), (1, 3)))
    assert torch.autograd.gradcheck(swiglu_cpp, small)
    assert torch.autograd.gradgradcheck(swiglu_cpp, small)
    print("C++ op: gradcheck and gradgradcheck passed")
    op = torch.ops.internals_lab_cpp.swiglu.default
    for backend in ("eager", "aot_eager", "inductor"):
        torch.compiler.reset()
        print(f"--- backend={backend}")
        check_parity((("composition", swiglu), ("C++ op", swiglu_cpp)), backend, op=op)


def code():
    from torch._inductor.utils import run_and_get_code

    gate, value = (torch.randn(3, 5, requires_grad=True) for _ in range(2))
    compiled = torch.compile(swiglu_cpp, fullgraph=True)
    _, sources = run_and_get_code(lambda: compiled(gate, value).sum().backward())
    for label, src in zip(("forward", "backward"), sources):
        print(f"--- Inductor {label} wrapper, selected lines")
        for line in src.splitlines():
            if re.search(r"= torch\.ops\.internals_lab_cpp|^\s*assert_tensor_metadata\(|^\s*cpp_fused_\w+\(", line):
                print("   ", line.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("check", "code"))
    args = parser.parse_args()
    print(f"PyTorch {torch.__version__} | CPU | C++ extension via load_inline")
    {"check": check, "code": code}[args.task]()


if __name__ == "__main__":
    main()
