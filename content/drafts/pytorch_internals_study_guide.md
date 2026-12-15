# PyTorch internals, from a tensor to a compiled backward pass

Why can a one-line PyTorch function become a fused kernel, while a custom kernel needs a shape rule and a derivative? Follow one operation through the stack to find out. The example is the activation at the center of a SwiGLU feed-forward layer, after the two projections have produced a gate `g` and a value `v`.

```python
import torch
import torch.nn.functional as F

def swiglu(g, v):
    return F.silu(g) * v
```

The source links into the repository are pinned to **v2.7.1**. The companion `pytorch_internals_lab.py` runs the eager examples and checks compiled training on CPU. The research draws on Edward Yang’s internals essays, the PyTorch 2 paper, PyTorch’s developer notes and the source code. Start with sections 1–4 to understand execution. Section 5 gives the three implementation choices and working code.

## 1. What is inside a tensor?

For a dense strided tensor, distinguish the bytes from the description of those bytes. The Python tensor wraps a C++ tensor handle. Its `TensorImpl` tracks the storage reference and metadata such as sizes, strides, dtype and storage offset. A view can have its own description of the same storage. Autograd attaches information such as the gradient edge, gradient accumulator and hooks through separate autograd metadata. This distinction explains how two views can share values while participating in different gradient computations. [Yang’s illustrated tensor walkthrough][internals] · [Tensor views][views] · [C++ tensor wrapper][wrapper] · [TensorImpl][impl] · [AutogradMeta][meta]

For a strided tensor the element at index `(i, j)` is at `storage_offset + i * stride(0) + j * stride(1)`, measured in elements.

```python
base = torch.arange(12).reshape(3, 4)
view = base[1:, ::2]
assert tuple(view.shape) == (2, 2)
assert view.stride() == (4, 2)
assert view.storage_offset() == 4
assert view[1, 1].item() == 10  # 4 + 1*4 + 1*2
assert view.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
```

**What happens when Python calls `F.silu(g)`?** In this eager example the dispatcher sees `aten.silu.default`. It selects an implementation from the operator’s table using dispatch keys from the inputs and thread-local state. Feature implementations such as autograd can do their work and redispatch to the next applicable implementation. A backend kernel then computes the values. Multiplication is a second operator, `aten.mul.Tensor`. Composite operators can instead expand into other ATen operations. [Yang’s dispatcher walkthrough][dispatcher] · [PyTorch’s description of dispatch and redispatch][extend]

**Follow SiLU in the actual source.** Its functional schema delegates to the structured `silu.out` implementation. The CPU/CUDA `silu_out` implementation calls a device stub. Follow the stub to the CPU loop or the CUDA kernel, depending on the input. A separate derivative declaration specifies which backward formula to use when autograd records the operation. [SiLU schemas][silu-schema] · [Device stub call][silu-stub] · [CPU kernel][silu-cpu] · [CUDA kernel][silu-cuda] · [Derivative declaration][silu-derivative]

## 2. How autograd builds and executes backward

In ordinary grad-enabled eager execution, a differentiable operation with an input requiring grad runs its forward computation and records a backward node when needed. An output’s `grad_fn` is the entry point. A node’s `next_functions` are edges to earlier gradient computations. A leaf that requires grad normally has `grad_fn is None`. The engine can still deliver a gradient to its accumulator. The forward execution determines the graph afresh, so a Python branch can produce a different graph on the next call. [Autograd mechanics][autograd] · [Developer walkthrough of the engine][engine-guide]

With both SwiGLU inputs requiring gradients, the lab observed `MulBackward0` at the output. One edge leads to `SiluBackward0` on the gate branch. The other leads directly to `AccumulateGrad` for the value. Inspect this with `python pytorch_internals_lab.py graphs`. These class names describe this particular eager trace and may change across releases.

For equal-shaped inputs, the edge labels below show the gradient passed to each node. Read from the output toward the inputs.

```mermaid
flowchart TD
    U["Incoming gradient u"] --> M["MulBackward0"]
    M -->|"u × v"| S["SiluBackward0"]
    M -->|"u × SiLU(g)"| V["AccumulateGrad for v"]
    S -->|"u × v × SiLU′(g)"| G["AccumulateGrad for g"]
```

A backward node evaluates a **vector–Jacobian product (VJP)**. For `y = f(x)` and an incoming gradient `u`, it computes `J_f(x)ᵀ u`. For a scalar loss, `loss.backward()` implicitly starts at 1. For a multi-element output, supply a cotangent of the same shape, for example `torch.autograd.grad(y, (g, v), grad_outputs=u)`. The latter returns the requested gradients. Ordinary `loss.backward()` accumulates contributions into leaf `.grad` fields, so a second training step can add to an existing value. [Autograd API][autograd-api] · [How computational graphs execute][engine-blog]

Underneath, one backward invocation creates a `GraphTask`. The engine tracks dependencies and buffers gradient contributions until a node is ready. If an intermediate is used twice, both contributions enter its VJP. A node can save selected forward tensors for this computation. By default, autograd records their version counters and can detect an intervening in-place write when it unpacks them. A normal backward releases saved intermediates as it proceeds. `retain_graph=True` keeps them for another traversal. `create_graph=True` records derivative computations for a potential higher derivative. [Engine evaluation loop][engine-src] · [SavedVariable unpacking][saved-src] · [In-place correctness checks][autograd]

## 3. Which hook observes which event?

| What you want to observe or change | Interface | What the hook receives and when it runs |
|---|---|---|
| Gradient arriving at a tensor | `t.register_hook(fn)` | Receives the incoming gradient for `t`. Return a replacement gradient to change what flows onward, or `None` to observe. Works on leaves and intermediates requiring grad. [Tensor hook API][tensor-hook] |
| A parameter’s accumulated `.grad` | `leaf.register_post_accumulate_grad_hook(fn)` | Receives the **leaf tensor** after its `.grad` has been updated. Read `leaf.grad` inside the callback. This makes an existing accumulated value visible. [Autograd hook ordering][hook-order] |
| Inputs or outputs of one backward formula | `t.grad_fn.register_prehook(fn)` and `register_hook(fn)` | A node pre-hook receives a tuple of output gradients entering the local derivative. A node post-hook receives `(grad_inputs, grad_outputs)` after the derivative ran. These hooks depend on that node executing. [Autograd graph API][autograd-api] |
| An activation being stored or restored for backward | `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` | `pack(t)` produces the stored representation. `unpack(obj)` must reconstruct the needed tensor and may run multiple times. One use is activation offload. [Saved-tensor hooks tutorial][saved-hooks] |
| Inputs or outputs of a layer | `module.register_forward_pre_hook`, `register_forward_hook`, `register_full_backward_hook` | Forward hooks surround a call such as `module(x)`. A full backward hook receives input and output gradient tuples at the module boundary. [Module hooks][module-api] |
| Operations performed on or around a tensor | `__torch_function__`, `__torch_dispatch__`, dispatch modes | The first intercepts overridable Python API calls. The second sees operators that reach its ATen dispatcher key. A composite operation can appear as its constituent operators. The lab uses `TorchDispatchMode` to print the eager SwiGLU calls. [Tensor subclasses and dispatch modes][extend] |

**A hook experiment with a result you can predict.** Let `x = 2`, `h = x.square()` and `loss = h + h`. Start `x.grad` at 10, retain `h.grad`, and attach a tensor hook to `h` that returns half its incoming gradient. Run `python pytorch_internals_lab.py hooks`.

| Observation in execution order | Value | Reason |
|---|---:|---|
| Tensor hook on `h` | 2 | Each use in `h + h` contributes 1. The hook returns 1. |
| Pre-hook on the square backward node | 1 | It sees the replacement gradient. The retained `h.grad` also becomes 1. |
| Post-hook on the square node | 4 | The local derivative is `2x = 4`, multiplied by 1. |
| Tensor hook on leaf `x` | 4 | This is the contribution from this backward call. |
| Post-accumulation hook on `x` | 14 | The leaf accumulator added 4 to the existing 10. |

In v2.7.1, `Tensor.register_hook` stores callbacks in an ordered dictionary and returns a removable handle. For a tensor with a `grad_fn`, registration connects that dictionary to the current node. The engine calls tensor hooks before node pre-hooks, updates retained gradients, executes the node, runs eligible leaf post-accumulation hooks, then runs node post-hooks. That order applies locally. With `torch.autograd.grad(loss, h)`, a tensor hook on `h` can fire even when the engine stops before executing the node that produced `h`. Hooks registered before an in-place change can remain associated with the earlier gradient function. [Python hook registration][hook-src] · [Engine hook calls][hook-engine] · [Leaf accumulation][accum-src] · [Precise firing rules][hook-order]

The same lab uses a separate sigmoid forward to show saved-tensor packing and unpacking. Returning `t.detach()` from the example packer retains the original storage. For actual CPU offload, see `torch.autograd.graph.save_on_cpu` and the pack/unpack examples. [Saved-tensor hooks tutorial][saved-hooks] · [Autograd graph API][autograd-api]

## 4. How `torch.compile` changes execution

| Stage | What it does for a training function | How to see it |
|---|---|---|
| **TorchDynamo** | Intercepts Python frame execution and symbolically interprets bytecode. It extracts supported tensor computation into an FX graph, emits code to call the compiled region and records guards for the assumptions that make reuse valid. | `python pytorch_internals_lab.py graphs` prints `gm.code` from a small custom backend. [Dynamo deep dive][dynamo] |
| **Fake tensors and symbolic shapes** | Propagate metadata such as shape, dtype, device and stride through operators during tracing. A dimension can be a symbolic integer. This is where an external operation needs a way to describe its outputs without reading input values. | Compare the real allocator and fake implementation in section 5. [Fake tensors][fake] |
| **AOTAutograd** | Traces a joint computation for a differentiable captured region and partitions it into forward and backward graphs. Along this path functionalization represents supported mutations in functional form, and decompositions can turn an operator into simpler operations. Partitioning determines what the forward saves and what the backward recomputes. | `TORCH_LOGS="aot_graphs"` shows the graphs. Inspect the extra return values of the forward and the inputs to the backward. [AOTAutograd with worked graphs][aot] |
| **TorchInductor** | Lowers and schedules those graphs. It can fuse compatible operations, emit C++ on CPU or Triton on supported GPUs, and call existing kernels or external operators. Generated code depends on device, layout, shape and version. | `TORCH_LOGS="output_code"` shows the generated wrapper and kernels. [PyTorch 2 paper][pt2] · [Compiler troubleshooting][troubleshoot] |

**Graph break, guard failure and external call mean different things.** A graph break ends a capture region, for example at a data-dependent Python `if g.sum() > 0`. With the usual partial-graph setting, supported code can resume in another graph. A guard failure happens when a later invocation no longer matches a cached specialization, for example after a dtype or shape change. It can trigger recompilation. A registered external operation can stay inside a captured FX graph as one call. `fullgraph=True` requires the target function to be captured as one Dynamo graph for that specialization. Forward and backward can still have separate graphs and launch several kernels. [Dynamo deep dive][dynamo] · [`torch.compile` arguments][compile-api] · [Graph breaks and recompilation][troubleshoot]

**What the generated code showed.** For two contiguous `(2, 3)` float32 inputs on CPU, we ran a compiled forward and then `out.sum().backward()`. The sum was outside the compiled callable.

| What we inspected | Native `F.silu(g) * v` | Registered NumPy forward from section 5 |
|---|---|---|
| Dynamo FX | SiLU followed by multiplication | One `torch.ops.internals_lab.swiglu.default` call |
| AOT forward and backward | The forward returned the output and the two inputs needed later. The backward recomputed sigmoid. | The forward retained the named custom op. The backward contained ordinary ATen operations from our registered derivative. |
| CPU code generated by Inductor | One fused forward kernel named `cpp_fused_mul_silu_0` | The forward wrapper called the registered op. Inductor generated a fused C++ kernel for the backward formula. |

To reproduce these two graphs with only one shape, run from the directory containing the lab.

```bash
TORCH_LOGS="aot_graphs,output_code" python - <<'PY'
import torch
from pytorch_internals_lab import swiglu, swiglu_external

for fn in (swiglu, swiglu_external):
    g, v = [torch.randn(2, 3, requires_grad=True) for _ in range(2)]
    y = torch.compile(fn, fullgraph=True)(g, v)
    y.sum().backward()
PY
```

**What about backward hooks under compilation?** Normal compiled training already generates backward graphs for captured differentiable forward regions. The surrounding eager autograd engine may still run hooks and join regions. PyTorch’s separately enabled **Compiled Autograd** integrates with that engine to capture a larger runtime backward, potentially including traceable hooks. For module hooks in 2.7, install hooks before compilation and verify their observed values and timing with the actual backend. A Python side effect such as logging can affect capture. [Compiled Autograd tutorial][compiled-autograd] · [2.7 module hook support][module-compile]

Here is a leaf hook outside the compiled forward. At `g = 0` and `v = 2`, the incoming gate gradient is 1. The hook triples it, and the accumulator adds 3 to the existing 10.

```python
p = torch.tensor(0.0, requires_grad=True)
p.grad = torch.tensor(10.0)
seen = []
before = p.register_hook(lambda incoming: incoming * 3)
after = p.register_post_accumulate_grad_hook(lambda leaf: seen.append(leaf.grad.item()))
torch.compile(swiglu, fullgraph=True)(p, torch.tensor(2.0)).backward()
assert seen == [13.0]
before.remove()
after.remove()
```

## 5. Choose how to implement a new operation

| Your requirement | Use | What you supply |
|---|---|---|
| The forward is expressible in PyTorch and its ordinary derivative is correct | A Python function or `nn.Module` | Write the forward. Autograd derives gradients and the compiler can inspect the constituent operations. [Extending PyTorch][extend] |
| You need to control the derivative or choose which tensors to save | `torch.autograd.Function` | Call `.apply`. Supply forward, saved context and a backward VJP. Keep the paths you expect Dynamo and AOTAutograd to capture traceable. [Extending autograd][extend] |
| Python calls foreign code such as NumPy or an external CUDA library | `torch.library.custom_op`, or `TORCH_LIBRARY` for C++ registration | Define an accurate operator schema and device implementation. Supply fake output metadata for capture and register the backward formula for training. [Functional custom operators][functional-ops] · [Training registrations][registrations] |
| You own a Triton kernel and want the compiler to see its launch | `torch.library.triton_op` with `torch.library.wrap_triton` | Wrap the Triton launch and add an autograd registration when training requires one. Compiler visibility can enable optimizations around the launch. Inspect output code for the actual fusion decisions. [Triton integration recipe][triton] |

### A. Use a native composition as the reference

The `swiglu` function at the beginning is already differentiable and compile-compatible. Keep it as an independent oracle when you introduce an explicit backward or a kernel. Use a nonuniform incoming gradient in comparisons so a mistake in broadcasting or an elementwise derivative is easier to catch. [Extension guidelines][extend] · [Gradcheck mechanics][gradcheck]

### B. Define an explicit, traceable VJP

Let `s = sigmoid(g)` and `u = ∂L/∂y`. For elementwise inputs the two contributions are `u · v · s · (1 + g · (1 − s))` for the gate and `u · g · s` for the value. When the inputs broadcast, each gradient must be summed back to its input’s shape. Saving the original inputs also lets eager autograd differentiate the derivative formula.

```python
class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(gate, value):
        return F.silu(gate) * value

    @staticmethod
    def setup_context(ctx, inputs, output):
        gate, value = inputs
        ctx.save_for_backward(gate, value)

    @staticmethod
    def backward(ctx, u):
        gate, value = ctx.saved_tensors
        s = gate.sigmoid()
        dg = u * value * s * (1 + gate * (1 - s))
        dv = u * (gate * s)
        return dg.sum_to_size(gate.shape), dv.sum_to_size(value.shape)

def layer(gate, value):
    return SwiGLU.apply(gate, value)

gate = torch.randn(2, 1, requires_grad=True)
value = torch.randn(1, 3, requires_grad=True)
y = torch.compile(layer, fullgraph=True)(gate, value)
y.sum().backward()
assert gate.grad.shape == (2, 1) and value.grad.shape == (1, 3)
```

Backward receives one cotangent per forward output and returns one gradient per forward input, with `None` where an input has no derivative. Save tensors with `ctx.save_for_backward` so autograd can manage their lifetime and apply saved-tensor hooks. If a second derivative matters, recompute differentiable intermediates from saved inputs in backward or expose needed intermediates as forward outputs. The split `forward`/`setup_context` form also lets you extend the function for `torch.func`. Forward-mode AD and batching have additional `jvp` and `vmap` contracts. [Autograd extension contract][extend] · [Double backward tutorial][double] · [Extending torch.func][func]

### C. Register an external kernel

Here is the complete registration pattern for a CPU NumPy implementation. It reuses the VJP from B. Its contract accepts dense strided float32 or float64 CPU inputs of matching dtype, permits broadcasting, mutates no input and returns a fresh contiguous output.

```python
import numpy as np
from torch import Tensor

def allocate_output(gate, value):
    if gate.layout != torch.strided or value.layout != torch.strided:
        raise ValueError("Expected strided tensors")
    if gate.device.type != "cpu" or value.device != gate.device:
        raise ValueError("Expected CPU tensors")
    if gate.dtype not in (torch.float32, torch.float64) or value.dtype != gate.dtype:
        raise ValueError("Expected matching float32 or float64 inputs")
    return gate.new_empty(torch.broadcast_shapes(gate.shape, value.shape))

@torch.library.custom_op("guide::swiglu", mutates_args=(), device_types="cpu")
def external_swiglu(gate: Tensor, value: Tensor) -> Tensor:
    out = allocate_output(gate, value)
    g = gate.detach().resolve_neg().numpy()
    v = value.detach().resolve_neg().numpy()
    s = np.exp(-np.logaddexp(np.zeros((), dtype=g.dtype), -g))
    np.multiply(g * s, v, out=out.numpy())
    return out

@external_swiglu.register_fake
def fake_swiglu(gate, value):
    return allocate_output(gate, value)

external_swiglu.register_autograd(SwiGLU.backward, setup_context=SwiGLU.setup_context)
```

The **real implementation** computes values. The **fake implementation** describes the output using metadata only. Sharing an allocation rule keeps the two aligned for broadcast and noncontiguous inputs. An unconditional `empty_like(gate)` would give the wrong shape when a `(2, 1)` gate broadcasts against a `(1, 3)` value. The **autograd registration** makes the VJP available to eager execution and AOTAutograd. If your backward calls another foreign kernel, register that kernel too and call its registered operator from the derivative. For a C++/CUDA extension, declare the schema with `TORCH_LIBRARY`, provide kernels with `TORCH_LIBRARY_IMPL` and load the definitions before adding Python-side registrations. [2.7 torch.library API][library] · [Functional operators and fake implementations][functional-ops] · [Training registrations][registrations] · [C++/CUDA operators tutorial][cpp-ops]

## 6. Reproduce and diagnose

The lab ran on Linux x86-64 with **PyTorch 2.7.1+cpu, Python 3.12 and NumPy 2.3.5**. The CPU Inductor run used the system C++ compiler, g++ 14.2. NumPy supplies the foreign forward so all three paths run on the same machine. CUDA and Triton are covered through source and tutorials. [Inductor CPU debugging and profiling][cpu-debug]

```bash
# In an isolated Python environment, to match the tested CPU wheel
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5

python pytorch_internals_lab.py hooks
python pytorch_internals_lab.py graphs
python pytorch_internals_lab.py check --backend eager
python pytorch_internals_lab.py check --backend aot_eager
python pytorch_internals_lab.py check --backend inductor
```

| Check | What a passing result establishes for the supplied examples |
|---|---|
| `gradcheck` on float64 | The analytical first derivative agrees with finite differences. The lab checks both custom implementations. |
| `gradgradcheck` in eager | The derivative formula itself has the tested second derivatives. |
| `torch.library.opcheck` | The registered operator passes PyTorch’s schema, autograd registration, fake tensor and AOT dispatch checks on the tested inputs. Gradient mathematics has its own `gradcheck` above. |
| Compiled forward **and backward** parity | All three implementations match the native eager output and both input VJPs for a random cotangent. The five cases cover contiguous inputs, a transpose, broadcasting of both inputs, a scalar gate and an empty batch. All passed with `fullgraph=True` on the three backends above. |

For a local failure, run the uncompiled function first. Then use the backend ladder above. `backend="eager"` adds Dynamo capture. `"aot_eager"` also exercises the AOT forward/backward path. `"inductor"` adds code generation. To investigate a graph break or repeated compilation, use `TORCH_LOGS="graph_breaks,recompiles,guards"`. To understand a memory or fusion result, inspect `aot_graphs` and `output_code`. Warm-cache execution and the first compilation measure different costs. [Compiler troubleshooting][troubleshoot] · [Logging keys][logging] · [Compiler caches][caching] · [opcheck and gradcheck][library]

One concrete recompilation showed up while building this lab. Compiling `SwiGLUFunction.apply` and the registered operator object directly sent both through the same internal Python wrapper in 2.7.1. Across the test shapes, Dynamo reported eight cached specializations for that wrapper and a failed guard on the callable’s type. Giving each implementation its own named Python entry point let all five cases pass with the default limit. The diagnostic pointed to the wrapper’s code object, which is where Dynamo associates its cache entries. [Per-code-object caching in the compile API][compile-api]

## Source reading order

| Read in this order | What to look for |
|---|---|
| 1. Tensor representation and operator dispatch | Work through the stride examples, then follow one redispatch. The 2019 essay provides the intuition. The v2.7.1 links in section 1 locate the implementation. [PyTorch internals][internals] · [Let’s talk about the dispatcher][dispatcher] |
| 2. Eager autograd | Read the saved-tensors and hook-order sections first. Use the developer walkthrough to find `SavedVariable`, `Node` and `GraphTask` in C++. [Autograd mechanics][autograd] · [How to read the autograd codebase][engine-guide] · [How graphs execute][engine-blog] |
| 3. Python capture and compiled backward | Trace an example with guards in the Dynamo deep dive. Then compare an AOT forward’s extra outputs with its backward’s inputs before reading the Inductor fusion discussion in the paper. [Dynamo deep dive][dynamo] · [AOTAutograd worked example][aot] · [PyTorch 2, ASPLOS 2024][pt2] |
| 4. Building and testing a new operator | Read `Extending PyTorch` for a custom VJP, the functional-operator tutorial for fake metadata and the registration tutorial for training. Carry the same tests to the C++ or Triton implementation. [Extending PyTorch][extend] · [Functional custom ops][functional-ops] · [Custom-op training][registrations] · [Triton recipe][triton] |

For a debugger session in the compiler checkout, follow the captured region into these v2.7.1 entry points. [Dynamo’s instruction translator][dynamo-src] · [AOTAutograd module compilation][aot-src] · [Inductor’s `compile_fx`][inductor-src]

[internals]: https://blog.ezyang.com/2019/05/pytorch-internals/
[dispatcher]: https://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/
[views]: https://docs.pytorch.org/docs/2.7/tensor_view.html
[wrapper]: https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/autograd/python_variable.h#L17
[impl]: https://github.com/pytorch/pytorch/blob/v2.7.1/c10/core/TensorImpl.h#L440
[meta]: https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/autograd/variable.h#L205
[extend]: https://docs.pytorch.org/docs/2.7/notes/extending.html
[silu-schema]: https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/native_functions.yaml#L5232
[silu-stub]: https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/Activation.cpp#L288
[silu-cpu]: https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cpu/Activation.cpp#L1166
[silu-cuda]: https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cuda/ActivationSiluKernel.cu#L23
[silu-derivative]: https://github.com/pytorch/pytorch/blob/v2.7.1/tools/autograd/derivatives.yaml#L2096
[engine-src]: https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/autograd/engine.cpp#L1061
[engine-guide]: https://dev-discuss.pytorch.org/t/how-to-read-the-autograd-codebase/383
[engine-blog]: https://pytorch.org/blog/how-computational-graphs-are-executed-in-pytorch/
[autograd]: https://docs.pytorch.org/docs/2.7/notes/autograd.html
[autograd-api]: https://docs.pytorch.org/docs/2.7/autograd.html
[saved-src]: https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/autograd/saved_variable.cpp#L126
[tensor-hook]: https://docs.pytorch.org/docs/2.7/generated/torch.Tensor.register_hook.html
[hook-order]: https://docs.pytorch.org/docs/2.7/notes/autograd.html#backward-hooks-execution
[hook-src]: https://github.com/pytorch/pytorch/blob/v2.7.1/torch/_tensor.py#L652
[hook-engine]: https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/autograd/engine.cpp#L1013
[accum-src]: https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/autograd/functions/accumulate_grad.cpp#L25
[saved-hooks]: https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html
[module-api]: https://docs.pytorch.org/docs/2.7/generated/torch.nn.Module.html
[dynamo]: https://docs.pytorch.org/docs/2.7/torch.compiler_dynamo_deepdive.html
[fake]: https://docs.pytorch.org/docs/2.7/torch.compiler_fake_tensor.html
[aot]: https://docs.pytorch.org/functorch/stable/notebooks/aot_autograd_optimizations.html
[pt2]: https://docs.pytorch.org/assets/pytorch2-2.pdf
[troubleshoot]: https://docs.pytorch.org/docs/2.7/torch.compiler_troubleshooting.html
[compile-api]: https://docs.pytorch.org/docs/2.7/generated/torch.compile.html
[compiled-autograd]: https://docs.pytorch.org/tutorials/intermediate/compiled_autograd_tutorial.html
[module-compile]: https://docs.pytorch.org/docs/2.7/torch.compiler_nn_module.html
[functional-ops]: https://docs.pytorch.org/tutorials/advanced/python_custom_ops_functional.html
[registrations]: https://docs.pytorch.org/tutorials/advanced/python_custom_ops_registrations.html
[triton]: https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html
[gradcheck]: https://docs.pytorch.org/docs/2.7/notes/gradcheck.html
[double]: https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html
[func]: https://docs.pytorch.org/docs/2.7/notes/extending.func.html
[library]: https://docs.pytorch.org/docs/2.7/library.html
[cpp-ops]: https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html
[logging]: https://docs.pytorch.org/docs/2.7/logging.html
[caching]: https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html
[cpu-debug]: https://docs.pytorch.org/tutorials/intermediate/inductor_debug_cpu.html
[dynamo-src]: https://github.com/pytorch/pytorch/blob/v2.7.1/torch/_dynamo/symbolic_convert.py#L1055
[aot-src]: https://github.com/pytorch/pytorch/blob/v2.7.1/torch/_functorch/aot_autograd.py#L1069
[inductor-src]: https://github.com/pytorch/pytorch/blob/v2.7.1/torch/_inductor/compile_fx.py#L1706
