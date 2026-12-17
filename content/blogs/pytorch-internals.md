---
title: "PyTorch Operator Fusion - What Happens When You Run F.silu(g) * v"
date: 2025-12-03
tags: ["pytorch", "pytorch-internals", "autograd", "torch-compile", "inductor", "custom-ops", "triton"]
author: "Ryan H."
description: "Follow one SwiGLU activation through PyTorch 2.15: strided tensors and the dispatcher, the autograd graph and engine, every kind of backward hook, how Dynamo, AOTAutograd and Inductor turn a training step into fused kernels, and five ways to add your own operation that works in eager and compiled training. Includes CPU, C++ and Triton GPU labs."
summary: "Trace F.silu(g) * v from a Python call to a fused compiled backward kernel. Predict what every autograd hook sees, read torch.compile's graphs and generated code, and build a custom op with autograd.Function, torch.library, C++ or Triton that passes gradcheck, opcheck and compiled-backward parity."
ShowToc: true
TocOpen: true
math: true
---

On a GPU, `F.silu(g) * v`, the activation in the middle of a SwiGLU feed-forward layer, runs as five kernels per training step in eager PyTorch and as two under `torch.compile`. The compiled step is 1.74× faster, and it moves 1.75× fewer bytes. Replace the body with a call into a C++ or CUDA library that PyTorch cannot see into, and `torch.compile` still produces a working training step. It does so only after you tell PyTorch three things it can no longer work out for itself: the shape of the output, the derivative, and the fact that the call leaves its inputs alone.

Most of the time you never need to know how PyTorch runs your code. You need to know when a gradient hook prints a value you didn't expect, when an in-place edit breaks backward, when a compiled model recompiles every step or holds more memory than eager, or when you wrap a kernel that neither autograd nor the compiler can see into. A small set of mechanisms explains all of these: strided tensors, the dispatcher, the autograd graph and its engine, and the four stages of `torch.compile`. Everything you add to PyTorch, from a hook to a Triton kernel, plugs into one of them.

This guide follows one operation through each layer:

```python
import torch
import torch.nn.functional as F

def swiglu(gate, value):
    return F.silu(gate) * value
```

Every claim comes with a lab command and the output it printed on PyTorch 2.15. Sections 2–4 cover eager execution: tensors, dispatch, and autograd. Section 5 covers hooks. Sections 6–7 cover `torch.compile`. Sections 8–9 build the same operation five ways, from a one-line composition to C++ and Triton kernels, and prove each one correct in eager and compiled training. Section 10 lists what to read next.

## 1. How to use this guide

**What you should already know.** You have trained a model in PyTorch. You have written an `nn.Module`, called `loss.backward()`, and tried `torch.compile`. You know the chain rule. You don't need to read C++: the source links are there for when you want to verify a claim or set a breakpoint.

**Versions.** Everything was run on **PyTorch 2.15.0**. Operator names, generated node names, and kernel names can change between releases. The mechanisms in this guide have been stable since PyTorch 2.0.

**The labs.** Three scripts in [`/pytorch-internals/`](/pytorch-internals/README.md) produce every output in this post:

```bash
python -m pip install torch==2.15.0 numpy    # CPU is enough for lab.py
python lab.py tensor                         # each task prints one section's evidence
python cpp_lab.py check                      # needs a C++ compiler and `pip install ninja`
python triton_lab.py check                   # needs an NVIDIA GPU; imports lab.py
```

- [`lab.py`](/pytorch-internals/lab.py) runs on any CPU. Inductor's CPU backend needs a C++ compiler on your `PATH`: Xcode command-line tools on macOS, `g++` on Linux.
- [`cpp_lab.py`](/pytorch-internals/cpp_lab.py) builds a C++ operator with `torch.utils.cpp_extension.load_inline`, which also needs `ninja`.
- [`triton_lab.py`](/pytorch-internals/triton_lab.py) needs an NVIDIA GPU and the Triton that ships with the CUDA wheel of PyTorch.

| Section | Concept | Lab task | Afterward you can |
|---|---|---|---|
| 2 | Storage, strides, views, version counters | `lab.py tensor` | Predict which writes are visible through which views |
| 3 | The dispatcher and its keys | `lab.py dispatch` | Say what `__torch_function__` and `__torch_dispatch__` will see |
| 4 | The autograd graph and engine | `lab.py graphs`, `lab.py trace`, `lab.py saved` | Explain where a gradient is summed, and when a saved tensor is checked |
| 5 | Hooks | `lab.py hooks`, `lab.py saved` | Pick the hook for an event and predict its value |
| 6 | Dynamo, AOTAutograd, Inductor | `lab.py compile`, `triton_lab.py code`, `triton_lab.py kernels` | Read what the forward saves and what got fused |
| 7 | Graph breaks, guards, recompiles | `lab.py breaks` | Tell a graph break from a recompile in the logs |
| 8 | Five ways to add an operation | `lab.py mistakes`, `cpp_lab.py code` | Choose an implementation and supply what the compiler can't see |
| 9 | Proving a custom op correct | `lab.py check`, `cpp_lab.py check`, `triton_lab.py check` | Ship a custom op that is correct eager and compiled |
## 2. A tensor is a strided view over storage

Two facts about tensors explain a surprising number of bugs. A kernel that indexes flat memory gives wrong answers for a transposed input. And an in-place write through one view can break the backward of a computation that never touched that view. Both follow from the split between a tensor's bytes and its description of them.

A Python `torch.Tensor` wraps a C++ `at::Tensor`, which points to a `TensorImpl`. [THPVariable][src-thpvariable] · [TensorImpl][src-tensorimpl] The `TensorImpl` holds the description: sizes, strides, a storage offset, the dtype, the device, and a set of dispatch keys (Section 3). The bytes live in a separate, untyped `StorageImpl` that many `TensorImpl`s can share. Autograd's per-tensor state, including `grad`, `grad_fn` and hooks, sits in an `AutogradMeta` object that is allocated only when a tensor first needs it. [AutogradMeta][src-autogradmeta] · [Tensor views][views-docs] · [Yang's illustrated walkthrough][ezyang-internals]

For a strided tensor, element `(i, j)` lives at `storage_offset + i * stride(0) + j * stride(1)`, counted in elements. A view, made by slicing, transposing or `view`, is a new `TensorImpl` with different numbers over the same storage:

```python
base = torch.arange(12.0).reshape(3, 4)
view = base[1:, ::2]
```

```text
$ python lab.py tensor
base  sizes (3, 4) strides (4, 1) offset 0
view  sizes (2, 2) strides (4, 2) offset 4
view[1, 1] = 10.0 = storage[4 + 1*4 + 1*2]
same storage: True
view._base: (12,) | base._base is view._base: True
view is contiguous: False
versions before/after view.mul_: (0, 0) -> (1, 1)
base after the write:
 tensor([[  0.,   1.,   2.,   3.],
        [ 40.,   5.,  60.,   7.],
        [ 80.,   9., 100.,  11.]])
transpose sizes (3, 5) strides (1, 3) contiguous: False
dispatch keys of a CPU float tensor: DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
```

Read the output for three lessons:

- **`_base` points at the root tensor that owns the storage**, not at the tensor you sliced. `base` is itself a view of the 12-element `arange`, so both views report the same `(12,)` root.
- **Views share a version counter.** `view.mul_(10)` bumped the counter of `base` too. Autograd uses this counter to detect that a saved tensor changed (Section 4.4), which is how a write through one view can invalidate a backward that saved another.
- **A transpose is not contiguous.** Its strides are `(1, 3)`. A kernel that walks memory assuming row-major order, like the Triton kernel in Section 8.4, must call `.contiguous()` first or honor the strides.

## 3. One call through the dispatcher

`F.silu(g)` is a Python call, but most of what makes PyTorch PyTorch happens after it: autograd recording, autocast, functionalization, tensor subclasses, `vmap`, and the choice between a CPU and a CUDA kernel. All of them are layers of one mechanism, the **dispatcher**. Knowing its order tells you what a `__torch_dispatch__` mode can see, why `no_grad` is cheap but not free, and where a custom operator plugs in.

### 3.1 Dispatch keys decide which layer runs next

Every operator has a schema, such as `silu(Tensor self) -> Tensor`, and a table with one kernel slot per **dispatch key**. A call computes the set of keys from its tensor arguments, adds the thread-local "include" keys, removes the thread-local "exclude" keys, and runs the kernel of the highest-priority key left. [Key-set computation][src-key-extractor] · [Yang's dispatcher walkthrough][ezyang-dispatcher] The lab prints the winner under four modes, then part of `silu`'s table (paths shortened):

```text
$ python lab.py dispatch
highest-priority dispatch key for gate
  default         -> DispatchKey.AutogradCPU
  no_grad         -> DispatchKey.AutogradCPU
  inference_mode  -> DispatchKey.ADInplaceOrView
  autocast(cpu)   -> DispatchKey.AutocastCPU
aten::silu dispatch table, selected rows
   CPU: registered at .../RegisterCPU_1.cpp:4078 [kernel]
   Python: registered at .../PythonFallbackKernel.cpp:192 [backend fallback]
   ADInplaceOrView: fallthrough registered at .../VariableFallbackKernel.cpp:103 [backend fallback]
   AutogradCPU: registered at .../generated/VariableType_3.cpp:11554 [autograd kernel]
   AutocastCPU: fallthrough registered at .../autocast_mode.cpp:333 [backend fallback]
```

Every CPU tensor created outside inference mode carries `AutogradCPU`, whether or not it requires a gradient. Under `no_grad`, the autograd kernel still runs. It just records nothing. `inference_mode` excludes the autograd keys entirely, so the call skips that layer. `AutocastCPU` wins only inside `torch.autocast`, because the default thread-local state excludes it. A **fallthrough** entry, like `ADInplaceOrView` for an out-of-place op such as `silu`, means "skip me". [Default thread-local keys][src-tls-keys] · [Inference mode][src-inference-mode]

A kernel does its work and then **redispatches** with its own key removed. The autograd kernel for `silu` records `SiluBackward0`, excludes the autograd keys, and calls `silu` again, which lands on the CPU kernel. From the top, the order that matters for this post is: autocast → autograd → `ADInplaceOrView` → functionalization → Python (`__torch_dispatch__`) → backend. [Extending PyTorch: native API][extending-native] · [DispatchKey enum][src-dispatchkey]

### 3.2 What `__torch_function__` and `__torch_dispatch__` see

Python can hook in at two heights. A `TorchFunctionMode` intercepts the Python API call before the dispatcher runs. A `TorchDispatchMode` runs at the Python key, *below* autograd, so it sees ATen operators after autograd has recorded them. [Extending PyTorch][extending]

```text
$ python lab.py dispatch
forward of F.silu(gate) * value
  torch_function: silu
  torch_dispatch: aten.silu.default
  torch_function: mul
  torch_dispatch: aten.mul.Tensor
backward of out.sum()
  torch_dispatch: aten.sum.default
  torch_dispatch: aten.ones_like.default
  torch_dispatch: aten.expand.default
  torch_dispatch: aten.mul.Tensor
  torch_dispatch: aten.mul.Tensor
  torch_dispatch: aten.detach.default
  torch_dispatch: aten.silu_backward.default
  torch_dispatch: aten.detach.default
forward of F.linear(gate, weight), a CompositeImplicitAutograd operator
  torch_function: linear
  torch_dispatch: aten.t.default
  torch_dispatch: aten.mm.default
```

Three things in this output generalize:

- **The backward is ordinary operators.** `MulBackward0` became two `aten.mul` calls, and `SiluBackward0` became one `aten.silu_backward` call. Section 6 relies on this: anything that intercepts ATen operators can record the backward too.
- **Composite operators arrive as their pieces.** `aten::linear` has a `CompositeImplicitAutograd` kernel. It runs at the autograd key and expands into `t` and `mm` before reaching the Python key, so a dispatch mode never sees `linear`. A `CompositeExplicitAutograd` kernel runs below autograd instead and needs its own derivative. [native_functions.yaml guide][native-readme]
- **The derivative formula can depend on the mode.** With `create_graph=True`, the same backward runs sigmoid, multiply and add instead of `silu_backward`, because `derivatives.yaml` picks a twice-differentiable formula when grad mode is on during backward. Run `python lab.py dispatch` to see the extra block.

### 3.3 Follow SiLU through the source

You can trace the whole path in the v2.15.0 source in five files:

1. **The schema.** [`native_functions.yaml`][src-silu-schema] declares `silu` as `structured_delegate: silu.out`. Codegen produces the Python binding, the dispatcher registration, and the autograd kernel from this one entry.
2. **The structured kernel.** [`TORCH_META_FUNC(silu)`][src-silu-meta] computes the output's shape and dtype. [`silu_out`][src-silu-stub] calls `silu_stub`.
3. **The device stub.** `silu_stub` is a *second* dispatch, inside the kernel, keyed on device type and CPU instruction set rather than on dispatch keys. [DispatchStub][src-dispatchstub]
4. **The kernels.** The [CPU loop][src-silu-cpu] and the [CUDA kernel][src-silu-cuda] compute `x / (1 + exp(-x))` elementwise.
5. **The derivative.** [`derivatives.yaml`][src-silu-derivative] maps `silu` to `silu_backward`, or to `infinitely_differentiable_silu_backward` when grad mode is on during backward. Codegen turns this entry into `SiluBackward0`.

The rest of the post builds on these five files. A native operator gets its shape rule from the meta function and its derivative from `derivatives.yaml`. Section 8 provides the same two pieces for an operator PyTorch doesn't know.
## 4. Autograd records a graph, and the engine walks it

Every backward hook, every "modified by an inplace operation" error, and every tensor that stays alive between forward and backward comes from two structures. One is the graph that autograd records during the forward. The other is the task the engine creates for each backward call. This section builds both for SwiGLU.

### 4.1 The forward records nodes and edges

The graph is recorded by the autograd kernel from Section 3.1. Codegen writes one for every operator with a `derivatives.yaml` entry. In grad mode, when any input requires a gradient, each of them runs the same three steps in the same order. [Autograd kernel codegen][src-codegen-order]

1. **Before the computation**, it creates the backward **node**, such as `SiluBackward0`, the class codegen generates from `silu`'s `derivatives.yaml` entry. It points the node's **edges** at the nodes that produced each input. Then it saves the inputs the derivative formula reads, as `SavedVariable` fields inside the node. [SavedVariable][src-saved-ctor]
2. **The computation**: it redispatches below autograd, and the CPU kernel computes the output. The autograd kernel never touches the values.
3. **After the computation**, it sets the output's `grad_fn` to the new node. [set_history][src-set-history] If the formula reads the output, as `sigmoid`'s does, it saves the output now, because the output didn't exist before the kernel ran.

Here is the forward of a SwiGLU training step, `loss = (F.silu(g) * v).sum()`, with `g` and `v` as leaves that require gradients:

```mermaid
sequenceDiagram
    autonumber
    participant Py as Python
    participant AG as AutogradCPU kernel
    participant CPU as CPU kernel
    participant G as Autograd graph
    Py->>AG: s = F.silu(g)
    AG->>G: new SiluBackward0<br/>edge → AccumulateGrad(g)
    AG->>G: save g in SiluBackward0
    AG->>CPU: redispatch silu(g)
    CPU-->>AG: s
    AG->>G: s.grad_fn = SiluBackward0
    AG-->>Py: s
    Py->>AG: out = s * v
    AG->>G: new MulBackward0<br/>edges → SiluBackward0, AccumulateGrad(v)
    AG->>G: save v and s in MulBackward0
    AG->>CPU: redispatch mul(s, v)
    CPU-->>AG: out
    AG->>G: out.grad_fn = MulBackward0
    AG-->>Py: out
    Py->>AG: loss = out.sum()
    Note over AG,G: same steps, SumBackward0 saves only out's shape
    AG-->>Py: loss
```

You can read `next_functions` to see the edges. Each edge is a pair of a node and an input index. A leaf has `grad_fn is None`, so the edge for `g` leads to an `AccumulateGrad` node, which adds into `g.grad`. The first operation that uses a leaf creates its `AccumulateGrad`. The leaf keeps only a weak reference to it, so every graph that uses `g` while that node is alive shares it. [grad_accumulator][src-grad-accumulator] · [Autograd mechanics][autograd-notes] · [Autograd graph API][autograd-graph]

```text
$ python lab.py graphs
eager backward root: MulBackward0
its next_functions: ['SiluBackward0', 'AccumulateGrad']
SiluBackward0 next_functions: ['AccumulateGrad']
gate.grad_fn: None | gate.is_leaf: True
```

**The saved tensors are your activation memory, and they live inside the nodes.** `SiluBackward0` holds `g`; `MulBackward0` holds `v` and `s`. Once the multiply has run, the forward has no further use for `s`. It stays alive anyway, even when your code never names it, because `loss.grad_fn` owns `SumBackward0`, whose edge owns `MulBackward0`, which owns `s`. The whole graph and every activation in it stay alive as long as `loss` does, or until backward frees them (Section 4.3). The lab shows the order. It prints a line from a saved-tensor `pack` hook (Section 5.3) each time a node saves a tensor, from a `TorchDispatchMode` each time an operator reaches the kernel, and the output's `grad_fn` after each line of Python:

```text
$ python lab.py trace
forward of s = F.silu(g); out = s * v; loss = out.sum()
  pack: g
  torch_dispatch: aten.silu.default
  s.grad_fn: SiluBackward0
  pack: v
  pack: s
  torch_dispatch: aten.mul.Tensor
  out.grad_fn: MulBackward0
  torch_dispatch: aten.sum.default
  loss.grad_fn: SumBackward0
```

Each `pack` line comes before its operator's kernel line, as in steps 3–4 and 10–11 of the diagram. `SumBackward0` packs nothing.

The forward rebuilds this graph on every call. A Python `if` that takes a different branch next step simply records a different graph, which is why eager PyTorch never needs to know about your control flow.

### 4.2 Each node computes a vector–Jacobian product

A node never builds a Jacobian. For $y = f(x)$ and an incoming gradient $u = \partial L/\partial y$, it returns the **vector–Jacobian product** (VJP) $J_f(x)^\top u$. For $y = \mathrm{SiLU}(g) \odot v$ with $\sigma$ the sigmoid, the two VJPs are elementwise:

$$
\frac{\partial L}{\partial v} = u \odot \mathrm{SiLU}(g), \qquad
\frac{\partial L}{\partial g} = u \odot v \odot \sigma(g)\,\bigl(1 + g\,(1 - \sigma(g))\bigr).
$$

The diagram shows which node computes which factor. Read it from the output toward the inputs.

```mermaid
flowchart TD
    U["incoming gradient u"] --> M["MulBackward0"]
    M -->|"u × v"| S["SiluBackward0"]
    M -->|"u × SiLU(g)"| V["AccumulateGrad → v.grad"]
    S -->|"u × v × SiLU′(g)"| G["AccumulateGrad → g.grad"]
```

`loss.backward()` on a scalar starts with $u = 1$. For a non-scalar output, you pass the cotangent yourself, as in `torch.autograd.grad(y, (g, v), grad_outputs=u)`, which returns the gradients instead of storing them. `backward()` **adds** into each leaf's `.grad`, so a second step without zeroing sums both steps' gradients. [Autograd API][autograd-api]

### 4.3 The engine runs one GraphTask per backward call

`loss.backward()` starts in Python, which creates the seed gradient `ones_like(loss)`. [_make_grads][src-make-grads] It then calls into C++, which releases the GIL and calls `Engine::execute`. `torch.autograd.grad()` takes the same path. [run_backward][src-run-backward] `Engine::execute` creates a `GraphTask` for that call. [Engine::execute][src-engine-execute] The task walks the graph once from the roots to count how many edges feed each node. [compute_dependencies][src-engine-deps] When a tensor feeds two operators, both gradient contributions arrive at its producer, and the engine sums them in that node's input buffer. The node runs once, when its count reaches zero. [InputBuffer][src-input-buffer] · [evaluate_function][src-engine-evaluate]

Ready nodes wait in a priority queue ordered by reentrant depth and then by sequence number, so on one device the node created last runs first. `AccumulateGrad` nodes get the largest possible sequence number, so they run as soon as they are ready. [ReadyQueue ordering][src-engine-queue] · [AccumulateGrad][src-accumulate] Nodes for CPU tensors run on the thread that called `backward()`. Each GPU gets one long-lived worker thread that all backward calls share. [ready_queue][src-engine-threads] · [How computational graphs are executed][pfn-blog]

From there the engine runs one loop until the task has no work left. It pops the highest-priority ready node and runs it. It releases the tensors that node saved. Then it adds each output gradient to the input buffer of the node at the end of that edge, and pushes that node once its count reaches zero. [thread_main][src-thread-main] · [evaluate_function][src-engine-evaluate] Here is that loop on the graph from Section 4.1, on a CPU:

```mermaid
sequenceDiagram
    autonumber
    participant Py as Python
    participant E as Engine
    participant Q as ReadyQueue
    participant N as Node
    Note over Py: seed = ones_like(loss)
    Py->>E: run_backward, GIL released
    Note over E: new GraphTask counts edges into each node<br/>MulBackward0, SiluBackward0, both AccumulateGrads: 1
    E->>Q: push SumBackward0 with seed
    Q-->>E: pop SumBackward0
    E->>N: run SumBackward0: u = seed expanded
    Note over E,N: run = tensor pre-hooks, pre-hooks, apply, post-hooks
    E->>Q: MulBackward0 count 0: push
    Q-->>E: pop MulBackward0
    E->>N: run MulBackward0<br/>unpack v, s<br/>u·v for s, u·s for v
    E->>N: release_variables: drop v, s
    E->>Q: push SiluBackward0, AccumulateGrad(v)
    Q-->>E: pop AccumulateGrad(v), largest sequence_nr
    E->>N: run AccumulateGrad: v.grad = u·s
    Q-->>E: pop SiluBackward0
    E->>N: run SiluBackward0<br/>unpack g<br/>u·v·SiLU′(g) for g
    E->>N: release_variables: drop g
    E->>Q: push AccumulateGrad(g)
    Q-->>E: pop AccumulateGrad(g)
    E->>N: run AccumulateGrad: g.grad = u·v·SiLU′(g)
    E-->>Py: return, no tasks left
```

The same lab run shows the backward. It adds a node pre-hook that prints each node as it starts and an `unpack` hook that prints each saved tensor as a node reads it. It hides `aten.detach` calls, which here only rewrap tensors without computing anything:

```text
$ python lab.py trace
backward of loss.backward()
  torch_dispatch: aten.ones_like.default
  run: SumBackward0
  torch_dispatch: aten.expand.default
  run: MulBackward0
  unpack: v
  unpack: s
  torch_dispatch: aten.mul.Tensor
  torch_dispatch: aten.mul.Tensor
  run: AccumulateGrad(v)
  run: SiluBackward0
  unpack: g
  torch_dispatch: aten.silu_backward.default
  run: AccumulateGrad(g)
after backward
  MulBackward0._saved_self: RuntimeError: Trying to backward through the graph a second time
  every node ran on the calling thread: True
```

Three things in this output follow from the loop:

- **The queue, not the graph, decides the order.** `SiluBackward0` and `AccumulateGrad(v)` became ready together at step 9, and `AccumulateGrad(v)` ran first. So `v.grad` was final before the engine started on `g`'s gradient. That is when a post-accumulate hook (Section 5.1) can step `v`'s optimizer while the backward continues.
- **A node reads its saved tensors only when it runs, and gives them up as soon as it returns** (steps 7–8 and 13–14). Activation memory shrinks as the backward walks the graph. Reading a saved tensor afterwards raises the same error a second backward would.
- **Everything ran on the thread that called `backward()`**, because every tensor is on the CPU. With CUDA tensors, the nodes would run on that GPU's worker thread instead.

Three arguments change the walk:

- `torch.autograd.grad(outputs, inputs)` and `backward(inputs=...)` mark which nodes are needed and skip the rest. [init_to_execute][src-engine-init]
- `retain_graph=True` keeps the saved tensors. By default the engine releases them as each node finishes, and a second backward through the same graph fails. [Release after execution][src-engine-release]
- `create_graph=True` records the backward computation itself as a graph, so you can differentiate it again.

### 4.4 Saved tensors carry a version check

When a node saves a tensor, autograd stores it as a `SavedVariable` that remembers the tensor's version counter at that moment. Every in-place operation bumps the counter. Section 2 showed that views share one. On unpack, the engine compares the two versions and refuses to compute with data that changed. [SavedVariable::unpack][src-saved-unpack]

```text
$ python lab.py saved
modify a saved tensor in place, then call backward
  RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]], which is output 0 of Sigmoid, is at version 1; expected version 0 instead
the same mutation while saved-tensor hooks are active
  no error; z.grad = [0.0, -1.3513] | correct = [0.25, 0.1966]
```

The second result is the one to remember. While saved-tensor hooks are active (Section 5.3), `unpack` skips the version check. The source says so in one line: "Only check version counter in the case without hooks". [Version check][src-saved-check] The same in-place write then produces wrong gradients with no error. The autograd notes promise that a backward without errors computed correct gradients. That promise does not hold while saved-tensor hooks, including activation offloading and checkpointing, are active. [In-place correctness checks][autograd-inplace]

The grad modes control whether the forward records anything at all. Under `torch.no_grad()`, autograd kernels still run, but they record no nodes. Under `torch.inference_mode()`, PyTorch also skips the bookkeeping for views and version counters. The tensors it creates can never be saved for backward or changed in place outside the mode. [Grad modes][autograd-modes]

## 5. Which hook sees which event

Hooks are how logging, gradient clipping, activation offloading, optimizer-in-backward, and FSDP-style communication attach to training without editing the model. Each hook observes a different event in Section 4's machinery. A hook on the wrong event fires at the wrong time, or not at all.

### 5.1 Choose the hook by the event you need

| To observe or change | Register | The hook receives, and when |
|---|---|---|
| The gradient arriving at a tensor | `t.register_hook(fn)` | The incoming gradient for `t`, before the node that consumes it runs. Return a tensor to replace it. Works on leaves and intermediates. [Tensor.register_hook][tensor-hook] |
| A parameter's `.grad` after accumulation | `p.register_post_accumulate_grad_hook(fn)` | The leaf tensor itself, right after its `AccumulateGrad` runs, partway through the backward. Read `p.grad`. This is the hook behind optimizer-in-backward. [Optimizer step in backward][opt-in-backward] |
| The inputs or outputs of one backward formula | `t.grad_fn.register_prehook(fn)`, `t.grad_fn.register_hook(fn)` | A pre-hook gets the gradients entering the node. A post-hook gets `(grad_inputs, grad_outputs)` after it ran. Both may return replacements. Both fire only if the node executes. [Node hooks][autograd-graph] |
| Gradients of several tensors at once | `torch.autograd.graph.register_multi_grad_hook(tensors, fn, mode=...)` | With `mode="all"`, a list with `None` for tensors that got no gradient. With `mode="any"`, the first gradient computed. [Multi-grad hook][autograd-graph] |
| A tensor saved for backward | `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` | `pack(t)` once, when the forward saves `t`. `unpack(obj)` each time the backward needs it, possibly more than once. [Saved-tensor hooks][saved-hooks-notes] |
| A module's inputs and outputs | `register_forward_pre_hook`, `register_forward_hook`, `register_full_backward_pre_hook`, `register_full_backward_hook` | Arguments and outputs around `module(x)`. Gradients with respect to the module's outputs (pre-hook) and inputs (hook). Global versions in `torch.nn.modules.module` fire before per-module hooks. [Module hooks][module-api] |
| Every operator call | `TorchFunctionMode`, `TorchDispatchMode` | Python API calls, or ATen operators below autograd (Section 3). [Extending PyTorch][extending] |

### 5.2 Predict five hook values, then run them

Here is a graph small enough to compute by hand. Let `x = 2`, so `h = x.square()` is 4 and `loss = h + h`. Start with `x.grad = 10`, as if an earlier backward had already accumulated 10. Retain `h.grad`. Attach a tensor hook to `h` that halves its gradient and a node pre-hook to `h.grad_fn` that triples it. Then predict what each hook sees before you read on.

```python
x = torch.tensor(2.0, requires_grad=True)
x.grad = torch.tensor(10.0)
h = x.square()
h.retain_grad()
h.register_hook(lambda grad: grad * 0.5)
h.grad_fn.register_prehook(lambda grad_outputs: (grad_outputs[0] * 3,))
# ... plus printing hooks on h.grad_fn (post), x (tensor), and x (post-accumulate)
(h + h).backward()
```

```text
$ python lab.py hooks
1. tensor hook on h, incoming: 2.0 -> returns half
2. pre-hook on h.grad_fn (PowBackward0), sees: 1.0 -> returns triple
3. post-hook on h.grad_fn, gradient for x: 12.0
4. tensor hook on leaf x, incoming: 12.0
5. x after accumulation: 22.0
h.grad (retained): 1.0 | x.grad: 22.0
```

| Observation | Value | Why |
|---|---:|---|
| Tensor hook on `h` | 2 | Each use of `h` in `h + h` contributes 1, and the input buffer sums them. The hook returns 1. |
| Pre-hook on `PowBackward0` | 1 | It sees what the tensor hook returned, and returns 3. |
| Post-hook on `PowBackward0` | 12 | The local derivative is $2x = 4$, times the 3 that entered the node. |
| Tensor hook on `x` | 12 | This backward's contribution, before accumulation. |
| Post-accumulate hook on `x` | 22 | `AccumulateGrad` added 12 to the existing 10. |
| Retained `h.grad` | **1**, not 3 | Retaining a gradient is itself a tensor hook, and it runs before node pre-hooks. |

The last row tells you the order inside one node. The engine runs the tensor hooks first, then the `retain_grad` hook, then the node's pre-hooks, then the node itself, then its post-hooks. [call_tensor_pre_hooks][src-engine-hooks] · [Hooks ordering note][src-node-hooks] For an `AccumulateGrad` node, "the node itself" includes the post-accumulate hooks, so they fire before that node's post-hooks. [AccumulateGrad::apply][src-accumulate-hook] The [autograd notes][hook-order] list `retain_grad` after the pre-hooks. The code has run it before them since at least v2.7.1, and the lab result above follows the code.

Three more rules from the same notes and source:

- **A tensor hook can fire for a node that never runs.** `torch.autograd.grad(loss, h)` stops at `h`, but the engine still calls `h`'s tensor hooks. Node hooks on `h.grad_fn` don't fire. With `loss.backward(inputs=[h])`, by contrast, the engine executes `h.grad_fn` and its node hooks fire.
- **Hooks follow the node, not the variable.** After an in-place operation gives `h` a new `grad_fn`, hooks registered earlier stay with the old node.
- **Module backward hooks change the graph.** A full backward hook wraps the module's inputs and outputs in `BackwardHookFunction` nodes. That is why `y.grad_fn` becomes `BackwardHookFunctionBackward`, and why in-place changes to those inputs and outputs inside `forward` raise an error. [Module hooks][module-api] · [Module hook implementation][src-module-hooks]

### 5.3 Saved-tensor hooks: offload, compress, or recompute activations

The tensors that nodes save are your activation memory. In a transformer, they usually outweigh the parameters. `saved_tensors_hooks(pack, unpack)` intercepts each save. `pack(t)` returns any object, and `unpack(obj)` must return a tensor equal to the one saved. [Saved-tensor hooks][saved-hooks-notes]

```text
$ python lab.py saved
forward of z.sigmoid() inside saved_tensors_hooks
  pack: (2,) torch.float32
backward
  unpack: (2,) torch.float32
```

Three built-in features are pack/unpack pairs:

- **`torch.autograd.graph.save_on_cpu()`** packs each saved tensor into CPU memory, pinned if you ask, and copies it back in unpack. [save_on_cpu][autograd-graph]
- **Non-reentrant activation checkpointing**, `torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)`, packs nothing and reruns `fn` in the backward to rebuild what it needs. Selective activation checkpointing adds a policy that saves some operators' outputs, matmuls for example, and recomputes the rest. [Activation checkpointing][checkpoint-docs] · [Checkpointing techniques][ac-blog]
- **Compression** is a pack that returns a smaller copy. Autograd never checks the dtype that unpack returns. A bfloat16 copy passes silently through an elementwise backward but makes a matmul's backward fail with a dtype error, so cast back in unpack.

Three rules keep pack hooks correct. Detach the tensor inside `pack`: since 2.14 the notes warn that it arrives with its `grad_fn` and can form a reference cycle. [Saved-tensor hook notes][saved-hooks-notes] Never modify it in place. And remember Section 4.4: while hooks are active, nothing checks the version counter for you.
## 6. torch.compile in four stages, on one function

On the GB10, compiling the SwiGLU training step cuts it from five GPU kernels to two and from 7.85 ms to 4.52 ms. Compiling can also go wrong: it can quietly split your function, recompile every step, or keep more memory than you expect. Each of these outcomes is decided at one of four stages. This section runs `F.silu(g) * v` through each stage and shows its output.

| Stage | What it does in a training step | How to see it |
|---|---|---|
| **TorchDynamo** | Hooks CPython's frame evaluation (PEP 523), interprets the function's bytecode symbolically, and records tensor operations into an FX graph. Records **guards**, the conditions under which the graph may be reused. | A custom backend that prints `gm.code` (`lab.py graphs`), `TORCH_LOGS=graph_code,guards`. [Dynamo deep dive][dynamo-deepdive] · [Core concepts][dynamo-concepts] |
| **Fake tensors, symbolic shapes** | Run every operator on tensors that have metadata but no data, so the compiler knows each output's shape, dtype and strides. A size can be a symbol such as `s8`. | `TORCH_LOGS=dynamic`. [Fake tensors][fake-tensor] · [Dynamic shapes][dynamic-shapes] |
| **AOTAutograd** | Traces the forward and the backward together into one joint graph, functionalizes mutations, applies decompositions, then **partitions** the joint graph into a forward graph and a backward graph. The partition decides what the forward saves. | A printing `aot_autograd` backend (`lab.py compile`), `TORCH_LOGS=aot_graphs`. [Compiled backward semantics][compile-backward] · [Min-cut recomputation][mincut-post] |
| **TorchInductor** | Lowers each graph to a loop-level IR, fuses compatible operations, and generates C++/OpenMP on CPU or Triton on GPU. Calls library kernels and opaque custom operators as they are. | `TORCH_LOGS=output_code`, `run_and_get_code`. [Inductor design][inductor-post] · [PyTorch 2 paper][pt2-paper] |

### 6.1 Dynamo captures each implementation differently

A Dynamo backend is any function that takes an FX `GraphModule` and returns a callable. The lab's backend prints the graph and runs it unchanged (output trimmed):

```text
$ python lab.py graphs
Dynamo FX graph for the composition
def forward(self, L_gate_ : torch.Tensor, L_value_ : torch.Tensor):
    ...
    silu = torch.nn.functional.silu(l_gate_);  l_gate_ = None
    mul = silu * l_value_;  silu = l_value_ = None
    return (mul,)

Dynamo FX graph for the autograd.Function
    ...
    autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_gate_, l_value_, non_differentiable_idx = [], saved_for_backward_idx = [0, 1])
    ...

Dynamo FX graph for the custom op (NumPy)
    ...
    swiglu_default = torch.ops.internals_lab.swiglu.default(l_gate_, l_value_);  l_gate_ = l_value_ = None
    ...
```

The three graphs show how much the compiler can see:

- **The composition** is two transparent operations. Later stages can decompose, differentiate and fuse them.
- **The `autograd.Function`** becomes a higher-order operator that holds two subgraphs, Dynamo's traces of your `forward` and `backward`. It also records which inputs you saved. The compiler sees inside both, so your backward formula can be fused. [autograd_function_apply][src-autograd-function-apply]
- **The custom operator** is one opaque call. Dynamo never looks inside it. Everything the compiler needs, the output's metadata and the derivative, must come from registrations (Section 8.3).

Each captured graph comes with guards. Here is part of what `TORCH_LOGS=guards` printed for one compile:

```text
TENSOR_MATCH: check_tensor(L['g'], Tensor, DispatchKeySet(CPU, BackendSelect, ADInplaceOrView, AutogradCPU), torch.float32, device=None, requires_grad=False, size=[2, 3], stride=[3, 1])
NO_TENSOR_ALIASING: check_no_aliasing(L['g'], L['v'])
```

Every later call evaluates these checks, which run in C++, before reusing the compiled code. When a check fails, Dynamo recompiles (Section 7.2).

### 6.2 AOTAutograd decides what the forward saves

To compile a training step, AOTAutograd runs your graph and its autograd backward under fake tensors and records both as one joint graph. In that graph the forward's inputs are `primals_*` and the incoming gradients are `tangents_*`. A **partitioner** then cuts the joint graph in two. Every value that crosses the cut must be saved by the forward and kept alive until the backward runs. [aot_module_simplified][src-aot-module] · [Joint graph][src-create-joint]

The lab runs the same composition through two partitioners. `default_partition` saves whatever the backward reads. `min_cut_rematerialization_partition`, which `aot_eager` and Inductor use, chooses the cut that minimizes saved bytes and recomputes cheap operations in the backward instead. [Partitioners][src-partitioners] The output is trimmed after the second backward graph's first line:

```text
$ python lab.py compile
===== composition, default partitioner
--- AOT forward graph
def forward(self, primals_1, primals_2):
    silu = torch.ops.aten.silu.default(primals_1)
    mul = torch.ops.aten.mul.Tensor(silu, primals_2)
    return (mul, primals_1, primals_2, silu)
--- AOT backward graph
def forward(self, primals_1, primals_2, silu, tangents_1):
    mul_1 = torch.ops.aten.mul.Tensor(tangents_1, silu);  silu = None
    mul_2 = torch.ops.aten.mul.Tensor(tangents_1, primals_2);  tangents_1 = primals_2 = None
    silu_backward = torch.ops.aten.silu_backward.default(mul_2, primals_1);  mul_2 = primals_1 = None
    return (silu_backward, mul_1)
===== composition, min-cut partitioner
--- AOT forward graph
def forward(self, primals_1, primals_2):
    silu = torch.ops.aten.silu.default(primals_1)
    mul = torch.ops.aten.mul.Tensor(silu, primals_2);  silu = None
    return (mul, primals_1, primals_2)
--- AOT backward graph
def forward(self, primals_1, primals_2, tangents_1):
    silu = torch.ops.aten.silu.default(primals_1)
    ...
```

The forward's return value is the place to look. After the output `mul`, every extra value is an activation saved for the backward. With the default partitioner, the forward saves `silu(g)`, an extra tensor as large as the input. With min-cut, it saves only `g` and `v`. The training step has to keep those anyway, because they are the inputs. The backward recomputes `silu`, which costs one cheap elementwise pass. The GPU measurement in Section 6.3 shows the effect: the eager step holds 256 MiB between forward and backward, and the compiled step holds 128 MiB.

Inductor's real graphs, which `TORCH_LOGS=aot_graphs` prints, differ in two ways. They are decomposed (`silu` becomes `neg`, `exp`, `add`, `div`), and they annotate each saved value as `SavedForBackwardsAOTOutput`. The partition is the same. Inductor exposes the trade-off as a knob, `torch._functorch.config.activation_memory_budget`, which defaults to 1.0. Lower values make the partitioner recompute more to save memory. [Activation checkpointing techniques][ac-blog]

### 6.3 Inductor fuses each graph into kernels

Inductor turns each graph into code. For the composition it generates one kernel for the forward and one for the whole backward. For the custom operator it calls the operator as it is and fuses the registered backward formula, which is ordinary ATen:

```text
$ python lab.py compile
===== what Inductor generates (CPU)
composition        forward : generated kernels ['cpp_fused_mul_silu_0'], calls ops []
composition        backward: generated kernels ['cpp_fused_mul_silu_silu_backward_0'], calls ops []
custom op (NumPy)  forward : generated kernels [], calls ops ['internals_lab.swiglu']
custom op (NumPy)  backward: generated kernels ['cpp_fused_add_mul_rsub_sigmoid_0'], calls ops []
```

```text
$ python triton_lab.py code
composition        forward launches ['triton_poi_fused_mul_silu_0'], backward launches ['triton_poi_fused_mul_silu_silu_backward_0']
autograd.Function  forward launches ['triton_poi_fused_mul_silu_0'], backward launches ['triton_poi_fused_add_mul_rsub_sigmoid_0']
triton op          forward launches ['_fwd_0'], backward launches ['_bwd_0']
```

On the GPU, the names follow the same pattern: `triton_poi_` marks a pointwise Triton kernel, and the suffix lists the operations fused into it. The `autograd.Function`'s backward kernel is named after the operations in *your* formula (`sigmoid`, `rsub`, `mul`, `add`), because Dynamo traced it. The Triton operator's own kernels, `_fwd` and `_bwd`, appear in the generated code under their own names (Section 8.4).

Why does fusion pay? SwiGLU does almost no arithmetic per byte, so its time is the time to move its tensors through memory. Count the tensor-sized reads and writes. Eager runs five kernels per step. In the forward, `silu` reads `g` and writes `s`, and `mul` reads `s` and `v` and writes `y`: 5 passes. In the backward, three kernels read two tensors and write one each: 9 passes. That is 14 passes in total. The fused step reads `g` and `v` and writes `y` in the forward, then reads `u`, `g` and `v` and writes both gradients in the backward: 8 passes. The model predicts a speedup of 14/8 = 1.75×.

```text
$ python triton_lab.py kernels
inputs: two (8192, 8192) torch.bfloat16 tensors of 128 MiB; each step runs forward + backward
variant                kernels  MiB held  ms/step  kernel names
eager composition            5       256     7.85  silu_kernel, MulFunctor, MulFunctor, MulFunctor, silu_backward_kernel
compiled composition         2       128     4.52  triton_poi_fused_mul_silu_0, triton_poi_fused_mul_silu_silu_backward_0
eager triton op              2       128     4.61  _fwd, _bwd
compiled triton op           2       128     4.60  _fwd, _bwd
```

Measured, 7.85 / 4.52 = 1.74×, and three earlier runs gave 1.74–1.75×. Both variants move data at about 238 GB/s, close to the GB10's 273 GB/s of LPDDR5x bandwidth (14 × 128 MiB in 7.85 ms, 8 × 128 MiB in 4.52 ms). Fusion did not make any kernel faster. It removed bytes. The "MiB held" column is Section 6.2's partition: the eager step keeps `silu(g)` alive until the backward, and the compiled step does not. Your numbers will differ by GPU, but the ratios depend only on the pass counts, as long as the tensors are large enough to be bandwidth-bound.

## 7. When compile captures less than you think

Most `torch.compile` problems are performance problems that raise no error. A function can be split into several graphs, or recompiled for every new shape, or fall back to eager after too many recompiles. Each failure leaves a specific trace in the logs.

### 7.1 A graph break splits the function

Dynamo cannot put Python control flow that depends on tensor values into a graph. At such a point it ends the graph, lets Python run the branch, and resumes capture afterwards in a new graph. The log below is trimmed to the key lines:

```python
def gated(gate, value):
    if gate.sum() > 0:  # data-dependent Python control flow
        return swiglu(gate, value)
    return value
```

```text
$ python lab.py breaks
[__graph_breaks] Graph Break Reason: Data-dependent branching
[__graph_breaks]   Explanation: Detected data-dependent branching (e.g. `if my_tensor.sum() > 0:`). Dynamo does not support tracing dynamic control flow.
[__graph_breaks]   Hint: Use `torch.cond` to express dynamic control flow.
  captured graph 0: def forward(self, L_gate_ : torch.Tensor):
    ops: ['sum', 'gt']
  captured graph 1: def forward(self, L_gate_ : torch.Tensor, L_value_ : torch.Tensor):
    ops: ['silu', 'mul']
with fullgraph=True: Unsupported - Data-dependent branching
```

The function compiled into two graphs, with a round trip to Python between them. Each graph is optimized separately, so nothing fuses across the break, and on a GPU the condition forces a device-to-host synchronization. `fullgraph=True` turns the break into an error, which is what you want for code you expect to capture whole. The log links each break type to an entry on the [graph-break site][graph-break-site], and the fix is usually `torch.cond` or a branchless rewrite. [Programming model][programming-model]

### 7.2 A guard failure recompiles it

A graph is reused only while its guards pass. Change the dtype and a guard fails. Change a size and a guard fails again. On that second shape, Dynamo marks the dimension dynamic and compiles a graph that takes the size as a symbol (log trimmed):

```text
$ python lab.py breaks
call with torch.float32 (3, 5)
  captured graph 0: def forward(self, L_gate_ : torch.Tensor, L_value_ : torch.Tensor):
call with torch.float64 (3, 5)
[__recompiles]     - 0/0: tensor 'gate' dtype mismatch. expected Float, actual Double
  captured graph 1: def forward(self, L_gate_ : torch.Tensor, L_value_ : torch.Tensor):
call with torch.float32 (4, 5)
[__recompiles]     - 0/1: tensor 'gate' dtype mismatch. expected Double, actual Float
[__recompiles]     - 0/0: tensor 'gate' size mismatch at index 0. expected 3, actual 4
  captured graph 2: def forward(self, s8 : torch.SymInt, L_gate_ : torch.Tensor, L_value_ : torch.Tensor):
call with torch.float32 (6, 5)
3 graphs for 4 calls | recompile_limit = 8
```

On the third call, Dynamo checked both cached graphs and reported why each failed. The fourth call reused the dynamic graph, with no recompile. Two rules follow from **automatic dynamic shapes**. The first compile is always static. And sizes 0 and 1 stay specialized, so a batch of one still gets its own graph. [Recompilation][recompilation] · [0/1 specialization][zero-one] After `recompile_limit` (8) compiled versions of one function, Dynamo stops compiling it and runs it eagerly. Under `fullgraph=True` it raises instead. In production, `torch.compiler.set_stance("fail_on_recompile")` turns an unexpected recompile into an error. [set_stance][set-stance]

### 7.3 A wrong turn: two functions that shared one cache

The parity check in Section 9 compiles each implementation once and runs it on five cases. The first version of this lab compiled `SwiGLUFunction.apply` and the custom-op object directly. The composition passed, and then Dynamo reported `FailOnRecompileLimitHit` partway through the cases. The lab reproduces the failure:

```text
$ python lab.py breaks
compile SwiGLUFunction.apply and the op object directly, then run the parity cases
  isolate_recompiles=False: FailOnRecompileLimitHit on case 'empty batch'
  isolate_recompiles=True: all cases compiled
```

The cause was that Dynamo caches compiled code **per code object**, not per `torch.compile` call. [torch.compile][compile-api] Neither callable is a Python function with its own bytecode. Dynamo wraps both in the same internal function, `inner` in `torch/_dynamo/external_utils.py`, and guards on the identity of the wrapped object. `TORCH_LOGS=recompiles` shows the guard:

```text
Recompiling function inner in .../torch/_dynamo/external_utils.py:67
    - 1/0: ___check_obj_id(fn, 4611242912), type=<class 'builtin_function_or_method'>
```

So both implementations, each with its several shapes and dtypes, filled the eight cache entries of one shared code object. The same thing happens when you compile one function under two backends in one process. That is why `triton_lab.py` calls `torch.compiler.reset()` between backends. There are three fixes. Give each implementation its own `def`, as the lab does. Pass `isolate_recompiles=True`, which gives a `torch.compile` call its own cache and limit. Or raise the limit for that call with `recompile_limit=`.

### 7.4 Hooks and compiled backward

Normal compiled training compiles the backward of each captured forward graph ahead of time, but the eager autograd engine still runs the graph between those pieces. So tensor hooks on leaves still fire as in Section 5. At `g = 0` and `v = 2` the gate's incoming gradient is 1, the hook triples it, and the accumulator adds 3 to the existing 10:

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

**Compiled Autograd** goes one step further. Enabled with `torch._dynamo.config.compiled_autograd = True`, it traces the engine's run of the whole backward at runtime, including hooks and gradient accumulation, into one graph. It is still opt-in in 2.15 and has no public `torch.compiler` API. For module hooks, the guidance is unchanged: register them before you compile, and check what they observe with the backend you deploy. [Compiled Autograd tutorial][compiled-autograd] · [Compiling modules with hooks][module-compile]

### 7.5 A debugging ladder

When a compiled run fails or disagrees with eager, change one stage at a time:

1. Run uncompiled. If eager is wrong, the compiler isn't the problem.
2. `backend="eager"` runs only Dynamo. A failure here is a capture problem, such as a graph break or an unsupported Python feature.
3. `backend="aot_eager"` adds AOTAutograd with the min-cut partitioner. A failure here usually means a missing fake implementation, a wrong autograd registration, or a mutation that functionalization rejected.
4. `backend="aot_eager_decomp_partition"` adds Inductor's decompositions.
5. `backend="inductor"` adds code generation. A numerical difference here points at fusion or precision, so compare with `torch.testing.assert_close` tolerances for your dtype.

`TORCH_LOGS="graph_breaks,recompiles,guards"` explains capture, `aot_graphs` explains memory, and `output_code` explains fusion. For a whole training run, set `TORCH_TRACE=/tmp/trace` and open the result with [tlparse][tlparse], which lays out every graph, guard and recompile as a browsable report. Measure compile time and warm-cache time separately. Inductor's FX graph cache and the AOTAutograd cache are both on by default, so a second process starts faster. [Troubleshooting][troubleshooting] · [Logging][logging-docs] · [Compile caching][caching]
## 8. Five ways to add an operation

Sooner or later you need an operation PyTorch doesn't have, or a faster kernel for one it does. Where you implement it decides what autograd and the compiler can see. Whatever they can't see, you must supply yourself. The native `silu` from Section 3.3 gets two pieces from codegen: a shape rule and a derivative. Each option below either keeps those automatic or asks you for them.

| Your situation | Use | You supply | The compiler sees |
|---|---|---|---|
| PyTorch ops express it, and their derivative is fine | A Python function or `nn.Module` | The forward | Every operation. It fuses forward and backward. |
| You need your own backward: stability, memory, or a cheaper formula | `torch.autograd.Function` | `forward`, `setup_context`, `backward` | Both, as subgraphs. It fuses your backward. |
| Code the compiler can't or shouldn't trace: a C extension, a library called through `ctypes`, one named node for export | `torch.library.custom_op` | A typed signature, a kernel, a fake kernel, an autograd registration | One opaque call. It fuses around the call and fuses your backward. |
| You wrote a Triton kernel | `torch.library.triton_op` with `wrap_triton` | The launch code and an autograd registration | Your kernel launch, which Inductor emits in its generated wrapper. It doesn't fuse other operations into your kernel. |
| You wrote a C++ or CUDA kernel | `TORCH_LIBRARY` and `TORCH_LIBRARY_IMPL`, or the stable ABI | A schema string and a kernel per device; fake and autograd from Python | One opaque call |

Read the table top to bottom: **choose the first row that meets your need**. Each row down hides more from the compiler and adds a contract you can get wrong. [Custom operators landing page][custom-ops-landing] · [Choosing an escape hatch][fine-grain-apis]

### 8.1 Keep the composition as your reference

The two-line `swiglu` from the introduction is already differentiable and compiles to two fused kernels. Keep it even after you replace it, as the **oracle** for every other implementation. Compare against it with a random cotangent rather than `out.sum()`. A gradient of all ones hides mistakes in broadcasting and in elementwise derivatives that a random one exposes. [Gradcheck mechanics][gradcheck-notes]

### 8.2 `torch.autograd.Function`: your backward, still traceable

Use a Function when you want to choose what to save or how to differentiate, and the forward is still PyTorch code. With $s = \sigma(g)$ and incoming gradient $u$, the two VJPs from Section 4.2 are `u * v * s * (1 + g * (1 - s))` for the gate and `u * g * s` for the value. When the inputs broadcast, each gradient must be summed back to its input's shape:

```python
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
```

The contract, from the [extension notes][extending-autograd]:

- `backward` receives one gradient per forward output and returns one per forward input, with `None` for inputs that have no gradient.
- Save tensors with `ctx.save_for_backward`, not as attributes on `ctx`. Autograd then frees them on time, checks their versions, and applies saved-tensor hooks.
- Keep `forward` and `setup_context` separate, as above. Only this form works with `torch.func` transforms such as `vmap` and `grad`. [Extending torch.func][extending-func]
- For a correct second derivative, compute `backward` with differentiable PyTorch operations on the saved inputs, as this one does. `gradgradcheck` passes in Section 9.

Under `torch.compile`, Dynamo traces `forward` and `backward` into the `autograd_function_apply` operator you saw in Section 6.1. It does this only when an input requires a gradient; otherwise it simply inlines `forward`. If either method contains something Dynamo cannot trace, such as a `ctypes` call or a custom `jvp`, the whole Function graph-breaks and runs eagerly. NumPy is not such a thing: Dynamo translates many NumPy calls into PyTorch operations, so a Function whose forward calls `.numpy()` and `np.sin` still compiled into one graph with no breaks. [Dynamo's Function support][src-dynamo-function]

### 8.3 `torch.library.custom_op`: a black box with a contract

Use a custom operator when the compiler must not look inside. The lab's NumPy kernel stands in for a C library or a vendor kernel. The decorator turns a typed Python function into a dispatcher operator, `torch.ops.internals_lab.swiglu`, and infers its schema from the type hints. Its contract: dense strided CPU tensors of one float dtype, broadcasting allowed, no input mutated, a fresh contiguous output:

```python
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
```

The operator has three registrations, one for each layer that can no longer see inside:

- **The kernel** computes values. `mutates_args=()` is a promise that no input changes. If you break that promise, `opcheck` reports it. The output must be a new tensor, not an input or a view of one. [custom_op][src-custom-op]
- **The fake kernel** computes only the output's metadata (shape, dtype, device and strides) without reading data. Dynamo and AOTAutograd run it on fake tensors (Section 6). Sharing `cpu_output` with the real kernel keeps the two in agreement for broadcast and non-contiguous inputs. For an output whose size depends on the data, the fake asks `torch.library.get_ctx().new_dynamic_size()` for a symbolic size. [register_fake][src-register-fake]
- **The autograd registration** supplies the VJP to eager autograd and to AOTAutograd. Here it reuses the Function's methods. The backward must be traceable. If it calls a foreign kernel, wrap that kernel in its own custom operator and call that operator, as the Triton backward in Section 8.4 does. [register_autograd][src-register-autograd] · [Training registrations][python-ops-tutorial]

Each registration fails differently when it is missing or wrong. The lab breaks each one:

```text
$ python lab.py mistakes
1. a fake kernel that ignores broadcasting: return torch.empty_like(gate)
   opcheck test_schema: SUCCESS
   opcheck test_autograd_registration: SUCCESS
   opcheck test_faketensor: found mismatched tensor metadata: Shapes torch.Size([2, 3]) and torch.Size([2, 1]) are not equal!
   opcheck test_aot_dispatch_dynamic: SUCCESS
   compiled with aot_eager: no error, output shape (2, 3)
   compiled with inductor: AssertionError: expected size 2==2, stride 3==1 at dim=0; expected size 3==1, stride 1==1 at dim=1
2. no fake kernel
   compiled with eager: TorchRuntimeError: There was no fake impl registered for <CustomOpDef(internals_lab_mistakes::no_fake)>
3. no autograd registration
   forward works: requires_grad=True, grad_fn=GeneratedBackwardFor_internals_lab_mistakes_no_autograd_defaultBackward
   backward: RuntimeError: Trying to backward through internals_lab_mistakes.no_autograd.default but no autograd formula was registered.
   opcheck test_schema: SUCCESS
   opcheck test_autograd_registration: SUCCESS
   opcheck test_faketensor: SUCCESS
   opcheck test_aot_dispatch_dynamic: Trying to backward through internals_lab_mistakes.no_autograd.default but no autograd formula was registered.
```

The first mistake is the easiest to make. `torch.empty_like(gate)` looks right until a `(2, 1)` gate broadcasts against a `(1, 3)` value. Then the fake says `(2, 1)` and the real kernel returns `(2, 3)`. Only two checks caught it: `opcheck`'s fake-tensor test and the metadata assertion that Inductor inserts after every opaque call. `aot_eager` raised nothing and returned the right values, because the real kernel ran. But every operation traced after the call was traced with the wrong shape. Mistake 3 has its own trap: `test_autograd_registration` checks *how* autograd was registered, not *whether* it was, so only the AOT test caught the missing derivative.

### 8.4 `triton_op`: a kernel the compiler can see

Use `torch.library.triton_op` when you own a Triton kernel. The forward kernel loads `g` and `v`, computes in float32, and stores `g * sigmoid(g) * v`. The backward kernel stores both gradients in one pass. The operator wraps each launch in `wrap_triton`. [Triton integration recipe][triton-recipe] · [triton_op][src-triton-op]

```python
@triton_op("internals_lab::swiglu_triton", mutates_args=())
def swiglu_triton(gate: Tensor, value: Tensor) -> Tensor:
    # The kernels index flat memory, so materialize broadcasting and strides first.
    # For contiguous inputs of equal shape, both calls return their inputs unchanged.
    g, v = (t.contiguous() for t in torch.broadcast_tensors(gate, value))
    out = torch.empty_like(g)
    n = out.numel()
    wrap_triton(_fwd)[(triton.cdiv(n, BLOCK),)](g, v, out, n, BLOCK=BLOCK, ACC=_accumulator(g))
    return out
```

`triton_op` differs from `custom_op` in three ways:

- **No fake kernel.** The function body *is* the fake: under fake tensors, PyTorch runs it, records the launch, and skips the kernel.
- **Visible to Inductor.** During compilation, the operator decomposes into its PyTorch operations plus a functional wrapper around the kernel. Inductor analyzes the kernel's Triton IR to learn which arguments it writes, and emits the launch in its own generated code, as `_fwd_0.run(...)` in Section 6.3. For contiguous inputs of equal shape, the broadcast and `contiguous` calls trace to nothing, so no copies appear. By default it does not fuse neighboring operations into your kernel.
- **Inside `torch.compile`, a plain `@triton.jit` launch also works.** The `triton_op` docstring recommends that simpler form when you don't need the dispatcher. Use `triton_op` when you also want eager autograd through `register_autograd`, a CPU fallback through `register_kernel`, or support for tensor subclasses and dispatch modes.

The backward is a second `triton_op`, `swiglu_triton_backward`, called from the registered backward. Nothing registers a derivative for *that* operator, so the operator is differentiable once. `gradgradcheck` says exactly that:

```text
$ python triton_lab.py check
triton op: gradcheck passed
triton op: gradgradcheck raised as expected: Trying to backward through internals_lab.swiglu_triton_backward.default but no autograd formula was registered. Please use register_autograd to add one.
```

Whether that matters depends on your training. Ordinary first-order training never takes a second derivative. Gradient penalties and some meta-learning methods do. For those, register an autograd formula for the backward operator too.

### 8.5 A C++ operator: `TORCH_LIBRARY` plus Python registrations

Most production kernels are C++ or CUDA. The C++ side defines the schema and registers a kernel for one dispatch key, here CPU. A CUDA kernel would go under `TORCH_LIBRARY_IMPL(internals_lab_cpp, CUDA, m)`. The fake kernel and the derivative can still be registered from Python, by operator name:

```cpp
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
```

```python
@torch.library.register_fake("internals_lab_cpp::swiglu")
def _(gate, value):
    return cpu_output(gate, value)


torch.library.register_autograd(
    "internals_lab_cpp::swiglu", SwiGLUFunction.backward, setup_context=SwiGLUFunction.setup_context
)
```

Inductor treats the result like the NumPy operator. It calls the operator, asserts that the output matches the fake's metadata, and fuses the Python backward into one generated kernel:

```text
$ python cpp_lab.py code
--- Inductor forward wrapper, selected lines
    buf0 = torch.ops.internals_lab_cpp.swiglu.default(primals_1, primals_2)
    assert_tensor_metadata(buf0, (3, 5), (5, 1), torch.float32, 'torch.ops.internals_lab_cpp.swiglu.default')
--- Inductor backward wrapper, selected lines
    cpp_fused_add_mul_rsub_sigmoid_0(primals_1, tangents_1, primals_2, buf1, buf2)
```

The lab builds the extension with `torch.utils.cpp_extension.load_inline`, which needs `ninja`. A package would use `setuptools` with `CppExtension` or `CUDAExtension`. [C++/CUDA operators tutorial][cpp-ops-tutorial]

An extension built this way works only with the PyTorch version it was compiled against. The **LibTorch stable ABI** removes that constraint:

- Write the kernel against `torch::stable::Tensor`.
- Register it with `STABLE_TORCH_LIBRARY` and `STABLE_TORCH_LIBRARY_IMPL`, wrapping the function in `TORCH_BOX`.
- Set `TORCH_TARGET_VERSION` to the oldest PyTorch you support.

PyTorch promises its C shims for at least two years. Add `py_limited_api=True`, and one wheel then serves several PyTorch and CPython versions. The same SwiGLU kernel, rewritten this way, passed `opcheck` and compiled under Inductor on 2.15. The only wrinkle: with `load_inline`, pass `no_implicit_headers=True`, or it includes a header that the stable ABI forbids. [Stable ABI notes][stable-abi]

## 9. Prove it: gradcheck, opcheck, and compiled parity

A custom operator can be wrong in four independent ways: its derivative, its registrations, its fake metadata, and its behavior after compilation. No single test covers all four, so the labs run four checks on every implementation:

| Check | What a pass establishes | What it misses |
|---|---|---|
| `torch.autograd.gradcheck` in float64 | The first derivative matches finite differences on small inputs | Fake metadata, compilation |
| `torch.autograd.gradgradcheck` | The backward is itself correctly differentiable | Not needed for ordinary first-order training |
| `torch.library.opcheck` | Default tests: `test_schema` (declared mutation and aliasing are true), `test_autograd_registration`, `test_faketensor` (fake matches real sizes and strides), `test_aot_dispatch_dynamic` (forward and backward trace under AOTAutograd with dynamic shapes) | Whether the gradient values are right. That is `gradcheck`'s job. |
| Parity with the composition, eager and compiled | Output and **both** VJPs match the native composition on five cases: contiguous, transposed, both inputs broadcast, a scalar gate, and an empty batch. The VJPs use a random cotangent. | Inputs outside these cases |

The parity harness, `check_parity` in `lab.py`, is about thirty lines. Each case uses the eager composition as the expected value:

```python
def values_and_vjp(fn, gate, value, cotangent):
    inputs = (gate.detach().requires_grad_(), value.detach().requires_grad_())
    output = fn(*inputs)
    return (output.detach(), *torch.autograd.grad(output, inputs, cotangent))
```

Every implementation passed every check on every backend:

| Implementation | Platform | gradcheck / gradgradcheck | opcheck | Parity: eager, `aot_eager`, `inductor` |
|---|---|---|---|---|
| `autograd.Function` | macOS arm64, Linux arm64 | ✓ / ✓ | — | ✓ |
| `custom_op` (NumPy) | macOS arm64, Linux arm64 | ✓ / ✓ | ✓ all 5 cases | ✓ |
| `TORCH_LIBRARY` (C++) | macOS arm64, Linux arm64 | ✓ / ✓ | ✓ all 5 cases | ✓ |
| `triton_op` | GB10, plus a bfloat16 case | ✓ / ✗ (once-differentiable, by design) | ✓ all 6 cases | ✓ |

```text
$ python lab.py check --backend inductor
autograd.Function: gradcheck and gradgradcheck passed
custom op (NumPy): gradcheck and gradgradcheck passed
contiguous: opcheck, outputs and both input gradients match
transposed: opcheck, outputs and both input gradients match
broadcast both inputs: opcheck, outputs and both input gradients match
scalar gate: opcheck, outputs and both input gradients match
empty batch: opcheck, outputs and both input gradients match
```

Carry the same harness to your own operator. Keep the native composition as the oracle. Add the shapes and strides that production will send. When a compiled case fails, walk the ladder in Section 7.5 to find the stage responsible.

## 10. Reading order and sources

Read in this order. Each stage pairs one explanation with the source file to set a breakpoint in.

| Stage | Read | Then open |
|---|---|---|
| **1. Tensors and dispatch** | [Extending PyTorch: native API][extending-native], the authoritative key order and redispatch. Then Edward Yang's [PyTorch internals][ezyang-internals] (2019) for pictures of strides and views; its TH/THC parts are obsolete. Then [Let's talk about the PyTorch dispatcher][ezyang-dispatcher] (2020) for key sets, fallthroughs and boxing. | [`native_functions.yaml` guide][native-readme], the [SiLU path](#33-follow-silu-through-the-source) |
| **2. Eager autograd** | [Autograd mechanics][autograd-notes], especially the hook-order and saved-tensor sections, keeping Section 5.2's `retain_grad` caveat in mind. Then [How computational graphs are executed in PyTorch][pfn-blog] for GraphTask, ready queues and threads. | [`engine.cpp`][src-engine-evaluate], [`node.h`][src-node-hooks], [`saved_variable.cpp`][src-saved-unpack] |
| **3. torch.compile** | The [programming model][programming-model] for graph breaks, guards and recompiles. The [Dynamo deep dive][dynamo-deepdive] for bytecode, VariableTrackers and guards. The [min-cut recomputation post][mincut-post] for why the forward saves what it saves. The [PyTorch 2 paper][pt2-paper] for the design and its rationale. Ezyang's [torch.compile, the missing manual][missing-manual] for practical debugging. | [`symbolic_convert.py`][src-instruction-translator], [`partitioners.py`][src-partitioners], [`compile_fx.py`][src-compile-fx] |
| **4. Custom operators** | The [custom operators landing page][custom-ops-landing], then [Python custom ops][python-ops-tutorial], the [`torch.library` reference][library-docs] with its "choosing the kind of custom op" decision tree, the [Triton recipe][triton-recipe], the [C++/CUDA tutorial][cpp-ops-tutorial], and the [stable ABI notes][stable-abi]. | [`custom_ops.py`][src-custom-op], [`triton.py`][src-triton-op], [`opcheck`][src-opcheck] |

Three exercises test whether the model stuck:

1. In `lab.py compile`, change the composition to `(F.silu(g) * v) @ w` with a third input `w`. Before you run it, predict which tensors the min-cut forward returns for the backward.
2. In `triton_lab.py`, register an autograd formula for `swiglu_triton_backward` using PyTorch ops, and make `gradgradcheck` pass.
3. Make the NumPy kernel return a non-contiguous output, for example by allocating the transposed shape and returning `.T`, while the fake kernel stays contiguous. Predict which check catches it first, then run `lab.py check`.

## 11. The rules in one place, and a self-check

The guide reduces to ten rules. They hold for PyTorch 2.15 and, in substance, for every release since 2.0.

1. **A tensor is metadata over shared storage.** Views share bytes and a version counter. A kernel that indexes flat memory must call `.contiguous()` or honor strides (Section 2).
2. **Every operator goes through the dispatcher, and autograd is one layer of it.** `__torch_function__` sees the Python call. `__torch_dispatch__` sees ATen operators below autograd, with composite operators already expanded (Section 3).
3. **The backward is a graph of VJP nodes, and one GraphTask runs it.** Contributions to a tensor used twice are summed before its producer runs. `backward()` accumulates into `.grad`; `grad()` returns (Section 4).
4. **Saved tensors are version-checked, except while saved-tensor hooks are active.** Under offloading or custom pack hooks, an in-place write gives silently wrong gradients (Section 4.4).
5. **Choose the hook by the event.** Within one node, the order is: tensor hooks, then `retain_grad`, then pre-hooks, then the node (including post-accumulate hooks), then post-hooks (Section 5).
6. **`torch.compile` is capture, then partition, then codegen.** Dynamo's guards decide reuse. AOTAutograd's partition decides what the forward saves, so read the forward's return values. Inductor decides what fuses, so read `output_code` (Section 6).
7. **For bandwidth-bound operations, fusion speeds things up by removing memory passes.** Count passes to predict the gain: 14 to 8 predicted 1.75×, and the GB10 measured 1.75× (Section 6.3).
8. **A graph break splits a function; a guard failure recompiles it.** The second distinct shape compiles a dynamic graph. Sizes 0 and 1 stay specialized. The recompile limit counts per code object (Section 7).
9. **Choose the least opaque implementation that works.** Composition, then `autograd.Function`, then a custom, Triton or C++ operator (Section 8).
10. **An opaque operator needs four things, and four checks.** It needs a schema, a kernel, a fake kernel with exact sizes and strides, and a traceable autograd formula. Check it with `gradcheck`, `gradgradcheck` if you need it, `opcheck`, and compiled parity with a random cotangent (Section 9).

### Self-check

| Question | Answer |
|---|---|
| Why does a `TorchDispatchMode` see `aten.t` and `aten.mm` but never `aten.linear`? | `linear` has a `CompositeImplicitAutograd` kernel. It expands at the autograd key, which comes before the Python key (Section 3.2). |
| `h.retain_grad()` is set, and a pre-hook on `h.grad_fn` triples the gradient. Does `h.grad` include the tripling? | No. The `retain_grad` hook runs before node pre-hooks (Section 5.2). |
| A teammate adds an in-place op on an activation that your CPU-offload hook packs. What happens? | Backward raises no error and computes wrong gradients. The version check is off while saved-tensor hooks are active (Section 4.4). |
| Why does the compiled SwiGLU step hold 128 MiB between forward and backward, and the eager one 256 MiB? | The min-cut partitioner saves only `g` and `v`, which the step keeps anyway, and recomputes `silu(g)` in the backward. Eager saves `silu(g)` (Section 6.2). |
| The logs show one "size mismatch at index 0" recompile and then none for new batch sizes. Why? | Automatic dynamic shapes: the second distinct size compiled a graph with a symbolic size (Section 7.2). |
| A custom op passes in eager and with `aot_eager`, but Inductor fails with `expected size ... stride ...`. Where is the bug? | In the fake kernel, which returns the wrong metadata. Run `opcheck` and look at `test_faketensor` (Section 8.3). |
| Your op's backward calls a CUDA library through `ctypes`. What must change for `torch.compile`? | Wrap that call in its own custom operator with a fake kernel, and call the operator from the backward (Section 8.3). |
| Your Triton op passes `gradcheck` but fails `gradgradcheck`. Is it broken? | Not for first-order training. Its backward operator has no derivative. Register one only if you need second derivatives (Section 8.4). |

[autograd-notes]: https://docs.pytorch.org/docs/2.15/notes/autograd.html
[autograd-inplace]: https://docs.pytorch.org/docs/2.15/notes/autograd.html#in-place-correctness-checks
[autograd-modes]: https://docs.pytorch.org/docs/2.15/notes/autograd.html#grad-modes
[hook-order]: https://docs.pytorch.org/docs/2.15/notes/autograd.html#backward-hooks-execution
[saved-hooks-notes]: https://docs.pytorch.org/docs/2.15/notes/autograd.html#hooks-for-saved-tensors
[autograd-api]: https://docs.pytorch.org/docs/2.15/autograd.html
[autograd-graph]: https://docs.pytorch.org/docs/2.15/autograd.html#autograd-graph
[tensor-hook]: https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.register_hook.html
[module-api]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html
[opt-in-backward]: https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html
[checkpoint-docs]: https://docs.pytorch.org/docs/2.15/checkpoint.html
[ac-blog]: https://pytorch.org/blog/activation-checkpointing-techniques/
[pfn-blog]: https://pytorch.org/blog/how-computational-graphs-are-executed-in-pytorch/
[extending]: https://docs.pytorch.org/docs/2.15/notes/extending.html
[extending-native]: https://docs.pytorch.org/docs/2.15/notes/extending.html#extending-torch-native-api
[extending-autograd]: https://docs.pytorch.org/docs/2.15/notes/extending.html#extending-torch-autograd
[extending-func]: https://docs.pytorch.org/docs/2.15/notes/extending.func.html
[views-docs]: https://docs.pytorch.org/docs/2.15/tensor_view.html
[ezyang-internals]: https://blog.ezyang.com/2019/05/pytorch-internals/
[ezyang-dispatcher]: https://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/
[native-readme]: https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/README.md
[gradcheck-notes]: https://docs.pytorch.org/docs/2.15/notes/gradcheck.html
[library-docs]: https://docs.pytorch.org/docs/2.15/library.html
[custom-ops-landing]: https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html
[python-ops-tutorial]: https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html
[cpp-ops-tutorial]: https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html
[triton-recipe]: https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html
[stable-abi]: https://docs.pytorch.org/docs/2.15/notes/libtorch_stable_abi.html
[fine-grain-apis]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_fine_grain_apis.html
[dynamo-deepdive]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamo_deepdive.html
[dynamo-concepts]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html
[fake-tensor]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_fake_tensor.html
[dynamic-shapes]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_backed_unbacked.html
[compile-backward]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_backward.html
[mincut-post]: https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467
[inductor-post]: https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747
[pt2-paper]: https://docs.pytorch.org/assets/pytorch2-2.pdf
[programming-model]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/programming_model.html
[graph-break-site]: https://meta-pytorch.github.io/compile-graph-break-site/gb/gb0170.html
[recompilation]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/programming_model.recompilation.html
[zero-one]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_zero_one_specialization.html
[set-stance]: https://docs.pytorch.org/docs/2.15/generated/torch.compiler.set_stance.html
[compile-api]: https://docs.pytorch.org/docs/2.15/generated/torch.compile.html
[compiled-autograd]: https://docs.pytorch.org/tutorials/intermediate/compiled_autograd_tutorial.html
[module-compile]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_nn_module.html
[tlparse]: https://github.com/meta-pytorch/tlparse
[troubleshooting]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_troubleshooting.html
[logging-docs]: https://docs.pytorch.org/docs/2.15/logging.html
[caching]: https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html
[missing-manual]: https://docs.google.com/document/d/1y5CRfMLdwEoF1nTk9q8qEu1mgMUuUtvhklPKJ2emLU8/edit
[src-thpvariable]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/python_variable.h#L17-L28
[src-tensorimpl]: https://github.com/pytorch/pytorch/blob/v2.15.0/c10/core/TensorImpl.h#L469-L540
[src-autogradmeta]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/variable.h#L225-L231
[src-key-extractor]: https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/core/dispatch/DispatchKeyExtractor.h#L24-L47
[src-tls-keys]: https://github.com/pytorch/pytorch/blob/v2.15.0/c10/core/DispatchKeySet.h#L670-L686
[src-inference-mode]: https://github.com/pytorch/pytorch/blob/v2.15.0/c10/core/InferenceMode.h#L64-L69
[src-dispatchkey]: https://github.com/pytorch/pytorch/blob/v2.15.0/c10/core/DispatchKey.h#L136
[src-silu-schema]: https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/native_functions.yaml#L5282-L5302
[src-silu-meta]: https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/Activation.cpp#L137-L139
[src-silu-stub]: https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/Activation.cpp#L291-L295
[src-dispatchstub]: https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/DispatchStub.h#L10-L35
[src-silu-cpu]: https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/cpu/Activation.cpp#L1132-L1162
[src-silu-cuda]: https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/cuda/ActivationSiluKernel.cu#L23-L36
[src-silu-derivative]: https://github.com/pytorch/pytorch/blob/v2.15.0/tools/autograd/derivatives.yaml#L2138-L2140
[src-codegen-order]: https://github.com/pytorch/pytorch/blob/v2.15.0/tools/autograd/gen_variable_type.py#L2272-L2301
[src-saved-ctor]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/saved_variable.cpp#L15-L80
[src-set-history]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/functions/utils.h#L67-L84
[src-grad-accumulator]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/variable.cpp#L288-L314
[src-make-grads]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/autograd/__init__.py#L231-L234
[src-run-backward]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/python_engine.cpp#L357-L363
[src-engine-execute]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/engine.cpp#L1428
[src-thread-main]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/engine.cpp#L575-L668
[src-engine-deps]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/engine.cpp#L1360
[src-input-buffer]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/input_buffer.cpp#L350
[src-engine-evaluate]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/engine.cpp#L1168
[src-engine-queue]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/engine.h#L91-L106
[src-accumulate]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/functions/accumulate_grad.cpp#L84-L87
[src-accumulate-hook]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/functions/accumulate_grad.cpp#L115-L118
[src-engine-threads]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/engine.cpp#L1687-L1703
[src-engine-init]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/engine.cpp#L1813
[src-engine-release]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/engine.cpp#L1247-L1249
[src-saved-unpack]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/saved_variable.cpp#L128
[src-saved-check]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/saved_variable.cpp#L163-L195
[src-engine-hooks]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/engine.cpp#L906-L913
[src-node-hooks]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/autograd/node.h#L711-L725
[src-module-hooks]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/hooks.py#L200-L248
[src-autograd-function-apply]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_functorch/autograd_function.py#L808
[src-dynamo-function]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_dynamo/variables/higher_order_ops.py#L5203
[src-aot-module]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_functorch/aot_autograd.py#L1142
[src-create-joint]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_functorch/_aot_autograd/graph_capture_wrappers.py#L294
[src-partitioners]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_functorch/partitioners.py#L4176
[src-instruction-translator]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_dynamo/symbolic_convert.py#L5758
[src-compile-fx]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_inductor/compile_fx.py#L3125
[src-custom-op]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_library/custom_ops.py#L67
[src-register-fake]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_library/custom_ops.py#L523
[src-register-autograd]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_library/custom_ops.py#L639
[src-triton-op]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_library/triton.py#L297
[src-opcheck]: https://github.com/pytorch/pytorch/blob/v2.15.0/torch/library.py#L1798
