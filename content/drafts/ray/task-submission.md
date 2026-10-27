The central idea is: **the submitting process owns a task’s output objects; another worker executes the task; raylets schedule resources and manage object storage.** Those roles have separate lifetimes.

I traced the ordinary Python task path at your exact commit, `dd83c3a`, starting at [`CoreWorker::SubmitTask`, line 2056](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/core_worker.cc#L2056).

Consider:

```python
@ray.remote
def double(x):
    return x * 2

x = ray.put(21)
y = double.remote(x)  # Returns an ObjectRef before execution finishes.
answer = ray.get(y)   # Waits for the value: 42.
```

Here, the driver owns both `x` and `y`. The worker running `double` borrows its input and produces its output.

The chart shows the normal path. Solid arrows carry task payloads or object bytes; dotted arrows carry scheduling, ownership, or location information.

```mermaid
flowchart TB
    subgraph Caller["Submitting process — driver or worker"]
        P["Python: double.remote(x)"]
        C["CoreWorker + TaskManager<br/>Register task and own output IDs"]
        S["NormalTaskSubmitter<br/>Resolve dependencies and queue"]
        M["Caller memory store<br/>Inline results or Plasma markers"]
        F["Python ObjectRef y<br/>Initially pending"]

        P --> C
        C --> S
        C -. "Return immediately" .-> F
    end

    R["Raylet(s)<br/>Choose node, fetch inputs,<br/>allocate resources, lease worker"]

    subgraph Execution["Execution node"]
        W["Execution worker<br/>CoreWorker → Python function"]
        O["Shared object store — Plasma<br/>Inputs and large outputs"]
    end

    I["Object stores on other nodes"]
    G["Consumer<br/>ray.get(y) or downstream task"]

    S -. "RequestWorkerLease" .-> R
    R -. "Worker address + resource mapping" .-> S
    S -->|"PushTask: spec, inline args, input refs"| W
    R -. "Arrange input fetch and pinning" .-> O
    I -->|"Object-manager transfer"| O
    O -->|"Read input buffers"| W
    W -->|"Write and seal large output"| O
    W -->|"Small output bytes in PushTaskReply"| M
    W -. "Large-output marker + borrower metadata" .-> C
    C -. "Record output location" .-> M
    M -->|"Inline value"| G
    M -. "Locate stored value" .-> G
    O -->|"Fetch or local shared-memory read"| G
```

This separation appears directly in [`NormalTaskSubmitter`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_submission/normal_task_submitter.cc#L260), [`SerializeReturnObject`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/common.cc#L65), and the raylet’s [`LocalLeaseManager`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/raylet/scheduling/local_lease_manager.cc#L79).

1. **Python prepares the call and chooses how arguments travel.**

   `RemoteFunction` flattens arguments and calls the Cython binding, `worker.core_worker.submit_task(...)`.

   Argument preparation has three cases:

   | Argument | Representation sent toward the executor |
   |---|---|
   | Top-level `ObjectRef` | Object ID and owner address |
   | Small ordinary value | Serialized bytes embedded in the task |
   | Larger ordinary value | Stored locally, then passed by object reference |

   Both a per-object threshold and a total RPC byte budget affect inlining. References nested inside serialized values are also recorded for lifetime tracking. See [`prepare_args_internal`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/python/ray/_raylet.pyx#L733).

   Function code has a separate distribution path: the Python function manager exports definitions through GCS storage when needed; task specifications identify the function to execute. See [`FunctionActorManager.export`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/python/ray/_private/function_manager.py#L219).

2. **Your selected function constructs the task and establishes ownership.**

   Read `SubmitTask` as three phases:

   ```text
   Build TaskSpecification
       ↓
   AddPendingTask → create output references and bookkeeping
       ↓
   Post asynchronous submission → return references to Python
   ```

   The specification includes identity, parent/caller information, function descriptor, arguments, resources, runtime environment, scheduling strategy, and retry settings.

   The crucial ordering is lines **2126–2134**: `AddPendingTask` happens before posting work to `io_service_`. Execution and network activity proceed asynchronously after this setup. See [`SubmitTask`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/core_worker.cc#L2123).

   Inside `AddPendingTask`, each return ID becomes an owned object with the caller’s address. It also retains task dependencies and the task record. Thus, **an output has an owner before it has bytes**. See [`TaskManager::AddPendingTask`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_manager.cc#L346).

3. **The submitter resolves dependencies without necessarily fetching their bytes.**

   `LocalDependencyResolver` waits until top-level input references resolve in the caller’s memory store.

   That store can contain either:

   - An actual small value, which can replace the reference inside the task specification.
   - An `OBJECT_IN_PLASMA` marker, meaning the bytes live in the distributed object store.

   Consequently, a large input can become ready for scheduling while its bytes remain on another node. The executor’s node fetches those bytes later. See [`ResolveDependencies` and `InlineDependencies`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_submission/dependency_resolver.cc#L26).

   This also explains:

   ```python
   a = produce.remote()
   b = consume.remote(a)
   ```

   The caller can submit both immediately; Ray handles the dependency. Passing `[a]` instead preserves a reference inside a container, so it does not create the same top-level argument-resolution requirement.

4. **The submitter obtains a worker lease.**

   Ready tasks enter queues grouped by scheduling class, remaining dependencies, and runtime environment. An applicable idle leased worker can be reused; otherwise the submitter requests another lease.

   The initial raylet choice can consider input locality—specifically, how many input bytes are already on each node—and explicit scheduling constraints. See [`LocalityAwareLeasePolicy`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/lease_policy.cc#L25).

   A raylet can grant the lease or redirect the caller to another raylet. On the selected node, the local lease manager waits for object-store dependencies, pins input buffers, allocates resource instances, and obtains a compatible worker from the worker pool. See [`ClusterLeaseManager`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/raylet/scheduling/cluster_lease_manager.cc#L421) and [`LocalLeaseManager`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/raylet/scheduling/local_lease_manager.cc#L315).

   **There are two dependency gates:** resolving what each input represents at the submitter, then making required object-store bytes available at the execution node.

5. **The caller sends the task directly to the leased worker.**

   `PushNormalTask` builds a `PushTaskRequest` containing the task specification, resource mapping, and intended worker ID.

   The worker receives it through `HandlePushTask`, queues execution through `TaskReceiver`, and invokes `CoreWorker::ExecuteTask`. This prepares input buffers and borrowed references, then calls the language execution callback. Python deserializes arguments, looks up the function, invokes it, and serializes outputs. See [`PushNormalTask`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_submission/normal_task_submitter.cc#L506) and [`TaskReceiver::ExecuteTask`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_execution/task_receiver.cc#L255).

6. **Results take one of two transport paths.**

   | Result path | Executor produces | Caller receives |
   |---|---|---|
   | Inline | Local serialized buffer | Bytes in `PushTaskReply` |
   | Object store | Sealed Plasma object on execution node | Object ID, size, and `in_plasma` marker |

   Both paths include information about references nested in the result. The reply also reports outstanding borrowing associated with task execution. See [`SerializeReturnObject`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/common.cc#L65) and [`HandleTaskExecutionResult`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_execution/task_receiver.cc#L29).

   This is why a large result can move directly from its production node to a downstream task’s node. Returning an `ObjectRef` to the driver does not require routing all result bytes through the driver.

7. **The caller completes the future; consumers retrieve the value.**

   `CompletePendingTask` processes the reply. Inline results enter the caller’s memory store. Plasma results update location bookkeeping and install a marker. Pending-task references are reconciled, and eligible reconstruction metadata may remain. See [`HandleTaskReturn`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_manager.cc#L671).

   `ray.get` checks the memory store and follows Plasma markers to the object-store provider. A consumer that borrowed a reference can resolve its status through the owner. See [`CoreWorker::GetObjects`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/core_worker.cc#L1482) and [`FutureResolver`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/future_resolver.cc#L25).

Ownership is easier to understand by separating the things being kept alive:

| Thing | Responsible component | Lifetime |
|---|---|---|
| Python `ObjectRef` | Language frontend | Until that local handle is released |
| Logical output object | Submitting process’s `ReferenceCounter` | While distributed references or applicable retention obligations remain |
| Task specification and retry state | Submitter’s `TaskManager` | Through execution, potentially longer for reconstruction |
| Worker lease | Submitter and granting raylet | Can cover several compatible tasks; returned when idle, expired, or unusable |
| Physical object bytes | Worker memory or node object stores | May be copied, spilled, restored, or freed |
| Borrowed input references | Executing worker, reconciled with owner | Through execution and any continuing downstream use |

The reference counter explicitly tracks local references, submitted-task references, containment, remote borrowers, and lineage obligations. Therefore, **`del y` removes one local reference; it does not establish that the distributed object is unused**. See [`Reference::RefCount`, `OutOfScope`, and `ShouldDelete`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/reference_counter.h#L342).

The output’s lifecycle looks like this; these are conceptual states, rather than exact dashboard status names:

```mermaid
flowchart TD
    P["Output ID registered<br/>Value pending"]
    A["Result available<br/>Task attempt has finished"]
    U["Object becomes unused<br/>Relevant retention obligations cleared"]
    F["Object copies released<br/>Metadata and lineage cleaned up"]
    L["Stored copies lost"]
    R["Owner attempts recovery<br/>Find another copy or rerun producer"]
    E["Terminal error available to consumers"]

    P -->|"Successful execution"| A
    P -->|"Failure with no further retry"| E
    A -->|"References released"| U
    E -->|"References released"| U
    U --> F
    A -->|"All usable copies disappear"| L
    L --> R
    R -->|"Recovery succeeds"| A
    R -->|"Recovery unavailable or exhausted"| E
```

Several consequences matter when reading this code:

- **Task completion and object cleanup happen separately.** A completed task’s specification can remain as *lineage*: the recipe needed to recreate a still-used output. This retention is conditional and bounded. See [`CompletePendingTask`’s lineage handling](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_manager.cc#L1372).
- **Executor failure and owner failure differ.** The owner may recover lost data by finding another copy or rerunning its producer. Borrowers cannot perform that owner role themselves; an unreachable owner can produce `OWNER_DIED`. See [`ObjectRecoveryManager`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/object_recovery_manager.cc#L27) and [`FutureResolver`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/future_resolver.cc#L48).
- **A retry can repeat user side effects.** Task execution can be retried after system failure, and configured application errors can also trigger retry. External writes therefore need their own idempotency strategy. See [`RetryTaskIfPossible`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_manager.cc#L1458).
- **Spilling changes physical placement.** It preserves a live object in backing storage; it does not mean the logical object is unused. See [`LocalObjectManager`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/raylet/local_object_manager.cc#L145).

Two especially useful details to notice during code review concern ownership handoffs:

- `PushNormalTask` deliberately uses protobuf **`CopyFrom`**: moving the message out would destroy information the task manager needs for retries. [`Source`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_submission/normal_task_submitter.cc#L517).
- `UpdateFinishedTaskReferences` **merges remote borrowers before decrementing task references**, preventing an object from becoming prematurely unreferenced during the handoff. [`Source`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/reference_counter.cc#L546).

Actor calls follow a related path, with a different placement lifecycle: actor creation goes through the actor-creation machinery, while subsequent method calls target the actor’s existing worker and its execution queues. They do not obtain a fresh normal-task worker lease for every method invocation. See [`ActorTaskSubmitter`](https://github.com/ray-project/ray/blob/dd83c3a703a5422d0b47f142cb380c6330817608/src/ray/core_worker/task_submission/actor_task_submitter.cc#L93).