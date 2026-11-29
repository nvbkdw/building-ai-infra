---
title: "The Four-Layer Architecture of an MLOps Platform"
date: 2026-11-28
tags: ["mlops", "platform", "kubernetes", "ray", "kueue"]
author: "Ryan H."
description: "A general four-layer architecture for MLOps platforms, illustrated with how Uber, Shopify, Instacart, Pinterest, Netflix, and Samsara apply it."
summary: "MLOps stacks used to be a pile of custom systems. They have converged on four layers: infrastructure, integration, ML domain abstraction, and developer experience. This post explains each layer, using six industry platforms as examples."
---

How do you build one MLOps platform that serves very different ML use cases: computer vision training on hundreds of millions of images, a ranking model retrained every day, a model served as an online microservice, a one-off research experiment?

MLOps is the practice of managing the lifecycle of ML research and applied ML products. It differs from the software development lifecycle, which is a fairly deterministic pipeline from dev → test → CI/CD → production. ML work moves through a non-linear loop of datasets, experiments, and evaluation feedback.

If you come from a software engineering background, an ML platform sounds like yet another engineering system. But many ML requirements go against engineering best practice, and you need good judgement about when to make things flexible for ML and when to make them rigid. The MLOps stack used to be very fragmented: many custom-built systems, a lot of tools, and complicated buy-versus-build trade-offs. Over the last decade it has converged on a general architecture pattern with **four layers**:

1. **Infrastructure**: storage, compute, and the plumbing you already own.
2. **Integration**: tracking and orchestration that connect those pieces.
3. **ML domain abstraction**: high-level ML objects such as Dataset, Training, and Deployment.
4. **Developer experience**: the SDK, CLI, and UI that ML practitioners actually touch.

This post explains each layer. It then maps six published platforms onto the pattern — Uber, Shopify, Instacart, Pinterest, Netflix, and Samsara — to show where each company spent its engineering effort and what it bought off the shelf. It ends with a starter stack for a midsized Kubernetes team and a rule for deciding which layer to build next.

This post is about platform architecture. For the design principles specific to a research lab (flexibility, one codebase, interactive workspaces), see [What Makes a Good MLOps Platform for an AI Research Lab?](/blogs/mlops-platform-for-research-lab/).

## Why the ML lifecycle breaks the software delivery pipeline

A software release is a straight line. Code changes, tests pass, the artifact ships, and the next change starts the line again.

An ML model is the product of code **and** data **and** configuration **and** compute. A typical iteration looks more like a loop:

- curate or version a dataset,
- preprocess it, often with a large distributed job,
- train dozens of variants, most of which are thrown away,
- evaluate them against each other and against production,
- deploy the winner, monitor it online, and feed what you learn back into the dataset.

Three properties of that loop shape the platform:

- **Exploration is the default.** Most runs are discarded, so friction on each run matters more than the robustness of any single run.
- **Lineage matters more than the artifact.** "Which data and config produced this checkpoint?" is a question every team eventually needs to answer, and a container image tag doesn't answer it.
- **Compute is expensive and shared.** A GPU fleet is shared by teams with different priorities, so admission and fairness become organizational problems, not just scheduling problems.

Uber's description of life before Michelangelo 2.0 is a good summary of what happens when no platform absorbs these properties: "Launching one ML project usually required constantly switching between such semi-isolated tools."

## The pattern: four layers, each with one responsibility

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 14, "rankSpacing": 16, "padding": 8, "subGraphTitleMargin": {"top": 4, "bottom": 12}}}}%%
flowchart TB
    subgraph L4["<span style='display:inline-block;width:740px;text-align:center;font-size:18px;font-weight:700'>4 · Developer experience</span>"]
        direction TB
        SDK["Python SDK & framework"]
        CLI["CLI"]
        UI["Web UI"]
        NB["Notebooks"]
    end
    subgraph L3["<span style='display:inline-block;width:740px;text-align:center;font-size:18px;font-weight:700'>3 · ML domain abstraction</span>"]
        direction TB
        DS["Dataset"]
        DP["Preprocess"]
        TR["Training"]
        EV["Evaluation"]
        DEP["Deployment"]
        MON["Monitoring"]
        API["<span style='white-space:nowrap'>Platform API + controllers · each ML object is backed by a workflow over the lower layers</span>"]
        DS ~~~ API
        DP ~~~ API
        TR ~~~ API
        EV ~~~ API
        DEP ~~~ API
        MON ~~~ API
    end
    subgraph L2["<span style='display:inline-block;width:740px;text-align:center;font-size:18px;font-weight:700'>2 · Integration</span>"]
        direction TB
        subgraph ORC["Orchestration"]
            direction LR
            O1["ML workflow DAGs<br/>flexible, per experiment"]
            O2["Repeated pipelines<br/>ETL, scheduled"]
        end
        subgraph TRK["Tracking & lineage"]
            direction LR
            T1["data → job → artifact → deployment"]
        end
    end
    subgraph L1["<span style='display:inline-block;width:740px;text-align:center;font-size:18px;font-weight:700'>1 · Infrastructure</span>"]
        direction TB
        subgraph AUX["Auxiliary"]
            direction LR
            A1["CI/CD"]
            A2["Container registry"]
            A3["Secrets & config"]
            A4["Networking"]
        end
        subgraph CMP["Compute"]
            direction LR
            C1["GPU / CPU fleet"]
            C2["Batch scheduler<br/>gang · priority · quota"]
            C3["Online serving"]
        end
        subgraph STO["Storage"]
            direction LR
            S1["Blob store"]
            S2["Data lake"]
            S3["Cache"]
            S4["Shared POSIX FS"]
        end
    end
    L4 --> L3 --> L2 --> L1
    style L4 stroke-width:2.5px
    style L3 stroke-width:2.5px
    style L2 stroke-width:2.5px
    style L1 stroke-width:2.5px
```

Each layer talks only to the one below it. The pattern's value is that boundary discipline: you can replace a lower layer (swap a homegrown scheduler for Kueue, or Airflow for Dagster) without changing the contract the layer above depends on. Netflix's scheduler migration, covered below, is a clean example.

### Layer 1 — Infrastructure: storage, compute, and the plumbing you already own

The bottom layer stores data, executes compute jobs, and connects to the rest of the company's infrastructure. Almost every platform in the survey buys or reuses this layer rather than building it.

**Data storage** comes in several forms:

- **Blob storage** for large volumes of raw data.
- **A data lake** that adds analytical semantics and versioning on top of raw data.
- **A cache layer** that accelerates data access for training.
- **A shared file system** that offers a POSIX interface mounted on compute machines.

**Compute** has three parts:

- **A shared fleet** of machines, especially GPUs.
- **A shared batch scheduler** with gang scheduling, job priority, quota, and multi-tenant fairness.
- **Online compute** for serving models.

**Auxiliary infrastructure** covers everything else a job touches: CI/CD, the container image registry, secret and config stores, service load balancers, and network policy.

The batch scheduler deserves the most attention. When the fleet is shared, the scheduler encodes the organization's policy: which team may use how many GPUs, who can borrow idle capacity, and whose job gets preempted.

### Layer 2 — Integration: tracking and orchestration connect the dots

The middle layer connects the components of Layer 1. It has two parts.

**Tracking** records dataset versions, the lineage between data and the jobs that consumed it, job runtime metrics, model deployments, and configuration changes. Tracking is what makes "which data trained this model?" answerable.

**Orchestration** runs a task that needs several steps, for example: build an image, prepare data, train, then evaluate. Orchestration should be flexible enough to connect any step in the system — container build, data preprocessing, a training job, an evaluation job — and should report into the same tracking system, so the steps stay connected. There are two kinds:

- **ML-focused orchestration** optimizes for flexibility: run any set of steps as a workflow DAG, often one that changes from experiment to experiment.
- **Repeated pipelines** are defined once and run many times. They are the norm for ETL and data pipelines that process data through a well-defined sequence.

Most companies in the survey reuse an existing engine here — usually Airflow, sometimes Dagster — rather than building one.

### Layer 3 — ML domain objects: Dataset, Training, and Deployment as declarative APIs

The third layer is a general abstraction over the ML domain. ML work has a set of well-defined stages: dataset, data processing, model training, model evaluation, model deployment, model serving, and online monitoring. These stages interact to form a feedback loop, or flywheel.

The stages are high-level abstractions that intentionally hide lower-layer details. Each stage might be backed by data storage, some compute jobs, and a few infrastructure configuration steps, but the ML practitioner sees only "a training run" or "a deployment."

The strongest form of this layer looks like Kubernetes custom resources. The platform lets users define high-level API objects, and a controller reconciles each object by running a workflow that orchestrates the detailed execution in the lower layers. That is the abstraction that frees ML practitioners from infrastructure toil.

This is also the layer where the survey shows the most variation, and it's where most companies' custom engineering ends up.

### Layer 4 — Developer experience: the SDK, CLI, and UI researchers actually touch

The top layer is the interface between platform users — ML practitioners and research scientists — and the platform underneath. It has three parts:

- **A code framework.** ML code should live in a shared monorepo, so everyone uses the same framework to schedule jobs, inspect data, and so on. The framework integrates the platform's APIs with deep learning frameworks like PyTorch.
- **A CLI** for the inner loop: launch a run, tail its logs, fetch its results.
- **A UI** for the outer loop: monitor workflow status, compare experiments, promote a model.

The CLI and UI both operate on the Layer 3 objects through the same API. Both are essential parts of daily ML development.

## Industry survey: how six companies built their MLOps platforms

The four layers are an architecture pattern. To see how it holds up in practice, this section surveys the production MLOps platforms of six companies — Uber, Shopify, Instacart, Pinterest, Netflix, and Samsara. Each built its platform independently, for different workloads and at different scales, yet each converged on the same layered structure.

Every profile follows the same arc: **where it started** (the system and pain points before the platform), **what they built** (the named components and the technology behind each), **how it maps onto the four layers**, and **what it achieved**. Read them for how each company built each layer, and where they invested custom engineering and where they reused off-the-shelf tools.

### Uber Michelangelo 2.0: the full four layers, with declarative ML objects

Michelangelo is the most complete implementation in the survey, and the largest ([Uber, 2024](https://www.uber.com/blog/from-predictive-to-generative-ai/)).

{{< figure src="/mlops-uber-michelangelo-architecture.png" caption="Michelangelo 2.0 system design. The control plane (top) is an API server backed by etcd/MySQL with controller managers for builds, pipelines, jobs, deployments, and inference servers; MA Studio and the CLI are both clients of the same API. The offline plane (bottom left) runs Canvas pipelines on Ray and Spark operators over Kubernetes batch; the online plane (bottom right) serves models. Source: [Uber Engineering](https://www.uber.com/blog/from-predictive-to-generative-ai/)." >}}

**Where it started.** Michelangelo launched in 2016 "to standardize the ML workflows via an end-to-end system." Its first era (2016–2019) was predictive ML on tabular data, mostly tree models like XGBoost for ETA, risk, and pricing. From 2019 Uber pushed toward deep learning and collaborative model development, and by 2023 toward generative AI. Uber lists four problems with the 1.0 design:

- no comprehensive definition of ML quality and no project tiering;
- insufficient support for deep learning models;
- inadequate support for collaborative model development;
- fragmented tooling — "launching one ML project usually required constantly switching between such semi-isolated tools."

**What they built.** Michelangelo 2.0 "re-architectured the fragmented ML platforms to a single coherent product with unified UI and API":

1. **Unified API and controllers.** ML entities — Project, Pipeline, PipelineRun, Model, Revision, InferenceServer, Deployment — are declarative resources, and the control plane "adopts the same Kubernetes Operator design pattern." Training runs are a job CRD controller that also provisions Ray clusters on GPUs.
2. **Job federation.** The job controller supports Spark and Ray jobs and hides "the region, and zone and cluster details" across many Kubernetes clusters, letting teams use other teams' idle capacity. Compute is migrating from Peloton/Mesos to Kubernetes.
3. **Canvas.** An ML monorepo that stores "all ML development sources of truth as code," with dependency management through Bazel and Docker builds, a Docker image per project, and pipelines as DAGs of steps with checkpoint and resume.
4. **MA Studio.** One UI for the whole lifecycle, with version-controlled code and config, safe zonal rollout with automatic rollback, observability, and pipeline debugging.
5. **Registries and data.** Gallery for model and metadata, Palette as the feature store (20,000+ features), and artifact and lineage tracking.
6. **Training and serving stack.** Ray-based trainers replaced Spark-based XGBoost and deep learning trainers; Ray Tune replaced an in-house tuner; Elastic Horovod handles distributed training; Triton replaced Neuropod for serving.
7. **Quality and GenAI.** A four-tier project scheme with a Model Excellence Score per lifecycle stage. For generative AI: a Gen AI Gateway with PII redaction, a model catalog, an LLM evaluation framework, and LLM fine-tuning on Ray with Hugging Face, PEFT, and DeepSpeed.

**How it maps onto the layers:**

- **Infrastructure:** Kubernetes with multi-cluster job federation, Ray, Spark, Triton, 5,000+ GPUs across on-premises data centers, OCI, and GCP.
- **Integration:** Gallery, artifact and lineage tracking, and pipelines that "support intermediate checkpoints and resume between steps."
- **ML domain abstraction:** the unified API and its controllers.
- **Developer experience:** MA Studio, Canvas, the ML monorepo, and PyML.

**What it achieved.** About 400 active ML projects, 20K+ training jobs a month, and 5K+ models in production serving 10 million real-time predictions per second at peak. The deep learning push shows up in one number: "the DL adoption in tier-1 projects has increased from almost zero to more than 60%."

The detail worth copying is why the declarative API matters: Uber says it is "crucial for Michelangelo to support mutation by both UI and code in a GIT repo." The UI and Git edit the same objects, so Layer 4 doesn't fork into two inconsistent interfaces.

### Shopify Merlin: per-use-case Ray workspaces behind a thin API

Merlin is built on Ray running on Shopify's existing Kubernetes clusters (GKE) ([Shopify, 2022](https://shopify.engineering/merlin-shopify-machine-learning-platform); [serving follow-up, 2023](https://shopify.engineering/shopifys-machine-learning-platform-real-time-predictions)).

{{< figure src="/mlops-shopify-merlin-architecture.png" caption="Merlin's architecture. Airflow, Oozie, and Jupyter call the Merlin API, which creates one Merlin Workspace (a Ray cluster) per use case on autoscaling Kubernetes; workspaces read features from Pano and datasets/models from the data lake. Source: [Shopify Engineering](https://shopify.engineering/merlin-shopify-machine-learning-platform)." >}}

**Where it started.** In 2021 Shopify "decided to redesign our machine learning platform." The article doesn't describe the previous platform. The requirement was one platform for use cases with "different (often conflicting) requirements, inputs, data types, dependencies and integrations," and the stated principle was "using open source tooling end-to-end."

**What they built.** Merlin shipped in two phases.

*Phase 1 (2022): training and batch inference.*

1. **Merlin Projects.** Each use case gets a Docker image with its own virtual environment. Dependencies live in a `config.yml` and code in `src`, and a push triggers CI/CD to build the project's image.
2. **Merlin Workspaces.** Short-lived Ray clusters, created on demand in a dedicated Kubernetes namespace and autoscaled by the Ray Kubernetes operator. Users pick resources; the article's example asks for 20 workers with a T4 GPU each, scaling to 30.
3. **Merlin API.** "A consolidated service to allow the creation of Merlin Workspaces on demand," hiding ingress, service accounts, and other Kubernetes details.
4. **Notebooks.** Users start a notebook on Shopify's central JupyterHub from their project's image and connect to a Workspace through the Ray Client API.
5. **Production.** Airflow (or Oozie) DAGs call the Merlin API to create a Workspace, run the job, and delete the Workspace. Jobs use Ray Train (TensorFlow and PyTorch), Ray Tune, and Ray ActorPool for batch inference. Data comes from Spark into the data lake or the Pano feature store; each Workspace gets a Datadog dashboard, and logs go to Splunk.

*Phase 2 (2023): online inference.*

{{< figure src="/mlops-shopify-merlin-online-inference.png" caption="Merlin Online Inference. Each use case (product classification, fraud detection, inbox classification, forecasting, a custom LLM) runs as its own Merlin Service on Kubernetes; Shopify services and Kafka/Flink streaming pipelines call them; models come from the Comet ML registry, features from the online feature store, and artifacts from GCS; metrics and logs go to Prometheus, Grafana, and Splunk. Source: [Shopify Engineering](https://shopify.engineering/shopifys-machine-learning-platform-real-time-predictions)." >}}

6. **One service per use case.** Each model runs as its own service on GKE, in its own namespace with its own autoscaling. The serving layer comes in three tiers: no-code (pre-built MLServer runtimes configured by JSON), low-code (a custom MLServer class), and fully custom (a FastAPI template).
7. **Deployment flow.** The Merlin CLI generates the serving layer from a cookiecutter template; Podman builds the image; the user tests it in a Workspace; the CLI registers a Merlin Service; merging triggers a Buildkite build, and Shipit deploys it. At startup the service loads its model from the Comet ML registry and reads features from Pano.

**How it maps onto the layers:**

- **Infrastructure:** GKE, Ray clusters with GPU workers, the data lake, Pano, Buildkite, Shipit.
- **Integration:** Airflow/Oozie, Datadog, Splunk, and Comet ML for experiment tracking and the model registry (adopted by 2023).
- **ML domain abstraction:** Projects, Workspaces, and Services behind the Merlin API. "Behind the scenes, Merlin Workspaces are actually Ray clusters that we deploy on our Kubernetes cluster."
- **Developer experience:** the Merlin CLI, JupyterHub notebooks, and the Merlin monorepo.

**What it achieved.** The first migrated use case was product categorization: both its TensorFlow training on Ray Train and its batch prediction. Neither article gives adoption or cost numbers. Of the 2022 roadmap, online inference and the model registry shipped in 2023. The 2023 roadmap adds inference graphs (evaluating Ray Serve, Seldon Core, and BentoML), continuous training, and platform-based drift monitoring, which today "is completely manual and requires a lot of effort from our users."

Shopify's objects sit close to infrastructure: a Workspace *is* a Ray cluster. The trade is deliberate. Isolation per use case, plus the same environment for notebook exploration and orchestrated production jobs, beats richer ML semantics for them.

### Instacart Griffin 2.0: an ML-shaped API over consolidated backends

Griffin 2.0's training platform aims to be "a unified and centralized platform where all MLEs can seamlessly create, track, and manage their training workloads" ([Instacart, 2023](https://company.instacart.com/tech-innovation/unveiling-the-core-of-instacarts-griffin-2-0-a-deep-dive-into-the-machine-learning-training-platform)).

{{< figure src="/mlops-instacart-griffin-architecture.png" caption="Griffin 2.0 training platform. The Griffin UI or a notebook submits a workflow definition (resources, build, input) to the Griffin Workflow Service, which records it in a metadata store and hands a Kubernetes configuration to ISC; ISC creates Ray or single-container jobs on EKS, and outputs land in the model registry, Datadog, and MLflow. Source: [Instacart Engineering](https://company.instacart.com/tech-innovation/unveiling-the-core-of-instacarts-griffin-2-0-a-deep-dive-into-the-machine-learning-training-platform)." >}}

**Where it started.** Griffin 1.0, Instacart's first ML platform, launched about a year before this article. It is a useful wrong turn:

- **Too many backends.** "Griffin 1.0 incorporated various training backend platforms, resulting in increased maintenance overhead," and engineers had to visit several systems to see one training job's full picture.
- **No standard runtime.** There was no standard choice of framework or version.
- **Vertical scaling only.** Large jobs needed bigger machines, not more of them.
- **No lineage.** "Griffin 1.0 lacked effective model lineage information."

The ML infra team was small, which pushed it toward one unified solution instead of supporting every backend.

**What they built.** Griffin 2.0 consolidated training onto Kubernetes and Ray, and added the ML layer above it:

1. **Metadata store.** Four data models: Model Store (model architectures), Offline Feature Store, Workflow Run (training job requests), and Model Registry (trained outputs). Lineage links each architecture, dataset, and run to its registry entry and its output URLs in MLflow, Datadog, and the Ray dashboard.
2. **REST API server and MLTP API.** Endpoints for models, registry, features, datasets, and workflows (create, get, terminate). Users specify worker count, CPU/GPU, memory, SSD, and runtime, and never touch Kubernetes.
3. **ISC worker.** ISC is Instacart's company-wide build-and-deploy suite. Its worker creates a Kubernetes namespace per workflow definition, generates RayCluster and RayJob resources, exposes the Ray dashboard URL, and manages the cluster's lifespan.
4. **Standardized ML runtimes.** Shared building blocks on Ray APIs for decision trees and neural networks. Users test in Ray local mode on a laptop or notebook, then scale out.
5. **Airflow integration.** A Griffin task operator and sensor operator submit workflow runs and poll them from production pipelines.

**How it maps onto the layers:**

- **Infrastructure:** Kubernetes (EKS), Ray, CPU/GPU/SSD options, the offline feature store, ISC.
- **Integration:** the metadata store with lineage, MLflow, Datadog, Airflow operators and sensors.
- **ML domain abstraction:** Workflow Run, Model Store, and Model Registry behind the MLTP API. A Workflow Run "represents a specific training job request submitted to our workflow services."
- **Developer experience:** the Griffin UI and Python SDKs.

**What it achieved.** The article gives no adoption or time-saved numbers. The qualitative results are one job abstraction across all training, horizontal scaling on Ray, and reproducible runs, and "the model lineage is now much better managed." Moving every job onto the one backend "requires a one-time migration for existing training jobs." Instacart's lessons: balance flexibility against standardization, unify when the infra team is small, and design training together with serving and feature engineering.

### Pinterest: moving cluster lifecycle out of the client

Pinterest's Ray platform is the clearest public example of a backend control plane for Ray jobs, and its article is honest about the wrong turn that led there ([Pinterest, 2024](https://medium.com/pinterest-engineering/ray-infrastructure-at-pinterest-0248efe4fd52)).

{{< figure src="/mlops-pinterest-ray-architecture.png" caption="Pinterest's Ray infrastructure. Workloads run on Ray over heterogeneous instance types; S3, MLflow, and Statsboard hold datasets, models, and metrics; four entry points (UI, workflow, dev app, Jupyter) all go through the Ray Infrastructure API. Source: [Pinterest Engineering](https://medium.com/pinterest-engineering/ray-infrastructure-at-pinterest-0248efe4fd52)." >}}

**Where it started.** The project began in 2023 with one engineer at 50% time, prototyping with help from Anyscale. The constraints came from running inside a company-wide platform rather than an ML-dedicated cluster:

- **No KubeRay.** Ray had to run on PinCompute, a general-purpose federated Kubernetes cluster with limited API access, so the team couldn't install the KubeRay operator or its CRDs. Pods also had to carry sidecars owned by other teams for secrets, traffic, and log rotation.
- **Ephemeral observability.** The Ray dashboard disappears with the cluster, and "it was not practical to maintain a resource-intensive Ray Cluster solely for debugging purposes."
- **Company standards.** Metrics had to land in an in-house time-series system, not Prometheus/Grafana, and every service needed authentication, authorization, and audit through the Envoy service mesh.
- **Cost.** Idle clusters were expensive, so the platform needed garbage collection and cost attribution.

**What they built.** The platform went through two iterations, on a quarterly timeline: an MVP with logging, metrics, UI, and CLI in 2023 Q2; the first production use case, integrated with the workflow system, in Q3; security and network hardening in Q4.

1. **Client-side launcher (the wrong turn).** The first version launched the Ray head and workers from a client-side script, using a Pinterest CRD that wraps Kubeflow's PyTorchJob. It was enough for engineers to try Ray, but "the client-side execution can be interrupted due to various reasons (such as network errors or expired credentials), resulting in a zombie Ray cluster that wastes resources on K8s."
2. **API gateway and controllers.** The second version moved lifecycle ownership server-side, into "a controller similar to KubeRay":
   - an **API server** (FastAPI) for request validation, authentication, and authorization;
   - **MySQL** for cluster state, which decouples the API server from the controllers and allows "the replay of necessary ephemeral statuses from the K8s side";
   - a **Ray Cluster controller** that provisions head and worker pods, monitors them, and cleans up;
   - a **Ray Job controller** that submits jobs, including several jobs to the same cluster so users don't wait for a new cluster per iteration.
3. **Persistent observability.** A dedicated Ray cluster UI backed by the API server. Logs are persisted to S3; a sidecar scrapes Prometheus metrics and reformats them for Goku, Pinterest's OpenTSDB-compatible time-series database; Ray's Grafana charts are rebuilt in Statsboard, with added DCGM GPU and dataloader metrics.
4. **Security.** The Ray dashboard sits behind Envoy (OAuth for users, mTLS for services). For Ray's gRPC traffic, the server creates a unique certificate authority per Ray cluster and signs pod certificates server-side, so pods from one cluster can't join another.

{{< figure src="/mlops-pinterest-ray-cluster-lifecycle.png" caption="Lifecycle of a Ray cluster at Pinterest. The API server writes the request to MySQL; the Ray Cluster controller reconciles it into head and worker pods on Kubernetes; clients connect only after the cluster is ready. Source: [Pinterest Engineering](https://medium.com/pinterest-engineering/ray-infrastructure-at-pinterest-0248efe4fd52)." >}}

**How it maps onto the layers:**

- **Infrastructure:** PinCompute (federated Kubernetes), the PyTorchJob-based CRD, heterogeneous CPU/GPU instances, S3.
- **Integration:** MLflow for models, Goku and Statsboard for metrics, S3 for logs, and a custom Airflow operator that translates a user's job configuration "into RayJob requests toward our MLP Server."
- **ML domain abstraction:** Ray cluster and Ray job as API objects, reconciled by controllers over MySQL state.
- **Developer experience:** a CLI on dev servers, Jupyter, the Airflow workflow, and the Ray cluster UI — all "powered by using the RESTful APIs in our ML Platform."

**What it achieved.** By mid-2024, Pinterest ran 5,000+ training jobs a month on Ray, mostly recommender models, and 300+ batch inference jobs a month. Ray let training scale data loading onto cheaper CPU-only instances, getting around the fixed 12:1 CPU:GPU ratio of a p4d.24xlarge node. The new Ray Data batch inference replaced a PySpark solution and gave "a 4x reduction in job runtime (1hr → 15 mins)" by pipelining preprocessing, GPU inference, and writes. During a hackathon, teams stood up an open-source large model on Ray Serve in a few hours. Adopting KubeRay on an ML-dedicated Kubernetes cluster is the stated next step.

Two details are worth copying. The controller's provisioning step can be swapped "from an in-house Kubernetes primitive to KubeRay with ease" — a Layer 3 contract that survives a Layer 1 change. And because metadata, events, and logs live in MySQL and S3 rather than in the Ray dashboard, users can debug a job after its cluster is gone, without keeping idle GPUs alive.

### Netflix: a platform assembled layer by layer

Netflix has never published a single "this is our ML platform" article. It has published one piece per layer, written by different teams over three years. Read together, they show the four layers being built bottom-up — and what it costs to add the integration layer last. The sources are a Ray Summit 2023 talk on Netflix's heterogeneous training cluster ([slides](https://drive.google.com/file/d/1Sas-bfzdnIRlfWn6qmxmx9iHmBTkjT_Z/view)), the Kueue batch-compute migration ([2026](https://netflixtechblog.com/how-netflix-simplified-batch-compute-with-kueue-87860682629c)), the Model Lifecycle Graph ([2026](https://netflixtechblog.com/democratizing-machine-learning-at-netflix-building-the-model-lifecycle-graph-5cc6d5828bb1)), and the LLM post-training framework ([2026](https://netflixtechblog.com/scaling-llm-post-training-at-netflix-0046f8790194)).

**Where it started.** More than a decade ago, ML at Netflix meant personalization: Scala, built by small teams. It now spans personalization, studio, payments, ads, and more, each "with a different tech stack." Three problems came with that growth:

- **GPUs starved by data loading (2023).** Netflix trained recommendation models (huge data, short compute), multimodal media models, and LLM fine-tunes that don't fit on one A100-40GB. A p4d node has 96 CPUs for 8 GPUs, but each GPU needed 30+ CPUs for data loading, so training on one node would "only get 3-4 GPUs saturated."
- **A scheduler without preemption.** General batch compute ran through Compute Managed Batch (CMB), built in 2018 in front of Titus, Netflix's container platform. Fair share applied only at admission: "CMB had no preemption, so once a job was admitted, it ran to completion regardless of shifts in fair-share demand."
- **Tools that don't know about each other.** Each ML tool had its own backend and UI: "The model registry is unaware of which A/B tests were using its models, and the pipeline orchestrator is unaware of downstream model dependencies." Questions like "which A/B tests use this model?" needed four systems to answer.

**What they built, layer by layer.**

*Layer 1 — compute and storage.* Three published pieces:

1. **A heterogeneous Ray training cluster (2023).** Ray clusters on EC2, deployed through Spinnaker as immutable infrastructure: one machine image pins CUDA, cuDNN, NCCL, Python, Ray, and file system drivers, using "VM isolation instead of Docker isolation." Each team shares a long-lived cluster, upgraded weekly or monthly, with autoscaling pools of p4d (A100), g5 (A10), and CPU-only nodes. Data loading moves off the GPU nodes onto CPU nodes through a Ray wrapper around TensorFlow's `tf.data` service. Jobs request only GPUs (1, 8, or multiples of 8), which turns multi-dimensional bin packing into one dimension. Storage is S3 with FSx for Lustre as a POSIX cache in front of it, hydrated before training and evicted after, plus EFS for checkpoints and logs. The talk's future work named the missing piece: "a central scheduler/queue that will help us route jobs to specific clusters transparently."
2. **Kueue for batch admission (2026).** Netflix replaced CMB's queuing and admission with Kueue and kept everything users touch. Kueue won over YuniKorn and Volcano because it "does not replace pod scheduling by the kube-scheduler," so Titus's scheduling profiles stayed. A custom Kueue router in Titus federation sends each job to the cell with the most quota for its tenant. Enrollment is a button in the CMB UI that "converts internal tenants to Cohorts and leaf tenants to a ClusterQueue + LocalQueue," with ClusterQueues set to `reclaimWithinCohort: Any` and `withinClusterQueue: LowerPriority`. The controller needed "much higher QPS, Burst, and groupKindConcurrency than the default configuration." The migration followed one tenet — "zero lift for CMB end users" — and moved the largest, most complex customer first.
3. **Mako (2026).** The post-training article names Mako as "Netflix's internal ML compute platform, which provisions GPUs on AWS." None of the sources says how Mako relates to Titus and Kueue, so treat these as separately published parts of Layer 1.

{{< figure src="/mlops-netflix-ray-heterogeneous-cluster.png" caption="Netflix's heterogeneous Ray training cluster (2023). A CPU head node schedules onto autoscaling pools of A100, A10, and CPU-only instances; FSx for Lustre serves training data and EFS holds checkpoints and logs. Source: Pablo Delgado and Lingyi Liu, [Heterogeneous Training Cluster with Ray at Netflix](https://drive.google.com/file/d/1Sas-bfzdnIRlfWn6qmxmx9iHmBTkjT_Z/view), Ray Summit 2023." >}}

{{< figure src="/mlops-netflix-kueue-submission-flow.png" width="520" caption="A batch job's path at Netflix after the Kueue migration. CMB keeps its gRPC API; the Kueue router in Titus federation picks the cell with the most quota for the tenant; the Kueue controller gates the pod until quota is available, then kube-scheduler places it. Source: [Netflix Technology Blog](https://netflixtechblog.com/how-netflix-simplified-batch-compute-with-kueue-87860682629c)." >}}

*Layer 2 — integration.* The **Metadata Service (MDS)** builds the Model Lifecycle Graph across the tools Netflix already had. It retrofits lineage onto existing tools instead of replacing them:

1. **Ingest.** Source systems — pipeline orchestration, the model registry, the experimentation platform, the feature store, the AI dataset platform, and identity — emit thin change events through Kafka (identity through AWS SNS→SQS).
2. **Enrich.** Workers call the source system's API for current state, so an event is a "notification of change rather than a log of changes" and event order doesn't matter. The trade-off is read load on the source systems.
3. **Normalize and store.** Entities are normalized into one model and addressed by URIs like `aip://<componentType>/<platformId>/<resourceId>`. "Once normalized, entities are persisted to Datomic and immediately indexed in Elasticsearch."
4. **Infer.** Background jobs materialize multi-hop edges, such as model instance → pipeline run → A/B test cell → A/B test.

{{< figure src="/mlops-netflix-model-lifecycle-graph.png" caption="How the Metadata Service builds the Model Lifecycle Graph. Domain sources emit change events through Kafka and SNS/SQS; MDS workers enrich each entity from its source service, store it in Datomic, and index it in Elasticsearch; background jobs infer relationships between entities. Source: [Netflix Technology Blog](https://netflixtechblog.com/democratizing-machine-learning-at-netflix-building-the-model-lifecycle-graph-5cc6d5828bb1)." >}}

*Layer 3 — ML domain abstraction.* Two pieces, neither a full control plane:

- **A unified entity model** in MDS: Model, Model Instance, Feature, Dataset, Pipeline Run, A/B Test, and more. Each *domain* (Models, Pipelines) is an abstract interface, and each *provider* is a concrete backing system, so a new model registry plugs in as another provider. The entities are metadata. They describe what happened rather than driving execution the way Uber's controllers do.
- **Post-training recipes.** The Netflix Post-Training Framework turns an LLM training run into a config file that picks a recipe — SFT, DPO, GRPO-style RL, or knowledge distillation — and plugs in task-specific data and model components. Underneath, it uses PyTorch, Ray, and vLLM "largely out of the box," with Hugging Face checkpoints and tokenizers as the source of truth to avoid training–serving skew. For online RL, it uses Verl's core to manage Ray actor lifecycles and GPU allocation across policy, rollout, reward, and reference roles.

{{< figure src="/mlops-netflix-post-training-stack.png" caption="Where the post-training library sits in Netflix's stack: recipes (SFT, DPO, GRPO, KD) on top of open-source frameworks (Ray, PyTorch, vLLM), on top of the Netflix training platform (Mako, AWS, NVIDIA CUDA). Source: [Netflix Technology Blog](https://netflixtechblog.com/scaling-llm-post-training-at-netflix-0046f8790194)." >}}

*Layer 4 — developer experience.* The **AIP Portal** puts the lifecycle graph behind search, entity pages, and relationship navigation, with a GraphQL-style query API; new entity types get baseline pages automatically. Training code uses the post-training library and its config recipes. On the 2023 cluster, jobs live in a monorepo, and notebooks connect through Ray Client.

**How it maps onto the layers:**

- **Infrastructure:** Ray clusters on EC2 GPU/CPU pools (Spinnaker, S3 + FSx + EFS); Titus with Kueue for batch admission; Mako for ML GPU provisioning.
- **Integration:** MDS and the Model Lifecycle Graph (Kafka, SNS/SQS, Datomic, Elasticsearch) over the existing orchestrator, model registry, feature store, and experimentation platform.
- **ML domain abstraction:** MDS's entity, domain, and provider model; post-training recipes.
- **Developer experience:** the AIP Portal, the post-training library and config recipes, the monorepo, and Ray Client notebooks.

**What it achieved.**

- **Training cluster (2023):** "Hundreds of jobs run on the same cluster daily," typically 1–10 hours each, with faster job start and a smaller version matrix to maintain.
- **Kueue (2026):** the production migration took "only 4 weeks." Kueue now manages "millions of batch workloads" with preemption-based fair sharing and a "significant increase in average resource utilization."
- **Post-training (2026):** LLM post-training went "from a loose collection of scripts into a managed, scalable system." On-the-fly sequence packing alone "improved the effective token throughput by up to 4.7x."
- **Model Lifecycle Graph (2026):** cross-tool questions — which A/B tests use this model, where a degraded metric came from — went from four systems to one query or one portal page. No usage numbers are given.

Two lessons stand out. First, the boundary held: Netflix swapped its batch scheduler without changing the API above it. Second, MDS is the price of adding Layer 2 last. When every tool keeps its own backend, lineage has to be rebuilt from events after the fact, with consistency and read load to manage. The sources leave two gaps: none names the workflow orchestrator (Metaflow appears only as a logo on a slide), and none describes model deployment or serving.

### Samsara: one Ray foundation, a thin YAML layer on Dagster

Samsara built its platform on Ray so that scientists could be "full-stack" ML developers ([Samsara, 2023](https://www.samsara.com/uk/blog/building-a-modern-machine-learning-platform-with-ray)).

{{< figure src="/mlops-samsara-lifecycle-platform.png" caption="Samsara's ML lifecycle (top) and the platform stack under each stage (bottom): Ray and Spark-on-Ray for data processing, Ray AIR for training and batch inference, Ray Serve for online inference, and Dagster gluing platform tasks together. Source: [Samsara](https://www.samsara.com/uk/blog/building-a-modern-machine-learning-platform-with-ray)." >}}

**Where it started.** Samsara's production ML pipelines "were hosted across several microservices," and "split infrastructure involved complex management to synchronize resources." Spark and PyTorch ran on separate platforms. Teams were split by stage — data preparation, modeling, operations — which created coordination overhead, and keeping data preparation outside the ML platform complicated change management and lineage.

**What they built.** One compute foundation, Ray, for every stage:

1. **Spark on Ray.** RayDP runs Spark inside Ray and hands data to training as a Ray Dataset, so preprocessing and training share one cluster. Samsara contributed deployment controls upstream.
2. **Training and tuning.** Ray Tune for hyperparameter search. For hardware-in-the-loop tuning, Ray workers reserve physical AI dash cams, convert trained models to SoC-compatible artifacts, and evaluate them on the device.
3. **Compute.** Ray's cloud VM deployment for development and KubeRay on Kubernetes in production, hiding the "underlying compute backbone" from scientists.
4. **Owlster.** An internal wrapper on Dagster that lets scientists "define their workload as a simple no-code YAML file." It infers dependencies between ops, registers custom operators through a decorator, and tags each deployed pipeline with its git commit.
5. **Serving.** Separate microservices were replaced by one Ray Serve worker pool that runs data processing, inference, and business logic.

**How it maps onto the layers:**

- **Infrastructure:** Ray on VMs and KubeRay, Ray Serve, an internal data lake.
- **Integration:** Dagster, plus git-commit tags on pipeline state for lineage.
- **ML domain abstraction:** partial — Owlster's YAML pipelines are generic steps rather than typed ML objects.
- **Developer experience:** one shared codebase; the article doesn't describe a CLI or UI.

**What it achieved.** Experiments scale to "hundreds of millions of image inputs," and the Ray Serve migration gave "a ~50% reduction in total ML inferencing cost per year for the company." The roadmap fills in the missing layers: a model registry and lifecycle management (rollout, shadow deployment), continuous training with adversarial examples, request batching and hardware acceleration in Ray Serve, and canary and blue/green deployments.

## What the survey says about where to spend engineering effort

Lined up side by side, the six platforms show four patterns.

**1. Everyone buys Layer 1, and the compute substrate is converging on Ray on Kubernetes.** Uber, Shopify, Instacart, Pinterest, and Samsara all run Ray on Kubernetes or are moving to it, and Netflix trains on Ray clusters on EC2. Netflix went further and deleted its custom scheduler in favor of Kueue. Uber replaced an in-house hyperparameter tuner with Ray Tune. Building Layer 1 yourself is now rarely justified.

**2. Layer 2 orchestration is borrowed, not built.** Shopify, Instacart, and Pinterest plug into Airflow; Samsara uses Dagster. In most of these designs the ML platform is something a DAG task *calls*, not the DAG engine itself. Tracking matures later and is usually bought: Shopify added Comet ML a year after launch, Instacart's lineage gap was a top reason for Griffin 2.0. Netflix shows the expensive version: with a separate backend per tool, it had to build a Metadata Service that rebuilds lineage from change events.

**3. Layer 3 is where platforms differ most, and where custom engineering goes.** The objects range across a spectrum:

| Shape of the Layer 3 objects | Platforms |
|---|---|
| Infrastructure-shaped: a cluster or a job | Shopify (Workspace = Ray cluster), Pinterest (cluster and job controllers over MySQL state) |
| Generic pipeline steps declared in YAML | Samsara (Owlster on Dagster) |
| ML nouns as services or API resources | Instacart (Workflow Run, Model Registry) |
| Declarative ML entities reconciled by controllers | Uber (Project, Pipeline, PipelineRun, Model) |
| A unified metadata graph over existing tools — describes, doesn't drive | Netflix (Model Lifecycle Graph entities; post-training recipes for LLM runs) |

Only Uber implements the full CRD-style form. That's not a failure of the others. The richer the objects, the more product surface the platform team has to maintain, so smaller teams fold Layer 3 into a thin API (Shopify) or a YAML wrapper (Samsara) and move up the spectrum as the number of users grows. Netflix takes a different route: rather than force every team onto one control plane, it unifies the *metadata* across many tools and leaves execution where it was.

**4. A stable contract lets you swap the implementation.** Netflix kept API parity while replacing its scheduler. Uber lets the UI and Git mutate the same declarative objects. Pinterest wrote its cluster controller so the provisioning step can move from an in-house primitive to KubeRay without changing the API users call. In every case, the layer boundary is what made the change cheap.

## A starter stack for a midsized Kubernetes team

For a small platform team running on Kubernetes, the survey suggests buying Layers 1 and 2 almost entirely and keeping your own code thin until Layer 3:

| Layer | Starting design |
|---|---|
| Developer experience | Notebooks and a small Python SDK/CLI for submitting jobs, selecting resources, and finding results |
| ML domain abstraction | A thin API over a handful of objects (run, dataset, model) — Shopify-sized, not Uber-sized |
| Integration | An existing workflow engine for dependencies, schedules, and retries; an experiment and model tracker |
| Infrastructure: admission | Kueue: team `LocalQueue`s, quota-bearing `ClusterQueue`s, cohorts for borrowing, `ResourceFlavor`s for GPU types |
| Infrastructure: execution | KubeRay-managed, ephemeral `RayJob` clusters for preprocessing, training, and batch inference; `RayService` for online serving |
| Infrastructure: storage | Object storage for datasets and checkpoints; shared logging and metrics |

### Who decides what: Kueue, KubeRay, Kubernetes, and Ray

The boundary to preserve inside Layer 1 is:

- **Kueue decides *when* a workload may run.** It holds the workload, admits it when quota is available, and preempts it when a higher-priority workload needs the capacity. Kueue admits "on an 'all or nothing' basis, ensuring that Kubernetes never partially provisions a RayJob or RayCluster" ([Ray docs](https://docs.ray.io/en/latest/cluster/kubernetes/k8s-ecosystem/kueue.html)).
- **KubeRay manages the Ray cluster's lifecycle:** creation, scaling, and teardown.
- **kube-scheduler places pods on nodes.** Kueue influences placement through the ResourceFlavor's node labels, but kube-scheduler does the binding.
- **Ray schedules work inside the cluster.**

The handoff between the first two is a single field. On AKS, Microsoft describes it this way: "Ray workloads start with `suspend: true`. Kueue evaluates quota availability and unsuspends admitted workloads, at which point KubeRay creates the Ray cluster and runs the job" ([Microsoft Learn](https://learn.microsoft.com/en-us/azure/aks/ray-overview)).

From the user's side, opting into a queue is one label on the `RayJob`. This excerpt is trimmed from the [Kueue example](https://kueue.sigs.k8s.io/docs/tasks/run/rayjobs/):

```yaml
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: rayjob-sample
  labels:
    kueue.x-k8s.io/queue-name: user-queue
spec:
  shutdownAfterJobFinishes: true
  entrypoint: python /home/ray/samples/sample_code.py
  rayClusterSpec:
    # ... head and worker group specs (trimmed)
```

The queue objects belong to the platform team. This is from the [Ray docs](https://docs.ray.io/en/latest/cluster/kubernetes/k8s-ecosystem/kueue.html), with the second priority class omitted:

```yaml
apiVersion: kueue.x-k8s.io/v1beta1
kind: ResourceFlavor
metadata:
  name: "default-flavor"
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: ClusterQueue
metadata:
  name: "cluster-queue"
spec:
  preemption:
    withinClusterQueue: LowerPriority
  namespaceSelector: {} # Match all namespaces.
  resourceGroups:
  - coveredResources: ["cpu", "memory"]
    flavors:
    - name: "default-flavor"
      resources:
      - name: "cpu"
        nominalQuota: 3
      - name: "memory"
        nominalQuota: 6G
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: LocalQueue
metadata:
  namespace: "default"
  name: "user-queue"
spec:
  clusterQueue: "cluster-queue"
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: WorkloadPriorityClass
metadata:
  name: prod-priority
value: 1000
description: "Priority class for prod jobs"
```

The Ray docs use `v1beta1`; recent Kueue releases document `v1beta2`. Check which version your Kueue install serves before copying this.

For complete, separated infrastructure → queue configuration → workload modules, the [Microsoft AKS walkthrough](https://learn.microsoft.com/en-us/azure/aks/ray-overview) is the cleanest reference. Red Hat's [OpenShift AI article](https://developers.redhat.com/articles/2025/12/03/tame-ray-workloads-openshift-ai-kuberay-and-kueue) shows a production/development queue split under one cohort, driven from a Python SDK. On AWS, [AI on EKS](https://github.com/awslabs/ai-on-eks) provides Terraform scaffolding and workload blueprints for Layer 1.

### Two constraints that shape the design

**A Kueue-managed RayJob always gets its own cluster.** The Kueue docs are explicit: "A Kueue managed RayJob cannot use an existing RayCluster. The RayCluster should be deleted at the end of the job execution, spec.ShutdownAfterJobFinishes should be true." So per-job admission implies ephemeral clusters. If you submit work to a long-lived shared Ray cluster, Kueue charges quota to the cluster, not to each job. That's fine for short interactive tasks that can't afford cluster startup, but it isn't per-job governance.

**Elasticity needs explicit integration.** RayJob autoscaling under Kueue requires Kueue v0.15.2+ (or v0.14.7+), the alpha feature gate `ElasticJobsViaWorkloadSlices`, the annotation `kueue.x-k8s.io/elastic-job: "true"`, and `enableInTreeAutoscaling: true` on the cluster spec ([Kueue docs](https://kueue.sigs.k8s.io/docs/tasks/run/rayjobs/)). I'd start with fixed-size training jobs and add elasticity only where it measurably improves utilization.

## Which layer to build next

Use the symptom your users complain about to locate the missing layer:

| Symptom | Missing or weak layer | First move |
|---|---|---|
| GPUs sit idle while another team's jobs queue; teams negotiate capacity in Slack | Layer 1 admission | Kueue queues, cohorts, and priorities |
| Nobody can say which data and config produced the deployed model | Layer 2 tracking | An experiment/model tracker, plus lineage written by every job |
| Multi-step work is glued together with scripts and manual handoffs | Layer 2 orchestration | Adopt an existing workflow engine; don't build one |
| Every ML engineer writes Kubernetes YAML or Helm charts; zombie clusters hold GPUs | Layer 3 | A backend API that owns job and cluster lifecycle |
| The platform exists, but people bypass it with their own scripts | Layer 4 | One SDK in the shared repo, and a CLI and UI over the same API |

Two conditions bound this rule. It assumes a shared compute fleet and more than one ML team; a single team on a few GPUs can skip Layer 3 entirely and live with a thin SDK over Layer 1. And it assumes you buy before you build: in the survey, the companies that wrote the most custom code at the bottom of the stack (Netflix's CMB, Uber's tuner) eventually replaced it with open source.

## Summary: six platforms on four layers

| Company / platform | 1. Infrastructure | 2. Integration | 3. ML domain abstraction | 4. Developer experience |
|---|---|---|---|---|
| **Uber — Michelangelo 2.0** | Kubernetes with multi-cluster job federation, Ray, Spark, Triton, Palette feature store, 5K+ GPUs | Gallery registry, artifact and lineage tracking, pipelines with checkpoint/resume | Unified API (Project, Pipeline, PipelineRun, Model, Deployment, InferenceServer) with Kubernetes-operator-style controllers | MA Studio UI, Canvas monorepo (Bazel, Docker), PyML |
| **Shopify — Merlin** | GKE, Ray, GPU workers, data lake, Pano feature store, Buildkite/Shipit | Airflow/Oozie, Datadog, Splunk, Comet ML | Merlin API; Projects, Workspaces (= ephemeral Ray clusters), and Services (MLServer/FastAPI, one per use case) | Merlin CLI, JupyterHub, Merlin monorepo |
| **Instacart — Griffin 2.0** | EKS, Ray (RayCluster/RayJob via the ISC worker), CPU/GPU/SSD options, offline feature store | MLflow, Datadog, Ray dashboard, metadata/lineage layer, Airflow operators | MLTP REST API; Workflow Run, Model Store, Model Registry | Griffin UI, Python SDKs |
| **Pinterest — Ray platform** | PinCompute (federated Kubernetes), Kubeflow PyTorchJob-based CRD, S3; KubeRay planned | Custom Airflow operator, MLflow, Goku/Statsboard metrics, S3 logs | FastAPI API server, Ray cluster and job controllers, MySQL state | CLI on dev servers, Jupyter, Ray cluster UI |
| **Netflix** | Ray clusters on EC2 GPU/CPU pools (Spinnaker, S3 + FSx + EFS); Titus + Kueue batch admission with a custom router; Mako GPU provisioning | Metadata Service / Model Lifecycle Graph (Kafka, SNS/SQS, Datomic, Elasticsearch) over the orchestrator, registry, feature store, experimentation | Unified entity/domain/provider model (metadata); post-training recipes (SFT, DPO, RL, KD) | AIP Portal, post-training library + config recipes, monorepo, Ray Client notebooks |
| **Samsara** | Ray (RayDP Spark on Ray, Ray Tune), VMs for dev and KubeRay in prod, Ray Serve, data lake | Dagster, git-commit lineage tags | Owlster: YAML pipelines on Dagster | Shared codebase |

The four-layer pattern is modular and composable: you can integrate off-the-shelf tools at the bottom, keep your own code where your ML domain is specific, and swap any layer without breaking the one above it.
