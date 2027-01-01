# MLSO Assignment — CIFAR-10 Parallel / Distributed Training

**Course:** ML System Optimization (MLSO)  
**Assignment:** Design, implement, and evaluate a parallelized or distributed training system for CIFAR-10.  
**Status:** Phase 0 — documentation and planning only (29 December 2026).

> No code execution, benchmark measurements, accuracy claims, or distributed runs have been completed or verified in this repository yet. Proposed choices below are subject to hardware validation.

## Objectives

- Train a CIFAR-10 image classifier with a reproducible single-worker baseline.
- Implement and evaluate a parallel/distributed training configuration.
- Compare **at least two configurations** and report speedup, parallel efficiency, communication cost, epoch response time, accuracy gap, convergence, and bottlenecks.
- Explain architecture, platform, framework, synchronization, and deviations from expectations.
- Prepare **one consolidated submission file** containing source code, Problem Formulation, Design Document, Results & Analysis for the Taxila platform.

## Provisional approach

| Decision | Phase-0 proposal | Status |
|---|---|---|
| Dataset | CIFAR-10; 50,000 training / 10,000 test 32×32 RGB images | Assignment requirement |
| Architecture | CIFAR-10-adapted ResNet-18 | Proposed |
| Baseline | Single worker / GPU | Proposed |
| Parallelism | Synchronous data parallelism using PyTorch DistributedDataParallel (DDP) | Proposed |
| Communication | Gradient all-reduce; NCCL on CUDA GPUs, Gloo for CPU fallback | Proposed |
| Platform | Single-node, multiple GPUs **if accessible** | Unconfirmed |
| Experimental matrix | 1 vs 2 workers; 4 workers optional | Subject to platform |
| Comparison | Fixed global batch size and equal training workload | Proposed |

**Hardware decision gate:** Confirm available GPUs, process count, memory, interconnect, runtime limits, and framework versions before promising specific worker configurations. If only one GPU is available, CPU multi-process DDP or a different feasible parallelism design may be investigated; document any change and do not claim GPU scaling from CPU results.

## Documentation

- [Assignment requirements and traceability](docs/requirements.md)
- [Problem formulation draft](docs/problem_formulation.md)
- [Design and architecture draft](docs/system_design.md)
- [Experimental protocol and metrics](docs/experiment_plan.md)
- [Roles and work breakdown](docs/work_plan.md)
- [Developer interfaces and integration contract](docs/integration_contract.md)
- [Environment and reproducibility checklist](docs/reproducibility.md)
- [Contribution log](docs/contributions.md)
- [Results and deviation-analysis template](docs/results_analysis.md)
- [Submission checklist](docs/submission_checklist.md)

## Planned repository structure (not yet implemented)

```text
configs/config.yaml
src/dataset.py
src/model.py
src/train_baseline.py
src/train_distributed.py
src/evaluate.py
src/profiler.py
src/metrics.py
scripts/run_baseline.sh
scripts/run_distributed.sh
scripts/visualize_results.py
tests/
results/baseline/
results/distributed/
results/plots/
docs/
```

These paths are **planned interfaces**, not a claim that those files already exist.

## Collaboration

- **Utsav:** baseline pipeline, model/dataset, system design, repository integration, final submission.
- **Aniket:** distributed training, profiling, benchmarking, performance and deviation analysis.
- **Person 3 (name pending):** supporting problem-formulation research and references.
- **Person 4 (name pending):** reproducibility documentation and requirement checks.

Only completed, evidenced work counts toward final contribution credit; provisional 45/45/5/5 percentages are planning estimates, not reported actual contributions. Aniket and the two other members are expected to start in the following work period; their tasks remain **not started** as of this initial documentation commit.

## Current priorities for Utsav

1. Validate platform feasibility and set a reproducible configuration contract.
2. Implement CIFAR-10 dataset handling and the adapted ResNet-18.
3. Build the single-worker training/evaluation baseline and deterministic logging.
4. Run correctness checks and obtain **measured** baseline evidence.
5. Agree on integration contract and experiment comparison with Aniket before distributed execution.

## Academic integrity and evidence

No fabricated measurements, screenshots, citations, or contribution claims. Record hardware, software versions, commands, seeds, logs, timing definitions, and result provenance. Update these Markdown files as actual implementation decisions and evidence become available.

## Formal benchmark configuration

The proposed common benchmark configuration is available at
`configs/formal.yaml`.

| Parameter | Value |
|---|---|
| Architecture | CIFAR-10 ResNet-18 |
| Training / validation / test | 45,000 / 5,000 / 10,000 |
| Epochs | 24 |
| Global batch size | 128 |
| Learning rate | 0.01 |
| Optimizer | SGD |
| Scheduler | Cosine annealing |
| Precision | FP32 |
| Official test interval | 4 epochs |
| Independent repetitions | 3 |

After confirming the common CUDA execution platform,
execute one formal baseline run with:

    python -m src.train_baseline \
        --config configs/formal.yaml \
        --device cuda

For a development smoke test:

    python -m src.train_baseline \
        --config configs/formal.yaml \
        --device cuda \
        --smoke-test

Formal results are stored under:

    results/formal/baseline/

Scheduled test evaluations are persisted in
`test_history.json`, while the final official test
evaluation is stored in `test_metrics.json`.

The formal benchmark platform and distributed performance
measurements are pending.

See:

- [Experiment plan](docs/experiment_plan.md)
- [Integration contract](docs/integration_contract.md)
- [Reproducibility guide](docs/reproducibility.md)
- [Configuration review](docs/final_configuration_review.md)
