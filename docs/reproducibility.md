# Environment and Reproducibility

## Status

Local CPU and Apple MPS development validation is complete.
Formal benchmarking and multi-process DDP validation are pending.

## Verified development environment

| Field | Value |
|---|---|
| Machine | Apple MacBook Air |
| Processor | Apple M4, 10 cores |
| Unified memory | 16 GB |
| Operating system | macOS 26.7.3 |
| Architecture | arm64 |
| Python | 3.12.16 |
| PyTorch | 2.16.0 |
| torchvision | 0.29.2 |
| CPU execution | Verified |
| MPS execution | Verified |
| CUDA | Unavailable locally |
| Gloo | Available |
| NCCL | Unavailable locally |
| Precision | FP32 |
| Seed | 42 |
| DataLoader workers | 2 |

## Environment setup

From the repository root:

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m pip install -r requirements-dev.txt
    python -m pip check

The resolved local environment is recorded in:

    environments/mac_arm64_python312.txt

All 13 direct dependencies and all 47 recorded snapshot
packages matched the installed versions.
No broken dependencies were reported.

A fresh installation has not been independently verified.
CUDA environments require platform-compatible dependencies.

## Dataset and workload

The official CIFAR-10 dataset contains 50,000 training
images and 10,000 test images across 10 classes.

Training uses random cropping, horizontal flipping,
tensor conversion and normalization.

Evaluation uses tensor conversion and normalization
without random augmentation or shuffling.

With global batch size 128 and drop_last enabled:

| World size | Local batch | Steps | Global samples |
|---:|---:|---:|---:|
| 1 | 128 | 390 | 49,920 |
| 2 | 64 | 390 | 49,920 |
| 4 | 32 | 390 | 49,920 |

These workload values are derived from the current
configuration. Actual multi-process execution is pending.

The official test set must not be used for hyperparameter
selection. Pilot tuning requires a separate validation split.

## Randomness and reproducibility

Python, NumPy and PyTorch RNGs are seeded.
CUDA RNGs are seeded when CUDA is available.

Training DataLoaders use seeded generators and worker
initialization. DistributedSampler uses a common seed,
while each rank's loader generator uses seed plus rank.

Distributed training must call sampler.set_epoch(epoch)
before each epoch.

Strict deterministic execution is configurable and
disabled by default. Comparable benchmark configurations
must use the same determinism setting.

All seven random seed and deterministic setting checks
passed.

All 14 DataLoader and sampler diagnostic checks passed.

Sampler validation established non-overlapping partitions:

| World size | Samples per rank | Unique samples |
|---:|---:|---:|
| 2 | 25,000 | 50,000 |
| 4 | 12,500 | 50,000 |

## Reproduction commands

The following are reference commands for future contributors.
They do not need to be executed again during this review.

    python -m scripts.verify_dataset
    python -m scripts.verify_model
    python -m scripts.check_reproducibility

CPU smoke test:

    python -m src.train_baseline --device cpu --smoke-test

Apple MPS smoke test:

    python -m src.train_baseline --device mps --smoke-test

## Verified smoke-test results

Eight smoke runs completed successfully: four CPU and
four MPS runs.

Each processed 640 training and 640 evaluation samples
across five batches per phase.

| Metric | CPU | MPS |
|---|---:|---:|
| Training loss | 4.833421325683593 | 4.868949890136719 |
| Training accuracy (%) | 7.96875 | 8.59375 |
| Evaluation loss | 796.4626953125 | 749.645556640625 |
| Evaluation accuracy (%) | 7.8125 | 7.8125 |

Numerical metrics matched exactly across all four
repetitions on each respective device.

The first two runs per device were also compared at
the checkpoint-state level.

| Check | CPU | MPS |
|---|---|---|
| Configuration equality | Passed | Passed |
| System information equality | Passed | Passed |
| Numerical metric equality | Passed | Passed |
| Model state equality | Passed | Passed |
| Optimizer state equality | Passed | Passed |
| Scheduler state equality | Passed | Passed |
| Checkpoint epoch equality | Passed | Passed |
| Completed runs | Passed | Passed |
| Matching model tensors | 122/122 | 122/122 |

All 16 checkpoint comparison checks passed.

The other four runs establish additional metric-level
repeatability, not independently checked tensor equality.

Timing and throughput are excluded from exact equality
checks because runtime conditions can vary.

High finite evaluation losses are retained as observed.
Smoke tests do not establish convergence or suitable
final hyperparameters.

## Experiment artifacts

Each experiment records:

    results/baseline/<run_id>/config.yaml
    results/baseline/<run_id>/system_info.json
    results/baseline/<run_id>/metrics.csv
    results/baseline/<run_id>/metrics.json
    results/baseline/<run_id>/summary.json

Local checkpoints are stored under:

    checkpoints/baseline/<run_id>/latest.pt

Checkpoint binaries are excluded from Git.

Consolidated reproducibility evidence:

    results/diagnostics/reproducibility_summary.json

The JSON records the original four-run checkpoint
comparison and the environment and DataLoader diagnostics.

## Git provenance

New experiments automatically record Git provenance
in summary.json at experiment initialization.

The recorded fields are:

| Field | Meaning |
|---|---|
| available | Git metadata collection succeeded |
| commit | Full Git commit SHA |
| branch | Active branch, or null for detached HEAD |
| dirty | Whether uncommitted changes exist |

Provenance is captured before experiment artifacts
are created and preserved during finalization.

Git command failures and timeouts do not prevent
experiment execution. Unavailable metadata is
represented using null values.

Historical experiments created before this feature
do not contain automatically captured Git provenance.

Formal benchmarks should start from a clean,
committed source revision.

The dirty flag covers tracked and non-ignored
untracked files, including experiment results.
Previous uncommitted experiment outputs can
therefore make subsequent runs appear dirty.

Git provenance does not reconstruct uncommitted
changes or detect source modifications made after
experiment initialization.

Git provenance validation completed successfully:

- 12 utility tests.
- 7 logger integration tests.
- Live repository metadata verification.
- Synthetic experiment persistence verification.
- Temporary artifact cleanup verification.

## Failure handling

Invalid configurations and invalid numerical metrics
are rejected.

Experiments distinguish completed, failed and
interrupted execution.

Checkpoint writes use temporary files and replacement.
Failed writes attempt temporary file cleanup.

Metrics and checkpoints are not persisted transactionally.
A checkpoint failure can leave logged metrics ahead of
the latest valid checkpoint.

Exact training resumption is not guaranteed because RNG
and DataLoader iteration states are not persisted.

## Verified code quality

| Metric | Result |
|---|---:|
| Passing tests | 290 |
| Failed tests | 0 |
| Skipped tests | 1 |
| Statement coverage | 100% |
| Branch coverage | 100% |
| Pylint | 10/10 |

The skipped test requires CUDA.
Standalone diagnostics are not included in the pytest count.

## Remaining validation

- Fresh environment installation.
- Independent contributor reproduction.
- Full-training reproducibility.
- CUDA execution.
- Multi-process DDP execution.
- Distributed training reproducibility.
- Formal baseline and distributed benchmarks.

## Limitations

Current results establish same-device repeatability for
the tested smoke runs only.

They do not establish cross-device numerical equivalence,
checkpoint byte equality, full-training reproducibility,
distributed reproducibility or final model convergence.

Formal benchmarks must use comparable hardware, software,
precision, workload and timing methodology.

Local CPU and MPS smoke results must not be used as the
single-device reference for a different GPU platform.
