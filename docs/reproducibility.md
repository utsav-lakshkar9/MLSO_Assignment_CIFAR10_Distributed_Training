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

## Validation-based pilot training

A reproducible stratified split is available for hyperparameter
selection without evaluating the official test dataset during
pilot experiments.

### Dataset partitioning

| Partition | Images | Images per class |
|---|---:|---:|
| Training | 45,000 | 4,500 |
| Validation | 5,000 | 500 |
| Official test | 10,000 | 1,000 |

The training and validation subsets are derived from the official
50,000-image training partition using seed 42 and a validation
fraction of 0.1.

The subsets share underlying image storage but use independent
transformation pipelines. Validation uses deterministic
transformations without random training augmentation.

### Verified split fingerprints

SHA-256 fingerprints are calculated over the ordered indices
encoded as little-endian int64 arrays.

Training:

    7e4256183a929d901b4d58ed6d3cf92959fbfd361ff86c668ff9d57edac75266

Validation:

    e205673867bbc0ac46124bb02c6c3500c9fb380ea1a76a41c9bac10ba2ef5745

### Pilot execution

Run a validation-based development smoke test:

    python -m src.train_baseline --device mps --pilot --smoke-test

Run validation-based training:

    python -m src.train_baseline --device mps --pilot

The optional training.pilot configuration field enables the
same behavior when set to true.

Without pilot mode, the existing baseline dataset and evaluation
behavior remain unchanged.

Pilot experiments produce validation-prefixed evaluation metrics.
The evaluation_split field identifies the evaluated partition,
and evaluation_is_partial identifies incomplete evaluation.

### Verified development evidence

- Run ID: 20261231T152206Z_5f65517d
- Device: Apple M4 MPS
- Training samples processed: 640
- Validation samples processed: 640
- Total runtime: 27.274634 seconds
- All nine artifact verification checks passed.
- 352 unit and integration tests passed.
- One CUDA-dependent test was skipped.
- Statement and branch coverage: 100%.
- Pylint: 10/10.

Detailed evidence is retained in:

    results/diagnostics/validation_split_summary.json

### Limitations

The smoke test verifies functional integration rather than
convergence or formal performance. Validation loss remains high
at the initial learning rate of 0.1.

DataLoader worker count and learning rate will be selected using
controlled pilot experiments.

The official test dataset was accessed during earlier development
smoke tests, but is excluded from validation-based pilot runs.

Formal benchmarks must use a clean committed codebase and a
consistent workload across baseline and distributed configurations.

## Local MPS DataLoader optimization

A controlled development benchmark compared DataLoader worker
counts of 0, 2 and 4 on Apple M4 MPS.

### Experimental protocol

- Training partition: 45,000 images.
- Global batch size: 128.
- Seed: 42.
- Precision: FP32.
- Temporary learning rate: 0.01.
- Three independent repetitions per worker count.
- Ten warm-up and fifty measured batches per trial.
- Rotated execution order.
- Fifteen-second cooldown between trials.
- No official test evaluation or checkpointing.

### Measured results

| Workers | Mean images/s | CV (%) | Startup (s) | Trial (s) |
|---|---:|---:|---:|---:|
| 0 | 607.54 | 1.58 | 0.007 | 12.687 |
| 2 | 608.73 | 2.44 | 2.424 | 25.139 |
| 4 | 614.54 | 0.77 | 4.302 | 36.931 |

Four workers improved mean steady-state throughput by only
approximately 1.15% relative to zero workers.

Zero workers reduced total short-trial runtime by approximately
49.53% relative to two workers and 65.65% relative to four.

### Configuration decision

Use zero DataLoader workers for local MPS pilot experiments.

This decision is based on comparable steady-state throughput,
lower first-batch latency and lower multiprocessing overhead.

The selected worker count is hardware-specific. Distributed
CUDA experiments require separate worker-count consideration.

### Limitations

The benchmark started on battery power with Low Power Mode
disabled and no recorded thermal warnings.

The results represent short development trials rather than
formal full-epoch measurements. Full-epoch runtime estimates
are extrapolations.

### Evidence

    scripts/benchmark_dataloader.py
    results/diagnostics/dataloader_benchmark.json
    results/diagnostics/dataloader_selection.json

All nine trials completed successfully.

## Formal benchmark configuration and execution

The proposed formal benchmark configuration is:

    configs/formal.yaml

The original configs/config.yaml remains available for
legacy experiments and development compatibility.

### Development evidence

The following files document configuration selection:

    results/diagnostics/validation_split_summary.json
    results/diagnostics/dataloader_benchmark.json
    results/diagnostics/dataloader_selection.json
    results/diagnostics/learning_rate_analysis.json
    results/diagnostics/convergence_analysis.json

These results are development and optimization evidence,
not formal distributed scaling measurements.

### Formal baseline command

After the common CUDA platform has been confirmed:

    python -m src.train_baseline \
        --config configs/formal.yaml \
        --device cuda

The command executes one independent formal run.

Repeat it three times on the agreed platform to satisfy
the proposed repetition protocol.

For a CPU fallback, explicitly select the CPU device and
use a comparable CPU distributed configuration.

### Formal smoke verification

    python -m src.train_baseline \
        --config configs/formal.yaml \
        --device cuda \
        --smoke-test

Smoke runs do not perform scheduled official test
evaluation and must be excluded from formal analysis.

### Data preparation

Download and verify the CIFAR-10 dataset before timed
formal measurements.

Record the exact effective configuration, including
whether dataset downloading was disabled after preparation.

### Reproducibility limitations

- Local optimization experiments used Apple MPS.
- CUDA DataLoader performance has not been measured.
- The independent 24-epoch cosine schedule is unverified.
- Some development runs used a dirty Git working tree.
- Identical seeds do not guarantee identical outcomes
  across different devices or distributed configurations.
- Actual multi-process distributed execution is pending.

Formal runs should use a clean committed source revision
and retain complete configuration, system information,
Git provenance and raw measurement artifacts.
