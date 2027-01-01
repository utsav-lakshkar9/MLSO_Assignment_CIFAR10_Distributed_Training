# Experimental Protocol and Measurement Plan

**Status:** Proposed; no experiments conducted.

## Baseline and distributed matrix

| ID | Workers | Backend | Global batch | Device | Status |
|---|---:|---|---|---|---|
| B1 | 1 | None | B | GPU if available | Not run |
| D2 | 2 | NCCL | B | 2 CUDA GPUs | Conditional / not run |
| D4 | 4 | NCCL | B | 4 CUDA GPUs | Optional / not run |
| C2 | 2 | Gloo | B | CPU processes | Fallback only / not run |

Select at least two configurations that are actually executable, and **never mix CPU and GPU performance numbers in one scaling curve**.

## Fair comparison

- Fix model and hyperparameters, data transforms, split, evaluation frequency, optimizer and scheduler, epoch count, and global batch size for strong scaling.
- Define the timed workload exactly: training phase of each epoch, including loading and synchronization, with start/end barriers and CUDA synchronization when applicable.
- Run warm-up before timed benchmarking; report warm-up separately.
- Select and record RNG seeds; repeat timed runs when runtime budget permits; show variation.
- Distinguish total wall-clock runtime (including initialization) from per-epoch training time.
- Record local and global batch sizes, num_workers, precision, gradient accumulation, hardware, interconnect, environment and versions.
- Avoid test-set tuning; use a validation subset of training data if tuning is needed, and state any split adjustment.
- Keep model-quality comparisons aligned by epoch/sample exposure and effective optimization steps. If DDP padding or batch adjustments create discrepancies, document them.

## Data schema (proposed)

```text
run_id, timestamp_utc, git_commit, configuration_id, world_size,
device, gpu_model, backend, seed, epoch, global_batch_size,
local_batch_size, training_samples, train_loss, test_accuracy,
epoch_wall_seconds, train_total_seconds, images_per_second,
communication_seconds, profiled_steps, timing_method
```

Communication timing should be reported as **time per step** and as a percentage of total training time. DDP collectives may overlap backward compute; a profiler-reported kernel duration is not automatically equal to exposed end-to-end overhead. State precisely whether communication is summed collective duration, exposed critical-path time, or both.

## Metrics and formulas

- Speedup: S(N) = T1/TN.
- Parallel efficiency: E(N) = S(N)/N × 100%.
- Communication cost: mean synchronization/all-reduce time per step.
- Response time: full measured epoch wall time including data load and sync.
- Accuracy gap (percentage points): Acc1 − AccN.
- Communication fraction: communication time / training wall time × 100%, with caveat about overlap.
- Throughput: distinct training images processed / elapsed training time.

## Planned graphics

1. Worker count vs speedup (observed vs ideal).
2. Worker count vs parallel efficiency.
3. Epoch and total training time by configuration.
4. Test accuracy vs cumulative **wall-clock training time**.
5. Communication time / total training time (definitions visible on graph).

## Sanity tests

- Train one small batch end-to-end and verify finite loss and gradients.
- Check sampler partitions, label range, tensor shapes, model output [batch, 10].
- Check rank synchronization / compatible parameter values after an optimizer step.
- Verify checkpoint restore and seed handling.
- Test metric formulas with known synthetic *unit-test values* (clearly distinct from experiment results).
- Validate complete CSV/JSON log schema and chart generation.

## Run evidence

Store raw metrics logs, commands, system details, profiler exports, commit SHA, and test results. Never substitute estimated or synthetic data for measured outcomes.

## Formal benchmark protocol — configuration freeze

The proposed workload is defined in configs/formal.yaml.

### Strong-scaling workload

| World size | Local batch | Steps per epoch | Global samples |
|---|---:|---:|---:|
| 1 | 128 | 351 | 44,928 |
| 2 | 64 | 351 | 44,928 |
| 4 | 32 | 351 | 44,928 |

All configurations use:

- The same stratified 45,000/5,000 train-validation split.
- The same official 10,000-image test partition.
- Global batch size 128.
- 24 training epochs.
- 8,424 optimizer steps per rank.
- 1,078,272 global training image presentations.
- Identical model, optimizer, scheduler and precision.
- Identical evaluation frequency and metric definitions.

Seventy-two training samples are omitted per epoch through
the configured drop-last policy.

### Evaluation protocol

Validation is performed after every training epoch.

Official test evaluation is performed at epochs:

    4, 8, 12, 16, 20, 24

Each scheduled test evaluation processes all 10,000 images.

The final epoch is evaluated only once. Its metrics are
also persisted as the final official test result.

Official test metrics must not influence hyperparameter
selection, early stopping or checkpoint selection.

### Timing protocol

Training epoch time includes:

- Data loading and host-to-device transfers.
- Forward propagation.
- Backward propagation.
- Gradient synchronization where applicable.
- Optimizer updates.
- Required device synchronization.

Training epoch time excludes:

- Validation and official test evaluation.
- Checkpoint persistence.
- Experiment initialization.

Report separately:

- Total training time across all 24 epochs.
- Mean training epoch time.
- Steady-state epoch time excluding epoch 1.
- Validation and official test evaluation durations.
- Total end-to-end experiment runtime.

Epoch 1 remains part of the actual training workload and
the cumulative training-time convergence curve.

The configured warmup_epochs value identifies the initial
epoch excluded from steady-state timing summaries. It does
not introduce an additional training epoch.

The current baseline trainer records all epochs. Warm-up
exclusion is performed during benchmark analysis.

### Repetition policy

Run three independent repetitions per selected configuration.

Each repetition starts from a freshly initialized model
using the same configured seed.

Report individual measurements, mean and standard deviation.

The repetitions setting describes the protocol; the trainer
does not automatically launch multiple independent runs.

### Communication measurement

Measure collective communication separately from computation.

Distinguish summed collective duration from exposed
communication overhead because communication may overlap
backward computation.

If profiling materially changes runtime, collect profiling
measurements in separate, matched runs and disclose this.

### Hardware comparability

Use the same hardware class, software environment, precision
and timing definitions for baseline and distributed runs.

The benchmark platform remains pending agreement.

Automatic CUDA DataLoader resolution currently selects two
workers per training rank. This is a provisional setting,
not a measured CUDA optimization result.

Record the effective worker count and any platform-specific
configuration changes before collecting formal measurements.
