# Integration Contract - Baseline and DDP

## Status

Baseline and shared components are implemented and tested.
Distributed integration requirements have been reviewed.
Actual DDP implementation and execution remain pending.

## Component ownership

| Component | Owner | Responsibility |
|---|---|---|
| src/config.py | Utsav | Shared configuration validation |
| src/dataset.py | Utsav | Datasets and rank-aware loaders |
| src/model.py | Utsav | CIFAR-10 ResNet-18 |
| src/utils.py | Utsav | Seeds, devices and system metadata |
| src/train_baseline.py | Utsav | Baseline training and shared factories |
| src/evaluate.py | Utsav | Evaluation |
| src/metrics.py | Shared | Local metrics and global metric calculation |
| src/experiment_logger.py | Utsav | Experiment persistence |
| src/checkpoint.py | Utsav | Checkpoint persistence |
| src/train_distributed.py | Aniket | DDP orchestration |
| src/profiler.py | Aniket | Communication and compute profiling |

Distributed metric reduction remains Aniket's responsibility.

## Shared interfaces

Configuration:

    load_config(path)
    validate_config(config)
    get_local_batch_size(global_batch_size, world_size)

Dataset:

    get_datasets(config)
    create_train_loader(dataset, config, device=device,
                        rank=rank, world_size=world_size)
    create_test_loader(dataset, config, device=device)

Model and training factories:

    build_model(config)
    build_optimizer(model, config)
    build_scheduler(optimizer, config)
    build_criterion(config)

Evaluation:

    evaluate_model(model, loader, criterion, device,
                   max_batches=None)

Metrics:

    EpochMetrics(device)
    accumulator.update(loss, outputs, labels)
    accumulator.finalize()

    calculate_epoch_metrics(
        total_loss,
        total_correct,
        total_samples,
        total_batches,
        elapsed_time,
    )

Persistence:

    ExperimentLogger(config, experiment_type="distributed",
                     smoke_test=False)
    logger.log_epoch(metrics)
    logger.finalize(elapsed_time_seconds=elapsed, status=status)

    save_checkpoint(path, model=model, optimizer=optimizer,
                    scheduler=scheduler, metrics=metrics)
    load_checkpoint(path, device="cpu")

The existing BaselineTrainer and run_training functions
are single-device orchestration and must not be used as
distributed training entry points.

## Distributed initialization

Obtain rank, local rank and world size from the launcher.

Validate the effective configuration against the actual
world size before starting training.

For CUDA execution, assign each process its local GPU
before initializing model and communication resources.

Use NCCL for supported CUDA configurations and Gloo for
CPU fallback.

MPS is a local development backend and is not the
planned distributed benchmark platform.

Initialize the process group with an appropriate timeout.
Ensure process group cleanup on normal exit and failure.

Download CIFAR-10 before launch or coordinate dataset
preparation through rank zero.

## Workload consistency

Use a fixed global batch size across configurations.

    local_batch_size = global_batch_size / world_size

Reject non-divisible batch configurations.

| World size | Local batch | Steps | Global samples |
|---:|---:|---:|---:|
| 1 | 128 | 390 | 49,920 |
| 2 | 64 | 390 | 49,920 |
| 4 | 32 | 390 | 49,920 |

Use DistributedSampler with the common project seed.
Call sampler.set_epoch(epoch) before each epoch.

Maintain consistent model architecture, optimizer,
scheduler, precision, augmentation and epoch count.

Batch Normalization statistics and augmentation sequences
can differ across world sizes. Equal global batch size
does not guarantee identical optimization trajectories.

Any subsequent validation-split or configuration changes
must be applied consistently to all benchmark variants.

## Global metric aggregation

EpochMetrics accumulates local statistics only.

Do not report rank-zero local metrics as global metrics.

Reduce the following values across all ranks:

| Statistic | Reduction |
|---|---|
| Sample-weighted loss sum | SUM |
| Correct prediction count | SUM |
| Processed sample count | SUM |
| Synchronized elapsed duration | MAX |
| Optimizer steps | Common per-rank count |

Use the reduced values with calculate_epoch_metrics.

Global loss equals total loss sum divided by total samples.

Global accuracy equals 100 times total correct predictions
divided by total samples.

Global throughput equals total samples divided by the
global measured training duration.

Do not sum per-rank batch counts to obtain optimizer steps.

All ranks must participate in collective operations in
the same order.

Coordinate numerical validation and failure handling to
avoid one rank exiting while others enter collectives.

## Timing methodology

Synchronize devices and coordinate rank timing boundaries.

Measure training epoch time including data loading,
forward pass, backward pass, gradient synchronization
and optimizer updates.

Account for the slowest participating rank.

Use a consistent policy for including metric reduction
and synchronization overhead in measured epoch time.

Record evaluation and end-to-end runtime separately.

Measure communication using a documented profiler-based
methodology. Communication can overlap with computation.

Do not treat summed collective durations as necessarily
equivalent to additional wall-clock communication overhead.

Keep profiling overhead separate from normal benchmark
timings when appropriate.

## Evaluation

Rank zero evaluates the unwrapped model:

    evaluate_model(ddp_model.module, test_loader,
                   criterion, device)

Other ranks must not enter the next training epoch until
evaluation and required synchronization complete.

Do not call the DDP wrapper on rank zero alone when its
forward pass may require collective communication.

Use the same complete evaluation dataset and evaluation
batch-size convention for formal comparisons.

Rank-zero model buffers define the evaluation checkpoint
unless another buffer synchronization policy is documented.

Smoke-test evaluation must be marked as partial.

## Logging and checkpointing

Only rank zero creates the ExperimentLogger and writes
shared experiment artifacts.

Use experiment_type="distributed".

The logger automatically captures Git commit SHA,
branch and working-tree status at initialization.

Only rank zero should initialize the logger.
Git metadata is preserved in completed, failed
and interrupted experiment summaries.

Git metadata collection is non-fatal if Git is
unavailable or a command fails.

Formal distributed benchmarks should use a clean,
committed source revision. Rank-zero provenance
does not independently verify source consistency
across multiple machines.


Persist global metrics, not local rank metrics.

Record the learning rate used during the epoch before
advancing the scheduler.

Advance the scheduler once per epoch on every rank.

Use the unwrapped model for checkpoint persistence:

    save_checkpoint(
        checkpoint_path,
        model=ddp_model.module,
        optimizer=optimizer,
        scheduler=scheduler,
        metrics=global_metrics,
    )

Distributed checkpoints belong under:

    checkpoints/distributed/<run_id>/latest.pt

Distributed experiment results belong under:

    results/distributed/<run_id>/

Do not commit checkpoint binaries or large profiler traces.

Metric persistence and checkpoint persistence are separate
operations and are not a single transaction.

Coordinate rank-zero evaluation and persistence failures
so other ranks do not wait indefinitely at synchronization
points.

## Common metric schema

Preserve the existing baseline fields:

- epoch
- loss
- accuracy
- samples
- batches
- epoch_time_seconds
- throughput_images_per_second
- test_loss
- test_accuracy
- test_samples
- test_batches
- evaluation_time_seconds
- inference_throughput_images_per_second
- learning_rate
- device
- smoke_test
- evaluation_is_partial
- cumulative_training_time_seconds
- cumulative_evaluation_time_seconds
- cumulative_epoch_time_seconds

Additional distributed metadata should identify world
size, backend, global batch size and local batch size.

Communication metrics must include their units and
measurement methodology.

Use add_cumulative_times(metrics, history) for compatible
cumulative training and evaluation fields.

## Assignment performance analysis

Speedup:

    S_N = T_1 / T_N

Parallel efficiency:

    E_N = 100 * S_N / N

Communication overhead fraction:

    100 * T_comm / T_epoch

Accuracy gap in percentage points:

    Acc_1 - Acc_N

Use comparable single-device and distributed hardware.

Record epoch time, total training time, end-to-end runtime,
test accuracy and accuracy versus training time.

Use consistent repetition and warm-up policies.

The local CPU and MPS smoke runs are development evidence,
not formal distributed benchmark references.

## Handoff acceptance checklist

- [x] Shared configuration validation implemented.
- [x] Dataset and model verification completed.
- [x] Rank-aware loader interfaces implemented.
- [x] Two-rank and four-rank sampler partitioning verified.
- [x] Baseline training and evaluation implemented.
- [x] Shared metric calculation implemented.
- [x] Experiment logging implemented.
- [x] Checkpoint persistence implemented.
- [x] CPU and MPS smoke tests completed.
- [x] Local reproducibility checks completed.
- [ ] Integration contract reviewed by both contributors.
- [ ] DDP process startup and shutdown verified.
- [ ] Global metric aggregation verified across processes.
- [ ] Distributed checkpoint compatibility verified.
- [ ] Communication profiling validated.
- [ ] Distributed failure handling validated.
- [ ] Formal benchmark configuration agreed.
- [ ] Formal baseline and distributed results collected.

## Validation split and pilot workload extension

The shared dataset module now exposes:

    get_train_validation_datasets(config)

This returns two PyTorch Subset objects representing the
45,000-image training and 5,000-image validation partitions
under the default seed and validation fraction.

The existing get_datasets(config) interface remains unchanged.

### Proposed validation-based workload

For global batch size 128:

| World size | Local batch | Steps | Global samples |
|---|---:|---:|---:|
| 1 | 128 | 351 | 44,928 |
| 2 | 64 | 351 | 44,928 |
| 4 | 32 | 351 | 44,928 |

With drop_last enabled, 72 training samples are omitted per
epoch across all three configurations.

Sampler partition integrity, epoch-dependent shuffling and
reproducibility have been verified for world sizes 2 and 4.
Actual multi-process distributed execution remains pending.

### Validation evaluation interface

The shared evaluate_model function accepts a keyword-only
split parameter.

    evaluate_model(
        model,
        loader,
        criterion,
        device,
        split="validation",
    )

Validation evaluation produces:

- validation_loss
- validation_accuracy
- validation_samples
- validation_batches

Timing and throughput metric names remain unchanged.

The default split is "test", preserving compatibility with
existing callers.

For DDP validation, rank zero should evaluate the unwrapped
model using the complete validation loader while other ranks
wait at the appropriate synchronization point.

### Reproducibility requirement

Both implementations must use identical dataset partitions,
seed, global batch size, training configuration and evaluation
protocol for comparable experiments.

Verified split fingerprints are recorded in:

    results/diagnostics/validation_split_summary.json

The validation-based workload is currently used for pilot
experiments. The final formal benchmark configuration will be
agreed before baseline and distributed performance measurement.

Official test accuracy must still be measured and reported
for the final assignment evaluation.

## Formal benchmark integration contract

The shared formal configuration is available at:

    configs/formal.yaml

The distributed trainer must preserve the same workload
and evaluation protocol as the single-worker baseline.

### Shared configuration and dataset interfaces

    load_config("configs/formal.yaml")
    validate_config(config)
    get_train_validation_datasets(config)
    get_test_dataset(config)
    resolve_num_workers(config, device)
    should_evaluate_test(config, epoch, smoke_test=False)

The distributed trainer should override the world size,
backend and device settings as required by the agreed
execution platform.

The global batch size must remain fixed at 128.

### Dataset and sampler requirements

Use the verified stratified train-validation split.

Use a rank-aware DistributedSampler for training and call:

    sampler.set_epoch(epoch)

Use a consistent epoch numbering convention across ranks.

The expected global workload is 44,928 training samples
and 351 optimizer updates per epoch.

### Global metric aggregation

Aggregate loss sums, correct predictions and sample counts
across all training ranks using SUM reductions.

Use the maximum synchronized rank elapsed time for the
global epoch duration.

Do not sum the number of optimizer steps across ranks.

Calculate global accuracy and throughput from the
aggregated sample counts and elapsed time.

### Validation and official test evaluation

Rank zero evaluates the unwrapped model on the complete
validation partition after every training epoch.

Use the shared should_evaluate_test function to determine
whether an official test evaluation is scheduled.

The formal test schedule is:

    4, 8, 12, 16, 20, 24

Rank zero loads the official test dataset once and reuses
its evaluation DataLoader.

Other ranks must wait at coordinated synchronization
points until evaluation and persistence are complete.

Evaluation failures must be communicated or handled so
other ranks do not remain blocked indefinitely.

### Shared logging interface

Only rank zero creates the distributed ExperimentLogger.

Use:

    logger.log_epoch(global_metrics)
    logger.log_test_evaluation(test_metrics)
    logger.log_final_test(test_metrics)

Call log_final_test only for the final scheduled test
evaluation, without repeating the model evaluation.

### Required experiment artifacts

    config.yaml
    system_info.json
    metrics.json
    metrics.csv
    summary.json
    test_history.json
    test_metrics.json

Training and validation history remains separate from
scheduled official test history.

Each test history entry must identify its epoch and
cumulative training time.

Record effective training and evaluation DataLoader
worker counts in the experiment metrics.

### Formal output locations

    results/formal/baseline/<run_id>/
    results/formal/distributed/<run_id>/
    checkpoints/formal/baseline/<run_id>/
    checkpoints/formal/distributed/<run_id>/

### Timing and convergence comparison

Exclude validation, test evaluation and checkpoint
persistence from measured training epoch durations.

Include all training epochs in cumulative training time.

Report epoch 1 separately when calculating steady-state
timing summaries.

Use test_history.json to generate test accuracy versus
cumulative training-time convergence curves.

### Outstanding integration requirements

- Agree on the common execution platform.
- Verify actual multi-process DDP execution.
- Verify global metric aggregation across processes.
- Verify rank synchronization and failure handling.
- Validate communication profiling.
- Collect comparable formal baseline and distributed runs.

The baseline implementation has passed local synthetic
integration tests. Actual CUDA and distributed execution
remain to be verified.
