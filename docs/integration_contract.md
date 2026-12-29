# Integration Contract — Baseline and DDP

**Status:** Draft interface agreement; not implemented.

## Proposed source modules

| File | Primary owner | Expected responsibility |
|---|---|---|
| `src/dataset.py` | Utsav | CIFAR-10 transforms, datasets and train/test loaders |
| `src/model.py` | Utsav | `build_model(num_classes=10, ...)` returns adapted ResNet-18 |
| `src/train_baseline.py` | Utsav | Single-process train/evaluate/checkpoint loop |
| `src/evaluate.py` | Utsav | Consistent accuracy/loss evaluation |
| `src/train_distributed.py` | Aniket | Rank init, device assignment, DDP wrapping, DistributedSampler |
| `src/profiler.py` | Aniket | Profiler-based compute/collective timings |
| `src/metrics.py` | Aniket | Aggregation of performance metrics |
| `configs/config.yaml` | Utsav | Experiment configuration and versioned defaults |

## Common arguments (design intent)

```text
--config PATH
--seed INTEGER
--epochs INTEGER
--global-batch-size INTEGER
--num-workers INTEGER
--output-dir PATH
--device {auto,cpu,cuda}
```

Distributed launch is expected to use `torchrun --standalone --nproc_per_node=N` when suitable; DDP obtains rank/world size from environment. Avoid making up final commands until scripts actually exist.

## Data contract

- Train dataset yields `(image_tensor, class_index)` with 10 label classes.
- Image tensor shape `[3,32,32]` before collation.
- `DistributedSampler` partitions the training set by rank; synchronize sampler epoch, and document padding/drop_last behavior.
- Exactly one global effective batch-size convention; enforce or reject unsupported configurations.
- CIFAR-10 test accuracy reported on the same evaluation protocol for all configurations.

## Model contract

- Build equivalent models with output dimension 10.
- Use the same adaptation on baseline and DDP.
- Match optimizer, scheduler, precision, augmentation and checkpoint semantics.

## Logging contract

- Every run has an immutable `run_id` and config/hardware snapshot.
- One record per epoch with rank-zero aggregated metrics.
- Raw per-rank profiling results may live separately.
- Save both machine-readable results and a human-readable summary.
- No writing to identical files from multiple ranks without coordination.

## Handoff gates

- [ ] Final config schema reviewed by Utsav and Aniket.
- [ ] Dataset/model shape tests passing.
- [ ] Baseline output schema established.
- [ ] Single training batch works.
- [ ] DDP process startup and shutdown tested on actual hardware.
- [ ] Cross-configuration metrics verified against raw logs.
