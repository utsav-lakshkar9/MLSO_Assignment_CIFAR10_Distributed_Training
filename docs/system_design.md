# System Design — Proposal

**Status:** Not implemented. All design choices below require platform confirmation.

## Choice register

| Dimension | Proposal | Rationale | Caveat |
|---|---|---|---|
| Architecture | ResNet-18 modified for 32×32 CIFAR-10 | Mature CNN benchmark, enough compute to assess scaling, manageable scope | Network may be too small to scale efficiently |
| Adaptation | Replace initial 7×7/stride-2 stem with 3×3/stride-1, omit initial max-pool; classifier output 10 | Preserve spatial detail on small images | Must document implementation precisely |
| Parallelism | Synchronous data parallelism | Each replica sees a distinct sample partition; straightforward comparative study | Communication every step |
| Communication | DDP gradient bucket all-reduce, synchronous optimizer update | Model replicas stay in step; built-in collective implementation | Communication and compute can overlap; profile carefully |
| Framework | PyTorch + torch.distributed / DDP | Widely supported baseline and distributed workflows | Pin versions after selecting platform |
| Platform | One multi-GPU node | Avoid multi-node deployment complexity | **Not yet confirmed accessible** |
| Backend | NCCL (CUDA); Gloo (CPU fallback) | Appropriate per-device collectives | CPU fallback is not evidence of multi-GPU scaling |

## Conceptual data flow

```text
CIFAR-10 train split
       |
preprocessing / augmentation
       |
DistributedSampler (disjoint rank partitions per epoch)
       |                       |
  Worker/rank 0            Worker/rank 1        ... rank N-1
  ResNet-18 replica       ResNet-18 replica
  forward/backward        forward/backward
       |                       |
       +--- DDP gradient all-reduce ---+
                      |
        synchronized optimizer steps
                      |
            new replica parameters
                      |
           checkpoint / evaluation
```

Each rank has its own model, optimizer, and DataLoader. Set the sampler epoch each epoch. Only one designated rank should write shared checkpoint/result files. Make sure ranks follow the same collective order and process group is cleaned up.

## Baseline design

A non-DDP one-worker run with the **same model**, data processing, global batch size, optimizer and comparable training workload. Use one shared metric schema so Aniket's DDP output and Utsav's baseline output can be compared automatically.

## Correctness invariants

- Model parameters initially identical across ranks and synchronized after completed optimizer steps.
- Distinct training partitions per rank (account for padding when size is not divisible).
- A fixed held-out CIFAR-10 test split, not used for training decisions.
- No duplicate checkpoint writes or inconsistent global metrics.
- Loss/accuracy computed with correct sample weighting and reduction across ranks if distributed evaluation is used.
- No deadlocks on initialization, barriers, collective operations or shutdown.

## Revisit after hardware confirmation

Single-node CPU DDP with Gloo, smaller model, batch-size changes, or other permitted parallelism strategies may be needed. Every change requires updated hypothesis, metrics, and justification; do not label CPU scaling as GPU scaling.
