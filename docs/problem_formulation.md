# Problem Formulation — Initial Draft

**Status:** Proposal, pending platform feasibility and team review.

## Workload

CIFAR-10 contains 60,000 color images across 10 classes: 50,000 training images and 10,000 test images, each 32 × 32 pixels. The dataset reduces data-preparation complexity, allowing controlled investigation of the compute/communication balance in distributed training. A moderately sized CNN can make synchronization overhead visible, so near-linear scaling must not be presumed.

## Research question

For a fixed training workload and comparable model quality, how does synchronous data-parallel training of a CIFAR-10 classifier compare with a one-worker baseline in throughput, wall-clock training time, scaling efficiency, communication overhead, and test accuracy?

## Proposed hypothesis

Using PyTorch DDP on a single node with replicated CIFAR-10-adapted ResNet-18 models, multiple GPUs may reduce per-epoch training time relative to a single GPU. Communication, input-pipeline overhead, and small per-worker workloads may limit speedup. This is a **hypothesis**, not an observed outcome.

## Configurations and expectations (provisional)

- Baseline: 1 GPU process.
- Comparison: 2 GPU processes if a suitable multi-GPU machine is available.
- Optional extension: 4 GPU processes if the hardware supports them.
- A fixed **global batch size** with per-rank batch size Bglobal/N, fixed model and dataset split, consistent optimizer and training schedule is proposed for a strong-scaling experiment. Require divisibility and handle sampler padding/duplicate samples consistently.
- Illustrative pre-registered targets, subject to hardware confirmation: S(2) ≥ 1.5, E(2) ≥ 75%; if 4 GPUs available, S(4) ≥ 2.5 and E(4) ≥ 62.5%. Accuracy-gap target: within 1 percentage point after equal training budgets. These targets have **not been measured** and must be revised if a pilot establishes an infeasible workload.

## Metrics

1. S(N) = T1/TN (using the same definition of wall-clock time).
2. E(N) = S(N)/N × 100%.
3. Communication cost: per-step synchronized collective overhead profiled separately.
4. Response time: end-to-end per-epoch wall time including loading, execution, and synchronization.
5. Accuracy gap: test_accuracy_single − test_accuracy_distributed, in percentage points.

Also report images/sec, time-to-accuracy where feasible, training time, and communication fraction. Do not interpret a negative accuracy gap as a defect without examining sampling and optimization differences.

## Threats to validity

DataLoader caching, initialization/warm-up, augmentation randomness, CPU contention, differing hardware, asynchronous GPU timing, uneven sample counts, run-to-run variance, and learning-rate/batch-size changes can all distort comparisons. GPU timings require synchronization around timing boundaries; collective overhead may overlap compute and should be labeled by measurement method.

## Pending decisions

- [ ] Confirm training platform, GPU count, hardware model, interconnect, runtime budget.
- [ ] Finalize baseline and distributed batch-size/optimizer schedule.
- [ ] Set number of epochs, seeds, and number of repeated benchmark runs.
- [ ] Record pre-run targets and rationale in the final report.
