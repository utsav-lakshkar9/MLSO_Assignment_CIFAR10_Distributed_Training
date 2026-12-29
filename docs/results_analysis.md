# Results, Comparison and Deviation Analysis

**Status:** EMPTY TEMPLATE — NO EXPERIMENTS RUN. Do not cite target values as results.

## Experiment register

| Run ID | Platform / devices | Workers | Batch size | Epochs | Seed | Commit | Logs |
|---|---|---:|---:|---:|---:|---|---|
| TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

## Performance table

| Configuration | Epoch time (s) | Total train time (s) | Speedup | Efficiency (%) | Comm. cost (ms/step) | Comm. fraction (%) | Test accuracy (%) | Accuracy gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single-worker baseline | TODO | TODO | 1.0 definition | 100 definition | N/A | N/A | TODO | 0 definition |
| Distributed configuration | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

*The baseline speedup, efficiency, and accuracy-gap entries are mathematical reference values, not measured runtime data.*

## Required charts (insert generated, source-linked figures)

- [ ] Speedup vs worker count, including ideal reference.
- [ ] Parallel efficiency vs worker count.
- [ ] Epoch and total training time.
- [ ] Test accuracy vs cumulative training wall time.
- [ ] Communication overhead fraction.

## Correctness evidence

- Tests run and result: TODO.
- Single/distributed loss behavior: TODO.
- Distributed synchronization and sample partition validation: TODO.
- Model checkpoints and reproducible command logs: TODO.

## Deviations from targets

| Hypothesis / target | Observed | Difference | Evidence | Explanation | Proposed mitigation |
|---|---|---|---|---|---|
| 2-worker speedup target | TODO | TODO | TODO | TODO | TODO |
| Efficiency target | TODO | TODO | TODO | TODO | TODO |
| Accuracy gap target | TODO | TODO | TODO | TODO | TODO |

## Bottleneck assessment

Investigate, with measured evidence:
- Collective communication latency and gradient all-reduce.
- Computation/communication overlap.
- DataLoader, storage and preprocessing I/O.
- CPU contention and GPU utilization.
- Per-rank batch size, load imbalance, memory bandwidth.
- Initialization/launch overhead and runtime variance.

## Interpretation guardrails

Performance targets are not observations. Do not label a profiler's summed communication kernel durations as exposed wall-clock overhead without clarifying overlap. Do not claim linear scaling, exact reproducibility, or accuracy equivalence until justified with measurements.
