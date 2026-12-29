# Assignment Requirements and Traceability

**Source:** Faculty-provided *ML System Optimization — Assignment*, two-page CIFAR-10 problem statement. This table summarizes the supplied assignment; the mark allocations are fixed by that statement.

| Section | Marks | Required evidence | Planned owners | Status |
|---|---:|---|---|---|
| 1. Problem Formulation | 5 | Parallelization/distribution strategy; measurable targets for speedup, efficiency, communication cost, response time; workload justification | Utsav (lead), Person 3 (support) | Draft |
| 2. Design | 6 | Model, parallelism, communication, platform, framework decisions and justifications; architecture/data-flow/synchronization diagram | Utsav (lead), Aniket (review) | Draft |
| 3. Implementation | 5 | Functional source code, environment, dependencies, reproducible instructions | Utsav + Aniket | Not started |
| 4. Testing & Performance Demonstration | 6 | Correctness tests; at least two configurations; speedup/efficiency; epoch and total time; accuracy vs time; communication fraction | Aniket (lead), Utsav (baseline) | Not started |
| 5. Deviation Analysis | 3 | Expected-vs-actual comparison; communication, load imbalance, bandwidth, I/O bottlenecks; mitigations | Aniket (lead), Utsav (review) | Not started |
| **Total** | **25** | | | |

## Mandatory metric definitions

| Metric | Definition | Measurement requirement |
|---|---|---|
| Speedup, S(N) | T1 / TN | Same workload and timing boundary for 1 and N workers |
| Parallel efficiency, E(N) | S(N) / N × 100% | Report actual worker count |
| Communication cost | Synchronization/all-reduce time per step | Distinguish from compute time |
| Response time | Wall-clock time per epoch | Includes data loading and synchronization |
| Accuracy gap | Acc1 − AccN | Same evaluation split and protocol |

Additional expected plots/tables: accuracy-versus-training-time convergence curves, epoch and total training durations, communication overhead as a fraction of overall training time.

## Submission constraint

Faculty requests **one file** containing source code, Problem Formulation, Design Document, and Results & Analysis, uploaded via Taxila. GitHub is a working repository, **not** a substitute for that single-file deliverable. Confirm permitted format and any submission limits with the course team when available.

## Acceptance conditions

- [ ] Strategy and concrete quantitative expectations documented *before* formal benchmarking.
- [ ] All five design decisions justified and synchronization/data flow shown.
- [ ] Code runs and instructions reproduce a run on the specified hardware.
- [ ] Correctness shown; at least two genuinely distinct configurations compared.
- [ ] All five mandatory metrics measured or calculation methodology explained with real measurements.
- [ ] Convergence, time, and overhead analysis based on real logs.
- [ ] Deviations and bottlenecks evidenced.
- [ ] One consolidated Taxila submission artifact prepared.
