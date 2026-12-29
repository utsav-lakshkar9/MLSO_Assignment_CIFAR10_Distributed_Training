# Submission Readiness Checklist

**Source:** Faculty CIFAR-10 MLSO assignment, 25 marks. **Current status:** Planning.

## Problem Formulation — 5 marks
- [ ] Choose and justify parallelization strategy.
- [ ] Quantify speedup, efficiency, communication and response-time targets.
- [ ] Connect workload characteristics to design choice.

## Design — 6 marks
- [ ] Model architecture and CIFAR-10 adaptations justified.
- [ ] Data / model / pipeline or hybrid strategy selected and justified.
- [ ] Communication sync/async, collectives and compression decisions stated.
- [ ] Execution platform chosen and evidenced.
- [ ] Framework chosen and justified.
- [ ] Architecture diagram includes data flow and synchronization points.

## Implementation — 5 marks
- [ ] Source code implemented and documented.
- [ ] Environment/dependencies pinned and captured.
- [ ] Clean reproducibility steps validated.

## Testing and Performance — 6 marks
- [ ] Correctness verification documented.
- [ ] At least two configurations genuinely tested.
- [ ] Speedup and efficiency reported.
- [ ] Per-epoch and total training times measured.
- [ ] Accuracy vs training wall-time convergence chart.
- [ ] Separately profiled communication overhead / fraction.
- [ ] Accuracy gap reported.

## Deviation Analysis — 3 marks
- [ ] Expectations vs actual results compared.
- [ ] Communication / load balance / memory bandwidth / I/O bottlenecks evaluated.
- [ ] Evidence-driven mitigations proposed.

## Administrative / final quality gates
- [ ] No synthetic or estimated metrics presented as measured.
- [ ] All plots trace back to raw experimental logs.
- [ ] All sources/references checked.
- [ ] Contributions reflect actual verified work.
- [ ] AI disclosure meets course requirements.
- [ ] **One consolidated file** contains source code, formulation, design, results and analysis.
- [ ] File uploaded to Taxila; submission confirmation retained.
