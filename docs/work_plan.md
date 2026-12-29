# Work Plan and Responsibilities

**Planning date:** 29 December 2026.  
**Start status:** Utsav begins now. Aniket, Person 3 and Person 4 plan to begin during the **next work period**; start date is not confirmed.

## Provisional effort allocation (not actual academic credit)

| Person | Proposed effort | Ownership |
|---|---:|---|
| Utsav (Person 1) | 45% | Dataset/model, baseline, design, integration, submission |
| Aniket (Person 2) | 45% | DDP, profiling, distributed experiments, analysis |
| Person 3 (name pending) | 5% | Workload research, strategy comparison, quantitative target draft, references |
| Person 4 (name pending) | 5% | Environment documentation, reproducibility and requirements review |

Actual contributions must be evidenced by completed files, experiments, commits, PRs, and reviews; percentages are not promises or predetermined grades.

## Utsav — immediate workstream

- U1: Create project documentation, common interfaces, and repository conventions.
- U2: Implement CIFAR-10 download/preprocessing and deterministic data-loading logic.
- U3: Implement CIFAR-10-adapted ResNet-18 with configurable hyperparameters.
- U4: Implement baseline train/evaluate/checkpoint workflow.
- U5: Add tests for data, forward pass, a training step, metrics and checkpoint.
- U6: Run a baseline only after environment validation; capture real results.
- U7: Produce architectural rationale and integrate the consolidated submission.

## Aniket — reserved workstream (not started)

- A1: Validate distributed environment and process-launch script.
- A2: Build DDP training and DistributedSampler integration against agreed interfaces.
- A3: Add communication and compute profiling.
- A4: Benchmark worker configurations and check correctness.
- A5: Implement speedup/efficiency/accuracy-gap calculation and plots.
- A6: Analyze bottlenecks and deviations with observed evidence.

## Person 3 — reserved workstream (not started)

- P3.1: CIFAR-10 and workload characteristics.
- P3.2: Tradeoff table: data/model/pipeline parallelism and sync/async communication.
- P3.3: Proposed quantitative targets with assumptions and citations.
- P3.4: Bibliography for design choices.

Deliverable: proposed changes to `docs/problem_formulation.md`. **Fallback:** Utsav.

## Person 4 — reserved workstream (not started)

- P4.1: Complete installation and execution guide after platform selection.
- P4.2: Check reproducibility on an independent environment if feasible.
- P4.3: Audit assignment requirements vs delivered evidence.
- P4.4: Capture documentation defects or missing references.

Deliverable: proposed changes to `docs/reproducibility.md` and `docs/submission_checklist.md`. **Fallback:** Aniket.

## Parallelism and handoff

1. Utsav commits the interface contract and baseline reference implementation.
2. Aniket can develop DDP scaffolding independently against that contract, using dummy batches initially.
3. Integrate through small PRs with tests and review; do not edit the same file without coordination.
4. Person 3 and Person 4 work in separate documentation files, without blocking technical milestones.
5. Utsav assembles final report; Aniket validates distributed claims and results.

## Suggested milestones (relative, not calendar commitments)

- M0: Docs and integration contract prepared.
- M1: Baseline code, tests and environment reproducible.
- M2: Baseline run and performance logging verified.
- M3: DDP integration validated and at least two configurations tested.
- M4: Profiling, plots and deviations completed.
- M5: Taxila single-file artifact assembled and checked.

A milestone is complete only when its evidence exists; leave others open.
