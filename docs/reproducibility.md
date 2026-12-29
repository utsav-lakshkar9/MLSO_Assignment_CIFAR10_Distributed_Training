# Environment and Reproducibility Checklist

**Status:** Template; environment and dependencies **not installed or verified** for this assignment.

## Environment record — fill after platform selection

| Field | Value |
|---|---|
| Execution provider / machine | TODO |
| Operating system | TODO |
| CPU / RAM | TODO |
| GPU count and model | TODO |
| GPU VRAM | TODO |
| GPU interconnect | TODO |
| Python | TODO |
| PyTorch / torchvision | TODO |
| CUDA / NCCL / Gloo | TODO |
| Dataset source/version/checksum | TODO |
| Git commit | TODO |
| Training precision | TODO |
| Number of ranks | TODO |
| DataLoader workers / threads | TODO |

## Installation plan

1. Create a fresh Python environment suitable for the selected machine.
2. Install compatible pinned `torch` and `torchvision`; CUDA package versions must match the runtime/platform.
3. Install any additional declared dependencies and record lockfile or resolved package versions.
4. Download/verify CIFAR-10 using `torchvision.datasets.CIFAR10` or another documented source.
5. Execute short CPU/GPU smoke tests before any full training job.
6. Verify that DDP communication backend works on actual available devices.
7. Archive exact commands, stdout/stderr, config, seed and device metadata.

**Do not copy these as executable run commands yet**: `src/train_baseline.py`, `src/train_distributed.py` and `requirements.txt` are currently planned, not committed implementations.

## Reproduction acceptance checklist

- [ ] Fresh environment install succeeds.
- [ ] Dataset download and shape/class tests pass.
- [ ] Baseline one-batch train and evaluation work.
- [ ] Same seed/config yields reasonably repeatable results (document unavoidable nondeterminism).
- [ ] Distributed launcher works without hangs.
- [ ] Metrics output is complete, parseable and tied to configuration and commit.
- [ ] Figures can be regenerated from raw measured results.
- [ ] Document differences between test hardware and final benchmark hardware.
- [ ] Another contributor can follow the instructions without undocumented steps.

## Known non-reproducibility risks

Unpinned dependencies, non-deterministic CUDA kernels, changing cloud hardware, interrupted notebook runtimes, distributed sampler differences, GPU asynchronous timing, and unrecorded augmentation seeds. Explicitly log all constraints and limitations.
