"""Benchmark DataLoader configurations on Apple MPS."""

import gc
import json
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter, sleep

import torch

from src.config import load_config
from src.dataset import (
    create_train_loader,
    get_train_validation_datasets,
)
from src.metrics import move_batch_to_device
from src.model import build_model
from src.train_baseline import build_criterion, build_optimizer
from src.utils import (
    get_git_info,
    get_system_info,
    set_seed,
    synchronize_device,
)

WARMUP_BATCHES = 10
MEASURED_BATCHES = 50
COOLDOWN_SECONDS = 15

WORKER_ORDERS = (
    (0, 2, 4),
    (2, 4, 0),
    (4, 0, 2),
)

OUTPUT_PATH = Path("results/diagnostics/dataloader_benchmark.json")


class DataLoaderTrial:
    """Execute one controlled DataLoader training trial."""

    def __init__(self, config, dataset, workers):
        """Initialize independent trial resources."""
        config["data"]["num_workers"] = workers

        set_seed(
            config["project"]["seed"],
            deterministic=config["training"]["deterministic"],
        )

        self.device = torch.device("mps")

        self.loader = create_train_loader(
            dataset,
            config,
            device=self.device,
        )

        self.model = build_model(config).to(self.device)
        self.model.train()

        self.optimizer = build_optimizer(self.model, config)
        self.criterion = build_criterion(config)
        self.workers = workers

    def train_batch(self, batch):
        """Execute one forward and backward training update."""
        images, labels = move_batch_to_device(
            *batch,
            self.device,
        )

        self.optimizer.zero_grad(set_to_none=True)

        outputs = self.model(images)
        loss = self.criterion(outputs, labels)

        loss.backward()
        self.optimizer.step()

        return images.size(0), loss.detach()

    def measure_batches(self, iterator):
        """Measure sustained training and data retrieval wait."""
        data_wait = 0.0
        samples = 0

        synchronize_device(self.device)
        start = perf_counter()

        for _ in range(MEASURED_BATCHES):
            wait_start = perf_counter()
            batch = next(iterator)
            data_wait += perf_counter() - wait_start

            count, loss = self.train_batch(batch)
            samples += count

        synchronize_device(self.device)
        elapsed = perf_counter() - start

        final_loss = loss.item()

        if not torch.isfinite(loss).item():
            raise ValueError("Nonfinite training loss.")

        return {
            "measured_batches": MEASURED_BATCHES,
            "measured_samples": samples,
            "measured_time_seconds": elapsed,
            "data_wait_seconds": data_wait,
            "data_wait_percent": 100 * data_wait / elapsed,
            "throughput_images_per_second": samples / elapsed,
            "final_batch_loss": final_loss,
        }

    def run(self):
        """Measure startup, warm-up and sustained training."""
        synchronize_device(self.device)
        trial_start = perf_counter()

        iterator = iter(self.loader)
        initialization = perf_counter() - trial_start

        first_batch = next(iterator)
        first_batch_latency = perf_counter() - trial_start

        warmup_start = perf_counter()

        self.train_batch(first_batch)

        for _ in range(WARMUP_BATCHES - 1):
            self.train_batch(next(iterator))

        synchronize_device(self.device)

        warmup_time = perf_counter() - warmup_start

        metrics = self.measure_batches(iterator)

        del iterator

        metrics.update(
            {
                "workers": self.workers,
                "iterator_initialization_seconds": initialization,
                "first_batch_latency_seconds": first_batch_latency,
                "warmup_batches": WARMUP_BATCHES,
                "warmup_time_seconds": warmup_time,
                "total_trial_seconds": (perf_counter() - trial_start),
            }
        )

        return metrics


def summarize_trials(trials):
    """Aggregate repeated measurements by worker count."""
    summaries = []

    for workers in (0, 2, 4):
        group = [trial for trial in trials if trial["workers"] == workers]

        throughput = [trial["throughput_images_per_second"] for trial in group]

        summaries.append(
            {
                "workers": workers,
                "repetitions": len(group),
                "mean_throughput": mean(throughput),
                "median_throughput": median(throughput),
                "throughput_std": stdev(throughput),
                "throughput_cv_percent": (100 * stdev(throughput) / mean(throughput)),
                "mean_first_batch_latency_seconds": mean(
                    trial["first_batch_latency_seconds"] for trial in group
                ),
                "mean_data_wait_percent": mean(
                    trial["data_wait_percent"] for trial in group
                ),
                "mean_total_trial_seconds": mean(
                    trial["total_trial_seconds"] for trial in group
                ),
            }
        )

    return summaries


def run_trials(config, dataset):
    """Execute trials in a rotated configuration order."""
    trials = []

    for repetition, order in enumerate(WORKER_ORDERS, start=1):
        for workers in order:
            print(
                f"\nRepetition {repetition}: " f"{workers} workers",
                flush=True,
            )

            trial = DataLoaderTrial(config, dataset, workers)
            metrics = trial.run()
            metrics["repetition"] = repetition

            trials.append(metrics)

            print(json.dumps(metrics, indent=2), flush=True)

            del trial
            gc.collect()
            torch.mps.empty_cache()

            if len(trials) < 9:
                print("Cooling down...", flush=True)
                sleep(COOLDOWN_SECONDS)

    return trials


def main():
    """Run and persist the controlled development benchmark."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable.")

    config = load_config()

    config["training"]["device"] = "mps"
    config["training"]["learning_rate"] = 0.01
    config["training"]["pilot"] = True
    config["data"]["download"] = False
    config["output"]["save_checkpoint"] = False

    git_info = get_git_info()

    dataset, _ = get_train_validation_datasets(config)

    print("Training images:", len(dataset))
    print("Warm-up batches:", WARMUP_BATCHES)
    print("Measured batches:", MEASURED_BATCHES)

    start = perf_counter()
    trials = run_trials(config, dataset)

    config["data"]["num_workers"] = 2

    results = {
        "purpose": "Controlled MPS DataLoader optimization",
        "formal_benchmark": False,
        "device": "mps",
        "worker_orders": WORKER_ORDERS,
        "warmup_batches": WARMUP_BATCHES,
        "measured_batches": MEASURED_BATCHES,
        "cooldown_seconds": COOLDOWN_SECONDS,
        "config": config,
        "system_info": get_system_info(),
        "git": git_info,
        "trials": trials,
        "summary": summarize_trials(trials),
        "total_runtime_seconds": perf_counter() - start,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print("\nBENCHMARK SUMMARY")
    print(json.dumps(results["summary"], indent=2))

    print("\nResults saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
