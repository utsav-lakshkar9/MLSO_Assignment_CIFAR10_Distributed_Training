"""Single-device baseline training for CIFAR-10."""

import argparse
import json
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.checkpoint import save_checkpoint
from src.config import (
    DEFAULT_CONFIG_PATH,
    load_config,
    should_evaluate_test,
    validate_config,
)
from src.dataset import (
    create_test_loader,
    create_train_loader,
    get_datasets,
    get_test_dataset,
    get_train_validation_datasets,
)
from src.evaluate import evaluate_model
from src.experiment_logger import ExperimentLogger
from src.metrics import EpochMetrics, move_batch_to_device
from src.model import build_model
from src.utils import (
    get_device,
    set_seed,
)


def build_optimizer(
    model: nn.Module,
    config: dict[str, Any],
) -> SGD:
    """Create the configured SGD optimizer."""
    settings = config["training"]

    if settings["optimizer"] != "sgd":
        raise ValueError("Unsupported optimizer.")

    return SGD(
        model.parameters(),
        lr=settings["learning_rate"],
        momentum=settings["momentum"],
        weight_decay=settings["weight_decay"],
    )


def build_scheduler(
    optimizer: SGD,
    config: dict[str, Any],
) -> CosineAnnealingLR:
    """Create the cosine annealing scheduler."""
    settings = config["training"]

    if settings["scheduler"] != "cosine_annealing":
        raise ValueError("Unsupported scheduler.")

    return CosineAnnealingLR(
        optimizer,
        T_max=settings["epochs"],
    )


def build_criterion(
    config: dict[str, Any],
) -> nn.Module:
    """Create the configured classification loss."""
    if config["training"]["loss_function"] != "cross_entropy":
        raise ValueError("Unsupported loss function.")

    return nn.CrossEntropyLoss()


# pylint: disable-next=too-many-arguments
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: SGD,
    criterion: nn.Module,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Train for one epoch and return measured metrics."""
    if max_batches is not None and max_batches <= 0:
        raise ValueError("Maximum batches must be positive.")

    model.train()

    accumulator = EpochMetrics(device)

    for images, labels in islice(loader, max_batches):
        images, labels = move_batch_to_device(images, labels, device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        accumulator.update(loss, outputs, labels)

    return accumulator.finalize()


# pylint: disable-next=too-many-instance-attributes
class BaselineTrainer:
    """Manage single-device training and evaluation."""

    def __init__(self, config: dict[str, Any]):
        """Initialize training and evaluation resources."""
        self.device = get_device(config["training"]["device"])

        print("Training device:", self.device)

        self.evaluation_split = "test"

        if config["training"].get("pilot", False) or config["training"].get(
            "formal_benchmark", False
        ):
            train_dataset, test_dataset = get_train_validation_datasets(config)
            self.evaluation_split = "validation"
        else:
            train_dataset, test_dataset = get_datasets(config)

        self.train_loader = create_train_loader(
            train_dataset,
            config,
            device=self.device,
        )

        self.test_loader = create_test_loader(
            test_dataset,
            config,
            device=self.device,
        )

        self.model = build_model(config).to(self.device)

        self.optimizer = build_optimizer(self.model, config)

        self.scheduler = build_scheduler(self.optimizer, config)

        self.criterion = build_criterion(config)

    def train_epoch(
        self,
        max_batches: int | None = None,
    ) -> dict[str, Any]:
        """Execute one training epoch."""
        return train_one_epoch(
            self.model,
            self.train_loader,
            self.optimizer,
            self.criterion,
            self.device,
            max_batches=max_batches,
        )

    def evaluate_epoch(
        self,
        max_batches: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate the current model."""
        return evaluate_model(
            self.model,
            self.test_loader,
            self.criterion,
            self.device,
            max_batches=max_batches,
            split=self.evaluation_split,
        )

    def run_epoch(
        self,
        epoch: int,
        *,
        smoke_test: bool = False,
        max_batches: int | None = None,
    ) -> dict[str, Any]:
        """Execute one training and evaluation epoch."""
        metrics = self.train_epoch(max_batches)

        metrics.update(self.evaluate_epoch(max_batches))

        metrics["epoch"] = epoch
        metrics["learning_rate"] = self.optimizer.param_groups[0]["lr"]
        metrics["device"] = str(self.device)
        metrics["smoke_test"] = smoke_test

        self.scheduler.step()

        return metrics


def add_cumulative_times(
    metrics: dict[str, Any],
    history: list[dict[str, Any]],
) -> None:
    """Record cumulative training and evaluation times."""
    previous = history[-1] if history else {}

    metrics["cumulative_training_time_seconds"] = (
        previous.get("cumulative_training_time_seconds", 0.0)
        + metrics["epoch_time_seconds"]
    )

    metrics["cumulative_evaluation_time_seconds"] = (
        previous.get("cumulative_evaluation_time_seconds", 0.0)
        + metrics["evaluation_time_seconds"]
    )

    metrics["cumulative_epoch_time_seconds"] = (
        metrics["cumulative_training_time_seconds"]
        + metrics["cumulative_evaluation_time_seconds"]
    )


def persist_epoch(
    trainer: BaselineTrainer,
    logger: ExperimentLogger,
    config: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    """Persist epoch metrics and optional checkpoint."""
    logger.log_epoch(metrics)

    if config["output"]["save_checkpoint"]:
        checkpoint_path = (
            Path(config["output"]["checkpoint_dir"])
            / "baseline"
            / logger.run_id
            / "latest.pt"
        )

        save_checkpoint(
            checkpoint_path,
            model=trainer.model,
            optimizer=trainer.optimizer,
            scheduler=trainer.scheduler,
            metrics=metrics,
        )


def evaluate_final_test(
    trainer: BaselineTrainer,
    config: dict[str, Any],
    history: list[dict[str, Any]],
    *,
    loader=None,
) -> dict[str, Any]:
    """Evaluate the trained model on the official test set."""
    if loader is None:
        loader = create_test_loader(
            get_test_dataset(config),
            config,
            device=trainer.device,
        )

    metrics = evaluate_model(
        trainer.model,
        loader,
        trainer.criterion,
        trainer.device,
        split="test",
    )

    if metrics["test_samples"] != len(loader.dataset):
        raise ValueError("Final test evaluation must be complete.")

    metrics.update(
        {
            "epoch": history[-1]["epoch"],
            "device": str(trainer.device),
            "evaluation_split": "test",
            "evaluation_is_partial": False,
            "cumulative_training_time_seconds": history[-1][
                "cumulative_training_time_seconds"
            ],
            "cumulative_epoch_time_seconds": history[-1][
                "cumulative_epoch_time_seconds"
            ],
            "num_workers": loader.num_workers,
        }
    )

    return metrics


def execute_training(
    config: dict[str, Any],
    logger: ExperimentLogger,
    *,
    smoke_test: bool = False,
) -> list[dict[str, Any]]:
    """Execute training and persist completed epochs."""
    settings = config["training"]

    set_seed(
        config["project"]["seed"],
        deterministic=settings["deterministic"],
    )

    trainer = BaselineTrainer(config)

    epochs = config["smoke_test"]["epochs"] if smoke_test else settings["epochs"]

    max_batches = config["smoke_test"]["max_batches"] if smoke_test else None

    history = []

    official_test_loader = None

    for epoch in range(1, epochs + 1):
        metrics = trainer.run_epoch(
            epoch,
            smoke_test=smoke_test,
            max_batches=max_batches,
        )

        metrics["evaluation_split"] = trainer.evaluation_split

        metrics["train_num_workers"] = trainer.train_loader.num_workers
        metrics["evaluation_num_workers"] = trainer.test_loader.num_workers

        metrics["evaluation_is_partial"] = metrics[
            f"{trainer.evaluation_split}_samples"
        ] < len(trainer.test_loader.dataset)

        add_cumulative_times(metrics, history)

        persist_epoch(
            trainer,
            logger,
            config,
            metrics,
        )

        history.append(metrics)

        print(json.dumps(metrics, indent=2))

        if should_evaluate_test(
            config,
            metrics["epoch"],
            smoke_test=smoke_test,
        ):
            if official_test_loader is None:
                official_test_loader = create_test_loader(
                    get_test_dataset(config),
                    config,
                    device=trainer.device,
                )

            test_metrics = evaluate_final_test(
                trainer,
                config,
                history,
                loader=official_test_loader,
            )

            logger.log_test_evaluation(test_metrics)

            if metrics["epoch"] == settings["epochs"]:
                logger.log_final_test(test_metrics)

            print("Scheduled official test evaluation:")
            print(json.dumps(test_metrics, indent=2))

    return history


def run_training(
    config: dict[str, Any],
    *,
    smoke_test: bool = False,
) -> list[dict[str, Any]]:
    """Execute and persist a single-device experiment."""
    validate_config(config)

    if config["distributed"]["world_size"] != 1:
        raise ValueError("Baseline training requires world size 1.")

    start_time = perf_counter()

    logger = ExperimentLogger(
        config,
        experiment_type="baseline",
        smoke_test=smoke_test,
    )

    print("Run ID:", logger.run_id)
    print("Results directory:", logger.run_dir)

    try:
        history = execute_training(
            config,
            logger,
            smoke_test=smoke_test,
        )

    except BaseException as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"

        try:
            logger.finalize(
                elapsed_time_seconds=perf_counter() - start_time,
                status=status,
            )

        except (OSError, ValueError, TypeError, RuntimeError) as finalization_error:
            error.add_note(f"Experiment finalization failed: {finalization_error}")

        raise

    logger.finalize(
        elapsed_time_seconds=perf_counter() - start_time,
        status="completed",
    )

    return history


def main() -> None:
    """Parse command-line arguments and run training."""
    parser = argparse.ArgumentParser(description="CIFAR-10 baseline training")

    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Train and evaluate using the validation split.",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    if args.device is not None:
        config["training"]["device"] = args.device

    if args.pilot:
        config["training"]["pilot"] = True

    run_training(
        config,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
