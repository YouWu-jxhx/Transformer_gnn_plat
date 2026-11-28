"""Task-agnostic PyTorch optimization, inference, and epoch checkpoints."""

import logging
import random
from collections.abc import Callable, Iterable
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import Tensor, nn

from .contracts import Batch, Target, Task

logger = logging.getLogger(__name__)
BatchSource = Callable[[int], Iterable[Batch]]
CHECKPOINT_FORMAT = 3


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)


def _rng_state():
    algorithm, keys, position, has_gaussian, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gaussian, gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def _restore_rng(state):
    random.setstate(state["python"])
    algorithm, keys, position, has_gaussian, gaussian = state["numpy"]
    np.random.set_state(
        (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gaussian, gaussian)
    )
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def batch_to_device(value, device):
    if isinstance(value, dict):
        return {key: batch_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(batch_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [batch_to_device(item, device) for item in value]
    return value.to(device) if hasattr(value, "to") else value


def _atomic_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class TrainingEngine:
    def __init__(
        self,
        model: nn.Module,
        task: Task,
        optimizer: torch.optim.Optimizer,
        *,
        device: str = "cpu",
        amp: bool = False,
        max_norm: float | None = None,
        scheduler=None,
    ):
        self.device = torch.device(device)
        if amp and self.device.type != "cuda":
            raise ValueError("the standard mixed precision path requires CUDA")
        if max_norm is not None and max_norm <= 0:
            raise ValueError("gradient clip norm must be positive")
        self.model = model.to(self.device)
        self.task = task
        self.optimizer = optimizer
        parameters = {id(parameter) for parameter in self.model.parameters()}
        if any(
            id(parameter) not in parameters
            for group in optimizer.param_groups
            for parameter in group["params"]
        ):
            raise ValueError(
                "move the model to its device before constructing the optimizer"
            )
        self.scheduler = scheduler
        self.max_norm = max_norm
        self.amp = amp
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=amp)
        self.epoch = 0
        self.global_step = 0
        self.best = float("inf")
        self.best_epoch = 0
        self.best_model = None
        self.stale = 0
        self.history = []
        self.evaluation_terms = {}

    def _auxiliary_terms(self, outputs, context):
        terms = getattr(self.task, "auxiliary_terms", None)
        return terms(outputs, batch_to_device(context, self.device)) if terms else {}

    def _with_auxiliary(self, primary, terms):
        loss = primary
        details = {"supervised": float(primary.detach())}
        weights = getattr(self.task, "auxiliary_weights", {})
        if (
            weights
            and not any(count for _, count in terms.values())
            and not self.task.has_supervision
        ):
            raise ValueError("physics-only batch has no comparable residual")
        for name, (total, count) in terms.items():
            if count:
                mean = total / count
                loss = loss + weights[name] * mean
                details[name] = {"mean_square": float(mean.detach()), "count": count}
            else:
                details[name] = {"mean_square": None, "count": 0}
        return loss, details

    def _train_epoch(self, batches: Iterable[Batch]) -> float:
        self.model.train()
        losses = []
        for batch in batches:
            inputs = batch_to_device(batch.model_input, self.device)
            targets = batch_to_device(batch.targets, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                outputs = self.model(inputs)
                if hasattr(self.task, "decode"):
                    outputs = self.task.decode(outputs, inputs)
                primary = self.task.loss(outputs, targets)
                loss, _ = self._with_auxiliary(
                    primary, self._auxiliary_terms(outputs, batch.context)
                )
            if loss.ndim or not torch.isfinite(loss):
                raise ValueError("task must produce a finite scalar loss")
            self.scaler.scale(loss).backward()
            if self.max_norm is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.global_step += 1
            losses.append(float(loss.detach()))
        if not losses:
            raise ValueError("training partition has no batches")
        return sum(losses) / len(losses)

    @torch.inference_mode()
    def predict(self, batches: Iterable[Batch]):
        self.model.eval()
        for batch in batches:
            inputs = batch_to_device(batch.model_input, self.device)
            outputs = self.model(inputs)
            if hasattr(self.task, "decode"):
                outputs = self.task.decode(outputs, inputs)
            yield {key: value.detach().cpu() for key, value in outputs.items()}, batch

    def evaluate(self, batches: Iterable[Batch]):
        predicted: dict[str, list[Tensor]] = {}
        values: dict[str, list[Tensor]] = {}
        masks: dict[str, list[Tensor]] = {}
        weights: dict[str, list[Tensor]] = {}
        totals = {}
        for outputs, batch in self.predict(batches):
            if batch.context is not None:
                for key, (value, count) in self._auxiliary_terms(
                    batch_to_device(outputs, self.device), batch.context
                ).items():
                    total, seen = totals.get(key, (0.0, 0))
                    totals[key] = total + float(value.detach()), seen + count
            for key, value in outputs.items():
                predicted.setdefault(key, []).append(value)
            for key, target in batch.targets.items():
                values.setdefault(key, []).append(target.values.cpu())
                masks.setdefault(key, []).append(target.mask.cpu())
                if target.weight is not None:
                    weights.setdefault(key, []).append(target.weight.cpu())
        if not predicted:
            raise ValueError("evaluation partition has no batches")
        outputs = {key: torch.cat(parts) for key, parts in predicted.items()}
        targets = {
            key: Target(
                torch.cat(parts),
                torch.cat(masks[key]),
                torch.cat(weights[key]) if key in weights else None,
            )
            for key, parts in values.items()
        }
        # Some customizable task losses are implemented on the accelerator.
        loss = self.task.loss(
            batch_to_device(outputs, self.device), batch_to_device(targets, self.device)
        )
        totals = {
            key: (loss.new_tensor(total), count)
            for key, (total, count) in totals.items()
        }
        loss, self.evaluation_terms = self._with_auxiliary(loss, totals)
        if hasattr(self.task, "channel_losses"):
            self.evaluation_terms.update(
                {
                    key: float(value) if value is not None else None
                    for key, value in self.task.channel_losses(outputs, targets).items()
                }
            )
        return float(loss.detach()), self.task.metrics(outputs, targets)

    def fit(
        self,
        train: BatchSource,
        validation: BatchSource,
        *,
        epochs: int,
        directory: Path,
        context: dict,
        patience: int | None = None,
    ):
        if epochs < self.epoch or (patience is not None and patience < 1):
            raise ValueError("invalid epoch bound or early stopping patience")
        for epoch in range(self.epoch + 1, epochs + 1):
            if patience is not None and self.stale >= patience:
                break
            train_loss = self._train_epoch(train(epoch))
            val_loss, _ = self.evaluate(validation(epoch))
            if not np.isfinite(val_loss):
                raise ValueError("validation loss is not finite")
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            elif self.scheduler is not None:
                self.scheduler.step()
            improved = val_loss < self.best
            self.best = val_loss if improved else self.best
            self.stale = 0 if improved else self.stale + 1
            self.epoch = epoch
            if improved:
                self.best_epoch = epoch
                self.best_model = deepcopy(
                    {
                        k: v.detach().cpu() if isinstance(v, Tensor) else v
                        for k, v in self.model.state_dict().items()
                    }
                )
            self.history.append(
                {
                    "epoch": epoch,
                    "step": self.global_step,
                    "train_loss": train_loss,
                    "validation_loss": val_loss,
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                }
            )
            logger.info(
                "epoch %d  train %.7g  validation %.7g", epoch, train_loss, val_loss
            )
            self.save(directory / "last.pt", context)
        if self.best_model is not None:
            # The authoritative last checkpoint also contains the best weights.
            self._save_best(directory, context)
        return list(self.history)

    def _save_best(self, directory: Path, context: dict):
        _atomic_checkpoint(
            directory / "best.pt",
            {
                "format": CHECKPOINT_FORMAT,
                "model": self.best_model,
                "context": context,
                "epoch": self.best_epoch,
            },
        )

    def use_best(self):
        if self.best_model is None:
            raise ValueError("no best model is available")
        self.model.load_state_dict(self.best_model)

    def save(self, path: Path, context: dict) -> None:
        payload = {
            "format": CHECKPOINT_FORMAT,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "best_model": self.best_model,
            "best_epoch": self.best_epoch,
            "scheduler": self.scheduler.state_dict()
            if self.scheduler is not None
            else None,
            "scaler": self.scaler.state_dict(),
            "rng": _rng_state(),
            "context": context,
            "epoch": self.epoch,
            "step": self.global_step,
            "best": self.best,
            "stale": self.stale,
            "history": self.history,
        }
        _atomic_checkpoint(path, payload)

    def load(
        self, path: Path, *, context: dict | None = None, weights_only: bool = False
    ):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["format"] != CHECKPOINT_FORMAT or (
            context is not None and checkpoint["context"] != context
        ):
            raise ValueError("checkpoint format or experiment configuration differs")
        self.model.load_state_dict(checkpoint["model"])
        if weights_only:
            return checkpoint["context"]
        if "optimizer" not in checkpoint:
            raise ValueError("full training state requires the last checkpoint")
        if (checkpoint["scheduler"] is None) != (self.scheduler is None):
            raise ValueError("scheduler configuration differs")
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        self.epoch, self.global_step = checkpoint["epoch"], checkpoint["step"]
        self.best, self.stale, self.history = (
            checkpoint["best"],
            checkpoint["stale"],
            checkpoint["history"],
        )
        self.best_epoch, self.best_model = (
            checkpoint["best_epoch"],
            checkpoint["best_model"],
        )
        _restore_rng(checkpoint["rng"])
        return checkpoint["context"]
