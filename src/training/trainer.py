"""Vòng lặp huấn luyện/đánh giá: AdamW, CosineAnnealingLR + Warmup, Early Stopping, lưu best.pth và log."""

import contextlib
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR
from tqdm import tqdm

from src.evaluation.metrics import compute_classification_metrics
from src.training.losses import build_criterion
from src.utils.constants import CLASS_NAMES


def build_optimizer(
    model: nn.Module,
    optimizer_name: str = "adamw",
    lr: float = 1.0e-4,
    weight_decay: float = 1.0e-2,
) -> Optimizer:
    """Khởi tạo Optimizer (AdamW mặc định hoặc Adam)."""
    name = optimizer_name.strip().lower()
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adamw":
        return AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    if name == "adam":
        return Adam(params, lr=float(lr), weight_decay=float(weight_decay))
    raise ValueError(f"Optimizer '{optimizer_name}' không được hỗ trợ (dùng 'adamw' hoặc 'adam').")


def build_scheduler(
    optimizer: Optimizer,
    epochs: int,
    scheduler_name: str = "cosine",
    warmup_epochs: int = 2,
    min_lr: float = 1.0e-6,
) -> Optional[LRScheduler]:
    """Khởi tạo CosineAnnealingLR kết hợp Linear Warmup."""
    name = scheduler_name.strip().lower()
    if name in ("none", "constant", ""):
        return None
    if name != "cosine":
        raise ValueError(f"Scheduler '{scheduler_name}' không được hỗ trợ (dùng 'cosine' hoặc 'none').")

    total_epochs = max(1, int(epochs))
    eff_warmup = min(max(0, int(warmup_epochs)), max(0, total_epochs - 1))

    if eff_warmup > 0 and total_epochs > 1:
        warmup_sched = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=eff_warmup,
        )
        cosine_sched = CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_epochs - eff_warmup),
            eta_min=float(min_lr),
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[eff_warmup],
        )

    return CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=float(min_lr))


class Trainer:
    """Điều phối huấn luyện mô hình phân loại CRC, Early Stopping và lưu best.pth theo val_macro_f1."""

    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        device: Union[str, torch.device] = "cpu",
        criterion: Optional[nn.Module] = None,
        class_weights: Optional[Any] = None,
        output_dir: Optional[Union[str, Path]] = None,
        show_progress: bool = True,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.show_progress = bool(show_progress)

        train_cfg = config.get("training", {})
        paths_cfg = config.get("paths", {})
        model_cfg = config.get("model", {})

        self.epochs: int = int(train_cfg.get("epochs", 25))
        self.patience: int = int(train_cfg.get("patience", train_cfg.get("early_stopping_patience", 15)))
        self.max_grad_norm: Optional[float] = (
            float(train_cfg["max_grad_norm"]) if train_cfg.get("max_grad_norm") is not None else None
        )

        amp_requested = bool(train_cfg.get("amp", True))
        self.use_amp: bool = amp_requested and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        if criterion is not None:
            self.criterion = criterion.to(self.device)
        else:
            self.criterion = build_criterion(
                loss_name=str(train_cfg.get("loss", "cross_entropy")),
                class_weights=class_weights,
                label_smoothing=float(train_cfg.get("label_smoothing", 0.0)),
                device=self.device,
            ).to(self.device)

        self.optimizer = build_optimizer(
            self.model,
            optimizer_name=str(train_cfg.get("optimizer", "adamw")),
            lr=float(train_cfg.get("lr", 1.0e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 1.0e-2)),
        )
        self.scheduler = build_scheduler(
            self.optimizer,
            epochs=self.epochs,
            scheduler_name=str(train_cfg.get("scheduler", "cosine")),
            warmup_epochs=int(train_cfg.get("warmup_epochs", 2)),
            min_lr=float(train_cfg.get("min_lr", 1.0e-6)),
        )

        self.experiment_name: str = str(
            config.get("experiment_name") or model_cfg.get("name", "crc_model")
        )
        if output_dir is not None:
            base_out = Path(output_dir)
            self.checkpoint_dir = base_out / "checkpoints" / self.experiment_name
            self.logs_dir = base_out / "logs"
            self.metrics_dir = base_out / "metrics"
        else:
            self.checkpoint_dir = Path(paths_cfg.get("checkpoints_dir", "checkpoints")) / self.experiment_name
            self.logs_dir = Path(paths_cfg.get("logs_dir", "results/logs"))
            self.metrics_dir = Path(paths_cfg.get("metrics_dir", "results/metrics"))

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        self.best_checkpoint_path: Path = self.checkpoint_dir / "best.pth"
        self.history_csv_path: Path = self.logs_dir / f"{self.experiment_name}_history.csv"
        self.history_json_path: Path = self.logs_dir / f"{self.experiment_name}_history.json"
        self.metrics_json_path: Path = self.metrics_dir / f"{self.experiment_name}_metrics.json"

    def _autocast_ctx(self) -> Any:
        if self.use_amp:
            return torch.amp.autocast("cuda")
        return contextlib.nullcontext()

    def train_one_epoch(self, dataloader: Any, epoch: int) -> Dict[str, float]:
        """Chạy 1 epoch huấn luyện và trả về train loss, accuracy, macro_f1."""
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        iterator = tqdm(
            dataloader,
            desc=f"Epoch {epoch}/{self.epochs} [Train]",
            leave=False,
            disable=not self.show_progress,
        )
        for images, targets in iterator:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast_ctx():
                logits = self.model(images)
                loss = self.criterion(logits, targets)

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if self.max_grad_norm is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = torch.argmax(logits.detach(), dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.detach().cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_pred = np.concatenate(all_preds)
        metrics = compute_classification_metrics(y_true, y_pred, class_names=CLASS_NAMES)
        return {
            "loss": total_loss / max(1, total_samples),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
        }

    @torch.no_grad()
    def validate(self, dataloader: Any, epoch: Optional[int] = None) -> Dict[str, Any]:
        """Đánh giá mô hình trên tập Validation và trả về loss + bộ chỉ số phân loại."""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_probs: List[np.ndarray] = []
        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        desc = f"Epoch {epoch}/{self.epochs} [Val]" if epoch is not None else "Validate"
        iterator = tqdm(dataloader, desc=desc, leave=False, disable=not self.show_progress)
        for images, targets in iterator:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with self._autocast_ctx():
                logits = self.model(images)
                loss = self.criterion(logits, targets)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_pred = np.concatenate(all_preds)
        y_prob = np.concatenate(all_probs)
        metrics = compute_classification_metrics(y_true, y_pred, y_prob=y_prob, class_names=CLASS_NAMES)
        metrics["loss"] = total_loss / max(1, total_samples)
        return metrics

    def _save_checkpoint(self, epoch: int, val_macro_f1: float, val_metrics: Dict[str, Any]) -> None:
        """Lưu trọng số tốt nhất vào best.pth."""
        payload = {
            "epoch": epoch,
            "model_name": self.config.get("model", {}).get("name"),
            "experiment_name": self.experiment_name,
            "val_macro_f1": float(val_macro_f1),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "class_names": list(CLASS_NAMES),
            "config": self.config,
        }
        torch.save(payload, self.best_checkpoint_path)

    def _flush_logs(
        self,
        history: List[Dict[str, Any]],
        best_epoch: int,
        best_val_macro_f1: float,
        best_metrics: Dict[str, Any],
        stopped_early: bool,
    ) -> None:
        """Ghi lịch sử huấn luyện ra CSV/JSON và chỉ số tốt nhất ra results/metrics/."""
        if history:
            fieldnames = list(history[0].keys())
            with self.history_csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(history)
        self.history_json_path.write_text(
            json.dumps(history, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        summary_payload = {
            "experiment_name": self.experiment_name,
            "model_name": self.config.get("model", {}).get("name"),
            "best_epoch": best_epoch,
            "best_val_macro_f1": float(best_val_macro_f1),
            "best_checkpoint": str(self.best_checkpoint_path),
            "stopped_early": stopped_early,
            "best_metrics": best_metrics,
        }
        self.metrics_json_path.write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def fit(self, train_loader: Any, val_loader: Any) -> Dict[str, Any]:
        """Thực thi vòng lặp Train/Val với Early Stopping và lưu checkpoint tốt nhất."""
        history: List[Dict[str, Any]] = []
        best_val_macro_f1 = -1.0
        best_epoch = 0
        best_metrics: Dict[str, Any] = {}
        epochs_no_improve = 0
        stopped_early = False

        for epoch in range(1, self.epochs + 1):
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            train_stats = self.train_one_epoch(train_loader, epoch=epoch)

            if self.scheduler is not None:
                self.scheduler.step()

            val_stats = self.validate(val_loader, epoch=epoch)
            val_macro_f1 = float(val_stats["macro_f1"])

            record: Dict[str, Any] = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": float(train_stats["loss"]),
                "train_accuracy": float(train_stats["accuracy"]),
                "train_macro_f1": float(train_stats["macro_f1"]),
                "val_loss": float(val_stats["loss"]),
                "val_accuracy": float(val_stats["accuracy"]),
                "val_macro_f1": val_macro_f1,
                "val_balanced_accuracy": float(val_stats["balanced_accuracy"]),
            }
            history.append(record)

            improved = val_macro_f1 > best_val_macro_f1
            if improved:
                best_val_macro_f1 = val_macro_f1
                best_epoch = epoch
                best_metrics = val_stats
                epochs_no_improve = 0
                self._save_checkpoint(epoch, val_macro_f1, val_stats)
            else:
                epochs_no_improve += 1

            self._flush_logs(
                history=history,
                best_epoch=best_epoch,
                best_val_macro_f1=best_val_macro_f1,
                best_metrics=best_metrics,
                stopped_early=stopped_early,
            )

            print(
                f"[Epoch {epoch:02d}/{self.epochs:02d}] "
                f"lr={current_lr:.2e} | "
                f"train_loss={train_stats['loss']:.4f} train_f1={train_stats['macro_f1']:.4f} | "
                f"val_loss={val_stats['loss']:.4f} val_acc={val_stats['accuracy']:.4f} "
                f"val_f1={val_macro_f1:.4f}{' *best*' if improved else ''}"
            )

            if self.patience > 0 and epochs_no_improve >= self.patience:
                stopped_early = True
                self._flush_logs(
                    history=history,
                    best_epoch=best_epoch,
                    best_val_macro_f1=best_val_macro_f1,
                    best_metrics=best_metrics,
                    stopped_early=True,
                )
                print(
                    f"[EarlyStopping] Dừng sớm tại epoch {epoch} "
                    f"(không cải thiện val_macro_f1 sau {self.patience} epoch)."
                )
                break

        return {
            "experiment_name": self.experiment_name,
            "best_epoch": best_epoch,
            "best_val_macro_f1": float(best_val_macro_f1),
            "best_checkpoint": str(self.best_checkpoint_path),
            "history_csv": str(self.history_csv_path),
            "metrics_json": str(self.metrics_json_path),
            "stopped_early": stopped_early,
            "history": history,
            "best_metrics": best_metrics,
        }
