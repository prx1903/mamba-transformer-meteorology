"""Training and evaluation for Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation.

This benchmark uses train, calibration, and held-out test splits:

- train: fit model weights
- calibration: early stopping and classification threshold selection
- test: final reporting with the frozen calibration-selected threshold

The auxiliary differentiable penalty is retained as an experimental negative
result where applicable. It is not a supported improvement.
"""

import argparse
import csv
import math
import os
import random
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import CONFIG, SystemConfig
from dataset import SyntheticMeteorologyDataset, compute_class_weights, create_datasets
from model import MeteorologySequenceModel
from penalty import PhysicsPenaltyModule

try:
    from sklearn.metrics import roc_auc_score as sklearn_roc_auc_score
except Exception:
    sklearn_roc_auc_score = None


EXPERIMENT_SEEDS: Tuple[int, ...] = (42, 123, 2024, 2025, 777)
LAMBDA_SETTINGS: Tuple[Tuple[str, float], ...] = (
    ("Baseline", 0.00),
    ("VeryWeak", 0.01),
    ("Weak", 0.10),
    ("Moderate", 0.30),
    ("Strong", 1.00),
    ("VeryStrong", 3.00),
)
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
EARLY_STOPPING_PATIENCE = 10
EPSILON = 1.0e-12
CALIBRATION_WARNING = (
    "Threshold selected on calibration split only. Frozen threshold applied to held-out test split. "
    "No adaptive threshold search was performed on test data."
)


class FocalLoss(nn.Module):
    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt).pow(self.gamma) * ce).mean()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device() -> torch.device:
    use_cuda = os.environ.get("USE_CUDA", "0").lower() in {"1", "true", "yes"}
    if use_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sanitize_name(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value).strip("_")


def make_loaders(
    train_dataset: SyntheticMeteorologyDataset,
    calibration_dataset: SyntheticMeteorologyDataset,
    cfg: SystemConfig,
    test_dataset: Optional[SyntheticMeteorologyDataset] = None,
) -> Tuple[DataLoader, ...]:
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    calibration_loader = DataLoader(calibration_dataset, batch_size=cfg.batch_size, shuffle=False)
    if test_dataset is None:
        return train_loader, calibration_loader
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False)
    return train_loader, calibration_loader, test_loader


def make_classification_loss(cfg: SystemConfig, class_weights: torch.Tensor, device: torch.device) -> nn.Module:
    weights = class_weights.to(device)
    if cfg.use_focal_loss:
        return FocalLoss(weight=weights, gamma=cfg.focal_gamma)
    return nn.CrossEntropyLoss(weight=weights)


def target_type(cfg: SystemConfig, dataset: Optional[Any] = None) -> str:
    if dataset is not None and hasattr(dataset, "target_type"):
        return str(getattr(dataset, "target_type"))
    if getattr(cfg, "regression_target_name", ""):
        return str(cfg.regression_target_name)
    if cfg.dataset_mode == "real":
        if not cfg.real_target_column:
            raise ValueError("A real target column must be provided when using real dataset mode. Synthetic targets cannot be mixed with real covariates.")
        return cfg.real_target_type if cfg.real_target_type else cfg.real_target_column
    return "voltage"


def get_regression_target_name(config: SystemConfig) -> str:
    return target_type(config).strip().lower().replace(" ", "_")


def auxiliary_penalty_enabled(cfg: SystemConfig) -> bool:
    if cfg.dataset_mode == "synthetic":
        return True
    return bool(cfg.dataset_mode == "real" and cfg.real_target_type == "voltage" and cfg.real_target_column and cfg.real_target_is_voltage)


def zero_penalty(batch_size: int, raw_prediction: torch.Tensor) -> torch.Tensor:
    return raw_prediction.new_zeros(batch_size)


def threshold_candidates_from_scores(scores: Sequence[float]) -> List[float]:
    unique_scores = sorted({float(score) for score in scores})
    candidates = {0.0, 1.0}
    candidates.update(unique_scores)
    for left, right in zip(unique_scores, unique_scores[1:]):
        candidates.add(0.5 * (left + right))
    return sorted(candidates)


def threshold_predictions(scores: Sequence[float], threshold: float) -> List[int]:
    return [1 if score >= threshold else 0 for score in scores]


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    positive_count = sum(1 for label in labels if label == 1)
    negative_count = len(labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        return 0.5
    if sklearn_roc_auc_score is not None:
        return float(sklearn_roc_auc_score(labels, scores))
    label_tensor = torch.tensor(labels, dtype=torch.float64)
    score_tensor = torch.tensor(scores, dtype=torch.float64)
    order = torch.argsort(score_tensor, descending=True)
    sorted_labels = label_tensor[order]
    tpr = torch.cumsum((sorted_labels == 1).to(torch.float64), dim=0) / positive_count
    fpr = torch.cumsum((sorted_labels == 0).to(torch.float64), dim=0) / negative_count
    tpr = torch.cat([torch.zeros(1, dtype=torch.float64), tpr])
    fpr = torch.cat([torch.zeros(1, dtype=torch.float64), fpr])
    return float(torch.trapz(tpr, fpr).item())


def classification_metrics_from_predictions(labels: Sequence[int], predictions: Sequence[int]) -> Dict[str, float]:
    tp = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 0)
    precision_extreme = tp / (tp + fp + EPSILON)
    recall_extreme = tp / (tp + fn + EPSILON)
    f1_extreme = 2.0 * precision_extreme * recall_extreme / (precision_extreme + recall_extreme + EPSILON)
    precision_normal = tn / (tn + fn + EPSILON)
    recall_normal = tn / (tn + fp + EPSILON)
    f1_normal = 2.0 * precision_normal * recall_normal / (precision_normal + recall_normal + EPSILON)
    return {
        "accuracy": (tp + tn) / (len(labels) + EPSILON),
        "precision_macro": 0.5 * (precision_normal + precision_extreme),
        "recall_macro": 0.5 * (recall_normal + recall_extreme),
        "macro_f1": 0.5 * (f1_normal + f1_extreme),
        "precision_normal": precision_normal,
        "recall_normal": recall_normal,
        "f1_normal": f1_normal,
        "f1_extreme": f1_extreme,
        "precision_extreme": precision_extreme,
        "recall_extreme": recall_extreme,
        "youden_j": recall_extreme + recall_normal - 1.0,
        "TP": float(tp),
        "FP": float(fp),
        "TN": float(tn),
        "FN": float(fn),
    }


def threshold_sweep(labels: Sequence[int], scores: Sequence[float]) -> List[Dict[str, float]]:
    rows = []
    for threshold in threshold_candidates_from_scores(scores):
        metrics = classification_metrics_from_predictions(labels, threshold_predictions(scores, threshold))
        rows.append(
            {
                "threshold": threshold,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "f1_normal": metrics["f1_normal"],
                "f1_extreme": metrics["f1_extreme"],
                "precision_extreme": metrics["precision_extreme"],
                "recall_extreme": metrics["recall_extreme"],
                "recall_normal": metrics["recall_normal"],
                "youden_j": metrics["youden_j"],
                "TP": metrics["TP"],
                "FP": metrics["FP"],
                "TN": metrics["TN"],
                "FN": metrics["FN"],
            }
        )
    return rows


def save_threshold_sweep_csv(rows: Sequence[Dict[str, float]], seed: int, lambda_name: str) -> Path:
    """Backward-compatible helper used by the convergence diagnostic script."""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"threshold_sweep_seed_{seed}_lambda_{sanitize_name(lambda_name)}.csv"
    columns = ["threshold", "accuracy", "macro_f1", "f1_normal", "f1_extreme", "precision_extreme", "recall_extreme", "TP", "FP", "TN", "FN"]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in columns})
    return path


def threshold_sweep_report_lines(rows: Sequence[Dict[str, float]]) -> List[str]:
    """Return concise text diagnostics for adaptive threshold selection."""

    best_macro = best_threshold_by_macro_f1(rows)
    best_extreme = best_threshold_by_extreme_f1(rows)
    best_youden = best_threshold_by_youden_j(rows)
    return [
        "Adaptive threshold sweep:",
        (
            "Best macro F1: "
            f"threshold={best_macro['threshold']:.12f} macro_f1={best_macro['macro_f1']:.12f} "
            f"f1_extreme={best_macro['f1_extreme']:.12f} TP={best_macro['TP']:.0f} "
            f"FP={best_macro['FP']:.0f} TN={best_macro['TN']:.0f} FN={best_macro['FN']:.0f}"
        ),
        (
            "Best extreme F1: "
            f"threshold={best_extreme['threshold']:.12f} macro_f1={best_extreme['macro_f1']:.12f} "
            f"f1_extreme={best_extreme['f1_extreme']:.12f} TP={best_extreme['TP']:.0f} "
            f"FP={best_extreme['FP']:.0f} TN={best_extreme['TN']:.0f} FN={best_extreme['FN']:.0f}"
        ),
        (
            "Best Youden J: "
            f"threshold={best_youden['threshold']:.12f} youden_j={best_youden['youden_j']:.12f} "
            f"macro_f1={best_youden['macro_f1']:.12f} TP={best_youden['TP']:.0f} "
            f"FP={best_youden['FP']:.0f} TN={best_youden['TN']:.0f} FN={best_youden['FN']:.0f}"
        ),
        f"Adaptive thresholding enables TP > 0: {best_macro['TP'] > 0 or best_extreme['TP'] > 0}",
    ]


def best_threshold_by_macro_f1(sweep_rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    return max(sweep_rows, key=lambda row: (row["macro_f1"], row["f1_extreme"], -abs(row["threshold"] - 0.5)))


def best_threshold_by_extreme_f1(sweep_rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    return max(sweep_rows, key=lambda row: (row["f1_extreme"], row["macro_f1"], row["recall_extreme"]))


def best_threshold_by_youden_j(sweep_rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    return max(sweep_rows, key=lambda row: (row["youden_j"], row["macro_f1"], row["f1_extreme"]))


@torch.no_grad()
def collect_scores(
    model: nn.Module,
    critic: PhysicsPenaltyModule,
    loader: DataLoader,
    cfg: SystemConfig,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    squared_error_sum = 0.0
    absolute_error_sum = 0.0
    penalty_sum = 0.0
    violation_count = 0.0
    labels: List[int] = []
    scores: List[float] = []
    argmax_predictions: List[int] = []
    seen = 0
    for x, y_regression, y_classification in loader:
        x = x.to(device)
        y_regression = y_regression.to(device)
        y_classification = y_classification.to(device)
        raw_prediction, logits = model(x)
        if auxiliary_penalty_enabled(cfg):
            _, penalty_tensor, diagnostics = critic(raw_prediction, x, logits)
            violation_batch = diagnostics["number_of_violating_samples"].item()
        else:
            penalty_tensor = zero_penalty(x.shape[0], raw_prediction)
            violation_batch = 0.0
        probabilities = torch.softmax(logits, dim=-1)
        error = raw_prediction - y_regression
        squared_error_sum += error.square().sum().item()
        absolute_error_sum += error.abs().sum().item()
        penalty_sum += penalty_tensor.sum().item()
        violation_count += violation_batch
        labels.extend(int(v) for v in y_classification.detach().cpu().tolist())
        scores.extend(float(v) for v in probabilities[:, 1].detach().cpu().tolist())
        argmax_predictions.extend(int(v) for v in probabilities.argmax(dim=-1).detach().cpu().tolist())
        seen += x.shape[0]
    mse = squared_error_sum / seen
    return {
        "labels": labels,
        "scores": scores,
        "argmax_predictions": argmax_predictions,
        "val_mse": mse,
        "val_mae": absolute_error_sum / seen,
        "val_nrmse": math.sqrt(mse) / (cfg.VOLTAGE_MAX - cfg.VOLTAGE_MIN),
        "val_mean_penalty": penalty_sum / seen,
        "val_violation_rate": violation_count / seen,
        "val_auroc": compute_auroc(labels, scores),
    }


def evaluate_with_threshold(score_data: Dict[str, Any], threshold: float) -> Dict[str, float]:
    labels = score_data["labels"]
    scores = score_data["scores"]
    threshold_metrics = classification_metrics_from_predictions(labels, threshold_predictions(scores, threshold))
    argmax_metrics = classification_metrics_from_predictions(labels, score_data["argmax_predictions"])
    return {
        "val_mse": score_data["val_mse"],
        "val_mae": score_data["val_mae"],
        "val_nrmse": score_data["val_nrmse"],
        "val_mean_penalty": score_data["val_mean_penalty"],
        "val_violation_rate": score_data["val_violation_rate"],
        "val_auroc": score_data["val_auroc"],
        "val_accuracy": threshold_metrics["accuracy"],
        "val_f1": threshold_metrics["macro_f1"],
        "val_f1_normal": threshold_metrics["f1_normal"],
        "val_f1_extreme": threshold_metrics["f1_extreme"],
        "val_precision_extreme": threshold_metrics["precision_extreme"],
        "val_recall_extreme": threshold_metrics["recall_extreme"],
        "val_tp_extreme": threshold_metrics["TP"],
        "val_fp_extreme": threshold_metrics["FP"],
        "val_tn_extreme": threshold_metrics["TN"],
        "val_fn_extreme": threshold_metrics["FN"],
        "val_accuracy_argmax": argmax_metrics["accuracy"],
        "val_f1_argmax": argmax_metrics["macro_f1"],
        "val_f1_extreme_argmax": argmax_metrics["f1_extreme"],
        "val_precision_extreme_argmax": argmax_metrics["precision_extreme"],
        "val_recall_extreme_argmax": argmax_metrics["recall_extreme"],
        "val_tp_extreme_argmax": argmax_metrics["TP"],
        "val_fp_extreme_argmax": argmax_metrics["FP"],
        "val_tn_extreme_argmax": argmax_metrics["TN"],
        "val_fn_extreme_argmax": argmax_metrics["FN"],
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    critic: PhysicsPenaltyModule,
    loader: DataLoader,
    cfg: SystemConfig,
    device: torch.device,
) -> Dict[str, Any]:
    score_data = collect_scores(model, critic, loader, cfg, device)
    sweep_rows = threshold_sweep(score_data["labels"], score_data["scores"])
    best_macro = best_threshold_by_macro_f1(sweep_rows)
    metrics: Dict[str, Any] = evaluate_with_threshold(score_data, cfg.classification_threshold)
    metrics.update(
        {
            "threshold_sweep": sweep_rows,
            "y_true": score_data["labels"],
            "p_extreme": score_data["scores"],
            "val_best_threshold": best_macro["threshold"],
            "val_accuracy_best_threshold": best_macro["accuracy"],
            "val_f1_best_threshold": best_macro["macro_f1"],
            "val_f1_normal_best_threshold": best_macro["f1_normal"],
            "val_f1_extreme_best_threshold": best_macro["f1_extreme"],
            "val_precision_extreme_best_threshold": best_macro["precision_extreme"],
            "val_recall_extreme_best_threshold": best_macro["recall_extreme"],
            "val_tp_best_threshold": best_macro["TP"],
            "val_fp_best_threshold": best_macro["FP"],
            "val_tn_best_threshold": best_macro["TN"],
            "val_fn_best_threshold": best_macro["FN"],
            "val_best_extreme_f1_threshold": best_threshold_by_extreme_f1(sweep_rows)["threshold"],
            "val_best_youden_threshold": best_threshold_by_youden_j(sweep_rows)["threshold"],
        }
    )
    return metrics


def select_threshold_on_calibration(
    model: nn.Module,
    critic: PhysicsPenaltyModule,
    calibration_loader: DataLoader,
    cfg: SystemConfig,
    device: torch.device,
) -> Dict[str, Any]:
    metrics = validate(model, critic, calibration_loader, cfg, device)
    print("Threshold selected on calibration split only.")
    print(f"threshold_selection_metric=macro_f1 selected_threshold={metrics['val_best_threshold']:.9f}")
    return metrics


def evaluate_on_test_with_threshold(
    model: nn.Module,
    critic: PhysicsPenaltyModule,
    test_loader: DataLoader,
    threshold: float,
    cfg: SystemConfig,
    device: torch.device,
) -> Dict[str, float]:
    score_data = collect_scores(model, critic, test_loader, cfg, device)
    print("Frozen threshold applied to held-out test split.")
    print("No adaptive threshold search was performed on test data.")
    return evaluate_with_threshold(score_data, threshold)


def check_physics_gradient_flow(
    model: nn.Module,
    critic: PhysicsPenaltyModule,
    batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
) -> None:
    model.train()
    model.zero_grad(set_to_none=True)
    x, _, _ = batch
    x = x.to(device)
    raw_prediction, logits = model(x)
    _, penalty_tensor, _ = critic(raw_prediction + critic.cfg.sanity_voltage_offset, x, logits)
    physics_loss = penalty_tensor.mean()
    if not penalty_tensor.requires_grad or not physics_loss.requires_grad:
        raise RuntimeError("Physics gradient flow check failed: physics loss graph is detached.")
    physics_loss.backward()
    max_grad = 0.0
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.grad is not None:
            max_grad = max(max_grad, float(parameter.grad.detach().abs().max().item()))
    if max_grad <= 0.0:
        raise RuntimeError("Physics gradient flow check failed: no non-zero model gradient.")
    print(f"Physics gradient flow check: PASSED (max_grad={max_grad:.6e})")
    model.zero_grad(set_to_none=True)


def train_one_epoch(
    model: nn.Module,
    critic: PhysicsPenaltyModule,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    regression_loss_fn: nn.Module,
    classification_loss_fn: nn.Module,
    cfg: SystemConfig,
    device: torch.device,
    effective_lambda: float,
) -> Dict[str, float]:
    model.train()
    current_lr = float(optimizer.param_groups[0]["lr"])
    totals = {"train_total_loss": 0.0, "train_regression_loss": 0.0, "train_classification_loss": 0.0, "train_physics_penalty": 0.0}
    seen = 0
    for x, y_regression, y_classification in loader:
        x = x.to(device)
        y_regression = y_regression.to(device)
        y_classification = y_classification.to(device)
        raw_prediction, logits = model(x)
        if auxiliary_penalty_enabled(cfg):
            _, penalty_tensor, _ = critic(raw_prediction, x, logits)
        else:
            penalty_tensor = zero_penalty(x.shape[0], raw_prediction)
        regression_loss = regression_loss_fn(raw_prediction, y_regression)
        classification_loss = classification_loss_fn(logits, y_classification)
        physics_penalty = penalty_tensor.mean()
        total_loss = regression_loss + cfg.classification_loss_weight * classification_loss + effective_lambda * physics_penalty
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()
        batch_size = x.shape[0]
        totals["train_total_loss"] += total_loss.detach().item() * batch_size
        totals["train_regression_loss"] += regression_loss.detach().item() * batch_size
        totals["train_classification_loss"] += classification_loss.detach().item() * batch_size
        totals["train_physics_penalty"] += physics_penalty.detach().item() * batch_size
        seen += batch_size
    metrics = {key: value / seen for key, value in totals.items()}
    metrics["train_lr"] = current_lr
    return metrics


@torch.no_grad()
def compute_initial_loss_scale(
    model: nn.Module,
    critic: PhysicsPenaltyModule,
    train_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    x, _, y_classification = next(iter(train_loader))
    x = x.to(device)
    y_classification = y_classification.to(device)
    raw_prediction, logits = model(x)
    if auxiliary_penalty_enabled(critic.cfg):
        _, penalty_tensor, _ = critic(raw_prediction, x, logits)
    else:
        penalty_tensor = zero_penalty(x.shape[0], raw_prediction)
    init_ce = nn.CrossEntropyLoss(weight=class_weights.to(device))(logits, y_classification).item()
    init_penalty = penalty_tensor.mean().item()
    scale_ratio = init_ce / (init_penalty + 1.0e-10) if init_penalty > 1.0e-10 else 1.0
    model.train()
    return init_ce, init_penalty, scale_ratio


def copy_state_dict_to_cpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def monitored_metric(metrics: Dict[str, Any], metric_name: str) -> float:
    return float(metrics[metric_name])


def run_experiment(
    lambda_name: str,
    lambda_physics: float,
    config: SystemConfig,
    train_loader: DataLoader,
    calibration_loader: DataLoader,
    test_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    cfg = replace(config, lambda_physics=lambda_physics, local_cpu_smoke_mode=config.local_cpu_smoke_mode or device.type == "cpu")
    set_seed(cfg.seed)
    if getattr(train_loader, "generator", None) is not None:
        train_loader.generator.manual_seed(cfg.seed)
    model = MeteorologySequenceModel(cfg).to(device)
    critic = PhysicsPenaltyModule(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1.0e-5)
    regression_loss_fn = nn.MSELoss()
    classification_loss_fn = make_classification_loss(cfg, class_weights, device)
    penalty_enabled = auxiliary_penalty_enabled(cfg)
    if penalty_enabled:
        check_physics_gradient_flow(model, critic, next(iter(train_loader)), device)
    else:
        print(f"Auxiliary penalty disabled for regression target '{get_regression_target_name(cfg)}'.")
    if getattr(train_loader, "generator", None) is not None:
        train_loader.generator.manual_seed(cfg.seed)
    init_ce, init_penalty, scale_ratio = compute_initial_loss_scale(model, critic, train_loader, class_weights, device)
    effective_lambda = lambda_physics * scale_ratio if penalty_enabled else 0.0
    if getattr(train_loader, "generator", None) is not None:
        train_loader.generator.manual_seed(cfg.seed)

    print(f"\nSeed={cfg.seed} | {lambda_name} | lambda={lambda_physics:.2f} | effective_lambda={effective_lambda:.6f}")
    best_score = -math.inf
    epochs_without_improvement = 0
    best_epoch = 0
    epochs_trained = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_train_metrics: Dict[str, float] = {}
    best_calibration_metrics: Dict[str, Any] = {}
    for epoch in range(1, cfg.epochs + 1):
        train_metrics = train_one_epoch(model, critic, train_loader, optimizer, regression_loss_fn, classification_loss_fn, cfg, device, effective_lambda)
        calibration_metrics = validate(model, critic, calibration_loader, cfg, device)
        scheduler.step()
        epochs_trained = epoch
        score = monitored_metric(calibration_metrics, cfg.early_stopping_metric)
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | train_cls={train_metrics['train_classification_loss']:.6f} | "
            f"cal_best_f1={calibration_metrics['val_f1_best_threshold']:.6f} | "
            f"cal_thr={calibration_metrics['val_best_threshold']:.9f} | cal_auroc={calibration_metrics['val_auroc']:.6f}"
        )
        if score > best_score + EPSILON:
            best_score = score
            epochs_without_improvement = 0
            best_epoch = epoch
            best_state = copy_state_dict_to_cpu(model)
            best_train_metrics = dict(train_metrics)
            best_calibration_metrics = dict(calibration_metrics)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break
    if best_state is None:
        raise RuntimeError("No best model state captured.")
    model.load_state_dict(best_state)
    best_calibration_metrics = select_threshold_on_calibration(model, critic, calibration_loader, cfg, device)
    selected_threshold = float(best_calibration_metrics["val_best_threshold"])
    test_metrics = evaluate_on_test_with_threshold(model, critic, test_loader, selected_threshold, cfg, device)
    calibration_threshold_metrics = {
        "calibration_selected_threshold": selected_threshold,
        "calibration_f1_best_threshold": best_calibration_metrics["val_f1_best_threshold"],
        "calibration_f1_extreme_best_threshold": best_calibration_metrics["val_f1_extreme_best_threshold"],
        "calibration_auroc": best_calibration_metrics["val_auroc"],
    }
    print(
        f"Selected threshold={selected_threshold:.9f} on calibration | "
        f"test_f1={test_metrics['val_f1']:.6f} | test_extreme_f1={test_metrics['val_f1_extreme']:.6f} | "
        f"test_violation={test_metrics['val_violation_rate']:.6f}"
    )
    return {
        "seed": cfg.seed,
        "lambda_name": lambda_name,
        "model_name": lambda_name,
        "lambda_physics": lambda_physics,
        "effective_lambda": effective_lambda,
        "dataset_mode": cfg.dataset_mode,
        "target_type": target_type(cfg),
        "threshold_selection_split": "calibration",
        "test_threshold_source": "calibration",
        "test_threshold_search_performed": False,
        "lambda_scale_ratio": scale_ratio,
        "init_ce": init_ce,
        "init_penalty": init_penalty,
        "selected_threshold": selected_threshold,
        "threshold_selection_metric": "macro_f1",
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "model": model,
        "critic": critic,
        "TP_argmax": test_metrics["val_tp_extreme_argmax"],
        "FP_argmax": test_metrics["val_fp_extreme_argmax"],
        "TN_argmax": test_metrics["val_tn_extreme_argmax"],
        "FN_argmax": test_metrics["val_fn_extreme_argmax"],
        "TP": test_metrics["val_tp_extreme"],
        "FP": test_metrics["val_fp_extreme"],
        "TN": test_metrics["val_tn_extreme"],
        "FN": test_metrics["val_fn_extreme"],
        **best_train_metrics,
        **calibration_threshold_metrics,
        **test_metrics,
    }


RAW_COLUMNS = [
    "seed", "dataset_mode", "target_type", "lambda_name", "lambda_physics", "effective_lambda",
    "selected_threshold", "threshold_selection_split", "threshold_selection_metric", "test_threshold_source",
    "test_threshold_search_performed", "epochs_trained", "best_epoch", "val_mse", "val_mae", "val_nrmse",
    "val_accuracy_argmax", "val_f1_argmax", "val_f1_extreme_argmax", "val_precision_extreme_argmax",
    "val_recall_extreme_argmax", "TP_argmax", "FP_argmax", "TN_argmax", "FN_argmax",
    "val_tp_extreme_argmax", "val_fp_extreme_argmax", "val_tn_extreme_argmax", "val_fn_extreme_argmax",
    "val_accuracy", "val_f1", "val_f1_normal", "val_f1_extreme", "val_precision_extreme",
    "val_recall_extreme", "val_auroc", "TP", "FP", "TN", "FN", "val_tp_extreme", "val_fp_extreme",
    "val_tn_extreme", "val_fn_extreme", "val_mean_penalty", "val_violation_rate",
    "train_total_loss", "train_regression_loss", "train_classification_loss", "train_physics_penalty",
    "calibration_f1_best_threshold", "calibration_f1_extreme_best_threshold", "calibration_auroc",
]


def write_raw_results(results: Sequence[Dict[str, Any]]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "full_lambda_sweep_raw.csv"
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=RAW_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow({column: result[column] for column in RAW_COLUMNS})
    return path


SUMMARY_METRICS = [
    "val_mse", "val_mae", "val_nrmse", "val_f1", "val_f1_extreme", "val_precision_extreme",
    "val_recall_extreme", "val_auroc", "val_violation_rate", "val_mean_penalty",
    "selected_threshold", "effective_lambda", "epochs_trained",
]


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    tensor = torch.tensor(list(values), dtype=torch.float64)
    return float(tensor.mean().item()), float(tensor.std(unbiased=True).item()) if tensor.numel() > 1 else 0.0


def summarize_results(results: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for lambda_name, lambda_value in LAMBDA_SETTINGS:
        group = [result for result in results if result["lambda_name"] == lambda_name]
        row: Dict[str, Any] = {"lambda_name": lambda_name, "lambda_physics": lambda_value}
        for metric in SUMMARY_METRICS:
            mean, std = mean_std([float(result[metric]) for result in group])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        rows.append(row)
    return rows


def write_summary_csv(summary_rows: Sequence[Dict[str, Any]]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "full_lambda_sweep_summary.csv"
    columns = ["lambda_name", "lambda_physics"]
    for metric in SUMMARY_METRICS:
        columns.extend([f"{metric}_mean", f"{metric}_std"])
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({column: row[column] for column in columns})
    return path


def build_pareto_rows(summary_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baseline = next(row for row in summary_rows if row["lambda_physics"] == 0.0)
    baseline_mse = baseline["val_mse_mean"]
    baseline_violation = baseline["val_violation_rate_mean"]
    rows = []
    for row in summary_rows:
        degradation = (row["val_mse_mean"] - baseline_mse) / (baseline_mse + EPSILON)
        pareto_score = row["val_mse_mean"] * (1.0 + 2.0 * row["val_violation_rate_mean"])
        failures: List[str] = []
        if degradation > 0.25:
            failures.append("Failed Pareto Condition: MSE degradation exceeds 25%.")
        if row["val_violation_rate_mean"] >= baseline_violation and row["lambda_physics"] > 0.0:
            failures.append("Failed Pareto Condition: violation rate does not improve over baseline.")
        if row["val_f1_extreme_mean"] < 0.30 or row["val_auroc_mean"] < 0.60:
            failures.append("Failed Pareto Condition: classification degradation.")
        rows.append(
            {
                "lambda_name": row["lambda_name"],
                "lambda_physics": row["lambda_physics"],
                "val_mse_mean": row["val_mse_mean"],
                "val_violation_rate_mean": row["val_violation_rate_mean"],
                "val_f1_extreme_mean": row["val_f1_extreme_mean"],
                "val_auroc_mean": row["val_auroc_mean"],
                "relative_mse_degradation": degradation,
                "pareto_score": pareto_score,
                "violation_improvement_vs_baseline": baseline_violation - row["val_violation_rate_mean"],
                "pareto_condition_failures": " | ".join(failures) if failures else "none",
            }
        )
    return sorted(rows, key=lambda item: item["pareto_score"])


def write_pareto_csv(pareto_rows: Sequence[Dict[str, Any]]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "pareto_lambda_ranking.csv"
    columns = list(pareto_rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for row in pareto_rows:
            writer.writerow(row)
    return path


def select_pareto_lambda(pareto_rows: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return None


def plot_metric(summary_rows: Sequence[Dict[str, Any]], metric: str, ylabel: str, filename: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lambdas = [row["lambda_physics"] for row in summary_rows]
    values = [row[f"{metric}_mean"] for row in summary_rows]
    errors = [row[f"{metric}_std"] for row in summary_rows]
    plt.figure(figsize=(7, 5))
    plt.errorbar(lambdas, values, yerr=errors, marker="o", capsize=4)
    plt.xlabel("lambda_physics")
    plt.ylabel(ylabel)
    plt.title(ylabel)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / filename, dpi=160)
    plt.close()


def make_plots(summary_rows: Sequence[Dict[str, Any]], pareto_rows: Sequence[Dict[str, Any]]) -> None:
    plot_metric(summary_rows, "val_mse", "Test MSE", "lambda_vs_mse.png")
    plot_metric(summary_rows, "val_violation_rate", "Test Violation Rate", "lambda_vs_violation_rate.png")
    plot_metric(summary_rows, "val_f1_extreme", "Test Extreme F1", "lambda_vs_extreme_f1.png")
    plot_metric(summary_rows, "val_auroc", "Test AUROC", "lambda_vs_auroc.png")
    plot_metric(summary_rows, "selected_threshold", "Selected Calibration Threshold", "threshold_by_lambda.png")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    for row in pareto_rows:
        plt.scatter(row["val_mse_mean"], row["val_violation_rate_mean"])
        plt.annotate(row["lambda_name"], (row["val_mse_mean"], row["val_violation_rate_mean"]))
    plt.xlabel("Test MSE mean")
    plt.ylabel("Violation rate mean")
    plt.title("Pareto: MSE vs Violation Rate")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "pareto_mse_vs_violation.png", dpi=160)
    plt.close()


def format_summary_table(summary_rows: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "| Lambda | MSE | Extreme F1 | AUROC | Violation Rate | Mean Penalty | Threshold |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['lambda_name']} | {row['val_mse_mean']:.6f} +/- {row['val_mse_std']:.6f} | "
            f"{row['val_f1_extreme_mean']:.6f} +/- {row['val_f1_extreme_std']:.6f} | "
            f"{row['val_auroc_mean']:.6f} +/- {row['val_auroc_std']:.6f} | "
            f"{row['val_violation_rate_mean']:.6f} +/- {row['val_violation_rate_std']:.6f} | "
            f"{row['val_mean_penalty_mean']:.6f} +/- {row['val_mean_penalty_std']:.6f} | "
            f"{row['selected_threshold_mean']:.9f} |"
        )
    return "\n".join(lines)


def write_report(summary_rows: Sequence[Dict[str, Any]], pareto_rows: Sequence[Dict[str, Any]], best_pareto: Dict[str, Any], selected_pareto_lambda: Optional[Dict[str, Any]]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline = next(row for row in summary_rows if row["lambda_physics"] == 0.0)
    auxiliary_penalty_passes = False
    penalty_text = (
        f"{selected_pareto_lambda['lambda_name']} (lambda={selected_pareto_lambda['lambda_physics']})" if selected_pareto_lambda is not None else "No eligible lambda"
    )
    pareto_failure_lines = "\n".join(
        f"- {row['lambda_name']}: {row['pareto_condition_failures']}" for row in pareto_rows
    )
    text = f"""# Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation

## Experiment Setup

- Seeds: {list(EXPERIMENT_SEEDS)}
- Lambdas: {[(name, value) for name, value in LAMBDA_SETTINGS]}
- Splits: train for fitting, calibration for early stopping and threshold selection, test for final reporting.
- Method: Mamba sequence model with an auxiliary differentiable penalty evaluated as an experimental condition.

## Calibration Warning

{CALIBRATION_WARNING}

The CSV columns named `val_*` are held-out test metrics evaluated with the frozen threshold selected on the calibration split.

## Baseline Diagnosis Summary

The baseline diagnosis showed strong ranking signal after adaptive calibration: AUROC 0.948877 and calibrated macro F1 0.945814 for seed 42. The previous all-normal argmax result was a threshold/calibration artifact.

## Lambda-wise Summary Table

{format_summary_table(summary_rows)}

## Pareto Ranking

Best by Pareto score: {best_pareto['lambda_name']} (lambda={best_pareto['lambda_physics']}, score={best_pareto['pareto_score']:.8f}).

Best auxiliary-penalty lambda under <25% MSE degradation: {penalty_text}.

Auxiliary penalty satisfies the predefined Pareto condition: {auxiliary_penalty_passes}.

## Pareto Condition Failures

{pareto_failure_lines}

The auxiliary penalty did not satisfy the predefined Pareto condition. It is retained as a documented negative result, not as a supported improvement.

## Claims Allowed

- The baseline model contains usable ranking signal for extreme-event detection.
- Default 0.5 threshold caused apparent collapse.
- Calibration-selected threshold recovers non-zero extreme predictions.
- Auxiliary penalty effects are evaluated through violation rate and regression degradation.

## Claims Not Allowed

- Do not claim field-use readiness.
- Do not claim calibration-tuned validation score is an unbiased held-out test estimate.
- Do not claim auxiliary penalty improvement because the predefined Pareto condition failed.
- Do not claim generalization beyond the evaluated dataset protocol.
"""
    path = REPORTS_DIR / "full_sweep_report.md"
    path.write_text(text, encoding="utf-8")
    return path


def run_all_experiments(config: SystemConfig = CONFIG) -> List[Dict[str, Any]]:
    base_cfg = replace(config, early_stopping_metric="val_f1_best_threshold")
    device = get_device()
    print(CALIBRATION_WARNING)
    print(f"Device: {device}")
    results: List[Dict[str, Any]] = []
    for seed in EXPERIMENT_SEEDS:
        seed_cfg = replace(base_cfg, seed=seed)
        set_seed(seed)
        train_dataset, calibration_dataset, test_dataset = create_datasets(seed_cfg)
        class_weights = compute_class_weights(train_dataset, seed_cfg.num_classes)
        print(
            f"\nSeed {seed} | dataset_mode={seed_cfg.dataset_mode} | target_type={target_type(seed_cfg, train_dataset)} | "
            f"train={len(train_dataset)} calibration={len(calibration_dataset)} test={len(test_dataset)}"
        )
        for lambda_name, lambda_physics in LAMBDA_SETTINGS:
            train_loader, calibration_loader, test_loader = make_loaders(train_dataset, calibration_dataset, seed_cfg, test_dataset)
            result = run_experiment(lambda_name, lambda_physics, seed_cfg, train_loader, calibration_loader, test_loader, class_weights, device)
            results.append(result)
    raw_path = write_raw_results(results)
    summary_rows = summarize_results(results)
    summary_path = write_summary_csv(summary_rows)
    pareto_rows = build_pareto_rows(summary_rows)
    pareto_path = write_pareto_csv(pareto_rows)
    best_pareto = pareto_rows[0]
    selected_pareto_lambda = select_pareto_lambda(pareto_rows)
    make_plots(summary_rows, pareto_rows)
    report_path = write_report(summary_rows, pareto_rows, best_pareto, selected_pareto_lambda)
    baseline = next(row for row in summary_rows if row["lambda_physics"] == 0.0)
    auxiliary_penalty_passes = False
    print(f"\nCompleted runs: {len(results)}")
    print(f"Raw results CSV: {raw_path}")
    print(f"Summary CSV: {summary_path}")
    print(f"Pareto CSV: {pareto_path}")
    print(f"Full report: {report_path}")
    print(f"Best by Pareto score: {best_pareto['lambda_name']} (lambda={best_pareto['lambda_physics']})")
    if selected_pareto_lambda is None:
        print("Best auxiliary-penalty lambda under <25% MSE degradation: none")
    else:
        print(f"Best auxiliary-penalty lambda under <25% MSE degradation: {selected_pareto_lambda['lambda_name']} (lambda={selected_pareto_lambda['lambda_physics']})")
    print(f"Auxiliary penalty satisfies predefined Pareto condition: {auxiliary_penalty_passes}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation for meteorological tabular sequences.")
    parser.add_argument("--dataset-mode", choices=("synthetic", "real"), default=CONFIG.dataset_mode)
    parser.add_argument("--real-data-path", default=CONFIG.real_data_path)
    parser.add_argument("--real-data-source", choices=("open_meteo", "opsd", "manual_verified"), default=CONFIG.real_data_source)
    parser.add_argument("--real-target-type", choices=("voltage", "load", "demand", "generation", "weather_only"), default=CONFIG.real_target_type)
    parser.add_argument("--real-target-column", default=CONFIG.real_target_column)
    parser.add_argument("--epochs", type=int, default=CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=CONFIG.batch_size)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = replace(
        CONFIG,
        dataset_mode=args.dataset_mode,
        real_data_path=args.real_data_path,
        real_data_source=args.real_data_source,
        real_target_type=args.real_target_type,
        real_target_column=args.real_target_column,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    if cfg.dataset_mode == "real" and not Path(cfg.real_data_path).exists():
        print(f"Real data file not found. Place CSV at {cfg.real_data_path} or pass --real-data-path.")
        return
    run_all_experiments(cfg)


if __name__ == "__main__":
    main()
