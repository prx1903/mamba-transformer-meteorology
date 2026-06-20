"""Same-dataset performance and efficiency comparison for sequence baselines."""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CONFIG, SystemConfig
from dataset import create_datasets
from model import FALLBACK_WARNING, MeteorologySequenceModel
from scripts.benchmark_utils import count_trainable_parameters


RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
EPSILON = 1.0e-12
MODEL_NAMES = ("LSTM", "GRU", "TCN", "TransformerEncoder", "Mamba")
PROJECT_TITLE = "Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation"
ARTICLE_TITLE = (
    "AI-Driven Meteorology for Weather Detection, Classification, Nowcasting and Forecasting "
    "(1991-2025): A Comprehensive Review of Deep Learning and Machine Learning Approaches"
)


class SequencePooler(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x[:, -1, :] + x.mean(dim=1) + x.amax(dim=1)) / 3.0


class RecurrentBaseline(nn.Module):
    def __init__(self, cfg: SystemConfig, cell: str) -> None:
        super().__init__()
        input_dim = cfg.num_locations * cfg.num_features
        recurrent_cls = nn.LSTM if cell == "LSTM" else nn.GRU
        self.recurrent = recurrent_cls(
            input_size=input_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_blocks,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_blocks > 1 else 0.0,
        )
        self.pool = SequencePooler()
        self.regression_head = nn.Sequential(nn.LayerNorm(cfg.hidden_dim), nn.Linear(cfg.hidden_dim, 1))
        self.classification_head = nn.Sequential(nn.LayerNorm(cfg.hidden_dim), nn.Linear(cfg.hidden_dim, cfg.num_classes))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = flatten_locations(x)
        y, _ = self.recurrent(x)
        pooled = self.pool(y)
        return self.regression_head(pooled), self.classification_head(pooled)


class TCNBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float, dilation: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        y = y[..., : x.shape[-1]]
        y = self.dropout(F.silu(self.norm(y)))
        return x + y


class TCNBaseline(nn.Module):
    def __init__(self, cfg: SystemConfig) -> None:
        super().__init__()
        input_dim = cfg.num_locations * cfg.num_features
        self.input_projection = nn.Linear(input_dim, cfg.hidden_dim)
        self.blocks = nn.ModuleList([TCNBlock(cfg.hidden_dim, cfg.dropout, 2**index) for index in range(cfg.num_blocks)])
        self.pool = SequencePooler()
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.regression_head = nn.Linear(cfg.hidden_dim, 1)
        self.classification_head = nn.Linear(cfg.hidden_dim, cfg.num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.input_projection(flatten_locations(x)).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x.transpose(1, 2))
        pooled = self.pool(x)
        return self.regression_head(pooled), self.classification_head(pooled)


class TransformerEncoderBaseline(nn.Module):
    def __init__(self, cfg: SystemConfig) -> None:
        super().__init__()
        input_dim = cfg.num_locations * cfg.num_features
        num_heads = 4 if cfg.hidden_dim % 4 == 0 else 1
        self.input_projection = nn.Sequential(nn.Linear(input_dim, cfg.hidden_dim), nn.LayerNorm(cfg.hidden_dim), nn.SiLU())
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=num_heads,
            dim_feedforward=cfg.transformer_dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.num_blocks)
        self.final_norm = nn.LayerNorm(cfg.hidden_dim)
        self.pool = SequencePooler()
        self.regression_head = nn.Linear(cfg.hidden_dim, 1)
        self.classification_head = nn.Linear(cfg.hidden_dim, cfg.num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.input_projection(flatten_locations(x))
        x = self.final_norm(self.encoder(x))
        pooled = self.pool(x)
        return self.regression_head(pooled), self.classification_head(pooled)


def flatten_locations(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"Expected [batch, seq_len, num_locations, num_features], got {tuple(x.shape)}")
    batch, seq_len, locations, features = x.shape
    return x.reshape(batch, seq_len, locations * features)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(force_cpu: bool) -> torch.device:
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def labels_from_dataset(dataset: Dataset) -> torch.Tensor:
    if isinstance(dataset, Subset):
        source_labels = labels_from_dataset(dataset.dataset)
        return source_labels[torch.tensor(dataset.indices, dtype=torch.long)]
    labels = getattr(dataset, "labels", None)
    if labels is None:
        values = [int(dataset[index][2]) for index in range(len(dataset))]
        return torch.tensor(values, dtype=torch.long)
    return labels.detach().cpu().long() if isinstance(labels, torch.Tensor) else torch.tensor(labels, dtype=torch.long)


def limited_dataset(dataset: Dataset, limit: Optional[int]) -> Dataset:
    if limit is None or len(dataset) <= limit:
        return dataset
    return Subset(dataset, list(range(limit)))


def compute_class_weights_from_labels(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=num_classes).float()
    total = counts.sum().clamp_min(1.0)
    return torch.where(counts > 0, total / (num_classes * counts), torch.ones_like(counts))


def make_loaders(
    train_dataset: Dataset,
    calibration_dataset: Dataset,
    test_dataset: Dataset,
    cfg: SystemConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    calibration_loader = DataLoader(calibration_dataset, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False)
    return train_loader, calibration_loader, test_loader


def build_model(name: str, cfg: SystemConfig) -> nn.Module:
    if name == "LSTM":
        return RecurrentBaseline(cfg, "LSTM")
    if name == "GRU":
        return RecurrentBaseline(cfg, "GRU")
    if name == "TCN":
        return TCNBaseline(cfg)
    if name == "TransformerEncoder":
        return TransformerEncoderBaseline(cfg)
    if name == "Mamba":
        return MeteorologySequenceModel(cfg)
    raise ValueError(f"Unknown model name: {name}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    regression_loss: nn.Module,
    classification_loss: nn.Module,
    cfg: SystemConfig,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    seen = 0
    for x, y_regression, y_classification in loader:
        x = x.to(device)
        y_regression = y_regression.to(device)
        y_classification = y_classification.to(device)
        optimizer.zero_grad(set_to_none=True)
        regression_output, logits = model(x)
        loss_reg = regression_loss(regression_output, y_regression)
        loss_cls = classification_loss(logits, y_classification)
        loss = loss_reg + cfg.classification_loss_weight * loss_cls
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        batch = x.shape[0]
        total_loss += float(loss.item()) * batch
        seen += batch
    return {"train_loss": total_loss / max(seen, 1)}


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, List[float]]:
    model.eval()
    y_true_reg: List[float] = []
    y_pred_reg: List[float] = []
    labels: List[int] = []
    scores: List[float] = []
    for x, y_regression, y_classification in loader:
        x = x.to(device)
        regression_output, logits = model(x)
        probabilities = torch.softmax(logits, dim=-1)
        y_true_reg.extend(float(value) for value in y_regression.reshape(-1).cpu().tolist())
        y_pred_reg.extend(float(value) for value in regression_output.reshape(-1).cpu().tolist())
        labels.extend(int(value) for value in y_classification.reshape(-1).cpu().tolist())
        scores.extend(float(value) for value in probabilities[:, 1].detach().cpu().tolist())
    return {"y_true_reg": y_true_reg, "y_pred_reg": y_pred_reg, "labels": labels, "scores": scores}


def threshold_candidates(scores: Sequence[float]) -> List[float]:
    unique = sorted({float(score) for score in scores})
    candidates = {0.0, 1.0, *unique}
    for left, right in zip(unique, unique[1:]):
        candidates.add(0.5 * (left + right))
    return sorted(candidates)


def binary_predictions(scores: Sequence[float], threshold: float) -> List[int]:
    return [1 if score >= threshold else 0 for score in scores]


def confusion_counts(labels: Sequence[int], predictions: Sequence[int]) -> Tuple[int, int, int, int]:
    tp = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 0)
    return tp, fp, tn, fn


def classification_metrics(labels: Sequence[int], predictions: Sequence[int]) -> Dict[str, float]:
    tp, fp, tn, fn = confusion_counts(labels, predictions)
    support_0 = tn + fp
    support_1 = tp + fn
    precision_0 = tn / (tn + fn + EPSILON)
    recall_0 = tn / (tn + fp + EPSILON)
    f1_0 = 2.0 * precision_0 * recall_0 / (precision_0 + recall_0 + EPSILON)
    precision_1 = tp / (tp + fp + EPSILON)
    recall_1 = tp / (tp + fn + EPSILON)
    f1_1 = 2.0 * precision_1 * recall_1 / (precision_1 + recall_1 + EPSILON)
    total = max(len(labels), 1)
    return {
        "accuracy": (tp + tn) / total,
        "macro_f1": 0.5 * (f1_0 + f1_1),
        "weighted_f1": (f1_0 * support_0 + f1_1 * support_1) / (support_0 + support_1 + EPSILON),
        "class_0_precision": precision_0,
        "class_0_recall": recall_0,
        "class_0_f1": f1_0,
        "class_0_support": float(support_0),
        "class_1_precision": precision_1,
        "class_1_recall": recall_1,
        "class_1_f1": f1_1,
        "class_1_support": float(support_1),
        "TP": float(tp),
        "FP": float(fp),
        "TN": float(tn),
        "FN": float(fn),
    }


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    positives = sum(1 for label in labels if label == 1)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return 0.5
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    tp = 0.0
    fp = 0.0
    points: List[Tuple[float, float]] = [(0.0, 0.0)]
    for index in order:
        if labels[index] == 1:
            tp += 1.0
        else:
            fp += 1.0
        points.append((fp / negatives, tp / positives))
    auc = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        auc += (x1 - x0) * (y0 + y1) * 0.5
    return float(auc)


def select_threshold_on_calibration(labels: Sequence[int], scores: Sequence[float]) -> Tuple[float, Dict[str, float]]:
    rows = []
    for threshold in threshold_candidates(scores):
        metrics = classification_metrics(labels, binary_predictions(scores, threshold))
        rows.append({"threshold": threshold, **metrics})
    best = max(rows, key=lambda row: (row["macro_f1"], row["class_1_f1"], -abs(row["threshold"] - 0.5)))
    return float(best["threshold"]), best


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    true = torch.tensor(list(y_true), dtype=torch.float64)
    pred = torch.tensor(list(y_pred), dtype=torch.float64)
    error = pred - true
    mse = float(error.square().mean().item())
    mae = float(error.abs().mean().item())
    rmse = math.sqrt(mse)
    sse = float(error.square().sum().item())
    sst = float((true - true.mean()).square().sum().item())
    r2 = 1.0 - sse / (sst + EPSILON)
    return {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2}


def write_confusion_matrix(model_name: str, seed: int, metrics: Dict[str, float]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"confusion_matrix_{model_name}_seed_{seed}.txt"
    text = (
        f"Model: {model_name}\n"
        f"Seed: {seed}\n"
        "Rows=true class, columns=predicted class\n"
        f"[[TN={int(metrics['TN'])}, FP={int(metrics['FP'])}],\n"
        f" [FN={int(metrics['FN'])}, TP={int(metrics['TP'])}]]\n"
    )
    path.write_text(text, encoding="utf-8")
    return path


def write_classification_report(model_name: str, seed: int, metrics: Dict[str, float]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"classification_report_{model_name}_seed_{seed}.txt"
    text = (
        f"Model: {model_name}\n"
        f"Seed: {seed}\n\n"
        "Class | Precision | Recall | F1-score | Support\n"
        "---|---:|---:|---:|---:\n"
        f"0 | {metrics['class_0_precision']:.6f} | {metrics['class_0_recall']:.6f} | {metrics['class_0_f1']:.6f} | {int(metrics['class_0_support'])}\n"
        f"1 | {metrics['class_1_precision']:.6f} | {metrics['class_1_recall']:.6f} | {metrics['class_1_f1']:.6f} | {int(metrics['class_1_support'])}\n\n"
        f"accuracy: {metrics['accuracy']:.6f}\n"
        f"macro avg f1: {metrics['macro_f1']:.6f}\n"
        f"weighted avg f1: {metrics['weighted_f1']:.6f}\n"
    )
    path.write_text(text, encoding="utf-8")
    return path


def init_nvml(device: torch.device) -> Tuple[Optional[Any], Optional[Any]]:
    if device.type != "cuda":
        return None, None
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml, pynvml.nvmlDeviceGetHandleByIndex(device.index or 0)
    except Exception:
        return None, None


def sample_power_watts(nvml: Any, handle: Any) -> Optional[float]:
    try:
        return float(nvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
    except Exception:
        return None


@torch.no_grad()
def measure_efficiency(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    measured_iters: int,
    nvml: Optional[Any],
    nvml_handle: Optional[Any],
) -> Dict[str, Any]:
    model.eval()
    try:
        x, _, _ = next(iter(loader))
    except StopIteration:
        raise ValueError("Cannot measure efficiency with an empty test loader.")
    x = x.to(device)
    for _ in range(2):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        power_samples: List[float] = []
        start_wall = time.perf_counter()
        start_event.record()
        for _ in range(measured_iters):
            _ = model(x)
            if nvml is not None and nvml_handle is not None:
                power = sample_power_watts(nvml, nvml_handle)
                if power is not None:
                    power_samples.append(power)
        end_event.record()
        torch.cuda.synchronize(device)
        elapsed_ms_total = float(start_event.elapsed_time(end_event))
        elapsed_seconds = time.perf_counter() - start_wall
        peak_memory = float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
    else:
        peak_memory = float("nan")
        power_samples = []
        start_wall = time.perf_counter()
        for _ in range(measured_iters):
            _ = model(x)
        elapsed_seconds = time.perf_counter() - start_wall
        elapsed_ms_total = elapsed_seconds * 1000.0
    runtime_ms = elapsed_ms_total / max(measured_iters, 1)
    throughput = float(x.shape[0] * measured_iters / max(elapsed_seconds, EPSILON))
    if power_samples:
        avg_power = sum(power_samples) / len(power_samples)
        energy_joules = avg_power * elapsed_seconds / max(measured_iters, 1)
        energy_status = "measured_nvml_macro_system"
    else:
        energy_joules = float("nan")
        energy_status = "unavailable"
    return {
        "runtime_ms": runtime_ms,
        "peak_cuda_memory_mb": peak_memory,
        "energy_joules_per_forward": round(energy_joules, 2) if not math.isnan(energy_joules) else energy_joules,
        "energy_status": energy_status,
        "throughput_samples_per_sec": throughput,
    }


def model_validity(model_name: str, model: nn.Module, device: torch.device) -> Tuple[str, bool, bool]:
    if model_name == "Mamba":
        uses_real_mamba = bool(getattr(model, "uses_real_mamba", False))
        if not uses_real_mamba:
            print(FALLBACK_WARNING)
            return "MambaFallback", False, False
        return "Mamba", True, device.type == "cuda"
    return model_name, False, True


def run_model_seed(
    model_name: str,
    seed: int,
    cfg: SystemConfig,
    train_loader: DataLoader,
    calibration_loader: DataLoader,
    test_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: int,
    measured_iters: int,
    nvml: Optional[Any],
    nvml_handle: Optional[Any],
    strict_mamba: bool,
    classification_label_rule: str,
) -> Dict[str, Any]:
    set_seed(seed)
    model = build_model(model_name, cfg).to(device)
    output_model_name, uses_real_mamba, benchmark_valid_for_claims = model_validity(model_name, model, device)
    if model_name == "Mamba" and strict_mamba and not uses_real_mamba:
        raise RuntimeError("strict Mamba mode requested, but real mamba_ssm execution is unavailable.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    regression_loss = nn.MSELoss()
    classification_loss = nn.CrossEntropyLoss(weight=class_weights.to(device))
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, regression_loss, classification_loss, cfg, device)
        print(f"Seed {seed} | {output_model_name} | epoch {epoch:02d}/{epochs} | loss={train_metrics['train_loss']:.6f}")

    calibration_predictions = collect_predictions(model, calibration_loader, device)
    selected_threshold, calibration_metrics = select_threshold_on_calibration(
        calibration_predictions["labels"],
        calibration_predictions["scores"],
    )
    test_predictions = collect_predictions(model, test_loader, device)
    test_classification = classification_metrics(
        test_predictions["labels"],
        binary_predictions(test_predictions["scores"], selected_threshold),
    )
    test_auc = compute_auroc(test_predictions["labels"], test_predictions["scores"])
    test_regression = regression_metrics(test_predictions["y_true_reg"], test_predictions["y_pred_reg"])
    efficiency = measure_efficiency(model, test_loader, device, measured_iters, nvml, nvml_handle)
    status = "ok" if benchmark_valid_for_claims or output_model_name != "MambaFallback" else "fallback_invalid_for_claims"
    write_confusion_matrix(output_model_name, seed, test_classification)
    write_classification_report(output_model_name, seed, test_classification)
    return {
        "seed": seed,
        "model_name": output_model_name,
        "dataset_name": cfg.real_data_source if cfg.dataset_mode == "real" else "synthetic",
        "target_name": cfg.real_target_column if cfg.dataset_mode == "real" else "synthetic_sequence_target",
        "classification_label_rule": classification_label_rule,
        "seq_len": cfg.seq_len,
        "prediction_horizon": cfg.real_prediction_horizon if cfg.dataset_mode == "real" else 1,
        **test_regression,
        **{key: test_classification[key] for key in (
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "class_0_precision",
            "class_0_recall",
            "class_0_f1",
            "class_0_support",
            "class_1_precision",
            "class_1_recall",
            "class_1_f1",
            "class_1_support",
        )},
        "auc": test_auc,
        "TP": test_classification["TP"],
        "FP": test_classification["FP"],
        "TN": test_classification["TN"],
        "FN": test_classification["FN"],
        "selected_threshold": selected_threshold,
        "calibration_macro_f1": calibration_metrics["macro_f1"],
        "parameter_count": count_trainable_parameters(model),
        **efficiency,
        "uses_real_mamba": uses_real_mamba,
        "benchmark_valid_for_claims": benchmark_valid_for_claims,
        "status": status,
    }


CSV_COLUMNS = [
    "seed",
    "model_name",
    "dataset_name",
    "target_name",
    "classification_label_rule",
    "seq_len",
    "prediction_horizon",
    "mse",
    "mae",
    "rmse",
    "r2",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "auc",
    "TP",
    "FP",
    "TN",
    "FN",
    "class_0_precision",
    "class_0_recall",
    "class_0_f1",
    "class_0_support",
    "class_1_precision",
    "class_1_recall",
    "class_1_f1",
    "class_1_support",
    "selected_threshold",
    "calibration_macro_f1",
    "parameter_count",
    "runtime_ms",
    "peak_cuda_memory_mb",
    "energy_joules_per_forward",
    "energy_status",
    "throughput_samples_per_sec",
    "uses_real_mamba",
    "benchmark_valid_for_claims",
    "status",
]


def write_results_csv(rows: Sequence[Dict[str, Any]]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "same_dataset_comparison_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in CSV_COLUMNS})
    return path


def mean_std(values: Iterable[float]) -> Tuple[float, float]:
    items = [float(value) for value in values if not math.isnan(float(value))]
    if not items:
        return float("nan"), float("nan")
    tensor = torch.tensor(items, dtype=torch.float64)
    std = float(tensor.std(unbiased=True).item()) if tensor.numel() > 1 else 0.0
    return float(tensor.mean().item()), std


def summarize_by_model(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Tuple[float, float]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["model_name"])].append(row)
    metrics = [
        "mse",
        "mae",
        "rmse",
        "r2",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "auc",
        "class_0_f1",
        "class_1_f1",
        "runtime_ms",
        "peak_cuda_memory_mb",
        "energy_joules_per_forward",
        "throughput_samples_per_sec",
        "parameter_count",
    ]
    return {model: {metric: mean_std(row[metric] for row in model_rows) for metric in metrics} for model, model_rows in grouped.items()}


def table_from_summary(summary: Dict[str, Dict[str, Tuple[float, float]]], metrics: Sequence[str], headers: Sequence[str]) -> str:
    lines = ["| Model | " + " | ".join(headers) + " |", "|---|" + "|".join("---:" for _ in headers) + "|"]
    for model, values in summary.items():
        cells = []
        for metric in metrics:
            mean, std = values[metric]
            cells.append("nan" if math.isnan(mean) else f"{mean:.6f} +/- {std:.6f}")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def rank(values: Dict[str, float], reverse: bool = False) -> Dict[str, int]:
    ordered = sorted(values.items(), key=lambda item: item[1], reverse=reverse)
    return {model: index + 1 for index, (model, _) in enumerate(ordered)}


def tradeoff_table(summary: Dict[str, Dict[str, Tuple[float, float]]]) -> str:
    models = list(summary)
    rmse_rank = rank({model: summary[model]["rmse"][0] for model in models})
    macro_rank = rank({model: summary[model]["macro_f1"][0] for model in models}, reverse=True)
    runtime_rank = rank({model: summary[model]["runtime_ms"][0] for model in models})
    memory_rank = rank({model: summary[model]["peak_cuda_memory_mb"][0] for model in models})
    lines = [
        "| Model | RMSE Rank | Macro-F1 Rank | Runtime Rank | Memory Rank | Overall Heuristic Score |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        score = rmse_rank[model] + macro_rank[model] + runtime_rank[model] + memory_rank[model]
        lines.append(f"| {model} | {rmse_rank[model]} | {macro_rank[model]} | {runtime_rank[model]} | {memory_rank[model]} | {score} |")
    return "\n".join(lines)


def conclusion(rows: Sequence[Dict[str, Any]], summary: Dict[str, Dict[str, Tuple[float, float]]]) -> str:
    mamba_rows = [row for row in rows if row["model_name"] == "Mamba"]
    if not mamba_rows:
        return "Mamba claims cannot be made from this run because real Mamba execution was not present."
    if not all(bool(row["benchmark_valid_for_claims"]) for row in mamba_rows):
        return "Mamba claims cannot be made from this run because fallback execution was used."
    mamba = summary.get("Mamba")
    transformer = summary.get("TransformerEncoder")
    if not mamba or not transformer:
        return "Mamba rows are valid, but the Mamba vs TransformerEncoder comparison requires both model summaries."
    classification_improved = (
        mamba["macro_f1"][0] > transformer["macro_f1"][0]
        or mamba["auc"][0] > transformer["auc"][0]
    )
    regression_improved = mamba["rmse"][0] < transformer["rmse"][0]
    efficiency_improved = (
        mamba["runtime_ms"][0] < transformer["runtime_ms"][0]
        and mamba["energy_joules_per_forward"][0] < transformer["energy_joules_per_forward"][0]
        and mamba["peak_cuda_memory_mb"][0] < transformer["peak_cuda_memory_mb"][0]
    )
    classification_text = (
        "Mamba improves over TransformerEncoder in classification-oriented metrics."
        if classification_improved
        else "Mamba does not improve over TransformerEncoder in classification-oriented metrics."
    )
    regression_text = (
        "Mamba improves regression error against TransformerEncoder in this run."
        if regression_improved
        else "Mamba does not improve regression error against TransformerEncoder in this run."
    )
    efficiency_text = (
        "Mamba improves the combined runtime, memory, and energy efficiency comparison against TransformerEncoder in this run."
        if efficiency_improved
        else "Mamba does not improve the combined runtime, memory, and energy efficiency comparison against TransformerEncoder in this run."
    )
    return f"{classification_text} {regression_text} {efficiency_text} This does not establish universal Mamba superiority."


def write_aggregate_model_outputs(rows: Sequence[Dict[str, Any]]) -> None:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["model_name"])].append(row)
    for model_name, model_rows in grouped.items():
        confusion_lines = [f"Model: {model_name}", "Rows=true class, columns=predicted class", ""]
        report_lines = [f"Model: {model_name}", ""]
        for row in model_rows:
            seed = int(row["seed"])
            confusion_lines.extend(
                [
                    f"Seed {seed}",
                    f"[[TN={int(float(row.get('TN', 0)))}, FP={int(float(row.get('FP', 0)))}],",
                    f" [FN={int(float(row.get('FN', 0)))}, TP={int(float(row.get('TP', 0)))}]]",
                    "",
                ]
            )
            report_lines.extend(
                [
                    f"Seed {seed}",
                    "Class | Precision | Recall | F1-score | Support",
                    "---|---:|---:|---:|---:",
                    f"0 | {float(row['class_0_precision']):.6f} | {float(row['class_0_recall']):.6f} | {float(row['class_0_f1']):.6f} | {int(float(row['class_0_support']))}",
                    f"1 | {float(row['class_1_precision']):.6f} | {float(row['class_1_recall']):.6f} | {float(row['class_1_f1']):.6f} | {int(float(row['class_1_support']))}",
                    f"accuracy: {float(row['accuracy']):.6f}",
                    f"macro avg f1: {float(row['macro_f1']):.6f}",
                    f"weighted avg f1: {float(row['weighted_f1']):.6f}",
                    "",
                ]
            )
        (RESULTS_DIR / f"confusion_matrix_{model_name}.txt").write_text("\n".join(confusion_lines), encoding="utf-8")
        (RESULTS_DIR / f"classification_report_{model_name}.txt").write_text("\n".join(report_lines), encoding="utf-8")


def write_report(
    rows: Sequence[Dict[str, Any]],
    cfg: SystemConfig,
    result_path: Path,
    class_audit_lines: Sequence[str],
    strict_mamba: bool,
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize_by_model(rows)
    mamba_rows = [row for row in rows if row["model_name"] in {"Mamba", "MambaFallback"}]
    mamba_status = "real mamba_ssm" if any(bool(row["uses_real_mamba"]) for row in mamba_rows) else "fallback or unavailable"
    text = f"""# {PROJECT_TITLE}

## Same-Dataset Open-Meteo Predictive Comparison

## Advisor Requirement

The primary comparison is Mamba vs TransformerEncoder on the same dataset, split, input window, target, training budget, and metrics. LSTM, GRU, and TCN are included as contextual literature-inspired baselines.

## Article Motivation

This project is motivated by the review article `{ARTICLE_TITLE}` by Yogesh H. Bhosale. The review organizes AI-driven meteorology around datasets, model families, core tasks, applications, and open challenges.

This implementation narrows that broad taxonomy into a controlled same-dataset comparison for tabular meteorological time-series forecasting and threshold-derived classification. The comparison directly addresses standardized metrics, model complexity, energy constraints, and accuracy-efficiency trade-offs.

## Dataset

- Dataset mode: {cfg.dataset_mode}
- Dataset name: {cfg.real_data_source if cfg.dataset_mode == "real" else "synthetic"}
- Regression target: {cfg.real_target_column if cfg.dataset_mode == "real" else "synthetic_sequence_target"}
- Features: temperature, humidity, wind speed, pressure
- Input window: {cfg.seq_len}
- Prediction horizon: {cfg.real_prediction_horizon if cfg.dataset_mode == "real" else 1}
- Chronological split: train={cfg.real_train_ratio}, validation={cfg.real_calibration_ratio}, test={cfg.real_test_ratio}
- Normalization: train-split statistics only, then applied to validation and test.

## Derived Classification Label Rule

Labels are threshold-derived risk labels computed from training-split weather quantiles and then frozen for validation and test splits. They are proxy labels for benchmark comparison, not verified event annotations.

## Leakage Audit

- Time-series rows are split chronologically.
- Feature scaling is fit only on the training split.
- Classification label thresholds are computed only from the training split.
- Classification decision thresholds are selected only on validation predictions and then frozen for test evaluation.

## Class Distribution and Weights

{chr(10).join(class_audit_lines)}

## Baseline Models

- LSTM recurrent sequence baseline
- GRU lightweight recurrent sequence baseline
- TCN temporal convolutional baseline
- TransformerEncoder attention-based baseline
- Mamba state-space sequence model

## Fair Comparison Protocol

- Same preprocessing and chronological split for every model.
- Same input tensor format for every model.
- Same regression target and threshold-derived classification labels.
- Same epoch budget and optimizer settings for every model.
- Classification thresholds are selected on calibration predictions only and then frozen for test evaluation.

## Regression Metrics

{table_from_summary(summary, ["mse", "mae", "rmse", "r2"], ["MSE", "MAE", "RMSE", "R2"])}

## Classification Metrics

{table_from_summary(summary, ["accuracy", "macro_f1", "weighted_f1", "auc", "class_0_f1", "class_1_f1"], ["Accuracy", "Macro-F1", "Weighted-F1", "AUC", "Class-0 F1", "Class-1 F1"])}

## Confusion Matrices

Per-model confusion matrices are saved under `outputs/results/confusion_matrix_<model_name>.txt`; per-seed files are saved under `outputs/results/confusion_matrix_<model_name>_seed_<seed>.txt`.

## Classification Reports

Per-model classification reports are saved under `outputs/results/classification_report_<model_name>.txt`; per-seed files are saved under `outputs/results/classification_report_<model_name>_seed_<seed>.txt`.

## Efficiency Metrics

{table_from_summary(summary, ["parameter_count", "runtime_ms", "peak_cuda_memory_mb", "energy_joules_per_forward", "throughput_samples_per_sec"], ["Params", "Runtime ms", "Peak CUDA Memory MB", "Energy J/Forward", "Throughput"])}

## Performance-Efficiency Trade-Off

The score below is heuristic and should not be read as a formal ranking criterion.

{tradeoff_table(summary)}

## Output Files

- Raw results: {result_path}
- Confusion matrices: outputs/results/confusion_matrix_<model_name>_seed_<seed>.txt
- Classification reports: outputs/results/classification_report_<model_name>_seed_<seed>.txt

## Mamba Validity

- Strict Mamba requested: {strict_mamba}
- Mamba execution status: {mamba_status}
- If `MambaFallback` appears, that row is a pipeline smoke-test only and is invalid for Mamba claims.

## Safe Conclusion

{conclusion(rows, summary)}

## Limitations

- Baselines are literature-inspired and are not exact reproductions of published methods.
- Open-Meteo default mode is a weather-only next-step prediction task.
- Threshold-derived risk labels are not verified event annotations.
- Results are dataset-specific and hardware-specific.
- Energy is reported only when NVML macro-system measurement is available.
- Fallback smoke-test rows are invalid for Mamba claims.
"""
    path = REPORTS_DIR / "same_dataset_comparison_report.md"
    path.write_text(text, encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=PROJECT_TITLE)
    parser.add_argument("--seeds", nargs="*", type=int, default=[42, 123, 2024, 2025, 777])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=CONFIG.batch_size)
    parser.add_argument("--dataset-mode", choices=("real", "synthetic"), default="real")
    parser.add_argument("--real-data-path", default=CONFIG.real_data_path)
    parser.add_argument("--seq-len", type=int, default=CONFIG.real_seq_len)
    parser.add_argument("--target-column", default=CONFIG.real_target_column)
    parser.add_argument(
        "--classification-label-rule",
        choices=("weather_quantile_risk", "target_temperature_extremes"),
        default="weather_quantile_risk",
    )
    parser.add_argument("--strict-mamba", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--measured-iters", type=int, default=20)
    return parser.parse_args()


def ensure_real_data_available(cfg: SystemConfig) -> None:
    if cfg.dataset_mode == "real" and not (PROJECT_ROOT / cfg.real_data_path).exists():
        raise FileNotFoundError(
            "Prepared real data file not found. Run:\n"
            "python scripts/download_real_data.py --source open_meteo\n"
            "python scripts/prepare_real_data.py"
        )


def run_comparison(args: argparse.Namespace) -> List[Dict[str, Any]]:
    seeds = [42] if args.smoke_test else args.seeds
    epochs = 1 if args.smoke_test else args.epochs
    measured_iters = 2 if args.smoke_test else args.measured_iters
    if args.classification_label_rule != "weather_quantile_risk":
        raise ValueError(
            "Only weather_quantile_risk is implemented in the current real-data pipeline. "
            "It uses training-split quantiles for temperature, wind speed, pressure, and optional precipitation."
        )
    cfg = replace(
        CONFIG,
        dataset_mode=args.dataset_mode,
        real_data_path=args.real_data_path,
        real_data_source="open_meteo",
        real_target_type="weather_only",
        real_target_column=args.target_column,
        real_seq_len=args.seq_len,
        batch_size=args.batch_size,
        epochs=epochs,
        local_cpu_smoke_mode=args.force_cpu or not torch.cuda.is_available(),
    )
    ensure_real_data_available(cfg)
    device = get_device(args.force_cpu)
    print(f"Device: {device}")
    rows: List[Dict[str, Any]] = []
    nvml, nvml_handle = init_nvml(device)
    class_audit_lines: List[str] = []
    for seed in seeds:
        seed_cfg = replace(cfg, seed=seed)
        set_seed(seed)
        train_dataset, calibration_dataset, test_dataset = create_datasets(seed_cfg)
        if args.smoke_test:
            train_dataset = limited_dataset(train_dataset, 256)
            calibration_dataset = limited_dataset(calibration_dataset, 128)
            test_dataset = limited_dataset(test_dataset, 128)
        labels = labels_from_dataset(train_dataset)
        class_weights = compute_class_weights_from_labels(labels, seed_cfg.num_classes)
        counts = torch.bincount(labels, minlength=seed_cfg.num_classes).tolist()
        class_audit_lines.append(
            f"- Seed {seed}: train class counts={counts}, class weights={[round(float(value), 6) for value in class_weights.tolist()]}"
        )
        train_loader, calibration_loader, test_loader = make_loaders(train_dataset, calibration_dataset, test_dataset, seed_cfg)
        print(
            f"Seed {seed} | train={len(train_dataset)} calibration={len(calibration_dataset)} test={len(test_dataset)} | "
            f"class_counts={torch.bincount(labels, minlength=seed_cfg.num_classes).tolist()}"
        )
        for model_name in MODEL_NAMES:
            rows.append(
                run_model_seed(
                    model_name,
                    seed,
                    seed_cfg,
                    train_loader,
                    calibration_loader,
                    test_loader,
                    class_weights,
                    device,
                    epochs,
                    measured_iters,
                    nvml,
                    nvml_handle,
                    args.strict_mamba,
                    args.classification_label_rule,
                )
            )
    result_path = write_results_csv(rows)
    write_aggregate_model_outputs(rows)
    report_path = write_report(rows, cfg, result_path, class_audit_lines, args.strict_mamba)
    print(f"Raw comparison CSV: {result_path}")
    print(f"Comparison report: {report_path}")
    print(conclusion(rows, summarize_by_model(rows)))
    return rows


def main() -> None:
    try:
        run_comparison(parse_args())
    except Exception as error:
        print(f"Same-dataset comparison failed: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
