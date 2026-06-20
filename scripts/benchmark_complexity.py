"""Complexity benchmark: Mamba sequence model vs Transformer baseline."""

import argparse
import csv
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CONFIG, SystemConfig
from model import FALLBACK_WARNING, MAMBA_INSTALL_MESSAGE, Mamba, MeteorologySequenceModel
try:
    from benchmark_utils import ParameterAudit, count_trainable_parameters, parameter_audit
except ImportError:
    from scripts.benchmark_utils import ParameterAudit, count_trainable_parameters, parameter_audit


SEQUENCE_LENGTHS: Tuple[int, ...] = (24, 48, 96, 192, 384, 768, 1024)
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


class TransformerMeteorologyBaseline(nn.Module):
    def __init__(self, cfg: SystemConfig) -> None:
        super().__init__()
        input_dim = cfg.num_locations * cfg.num_features
        num_heads = 4 if cfg.hidden_dim % 4 == 0 else 1
        self.cfg = cfg
        self.input_projection = nn.Sequential(nn.Linear(input_dim, cfg.hidden_dim), nn.LayerNorm(cfg.hidden_dim), nn.SiLU())
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=num_heads,
            dim_feedforward=getattr(cfg, "transformer_dim_feedforward", 2 * cfg.hidden_dim),
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.num_blocks)
        self.final_norm = nn.LayerNorm(cfg.hidden_dim)
        self.regression_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim // 2, 1),
        )
        self.classification_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim // 2, cfg.num_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, num_locations, num_features = x.shape
        x = x.reshape(batch_size, seq_len, num_locations * num_features)
        x = self.input_projection(x)
        x = self.encoder(x)
        x = self.final_norm(x)
        pooled = (x[:, -1, :] + x.mean(dim=1) + x.amax(dim=1)) / 3.0
        return self.regression_head(pooled), self.classification_head(pooled)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation for meteorological tabular sequences.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--measured-iters", type=int, default=50)
    parser.add_argument("--max-seq-len", type=int, default=max(SEQUENCE_LENGTHS))
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--strict-mamba", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def select_device(force_cpu: bool) -> torch.device:
    if force_cpu or os.environ.get("FORCE_CPU", "0") == "1":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(name: str) -> torch.dtype:
    return torch.bfloat16 if name == "bfloat16" else torch.float16


def autocast_enabled(device: torch.device, use_amp: bool) -> bool:
    return use_amp and device.type == "cuda"


def describe_device(device: torch.device, amp_enabled: bool, dtype_name: str) -> List[str]:
    lines = [
        f"PyTorch version: {torch.__version__}",
        f"CUDA available: {torch.cuda.is_available()}",
        f"Selected device: {device}",
        f"mamba-ssm importable: {Mamba is not None}",
        f"AMP enabled: {amp_enabled}",
        f"AMP dtype: {dtype_name}",
    ]
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        lines.append(f"GPU name: {props.name}")
        lines.append(f"Total VRAM MB: {props.total_memory / (1024.0 * 1024.0):.2f}")
    return lines


def count_parameters(model: nn.Module) -> int:
    return count_trainable_parameters(model)


def make_model(model_name: str, cfg: SystemConfig) -> nn.Module:
    if model_name == "Mamba":
        return MeteorologySequenceModel(cfg)
    if model_name == "Transformer":
        return TransformerMeteorologyBaseline(cfg)
    raise ValueError(f"Unknown model_name={model_name}")


def enforce_parameter_equalization(device: torch.device, use_amp: bool, dtype_name: str) -> ParameterAudit:
    cfg = replace(CONFIG, use_amp=use_amp, amp_dtype=dtype_name, local_cpu_smoke_mode=(device.type != "cuda" or Mamba is None))
    mamba_model = make_model("Mamba", cfg).to(device)
    transformer_model = make_model("Transformer", cfg).to(device)
    audit = parameter_audit(
        mamba_model,
        transformer_model,
        tolerance=getattr(CONFIG, "benchmark_parameter_tolerance", 0.05),
    )
    print(audit.audit_line)
    try:
        if getattr(mamba_model, "model_kind", "") == "MambaFallback":
            print(FALLBACK_WARNING)
            print("Fallback smoke-test only. Not valid for runtime, memory, or energy claims.")
            return audit
        if not audit.parameter_audit_passed:
            raise ValueError(
                "Parameter equalization failed.\n"
                f"Mamba Params: {audit.mamba_param_count}\n"
                f"Transformer Params: {audit.transformer_param_count}\n"
                f"Absolute Diff: {audit.param_diff_abs}\n"
                f"Percentage Diff: {audit.param_diff_pct:.2f}%\n"
                f"Allowed Tolerance: {audit.param_tolerance_pct:.2f}%\n"
                "Recommendation: adjust d_model, hidden_dim, or number of layers before making efficiency claims."
            )
        return audit
    finally:
        del mamba_model, transformer_model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return math.nan, math.nan
    mean_value = sum(values) / len(values)
    if len(values) == 1:
        return mean_value, 0.0
    variance = sum((value - mean_value) ** 2 for value in values) / (len(values) - 1)
    return mean_value, math.sqrt(variance)


def forward_once(model: nn.Module, x: torch.Tensor, device: torch.device, use_amp: bool, dtype_name: str) -> None:
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=amp_dtype(dtype_name), enabled=autocast_enabled(device, use_amp)):
            model(x)


def measure_cpu(model: nn.Module, x: torch.Tensor, warmup_iters: int, measured_iters: int) -> Tuple[float, float]:
    for _ in range(warmup_iters):
        forward_once(model, x, torch.device("cpu"), False, "float16")
    timings = []
    for _ in range(measured_iters):
        start = time.perf_counter()
        forward_once(model, x, torch.device("cpu"), False, "float16")
        timings.append((time.perf_counter() - start) * 1000.0)
    return mean_std(timings)


def measure_cuda(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device,
    warmup_iters: int,
    measured_iters: int,
    use_amp: bool,
    dtype_name: str,
) -> Tuple[float, float, float]:
    for _ in range(warmup_iters):
        forward_once(model, x, device, use_amp, dtype_name)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    timings = []
    for _ in range(measured_iters):
        start_event.record()
        forward_once(model, x, device, use_amp, dtype_name)
        end_event.record()
        torch.cuda.synchronize(device)
        timings.append(float(start_event.elapsed_time(end_event)))
    peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    mean_ms, std_ms = mean_std(timings)
    return mean_ms, std_ms, peak_memory_mb


def benchmark_one(
    requested_model: str,
    cfg: SystemConfig,
    seq_len: int,
    batch_size: int,
    warmup_iters: int,
    measured_iters: int,
    device: torch.device,
    use_amp: bool,
    dtype_name: str,
) -> Dict[str, Any]:
    model: Optional[nn.Module] = None
    actual_model = requested_model
    complexity = "O(N^2)" if requested_model == "Transformer" else "O(N)"
    uses_real_mamba = False
    try:
        model = make_model(requested_model, cfg).to(device)
        model.eval()
        uses_real_mamba = bool(getattr(model, "uses_real_mamba", False)) if requested_model == "Mamba" else False
        if requested_model == "Mamba" and not uses_real_mamba:
            actual_model = "MambaFallback"
            complexity = "not_claimed"
            print(FALLBACK_WARNING)
        parameter_count = count_parameters(model)
        x = torch.randn(batch_size, seq_len, cfg.num_locations, cfg.num_features, device=device)
        if device.type == "cuda":
            mean_ms, std_ms, peak_memory_mb = measure_cuda(model, x, device, warmup_iters, measured_iters, use_amp, dtype_name)
        else:
            mean_ms, std_ms = measure_cpu(model, x, warmup_iters, measured_iters)
            peak_memory_mb = math.nan
        status = "ok" if actual_model != "MambaFallback" else "fallback_invalid_for_claims"
    except RuntimeError as error:
        status = "oom" if "out of memory" in str(error).lower() else "failed"
        actual_model = requested_model
        complexity = "O(N^2)" if requested_model == "Transformer" else "O(N)"
        mean_ms = math.nan
        std_ms = math.nan
        peak_memory_mb = math.nan
        parameter_count = count_parameters(model) if model is not None else 0
        if device.type == "cuda":
            torch.cuda.empty_cache()
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "model": actual_model,
        "model_name": actual_model,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "runtime_ms": mean_ms,
        "forward_time_mean_ms": mean_ms,
        "forward_time_std_ms": std_ms,
        "peak_cuda_memory_mb": peak_memory_mb,
        "parameter_count": parameter_count,
        "theoretical_complexity_label": complexity,
        "status": status,
        "uses_real_mamba": uses_real_mamba,
        "device": str(device),
        "amp_enabled": autocast_enabled(device, use_amp),
        "amp_dtype": dtype_name,
    }


def write_csv(rows: Sequence[Dict[str, Any]]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "complexity_benchmark.csv"
    columns = [
        "model",
        "model_name",
        "seq_len",
        "batch_size",
        "runtime_ms",
        "forward_time_mean_ms",
        "forward_time_std_ms",
        "peak_cuda_memory_mb",
        "parameter_count",
        "theoretical_complexity_label",
        "status",
        "uses_real_mamba",
        "device",
        "amp_enabled",
        "amp_dtype",
        "mamba_param_count",
        "transformer_param_count",
        "param_diff_abs",
        "param_diff_pct",
        "param_tolerance_pct",
        "parameter_audit_passed",
        "benchmark_valid_for_claims",
    ]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in columns})
    return path


def valid_xy(rows: Sequence[Dict[str, Any]], model_name: str, metric: str) -> Tuple[List[int], List[float]]:
    x_values, y_values = [], []
    for row in rows:
        if row["model"] != model_name or row["status"] not in {"ok", "fallback_invalid_for_claims", "invalid_fallback"}:
            continue
        value = float(row[metric])
        if not math.isnan(value):
            x_values.append(int(row["seq_len"]))
            y_values.append(value)
    return x_values, y_values


def plot_metric(rows: Sequence[Dict[str, Any]], metric: str, ylabel: str, filename: str, loglog: bool = False) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plotted = False
    for model_name in ("Mamba", "MambaFallback", "Transformer"):
        x_values, y_values = valid_xy(rows, model_name, metric)
        if x_values:
            plot_fn = plt.loglog if loglog else plt.plot
            plot_fn(x_values, y_values, marker="o", label=model_name)
            plotted = True
    plt.xlabel("seq_len")
    plt.ylabel(ylabel)
    plt.title(ylabel if plotted else f"{ylabel} unavailable")
    if plotted:
        plt.legend()
    else:
        plt.text(0.5, 0.5, f"{ylabel} unavailable", ha="center", va="center", transform=plt.gca().transAxes)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / filename, dpi=160)
    plt.close()


def format_float(value: Any, digits: int = 4) -> str:
    numeric = float(value)
    return "NA" if math.isnan(numeric) else f"{numeric:.{digits}f}"


def markdown_table(rows: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "| Model | Seq Len | Status | Real Mamba | Mean ms | Std ms | CUDA MB | Params | Complexity |",
        "|---|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['seq_len']} | {row['status']} | {row['uses_real_mamba']} | "
            f"{format_float(row['forward_time_mean_ms'])} | {format_float(row['forward_time_std_ms'])} | "
            f"{format_float(row['peak_cuda_memory_mb'])} | {row['parameter_count']} | {row['theoretical_complexity_label']} |"
        )
    return "\n".join(lines)


def compare_longest(rows: Sequence[Dict[str, Any]], metric: str) -> Optional[bool]:
    mamba_rows = {int(row["seq_len"]): row for row in rows if row["model"] == "Mamba" and row["status"] == "ok"}
    transformer_rows = {int(row["seq_len"]): row for row in rows if row["model"] == "Transformer" and row["status"] == "ok"}
    common = sorted(set(mamba_rows).intersection(transformer_rows))
    if not common:
        return None
    last = common[-1]
    left = float(mamba_rows[last][metric])
    right = float(transformer_rows[last][metric])
    if math.isnan(left) or math.isnan(right):
        return None
    return left < right


def longest_common_values(rows: Sequence[Dict[str, Any]], metric: str) -> Optional[Tuple[int, float, float]]:
    mamba_rows = {int(row["seq_len"]): row for row in rows if row["model"] == "Mamba" and row["status"] == "ok"}
    transformer_rows = {int(row["seq_len"]): row for row in rows if row["model"] == "Transformer" and row["status"] == "ok"}
    common = sorted(set(mamba_rows).intersection(transformer_rows))
    if not common:
        return None
    last = common[-1]
    mamba_value = float(mamba_rows[last][metric])
    transformer_value = float(transformer_rows[last][metric])
    if math.isnan(mamba_value) or math.isnan(transformer_value):
        return None
    return last, mamba_value, transformer_value


def memory_finding_text(rows: Sequence[Dict[str, Any]]) -> str:
    values = longest_common_values(rows, "peak_cuda_memory_mb")
    if values is None:
        return "Peak CUDA memory comparison unavailable."
    seq_len, mamba_memory, transformer_memory = values
    ratio = transformer_memory / (mamba_memory + 1.0e-12)
    if mamba_memory < transformer_memory:
        headline = "GPU memory efficiency supported: Mamba used less peak CUDA memory than Transformer at the longest common sequence length."
    else:
        headline = "GPU memory efficiency NOT supported: Mamba used more peak CUDA memory than Transformer at the longest common sequence length."
    return (
        f"{headline}\n"
        f"Longest common seq_len = {seq_len}\n"
        f"Mamba peak CUDA memory MB = {mamba_memory:.4f}\n"
        f"Transformer peak CUDA memory MB = {transformer_memory:.4f}\n"
        f"Memory ratio Transformer/Mamba = {ratio:.6f}"
    )


def parameter_audit_text(rows: Sequence[Dict[str, Any]]) -> str:
    for row in rows:
        if "mamba_param_count" in row:
            return (
                "[AUDIT] Mamba Params: "
                f"{row['mamba_param_count']} | Transformer Params: {row['transformer_param_count']} | "
                f"Diff: {float(row['param_diff_pct']):.2f}%\n\n"
                f"- Absolute parameter diff: {row['param_diff_abs']}\n"
                f"- Allowed tolerance: {float(row['param_tolerance_pct']):.2f}%\n"
                f"- Parameter audit passed: {row['parameter_audit_passed']}"
            )
    return "[AUDIT] Parameter audit unavailable."


def write_report(rows: Sequence[Dict[str, Any]], device_lines: Sequence[str], sequence_lengths: Sequence[int], args: argparse.Namespace) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    real_used = any(row["model"] == "Mamba" and row["uses_real_mamba"] for row in rows)
    fallback_used = any(row["model"] == "MambaFallback" for row in rows)
    runtime_better = compare_longest(rows, "forward_time_mean_ms")
    memory_better = compare_longest(rows, "peak_cuda_memory_mb")
    text = f"""# Synthetic Long-Sequence Mamba vs TransformerEncoder Efficiency Benchmark

## Benchmark Setup

- Batch size: {args.batch_size}
- Sequence lengths: {list(sequence_lengths)}
- AMP enabled: {args.amp}
- AMP dtype: {args.amp_dtype}
- Strict Mamba: {args.strict_mamba}
- Input data: synthetic random tensors for architecture scaling, not dataset accuracy.

## Device Details

{chr(10).join(f'- {line}' for line in device_lines)}

## Parameter Audit

{parameter_audit_text(rows)}

## Results

{markdown_table(rows)}

## Interpretation

Mamba was evaluated as a linear-time sequence-processing alternative to
Transformer self-attention. Real Mamba used: {real_used}. CPU/smoke fallback
used: {fallback_used}.

If fallback was used, those rows are not valid Mamba benchmark results and are
labeled `MambaFallback` with `not_claimed` complexity.

Mamba faster than Transformer at the longest common measured sequence length:
{runtime_better}.

Mamba lower peak CUDA memory than Transformer at the longest common measured
sequence length: {memory_better}.

{memory_finding_text(rows)}

Runtime efficiency and memory efficiency are evaluated separately. In this
measured synthetic benchmark, the long-sequence runtime and peak CUDA memory
conclusions are determined only by the longest common sequence length. These
conclusions are hardware-specific and benchmark-specific. If future
measurements differ, report the measured values directly.

Runtime efficiency is supported only when measured Mamba runtime is lower than
Transformer. GPU memory efficiency is supported only when measured peak CUDA
memory is lower for Mamba. This synthetic benchmark is not a deployment
benchmark.

Suggested Colab commands:

```bash
python scripts/benchmark_complexity.py --batch-size 8 --max-seq-len 1024 --strict-mamba
python scripts/benchmark_complexity.py --batch-size 16 --max-seq-len 768 --strict-mamba --amp --amp-dtype float16
```
"""
    path = REPORTS_DIR / "complexity_report.md"
    path.write_text(text, encoding="utf-8")
    return path


def run_benchmark(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.smoke_test:
        args.force_cpu = True
        args.batch_size = 1
        args.max_seq_len = min(args.max_seq_len, 96)
        args.warmup_iters = 1
        args.measured_iters = 2
    device = select_device(args.force_cpu)
    if args.strict_mamba and (device.type != "cuda" or Mamba is None):
        raise RuntimeError(
            "strict Mamba benchmark requested, but real mamba_ssm is unavailable. "
            "Fallback is invalid for scientific claims."
        )
    amp_active = autocast_enabled(device, args.amp)
    device_lines = describe_device(device, amp_active, args.amp_dtype)
    for line in device_lines:
        print(line)
    parameter_metadata = enforce_parameter_equalization(device, args.amp, args.amp_dtype)
    print(
        f"Trainable parameters: Mamba={parameter_metadata.mamba_param_count}, "
        f"Transformer={parameter_metadata.transformer_param_count}"
    )
    if device.type != "cuda" or Mamba is None:
        print(FALLBACK_WARNING)
    sequence_lengths = [seq_len for seq_len in SEQUENCE_LENGTHS if seq_len <= args.max_seq_len]
    rows: List[Dict[str, Any]] = []
    for seq_len in sequence_lengths:
        print(f"\nseq_len={seq_len}")
        for requested_model in ("Mamba", "Transformer"):
            cfg = replace(
                CONFIG,
                seq_len=seq_len,
                use_amp=args.amp,
                amp_dtype=args.amp_dtype,
                local_cpu_smoke_mode=(requested_model == "Mamba" and (device.type == "cpu" or Mamba is None)),
            )
            print(f"  benchmarking {requested_model}...", flush=True)
            row = benchmark_one(requested_model, cfg, seq_len, args.batch_size, args.warmup_iters, args.measured_iters, device, args.amp, args.amp_dtype)
            row.update(parameter_metadata.as_row_metadata())
            row["benchmark_valid_for_claims"] = bool(
                row["status"] == "ok"
                and row["parameter_audit_passed"]
                and device.type == "cuda"
                and (row["model"] != "Mamba" or row["uses_real_mamba"])
            )
            rows.append(row)
            print(
                f"    model={row['model']} status={row['status']} real_mamba={row['uses_real_mamba']} "
                f"mean_ms={format_float(row['forward_time_mean_ms'])} memory_mb={format_float(row['peak_cuda_memory_mb'])}"
            )
    csv_path = write_csv(rows)
    plot_metric(rows, "forward_time_mean_ms", "Forward Runtime Mean ms", "complexity_runtime.png")
    plot_metric(rows, "peak_cuda_memory_mb", "Peak CUDA Memory MB", "complexity_memory.png")
    plot_metric(rows, "forward_time_mean_ms", "Forward Runtime Mean ms (log-log)", "complexity_runtime_loglog.png", loglog=True)
    report_path = write_report(rows, device_lines, sequence_lengths, args)
    print(f"\nComplexity CSV: {csv_path}")
    print(f"Complexity report: {report_path}")
    print(f"Mamba faster than Transformer at longest common length: {compare_longest(rows, 'forward_time_mean_ms')}")
    print(f"Mamba lower peak CUDA memory than Transformer: {compare_longest(rows, 'peak_cuda_memory_mb')}")
    print(memory_finding_text(rows))
    if any(row["model"] == "MambaFallback" for row in rows):
        print(FALLBACK_WARNING)
        print("Fallback smoke-test only. Not valid for runtime, memory, or energy claims.")
    return rows


def main() -> None:
    run_benchmark(parse_args())


if __name__ == "__main__":
    main()
