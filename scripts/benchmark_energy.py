"""GPU energy benchmark for Mamba and Transformer inference."""

import argparse
import csv
import math
import os
import sys
import threading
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

try:
    import pynvml
except Exception:
    pynvml = None


REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
SEQUENCE_LENGTHS: Tuple[int, ...] = (24, 48, 96, 192, 384, 768, 1024)
DEFAULT_BATCH_SIZES: Tuple[int, ...] = (8, 16, 32)
UNAVAILABLE = "unavailable"
ENERGY_DISCLAIMER = (
    "DISCLAIMER: Energy metrics reported are macro-system power estimates polled via NVML. "
    "These include auxiliary hardware power draw (cooling, memory controllers) and are not "
    "micro-architectural kernel profiles. Precision is limited to coarse polling intervals."
)
POWER_ENERGY_COLUMNS = {
    "avg_power_watt",
    "peak_power_watt",
    "total_energy_joule",
    "energy_per_forward_joule",
    "energy_per_sample_joule",
    "energy_joules_per_forward",
}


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


class NvmlPowerMeter:
    def __init__(self, device_index: int, sample_interval_s: float) -> None:
        self.available = False
        self.reason = ""
        self.samples_watt: List[float] = []
        self.sample_interval_s = sample_interval_s
        self._handle: Any = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        if pynvml is None:
            self.reason = "pynvml/nvidia-ml-py is not installed"
            return
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self.available = True
        except Exception as error:
            self.reason = f"NVML initialization failed: {error}"

    def read_power_watt(self) -> float:
        if not self.available or self._handle is None:
            return math.nan
        return float(pynvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0

    def start(self) -> None:
        self.samples_watt = []
        if not self.available:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.available:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        try:
            self.samples_watt.append(self.read_power_watt())
        except Exception:
            pass

    def shutdown(self) -> None:
        if pynvml is None:
            return
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                value = self.read_power_watt()
                if not math.isnan(value):
                    self.samples_watt.append(value)
            except Exception:
                pass
            time.sleep(self.sample_interval_s)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation for meteorological tabular sequences.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--measured-iters", type=int, default=100)
    parser.add_argument("--max-seq-len", type=int, default=max(SEQUENCE_LENGTHS))
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--strict-mamba", action="store_true")
    parser.add_argument("--power-sample-interval-s", type=float, default=0.01)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def resolve_batch_sizes(args: argparse.Namespace) -> List[int]:
    if args.batch_size is not None:
        return [args.batch_size]
    if args.batch_sizes is not None:
        return list(args.batch_sizes)
    return list(DEFAULT_BATCH_SIZES)


def select_device(force_cpu: bool) -> torch.device:
    if force_cpu or os.environ.get("FORCE_CPU", "0") == "1":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(name: str) -> torch.dtype:
    return torch.bfloat16 if name == "bfloat16" else torch.float16


def autocast_enabled(device: torch.device, use_amp: bool) -> bool:
    return use_amp and device.type == "cuda"


def describe_device(device: torch.device, meter: Optional[NvmlPowerMeter], amp_enabled: bool, dtype_name: str) -> List[str]:
    lines = [
        f"PyTorch version: {torch.__version__}",
        f"CUDA available: {torch.cuda.is_available()}",
        f"Selected device: {device}",
        f"mamba-ssm importable: {Mamba is not None}",
        f"NVML available: {bool(meter is not None and meter.available)}",
        f"AMP enabled: {amp_enabled}",
        f"AMP dtype: {dtype_name}",
    ]
    if meter is not None and not meter.available:
        lines.append(f"NVML reason: {meter.reason}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        lines.append(f"GPU name: {props.name}")
        lines.append(f"Total VRAM MB: {props.total_memory / (1024.0 * 1024.0):.2f}")
    return lines


def make_model(model_name: str, cfg: SystemConfig) -> nn.Module:
    if model_name == "Mamba":
        return MeteorologySequenceModel(cfg)
    if model_name == "Transformer":
        return TransformerMeteorologyBaseline(cfg)
    raise ValueError(f"Unknown model_name={model_name}")


def count_parameters(model: nn.Module) -> int:
    return count_trainable_parameters(model)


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


def csv_value(column: str, value: Any) -> Any:
    if column not in POWER_ENERGY_COLUMNS:
        return value
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if math.isnan(numeric) else f"{numeric:.2f}"


def forward_once(model: nn.Module, x: torch.Tensor, device: torch.device, use_amp: bool, dtype_name: str) -> None:
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=amp_dtype(dtype_name), enabled=autocast_enabled(device, use_amp)):
            model(x)


def measure_cpu(model: nn.Module, x: torch.Tensor, warmup_iters: int, measured_iters: int) -> Dict[str, float]:
    for _ in range(warmup_iters):
        forward_once(model, x, torch.device("cpu"), False, "float16")
    timings = []
    start_unix = time.time()
    start_perf = time.perf_counter()
    for _ in range(measured_iters):
        iteration_start = time.perf_counter()
        forward_once(model, x, torch.device("cpu"), False, "float16")
        timings.append((time.perf_counter() - iteration_start) * 1000.0)
    elapsed = time.perf_counter() - start_perf
    end_unix = time.time()
    mean_ms, std_ms = mean_std(timings)
    return {
        "runtime_mean_ms": mean_ms,
        "runtime_std_ms": std_ms,
        "peak_cuda_memory_mb": math.nan,
        "avg_power_watt": math.nan,
        "peak_power_watt": math.nan,
        "total_energy_joule": math.nan,
        "energy_per_forward_joule": math.nan,
        "start_time_unix": start_unix,
        "end_time_unix": end_unix,
        "elapsed_time_s": elapsed,
    }


def measure_cuda(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device,
    meter: Optional[NvmlPowerMeter],
    warmup_iters: int,
    measured_iters: int,
    use_amp: bool,
    dtype_name: str,
) -> Dict[str, float]:
    for _ in range(warmup_iters):
        forward_once(model, x, device, use_amp, dtype_name)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    timings = []
    if meter is not None:
        meter.start()
    start_unix = time.time()
    start_perf = time.perf_counter()
    for _ in range(measured_iters):
        start_event.record()
        forward_once(model, x, device, use_amp, dtype_name)
        end_event.record()
        torch.cuda.synchronize(device)
        timings.append(float(start_event.elapsed_time(end_event)))
    elapsed = time.perf_counter() - start_perf
    end_unix = time.time()
    if meter is not None:
        meter.stop()
    peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    mean_ms, std_ms = mean_std(timings)
    samples = meter.samples_watt if meter is not None and meter.available else []
    if samples:
        avg_power = sum(samples) / len(samples)
        total_energy = avg_power * elapsed
        energy_per_forward = total_energy / measured_iters
        peak_power = max(samples)
    else:
        avg_power = math.nan
        total_energy = math.nan
        energy_per_forward = math.nan
        peak_power = math.nan
    return {
        "runtime_mean_ms": mean_ms,
        "runtime_std_ms": std_ms,
        "peak_cuda_memory_mb": peak_memory_mb,
        "avg_power_watt": avg_power,
        "peak_power_watt": peak_power,
        "total_energy_joule": total_energy,
        "energy_per_forward_joule": energy_per_forward,
        "start_time_unix": start_unix,
        "end_time_unix": end_unix,
        "elapsed_time_s": elapsed,
    }


def unavailable_metrics() -> Dict[str, float]:
    now = time.time()
    return {
        "runtime_mean_ms": math.nan,
        "runtime_std_ms": math.nan,
        "peak_cuda_memory_mb": math.nan,
        "avg_power_watt": math.nan,
        "peak_power_watt": math.nan,
        "total_energy_joule": math.nan,
        "energy_per_forward_joule": math.nan,
        "start_time_unix": now,
        "end_time_unix": now,
        "elapsed_time_s": math.nan,
    }


def benchmark_one(
    requested_model: str,
    cfg: SystemConfig,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    meter: Optional[NvmlPowerMeter],
    warmup_iters: int,
    measured_iters: int,
    use_amp: bool,
    dtype_name: str,
) -> Dict[str, Any]:
    model: Optional[nn.Module] = None
    actual_model = requested_model
    uses_real_mamba = False
    try:
        model = make_model(requested_model, cfg).to(device)
        model.eval()
        uses_real_mamba = bool(getattr(model, "uses_real_mamba", False)) if requested_model == "Mamba" else False
        if requested_model == "Mamba" and not uses_real_mamba:
            actual_model = "MambaFallback"
            print(FALLBACK_WARNING)
        parameter_count = count_parameters(model)
        x = torch.randn(batch_size, seq_len, cfg.num_locations, cfg.num_features, device=device)
        metrics = measure_cuda(model, x, device, meter, warmup_iters, measured_iters, use_amp, dtype_name) if device.type == "cuda" else measure_cpu(model, x, warmup_iters, measured_iters)
        status = "ok" if actual_model != "MambaFallback" else "fallback_invalid_for_claims"
    except RuntimeError as error:
        status = "oom" if "out of memory" in str(error).lower() else "failed"
        parameter_count = count_parameters(model) if model is not None else 0
        metrics = unavailable_metrics()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    energy_per_forward = float(metrics["energy_per_forward_joule"])
    energy_per_sample = energy_per_forward / batch_size if not math.isnan(energy_per_forward) else math.nan
    return {
        "model": actual_model,
        "model_name": actual_model,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "runtime_ms": metrics["runtime_mean_ms"],
        "runtime_mean_ms": metrics["runtime_mean_ms"],
        "runtime_std_ms": metrics["runtime_std_ms"],
        "peak_cuda_memory_mb": metrics["peak_cuda_memory_mb"],
        "avg_power_watt": metrics["avg_power_watt"],
        "peak_power_watt": metrics["peak_power_watt"],
        "total_energy_joule": metrics["total_energy_joule"],
        "energy_per_forward_joule": metrics["energy_per_forward_joule"],
        "energy_per_sample_joule": energy_per_sample,
        "status": status,
        "uses_real_mamba": uses_real_mamba,
        "device": str(device),
        "amp_enabled": autocast_enabled(device, use_amp),
        "amp_dtype": dtype_name,
        "parameter_count": parameter_count,
        "start_time_unix": metrics["start_time_unix"],
        "end_time_unix": metrics["end_time_unix"],
        "elapsed_time_s": metrics["elapsed_time_s"],
        "energy_status": "measured" if not math.isnan(float(metrics["energy_per_forward_joule"])) else UNAVAILABLE,
    }


def write_csv(rows: Sequence[Dict[str, Any]]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "energy_benchmark.csv"
    columns = [
        "model",
        "model_name",
        "seq_len",
        "batch_size",
        "runtime_ms",
        "runtime_mean_ms",
        "runtime_std_ms",
        "peak_cuda_memory_mb",
        "avg_power_watt",
        "peak_power_watt",
        "total_energy_joule",
        "energy_per_forward_joule",
        "energy_per_sample_joule",
        "status",
        "uses_real_mamba",
        "device",
        "amp_enabled",
        "amp_dtype",
        "parameter_count",
        "start_time_unix",
        "end_time_unix",
        "elapsed_time_s",
        "energy_status",
        "mamba_param_count",
        "transformer_param_count",
        "param_diff_abs",
        "param_diff_pct",
        "param_tolerance_pct",
        "parameter_audit_passed",
        "energy_joules_per_forward",
        "benchmark_valid_for_claims",
    ]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(column, row[column]) for column in columns})
    return path


def valid_xy(rows: Sequence[Dict[str, Any]], model_name: str, batch_size: int, metric: str) -> Tuple[List[int], List[float]]:
    xs, ys = [], []
    for row in rows:
        if row["model"] != model_name or int(row["batch_size"]) != batch_size or row["status"] not in {"ok", "fallback_invalid_for_claims", "invalid_fallback"}:
            continue
        value = float(row[metric])
        if not math.isnan(value):
            xs.append(int(row["seq_len"]))
            ys.append(value)
    return xs, ys


def plot_metric(rows: Sequence[Dict[str, Any]], batch_sizes: Sequence[int], metric: str, ylabel: str, filename: str, unavailable_title: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plotted = False
    for batch_size in batch_sizes:
        for model_name in ("Mamba", "MambaFallback", "Transformer"):
            xs, ys = valid_xy(rows, model_name, batch_size, metric)
            if xs:
                plt.plot(xs, ys, marker="o", label=f"{model_name} b{batch_size}")
                plotted = True
    plt.xlabel("seq_len")
    plt.ylabel(ylabel)
    plt.title(ylabel if plotted else unavailable_title)
    if plotted:
        plt.legend(fontsize=8)
    else:
        plt.text(0.5, 0.5, unavailable_title, ha="center", va="center", transform=plt.gca().transAxes)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / filename, dpi=160)
    plt.close()


def make_plots(rows: Sequence[Dict[str, Any]], batch_sizes: Sequence[int]) -> None:
    plot_metric(rows, batch_sizes, "runtime_mean_ms", "Runtime mean ms", "energy_runtime.png", "Runtime unavailable")
    plot_metric(rows, batch_sizes, "energy_per_forward_joule", "Energy per forward joule", "energy_per_forward.png", "GPU energy unavailable: CUDA/NVML required")
    plot_metric(rows, batch_sizes, "energy_per_sample_joule", "Energy per sample joule", "energy_per_sample.png", "GPU energy unavailable: CUDA/NVML required")


def format_float(value: Any, digits: int = 2) -> str:
    numeric = float(value)
    return "NA" if math.isnan(numeric) else f"{numeric:.{digits}f}"


def markdown_table(rows: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "| Model | Batch | Seq Len | Status | Real Mamba | Runtime ms | CUDA MB | Avg W | Peak W | J/Forward | J/Sample |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['batch_size']} | {row['seq_len']} | {row['status']} | {row['uses_real_mamba']} | "
            f"{format_float(row['runtime_mean_ms'])} | {format_float(row['peak_cuda_memory_mb'])} | "
            f"{format_float(row['avg_power_watt'])} | {format_float(row['peak_power_watt'])} | "
            f"{format_float(row['energy_per_forward_joule'])} | {format_float(row['energy_per_sample_joule'])} |"
        )
    return "\n".join(lines)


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


def compare_longest(rows: Sequence[Dict[str, Any]], metric: str, batch_size: int) -> Optional[bool]:
    mamba = {int(row["seq_len"]): row for row in rows if row["model"] == "Mamba" and row["status"] == "ok" and int(row["batch_size"]) == batch_size}
    transformer = {int(row["seq_len"]): row for row in rows if row["model"] == "Transformer" and row["status"] == "ok" and int(row["batch_size"]) == batch_size}
    common = sorted(set(mamba).intersection(transformer))
    if not common:
        return None
    last = common[-1]
    left = float(mamba[last][metric])
    right = float(transformer[last][metric])
    if math.isnan(left) or math.isnan(right):
        return None
    return left < right


def comparison_lines(rows: Sequence[Dict[str, Any]], batch_sizes: Sequence[int], metric: str, label: str) -> str:
    lines = []
    for batch_size in batch_sizes:
        lines.append(f"Batch {batch_size}: Mamba lower {label} at longest common length = {compare_longest(rows, metric, batch_size)}.")
    return "\n".join(lines)


def write_report(rows: Sequence[Dict[str, Any]], device_lines: Sequence[str], batch_sizes: Sequence[int], sequence_lengths: Sequence[int], args: argparse.Namespace) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    real_used = any(row["model"] == "Mamba" and row["uses_real_mamba"] for row in rows)
    fallback_used = any(row["model"] == "MambaFallback" for row in rows)
    nvml_measured = any(row["energy_status"] == "measured" for row in rows)
    text = f"""# Synthetic Long-Sequence Mamba vs TransformerEncoder Energy Benchmark

{ENERGY_DISCLAIMER}

## Benchmark Setup

- Batch sizes: {list(batch_sizes)}
- Sequence lengths: {list(sequence_lengths)}
- Warmup iterations: {args.warmup_iters}
- Measured iterations: {args.measured_iters}
- AMP enabled: {args.amp}
- AMP dtype: {args.amp_dtype}
- Strict Mamba: {args.strict_mamba}
- Input data: synthetic random tensors for architecture scaling, not dataset accuracy.

## Device and NVML Details

{chr(10).join(f'- {line}' for line in device_lines)}

## Parameter Audit

{parameter_audit_text(rows)}

## Results

{markdown_table(rows)}

## Interpretation

Real Mamba used: {real_used}. CPU/smoke fallback used: {fallback_used}. NVML
power measured: {nvml_measured}.

If fallback was used, those rows are not valid Mamba energy benchmark results.
Energy efficiency must not be inferred from runtime alone.

{comparison_lines(rows, batch_sizes, 'runtime_mean_ms', 'runtime')}

{comparison_lines(rows, batch_sizes, 'energy_per_forward_joule', 'J/forward')}

{comparison_lines(rows, batch_sizes, 'energy_per_sample_joule', 'J/sample')}

{comparison_lines(rows, batch_sizes, 'peak_cuda_memory_mb', 'peak CUDA memory')}

Under this tested synthetic benchmark, measured energy support is determined
only from rows with available NVML energy values at the longest common sequence
length. Energy efficiency is supported only for this measured configuration and
must not be generalized to all GPUs, batch sizes, or real workloads. GPU memory efficiency
is supported only if measured peak CUDA memory is lower for Mamba. This is a
synthetic inference benchmark, not deployment instrumentation.
"""
    path = REPORTS_DIR / "energy_report.md"
    path.write_text(text, encoding="utf-8")
    return path


def run_benchmark(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.smoke_test:
        args.force_cpu = True
        args.batch_size = 1
        args.batch_sizes = None
        args.max_seq_len = min(args.max_seq_len, 96)
        args.warmup_iters = 1
        args.measured_iters = 2
    device = select_device(args.force_cpu)
    if args.strict_mamba and (device.type != "cuda" or Mamba is None):
        raise RuntimeError(
            "strict Mamba benchmark requested, but real mamba_ssm is unavailable. "
            "Fallback is invalid for scientific claims."
        )
    meter = NvmlPowerMeter(torch.cuda.current_device(), args.power_sample_interval_s) if device.type == "cuda" else None
    amp_active = autocast_enabled(device, args.amp)
    device_lines = describe_device(device, meter, amp_active, args.amp_dtype)
    print(ENERGY_DISCLAIMER)
    for line in device_lines:
        print(line)
    parameter_metadata = enforce_parameter_equalization(device, args.amp, args.amp_dtype)
    print(
        f"Trainable parameters: Mamba={parameter_metadata.mamba_param_count}, "
        f"Transformer={parameter_metadata.transformer_param_count}"
    )
    if device.type != "cuda" or Mamba is None:
        print(FALLBACK_WARNING)
    if device.type != "cuda" or meter is None or not meter.available:
        print("Energy metrics unavailable: CUDA and NVML power measurement are required for energy claims.")
    batch_sizes = resolve_batch_sizes(args)
    sequence_lengths = [seq_len for seq_len in SEQUENCE_LENGTHS if seq_len <= args.max_seq_len]
    rows: List[Dict[str, Any]] = []
    try:
        for batch_size in batch_sizes:
            print(f"\nbatch_size={batch_size}")
            for seq_len in sequence_lengths:
                print(f"  seq_len={seq_len}")
                for requested_model in ("Mamba", "Transformer"):
                    cfg = replace(
                        CONFIG,
                        seq_len=seq_len,
                        use_amp=args.amp,
                        amp_dtype=args.amp_dtype,
                        local_cpu_smoke_mode=(requested_model == "Mamba" and (device.type == "cpu" or Mamba is None)),
                    )
                    print(f"    benchmarking {requested_model}...", flush=True)
                    row = benchmark_one(requested_model, cfg, batch_size, seq_len, device, meter, args.warmup_iters, args.measured_iters, args.amp, args.amp_dtype)
                    row.update(parameter_metadata.as_row_metadata())
                    row["energy_joules_per_forward"] = row["energy_per_forward_joule"]
                    row["benchmark_valid_for_claims"] = bool(
                        row["status"] == "ok"
                        and row["parameter_audit_passed"]
                        and device.type == "cuda"
                        and (row["model"] != "Mamba" or row["uses_real_mamba"])
                        and row["energy_status"] == "measured"
                    )
                    rows.append(row)
                    print(
                        f"      model={row['model']} status={row['status']} real_mamba={row['uses_real_mamba']} "
                        f"runtime_ms={format_float(row['runtime_mean_ms'])} j_sample={format_float(row['energy_per_sample_joule'])}"
                    )
    finally:
        if meter is not None:
            meter.shutdown()
    csv_path = write_csv(rows)
    make_plots(rows, batch_sizes)
    report_path = write_report(rows, device_lines, batch_sizes, sequence_lengths, args)
    print(f"\nEnergy CSV: {csv_path}")
    print(f"Energy report: {report_path}")
    print(comparison_lines(rows, batch_sizes, "runtime_mean_ms", "runtime"))
    print(comparison_lines(rows, batch_sizes, "energy_per_forward_joule", "J/forward"))
    print(comparison_lines(rows, batch_sizes, "energy_per_sample_joule", "J/sample"))
    print(comparison_lines(rows, batch_sizes, "peak_cuda_memory_mb", "peak CUDA memory"))
    if any(row["model"] == "MambaFallback" for row in rows):
        print(FALLBACK_WARNING)
        print("Fallback smoke-test only. Not valid for runtime, memory, or energy claims.")
    return rows


def main() -> None:
    run_benchmark(parse_args())


if __name__ == "__main__":
    main()
