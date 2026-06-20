# Google Colab Workflow

This guide is a copy-paste Google Colab workflow for the **Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation** project. It uses a project `.zip` upload only.

Use a GPU runtime when testing real Mamba:

```text
Runtime > Change runtime type > T4 GPU
```

## Cell 1 - GPU And PyTorch Check

```python
!nvidia-smi

import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU runtime before running strict Mamba benchmarks.")
```

## Cell 2 - Install Dependencies

Run this only after selecting a GPU runtime.

```python
!pip install -U pip setuptools wheel packaging ninja
!pip install "causal-conv1d>=1.2.0" --no-build-isolation
!pip install mamba-ssm --no-build-isolation
!pip install nvidia-ml-py matplotlib pandas pyarrow
```

If imports fail after installation, restart the runtime and continue from Cell 3.

## Cell 3 - Upload Project ZIP

Upload the project zip file, for example:

```text
task-develop-a-complete-runnable-modular.zip
```

```python
from google.colab import files
from pathlib import Path
import zipfile
import os

uploaded = files.upload()
zip_names = [name for name in uploaded if name.lower().endswith(".zip")]
if not zip_names:
    raise RuntimeError("Upload the project .zip file.")

project_parent = Path("/content/project")
project_parent.mkdir(parents=True, exist_ok=True)

for zip_name in zip_names:
    with zipfile.ZipFile(zip_name, "r") as archive:
        archive.extractall(project_parent)

candidate_roots = [
    path for path in project_parent.rglob("*")
    if path.is_dir() and (path / "train.py").exists() and (path / "model.py").exists()
]
if not candidate_roots:
    raise RuntimeError("Could not find project root containing train.py and model.py.")

PROJECT_ROOT = candidate_roots[0]
os.chdir(PROJECT_ROOT)
print("Project root:", PROJECT_ROOT)
!find . -maxdepth 2 -type f | sort | head -80
```

## Cell 4 - Mamba Import And Forward Test

```python
import torch
from mamba_ssm import Mamba

hidden_dim = 100
x = torch.randn(2, 128, hidden_dim, device="cuda")
model = Mamba(d_model=hidden_dim, d_state=16, d_conv=4, expand=1).cuda().eval()

with torch.no_grad():
    y = model(x)

print("Mamba import OK")
print("Output shape:", tuple(y.shape))
print("Peak CUDA memory MB:", torch.cuda.max_memory_allocated() / (1024 ** 2))

assert tuple(y.shape) == (2, 128, hidden_dim)
```

## Cell 5 - Compile Test

```python
!python -m py_compile \
  config.py dataset.py model.py penalty.py train.py \
  scripts/run_experiments.py scripts/download_real_data.py scripts/prepare_real_data.py \
  scripts/run_real_experiments.py scripts/run_forecasting_comparison.py scripts/benchmark_utils.py \
  scripts/benchmark_complexity.py scripts/benchmark_energy.py \
  scripts/automated_benchmark_runner.py scripts/check_report_consistency.py
```

## Cell 6 - Synthetic Training Smoke Test

This checks that the training loop runs. It is not the full benchmark.

```python
!python train.py --dataset-mode synthetic --epochs 2 --batch-size 32
```

## Cell 7 - Real Weather Pipeline Demonstration

This downloads Open-Meteo weather data, prepares a next-step weather target, and
runs the real-data pipeline. This is an I/O integration demonstration, not an
infrastructure or voltage experiment.

```python
!python scripts/download_real_data.py --source open_meteo
!python scripts/prepare_real_data.py
!python scripts/run_real_experiments.py
```

## Cell 8 - Same-Dataset Baseline Comparison Smoke Test

This verifies the LSTM, GRU, TCN, TransformerEncoder, and Mamba comparison
pipeline. If `MambaFallback` appears, the run is only a smoke test and cannot
support Mamba performance claims.

```python
!python scripts/run_forecasting_comparison.py --smoke-test
```

## Cell 9 - Full Same-Dataset Baseline Comparison

This is the advisor-facing comparison: same Open-Meteo dataset, same split, same
target, same metrics, and strict real-Mamba execution.

```python
!python scripts/run_forecasting_comparison.py \
  --seeds 42 123 2024 2025 777 \
  --epochs 10 \
  --batch-size 32 \
  --strict-mamba
```

If the run is too slow, use fewer epochs:

```python
!python scripts/run_forecasting_comparison.py \
  --seeds 42 123 2024 2025 777 \
  --epochs 5 \
  --batch-size 32 \
  --strict-mamba
```

If CUDA memory is insufficient, reduce batch size:

```python
!python scripts/run_forecasting_comparison.py \
  --seeds 42 123 2024 2025 777 \
  --epochs 5 \
  --batch-size 16 \
  --strict-mamba
```

## Cell 10 - Inspect Same-Dataset Results

```python
import pandas as pd
from pathlib import Path

csv_path = Path("outputs/results/same_dataset_comparison_results.csv")
df = pd.read_csv(csv_path)

display(df)

cols = [
    "seed",
    "model_name",
    "mse",
    "mae",
    "rmse",
    "r2",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "auc",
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

display(df[cols])
```

## Cell 11 - Mean Comparison Tables

```python
summary = df.groupby("model_name").agg({
    "mse": ["mean", "std"],
    "mae": ["mean", "std"],
    "rmse": ["mean", "std"],
    "r2": ["mean", "std"],
    "accuracy": ["mean", "std"],
    "macro_f1": ["mean", "std"],
    "weighted_f1": ["mean", "std"],
    "auc": ["mean", "std"],
    "runtime_ms": ["mean", "std"],
    "peak_cuda_memory_mb": ["mean", "std"],
    "energy_joules_per_forward": ["mean", "std"],
    "throughput_samples_per_sec": ["mean", "std"],
    "parameter_count": ["mean"],
})

display(summary)
```

## Cell 12 - Mamba Validity Gate

```python
mamba_rows = df[df["model_name"] == "Mamba"]

if len(mamba_rows) == 0:
    print("INVALID: No real Mamba row. MambaFallback may have been used.")
elif not mamba_rows["uses_real_mamba"].all():
    print("INVALID: uses_real_mamba is False.")
elif not mamba_rows["benchmark_valid_for_claims"].all():
    print("INVALID: benchmark_valid_for_claims is False.")
else:
    print("VALID: Real Mamba executed and rows are valid for bounded claims.")

display(df[["model_name", "uses_real_mamba", "benchmark_valid_for_claims", "status"]].drop_duplicates())
```

## Cell 13 - Show Same-Dataset Report

```python
from pathlib import Path

report_path = Path("outputs/reports/same_dataset_comparison_report.md")
print(report_path.read_text(encoding="utf-8")[:8000])
```

## Cell 14 - Strict Mamba Complexity Benchmark

Use this when you need valid Mamba vs Transformer runtime and peak CUDA memory
evidence. If this fails with OOM, lower the batch size.

```python
!python scripts/benchmark_complexity.py \
  --batch-size 8 \
  --max-seq-len 1024 \
  --warmup-iters 5 \
  --measured-iters 20 \
  --strict-mamba
```

Fallback command:

```python
!python scripts/benchmark_complexity.py \
  --batch-size 4 \
  --max-seq-len 1024 \
  --warmup-iters 5 \
  --measured-iters 20 \
  --strict-mamba
```

## Cell 15 - Strict Mamba Energy Benchmark

Energy claims require CUDA, real Mamba, and NVML. Values are macro-system NVML
estimates, not kernel-level energy profiles.

```python
!python scripts/benchmark_energy.py \
  --batch-size 8 \
  --max-seq-len 1024 \
  --warmup-iters 5 \
  --measured-iters 20 \
  --strict-mamba
```

## Cell 16 - Automated Audit

```python
!python scripts/automated_benchmark_runner.py \
  --initial-batch-size 8 \
  --max-seq-len 1024 \
  --strict
```

## Cell 17 - Report Consistency Check

```python
!python scripts/check_report_consistency.py
```

Expected output:

```text
Report consistency check passed: no outdated or unsupported benchmark-claim phrases found.
```

## Cell 18 - Inspect Main Outputs

```python
from pathlib import Path

for path in [
    "outputs/reports/complexity_report.md",
    "outputs/reports/energy_report.md",
    "outputs/reports/automated_benchmark_audit.md",
    "outputs/reports/same_dataset_comparison_report.md",
    "outputs/reports/real_data_preprocessing_report.md",
    "outputs/results/same_dataset_comparison_results.csv",
]:
    p = Path(path)
    print("\n==", path, "==")
    if p.exists():
        print(p.read_text(encoding="utf-8", errors="replace")[:2000])
    else:
        print("missing")
```

## Cell 19 - Download Outputs

```python
from google.colab import files
from pathlib import Path
import shutil

output_zip = "/content/benchmark_outputs.zip"
shutil.make_archive(output_zip.replace(".zip", ""), "zip", "outputs")
files.download(output_zip)
```

## Important Claim Boundaries

Allowed only when strict Mamba benchmark passes:

- Real Mamba executed on CUDA.
- Mamba showed lower runtime under the tested synthetic benchmark.
- Mamba showed lower peak CUDA memory under the tested synthetic benchmark.
- Mamba showed lower measured energy under the tested T4/NVML benchmark.

Not allowed:

- Field-use readiness.
- Dataset-general forecasting superiority.
- Voltage forecasting from Open-Meteo weather-only data.
- External infrastructure conclusions.
- Claims based on `MambaFallback`.
