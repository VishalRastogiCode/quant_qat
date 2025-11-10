# QAT (Quantization-Aware Training) — v3 (CPU-only) with Safe Fallback

This package runs **QAT when supported** and **auto‑falls back to Dynamic Quantization** when not,
so it works on almost any CPU (Windows/macOS/Linux), no GPU required.

## 0) Prereqs
- Python 3.10 or 3.11 recommended (python.org build, not Microsoft Store)
- VS Code (Python extension)
- Long paths enabled on Windows (optional but recommended)

## 1) Create & activate venv
### Windows (PowerShell)
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
### macOS / Linux
```
python3 -m venv .venv
source .venv/bin/activate
```

## 2) Install CPU-only PyTorch
```
pip install --upgrade pip
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
```

## 3) Run
```
python main.py --model mlp --epochs 5
# or
python main.py --model tiny_cnn --epochs 5
```

## What it does
- Detects supported quantized engines (`fbgemm` on x86, `qnnpack` on ARM).
- If an engine exists → Runs **true QAT** (prepare_qat → train → convert to INT8).
- If no engine → Runs **Dynamic Quantization** on Linear layers (PTQ-dynamic).
- Prints FP32 vs INT8 size and a tiny accuracy proxy so you can see the trade‑off.

## Troubleshooting
- If install fails on Windows due to path length: enable Win32 long paths (Group Policy) or use a short path like `C:\v` for your venv and project.
- If PyTorch wheel is missing for your Python version (e.g., 3.13), use Python 3.11.
- Apple Silicon: ensure you’re using an arm64 Python (not Rosetta).

