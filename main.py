
import argparse, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.ao.quantization import (
    get_default_qat_qconfig,
    prepare_qat,
    convert,
    quantize_dynamic,
)

def set_engine():
    engines = getattr(torch.backends.quantized, "supported_engines", [])
    print(f"[info] supported quantized engines: {engines}")
    for e in ("fbgemm", "qnnpack"):
        if e in engines:
            torch.backends.quantized.engine = e
            print(f"[info] using quantized engine: {e}")
            return e
    print("[warn] No supported quantized engine found; will fall back to dynamic quantization.")
    return "none"

class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 2)
    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.fc2(x)

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(8, 2)
    def forward(self, x):
        x = self.relu(self.conv(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

def synthetic_loader(kind="mlp", batches=20, batch_size=32):
    for _ in range(batches):
        if kind == "mlp":
            x = torch.randn(batch_size, 32)
        else:
            x = torch.randn(batch_size, 1, 16, 16)
        y = torch.randint(0, 2, (batch_size,))
        yield x, y

def evaluate(model, kind="mlp", batches=5):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in synthetic_loader(kind, batches=batches):
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / max(1,total)

def sizeof_mb(model: nn.Module):
    import torch
    total_bytes = 0
    for k, v in model.state_dict().items():
        if torch.is_tensor(v):
            total_bytes += v.numel() * v.element_size()
        elif isinstance(v, (list, tuple)):
            for t in v:
                if torch.is_tensor(t):
                    total_bytes += t.numel() * t.element_size()
        # else: skip non-tensors like torch.dtype, strings, ints, packed params, etc.
    return total_bytes / (1024 * 1024)

def run_dynamic_quant(model_fp32, kind, epochs):
    print("[flow] Dynamic Quantization path (engine not available)")
    model_fp32.train()
    opt = torch.optim.SGD(model_fp32.parameters(), lr=0.05)
    for epoch in range(epochs):
        total_loss = 0.0
        for x, y in synthetic_loader(kind, batches=20):
            opt.zero_grad()
            logits = model_fp32(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        acc = evaluate(model_fp32, kind)
        print(f"[epoch {epoch+1}] (FP32) loss={total_loss/20:.4f} acc≈{acc:.3f}")

    model_int8 = quantize_dynamic(model_fp32.eval(), {nn.Linear}, dtype=torch.qint8)

    print(f"[info] FP32 size ≈ {sizeof_mb(model_fp32):.3f} MB")
    print(f"[info] INT8 (dynamic) size ≈ {sizeof_mb(model_int8):.3f} MB")
    acc_int8 = evaluate(model_int8, kind)
    acc_fp32 = evaluate(model_fp32, kind)
    print(f"[result] FP32(acc≈proxy): {acc_fp32:.3f} | INT8(dynamic)(acc≈proxy): {acc_int8:.3f}")
    
    # Save the quantized model for reuse or inference
    torch.save(model_int8.state_dict(), "model_int8_dynamic.pt")

    print("[done] Dynamic quantization complete.")

def run_qat(model_fp32, kind, epochs):
    print("[flow] QAT path (using static int8 engine)")
    model_fp32.train()
    model_fp32.qconfig = get_default_qat_qconfig(torch.backends.quantized.engine)
    model_qat = prepare_qat(model_fp32)
    print("[info] model prepared for QAT")

    opt = torch.optim.SGD(model_qat.parameters(), lr=0.05)
    for epoch in range(epochs):
        model_qat.train()
        total_loss = 0.0
        for x, y in synthetic_loader(kind, batches=20):
            opt.zero_grad()
            logits = model_qat(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        acc = evaluate(model_qat, kind)
        print(f"[epoch {epoch+1}] loss={total_loss/20:.4f} acc≈{acc:.3f}")

    model_int8 = convert(model_qat.eval(), inplace=False)
    print(f"[info] FP32 size ≈ {sizeof_mb(model_fp32):.3f} MB")
    print(f"[info] INT8 (QAT) size ≈ {sizeof_mb(model_int8):.3f} MB")
    acc_int8 = evaluate(model_int8, kind)
    acc_fp32 = evaluate(model_qat, kind)
    print(f"[result] FP32(acc≈proxy): {acc_fp32:.3f} | INT8(QAT)(acc≈proxy): {acc_int8:.3f}")
    print("[done] QAT conversion complete.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mlp","tiny_cnn"], default="mlp")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    engine = set_engine()

    if args.model == "mlp":
        model = TinyMLP()
        kind = "mlp"
    else:
        model = TinyCNN()
        kind = "tiny_cnn"

    base_size = sizeof_mb(model)
    print(f"[info] FP32 model size (baseline) ≈ {base_size:.3f} MB")

    if engine == "none":
        run_dynamic_quant(model, kind, args.epochs)
    else:
        run_qat(model, kind, args.epochs)

if __name__ == "__main__":
    main()
