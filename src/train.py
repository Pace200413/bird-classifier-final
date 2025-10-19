# app.py — clean & formal UI with metrics and training curves
from __future__ import annotations
from pathlib import Path
import io, re, csv, json, warnings

import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import build_model

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------- Paths & constants ----------------
CKPT = Path("ckpt_final320/best.pt")
CLASSES_TXT = Path("classes.txt")
REPORT_DIR = Path("reports_final320")
RES = 320
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# ---------------- Model & transforms ----------------
def load_model_and_tfms():
    classes = [ln.strip() for ln in CLASSES_TXT.read_text().splitlines() if ln.strip()]
    model = build_model(len(classes), pretrained=False)
    sd = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(sd["model"])
    model.eval()

    tfm = transforms.Compose([
        transforms.Resize(int(RES * 256 / 224)),
        transforms.CenterCrop(RES),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return model, classes, tfm

MODEL, CLASSES, TFM = load_model_and_tfms()

# ---------------- Inference helpers ----------------
def plot_topk(probs: torch.Tensor, classes: list[str], k: int = 5):
    k = max(1, min(k, len(classes)))
    vals, idx = torch.topk(probs, k)
    vals = vals.detach().cpu().numpy()
    labels = [classes[i] for i in idx.tolist()]

    fig = plt.figure(figsize=(6, 3.6), dpi=140)
    ax = fig.add_subplot(111)
    ax.barh(range(k), vals[::-1])
    ax.set_yticks(range(k))
    ax.set_yticklabels(labels[::-1], fontsize=9)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Probability")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    fig.tight_layout()
    return fig

def predict(img: Image.Image, topk: int):
    if img is None:
        return None, "", None
    with torch.no_grad():
        x = TFM(img.convert("RGB")).unsqueeze(0)
        logits = MODEL(x)
        prob = F.softmax(logits, dim=1)[0]
    top1_p, top1_i = torch.max(prob, dim=0)
    top1_lbl = CLASSES[top1_i.item()]
    top1_pct = float(top1_p.item()) * 100.0
    badge = f"**Prediction:** {top1_lbl}  —  **{top1_pct:.2f}%**"

    fig = plot_topk(prob, CLASSES, k=topk)
    return img, badge, fig

# ---------------- Metrics / curves ----------------
def _find_history_file():
    cands = [
        REPORT_DIR / "history.json",
        REPORT_DIR / "history.csv",
        Path("history.json"),
        Path("history.csv"),
        Path("ckpt_final320/history.json"),
        Path("ckpt_final320/history.csv"),
    ]
    for p in cands:
        if p.exists():
            return p
    return None

def load_history():
    """
    Returns dict with lists:
    train_acc, val_acc, train_loss, val_loss
    """
    hp = _find_history_file()
    if hp is None:
        return None
    try:
        if hp.suffix == ".json":
            h = json.loads(hp.read_text())
            return {
                "train_acc": h.get("train_acc") or h.get("acc") or [],
                "val_acc":   h.get("val_acc")   or h.get("val") or [],
                "train_loss":h.get("train_loss")or [],
                "val_loss":  h.get("val_loss")  or [],
            }
        # CSV with header: epoch,train_acc,val_acc,train_loss,val_loss
        rows = list(csv.DictReader(hp.read_text().splitlines()))
        return {
            "train_acc": [float(r["train_acc"]) for r in rows if r.get("train_acc")],
            "val_acc":   [float(r["val_acc"])   for r in rows if r.get("val_acc")],
            "train_loss":[float(r["train_loss"])for r in rows if r.get("train_loss")],
            "val_loss":  [float(r["val_loss"])  for r in rows if r.get("val_loss")],
        }
    except Exception:
        return None

def plot_training_curves(history: dict | None):
    if not history or not history.get("train_acc"):
        return None

    ta, va = history["train_acc"], history["val_acc"]
    tl, vl = history["train_loss"], history["val_loss"]
    n = max(len(ta), len(va), len(tl), len(vl))
    ep = list(range(n))

    # Stretch shorter lists with last value so plots align
    def pad(a):
        if not a: return [None]*n
        if len(a) == n: return a
        return a + [a[-1]]*(n-len(a))

    ta, va, tl, vl = map(pad, (ta, va, tl, vl))

    fig = plt.figure(figsize=(10, 3.6), dpi=140)
    # Accuracy
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(ep, ta, label="Training Accuracy")
    ax1.plot(ep, va, label="Validation Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="lower right", fontsize=8)
    # Loss
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(ep, tl, label="Training Loss")
    ax2.plot(ep, vl, label="Validation Loss")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig

def parse_report():
    """
    Reads reports_final320/classification_report.txt and returns:
    - top1 (overall accuracy)
    - macro_recall (avg accuracy per class)
    """
    rpt = REPORT_DIR / "classification_report.txt"
    if not rpt.exists():
        return None, None, "Report file not found."
    txt = rpt.read_text()

    # Overall accuracy: line like 'accuracy  0.7874  1204'
    m_acc = re.search(r"accuracy\s+([0-9]*\.?[0-9]+)", txt)
    top1 = float(m_acc.group(1)) if m_acc else None

    # Macro line: 'macro avg  0.8097  0.7845  0.7823'
    m_macro = re.search(r"macro avg\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)", txt)
    macro_recall = float(m_macro.group(2)) if m_macro else None

    msg = ""
    if top1 is None or macro_recall is None:
        msg = "Could not parse metrics from classification_report.txt."
    return top1, macro_recall, msg

def load_metrics_and_curves():
    top1, macro_recall, msg = parse_report()
    hist = load_history()
    fig = plot_training_curves(hist) if hist else None

    top1_md = f"**Top-1 Accuracy (overall):** {top1:.4f}" if top1 is not None else "Top-1 Accuracy: —"
    macro_md = f"**Average Accuracy per Class (macro recall):** {macro_recall:.4f}" if macro_recall is not None else "Avg per class: —"
    note = msg or ("" if fig else "_No training history found — add `reports_final320/history.json|csv` to display curves._")
    return top1_md, macro_md, fig, note

# ---------------- Examples (optional) ----------------
def load_examples():
    try:
        txt = Path("test.txt")
        if not txt.exists():
            return []
        examples = []
        for line in txt.read_text().splitlines():
            if not line.strip():
                continue
            name = line.split()[0]
            p = Path("Test") / name
            if p.exists():
                examples.append([str(p)])
            if len(examples) >= 9:
                break
        return examples
    except Exception:
        return []
EXAMPLES = load_examples()

# ---------------- UI ----------------
CSS = """
.gradio-container { max-width: 980px !important; }
footer { visibility: hidden }
"""

with gr.Blocks(title="Bird Species Classifier — ResNet50", css=CSS, theme=gr.themes.Soft()) as demo:
    gr.Markdown("### Bird Species Classifier — ResNet50\nA simple, formal interface for inference and evaluation.")

    with gr.Tabs():
        with gr.Tab("Predict"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(type="pil", label="Image", height=340)
                    topk = gr.Slider(1, 10, value=5, step=1, label="Top-K")
                    btn = gr.Button("Predict", variant="primary")
                    if EXAMPLES:
                        gr.Examples(
                            examples=EXAMPLES,
                            inputs=[in_img],
                            label="Examples (from Test set)",
                            examples_per_page=6,
                        )
                with gr.Column(scale=1):
                    out_img = gr.Image(type="pil", label="Preview", height=340)
                    out_badge = gr.Markdown("")
                    out_plot = gr.Plot(label="Top-K Probabilities")

            btn.click(
                predict,
                inputs=[in_img, topk],
                outputs=[out_img, out_badge, out_plot],
                show_progress="full",
                api_name="predict",
            )

        with gr.Tab("Evaluation"):
            gr.Markdown("Load current metrics from your saved report and show training curves (if available).")
            m_btn = gr.Button("Load Metrics", variant="primary")
            m_top1 = gr.Markdown("")
            m_macro = gr.Markdown("")
            m_plot = gr.Plot(label="Training & Validation Curves")
            m_note = gr.Markdown("")
            m_btn.click(load_metrics_and_curves, inputs=None, outputs=[m_top1, m_macro, m_plot, m_note])

if __name__ == "__main__":
    demo.launch()
