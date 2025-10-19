from __future__ import annotations
import argparse, csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from list_dataset import ListDataset
from model import build_model

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def main(args):
    root = Path(args.data_root)
    classes = [ln.strip() for ln in Path(args.classes).read_text().splitlines() if ln.strip()]
    C = len(classes)

    tfms = transforms.Compose([
        transforms.Resize(int(args.resolution * 256/224)),
        transforms.CenterCrop(args.resolution),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    ds = ListDataset(root, args.list_file, classes_txt=args.classes, transform=tfms)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = get_device()
    model = build_model(C, pretrained=False)
    sd = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(sd["model"])
    model.to(device).eval()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device)
            logits = model(xb)
            if args.tta:
                xb_flip = torch.flip(xb, dims=[3])
                logits = (logits + model(xb_flip)) / 2
            pred = logits.argmax(1).cpu().numpy()
            all_preds.append(pred)
            all_targets.append(yb.numpy())
    all_preds = np.concatenate(all_preds) if all_preds else np.array([])
    all_targets = np.concatenate(all_targets) if all_targets else np.array([])

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["index","pred_label","pred_class"])
        for i, p in enumerate(all_preds):
            w.writerow([i, int(p), classes[int(p)]])

    has_labels = (len(all_targets) > 0) and (all_targets >= 0).any()
    if has_labels:
        mask = all_targets >= 0
        y_true, y_pred = all_targets[mask], all_preds[mask]
        acc = accuracy_score(y_true, y_pred)
        f1m = f1_score(y_true, y_pred, average="macro")
        print(f"Accuracy: {acc:.4f} | F1-macro: {f1m:.4f}")
        # confusion matrix/report (optional files)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(C)))
        np.savetxt(outdir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
        (outdir / "classification_report.txt").write_text(
            classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0)
        )
    else:
        print("No labels in list file; saved predictions only.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--list-file", default="test.txt")
    ap.add_argument("--classes", default="classes.txt")
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--outdir", default="reports")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--resolution", type=int, default=224)
    ap.add_argument("--tta", action="store_true")
    args = ap.parse_args()
    main(args)
