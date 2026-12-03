"""Milestone 4: evaluate the selected checkpoint ONCE on the held-out test split (CPU, eval preprocessing).

Usage: python scripts/evaluate.py [--checkpoint checkpoints/selected.pt] [--force]
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from braintumour.config import CHECKPOINTS, DISPLAY_NAMES, REPORTS
from braintumour.data import MRIDataset, load_splits, resolve_data_dir
from braintumour.models import load_checkpoint
from braintumour.plots import confusion_matrix_figure
from braintumour.transforms import build_eval_transform

TUMOURS = ["glioma", "meningioma", "pituitary"]


def error_grid(df, data_dir, out, title, n=12, seed=0):
    if not len(df):
        return 0
    pick = df.sample(min(n, len(df)), random_state=seed)
    cols = 4
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 3.1 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, pick.iterrows()):
        with Image.open(Path(data_dir) / r.rel_path) as im:
            ax.imshow(im.convert("L"), cmap="gray")
        ax.set_title(f"{Path(r.rel_path).name}\nlabel: {DISPLAY_NAMES[r.label]}\npred: {DISPLAY_NAMES[r.pred]} "
                     f"({r.confidence:.2f})", fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return len(pick)


def metrics_block(y, p, classes):
    rep = classification_report(y, p, labels=classes, output_dict=True, zero_division=0)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=classes, average="macro", zero_division=0)),
        "per_class": {c: {"precision": rep[c]["precision"], "recall": rep[c]["recall"], "f1": rep[c]["f1-score"],
                          "support": int(rep[c]["support"])} for c in classes},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(CHECKPOINTS / "selected.pt"))
    ap.add_argument("--data-dir")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--force", action="store_true", help="overwrite an existing test evaluation")
    args = ap.parse_args()

    metrics_path = REPORTS / "test_metrics.json"
    if metrics_path.exists() and not args.force:
        raise SystemExit(f"{metrics_path} exists: the test set has already been evaluated. Use --force to overwrite.")

    data_dir = resolve_data_dir(args.data_dir)
    model, ckpt = load_checkpoint(args.checkpoint, device="cpu")
    classes = ckpt["classes"]
    test = load_splits().query("split == 'test'").reset_index(drop=True)
    dl = DataLoader(MRIDataset(test, data_dir, build_eval_transform(ckpt["preprocess"])),
                    batch_size=args.batch_size, shuffle=False, num_workers=4)
    probs = []
    with torch.no_grad():
        for x, _ in dl:
            probs.append(torch.softmax(model(x), 1))
    probs = torch.cat(probs).numpy()
    test["pred"] = [classes[i] for i in probs.argmax(1)]
    test["confidence"] = probs.max(1)
    for i, c in enumerate(classes):
        test[f"p_{c}"] = probs[:, i]
    test["correct"] = test.pred == test.label
    test.to_csv(REPORTS / "test_predictions.csv", index=False)

    main_m = metrics_block(test.label, test.pred, classes)
    # Secondary: one image per content group (removes within-test duplicate weighting).
    dedup = test.sort_values("rel_path").drop_duplicates("group_id")
    dedup_m = metrics_block(dedup.label, dedup.pred, classes)
    cm = confusion_matrix(test.label, test.pred, labels=classes)
    display = [DISPLAY_NAMES[c] for c in classes]
    confusion_matrix_figure(cm, display, REPORTS / "confusion_matrix.png",
                            f"Test confusion matrix — {ckpt['arch']} (n={len(test)})")

    errors = test[~test.correct]
    t2n = errors[errors.label.isin(TUMOURS) & (errors.pred == "no_tumour")]
    n2t = errors[(errors.label == "no_tumour") & errors.pred.isin(TUMOURS)]
    error_grid(errors.sort_values("confidence", ascending=False), data_dir, REPORTS / "test_errors.png",
               "Sample of test errors")
    error_grid(t2n, data_dir, REPORTS / "test_tumour_as_no_tumour.png", "Tumour images predicted as no tumour", n=16)
    pairs = errors.groupby(["label", "pred"]).size().sort_values(ascending=False)

    record = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": str(Path(args.checkpoint).name), "arch": ckpt["arch"], "train_info": ckpt["extra"],
        "device": "cpu", "test": main_m, "test_one_per_group": dedup_m,
        "confusion_matrix": {"labels": classes, "matrix": cm.tolist()},
        "tumour_predicted_no_tumour": int(len(t2n)), "no_tumour_predicted_tumour": int(len(n2t)),
    }
    metrics_path.write_text(json.dumps(record, indent=2))

    def table(m):
        rows = ["| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
        for c in classes:
            r = m["per_class"][c]
            rows.append(f"| {DISPLAY_NAMES[c]} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['support']} |")
        return "\n".join(rows)

    lines = [
        "# Test-set evaluation", "",
        f"_Single run of `scripts/evaluate.py` at {record['evaluated_at']} on CPU. Model `{ckpt['arch']}` was selected on "
        f"validation macro-F1 ({ckpt['extra'].get('val_macro_f1', float('nan')):.4f}, epoch {ckpt['extra'].get('epoch')}). "
        "These are measured numbers from this run._", "",
        "## Headline (all kept test images)",
        f"- Images: **{main_m['n']}**",
        f"- Accuracy: **{main_m['accuracy']:.4f}**",
        f"- Macro-F1: **{main_m['macro_f1']:.4f}**", "",
        table(main_m), "",
        "![Confusion matrix](confusion_matrix.png)", "",
        "Rows show the dataset label and columns the predicted label. Each cell gives the count and the share of its row.", "",
        "## Secondary: one image per content group",
        f"The test set has duplicate groups (see `splits_summary.md`). Counting each group once "
        f"(n={dedup_m['n']}) gives accuracy **{dedup_m['accuracy']:.4f}** and macro-F1 **{dedup_m['macro_f1']:.4f}**.", "",
        table(dedup_m), "",
        "## Errors",
        f"- Total errors: {len(errors)} of {len(test)}",
        f"- **Tumour images predicted as no tumour: {len(t2n)}**"
        + (" (" + ", ".join(f"{DISPLAY_NAMES[k]}: {v}" for k, v in t2n.label.value_counts().items()) + ")" if len(t2n) else ""),
        f"- No-tumour images predicted as a tumour: {len(n2t)}", "",
        "| dataset label | predicted | count |", "|---|---|---|",
        *(f"| {DISPLAY_NAMES[a]} | {DISPLAY_NAMES[b]} | {n} |" for (a, b), n in pairs.items()), "",
        "![Sample errors](test_errors.png)", "",
    ]
    if len(t2n):
        lines += ["### Tumour images predicted as no tumour", "",
                  "| file | dataset label | p(no tumour) |", "|---|---|---|",
                  *(f"| `{r.rel_path}` | {DISPLAY_NAMES[r.label]} | {r.p_no_tumour:.3f} |" for _, r in t2n.iterrows()), "",
                  "![Tumour as no tumour](test_tumour_as_no_tumour.png)", ""]
    lines += [
        "## Scope",
        "- These are image-level results on one public dataset. No reliable patient IDs exist, so slices from the same "
        "patient may appear in both training and test, which can inflate these numbers.",
        "- This is an educational classifier of dataset labels. It is not a diagnostic tool.",
    ]
    (REPORTS / "evaluation.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: record[k] for k in ["arch", "tumour_predicted_no_tumour", "no_tumour_predicted_tumour"]}))
    print(f"accuracy={main_m['accuracy']:.4f} macro_f1={main_m['macro_f1']:.4f} | one-per-group "
          f"accuracy={dedup_m['accuracy']:.4f} macro_f1={dedup_m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
