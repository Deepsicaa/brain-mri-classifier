"""Milestone 3: train a model on the saved split and keep the best checkpoint by validation macro-F1.

Usage:
    python scripts/train.py --arch cnn --smoke-test        # one-batch sanity check
    python scripts/train.py --arch cnn --epochs 25
    python scripts/train.py --arch resnet18 --epochs 12
    python scripts/train.py --select                       # pick the best of the trained models -> selected.pt
"""
import argparse
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from braintumour.config import CHECKPOINTS, CLASSES, PREPROCESS, REPORTS, SEED
from braintumour.data import MRIDataset, load_splits, resolve_data_dir
from braintumour.models import build_model, load_checkpoint, pick_device, save_checkpoint
from braintumour.transforms import build_eval_transform, build_train_transform

DEFAULTS = {"cnn": {"epochs": 25, "lr": 1e-3}, "resnet18": {"epochs": 12, "lr": 3e-4}}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loaders(data_dir, batch_size, workers, seed):
    splits = load_splits()
    tr, va = splits[splits.split == "train"], splits[splits.split == "val"]
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=workers, worker_init_fn=seed_worker, persistent_workers=workers > 0)
    train_dl = DataLoader(MRIDataset(tr, data_dir, build_train_transform(PREPROCESS)), batch_size=batch_size,
                          shuffle=True, generator=g, drop_last=False, **kw)
    val_dl = DataLoader(MRIDataset(va, data_dir, build_eval_transform(PREPROCESS)), batch_size=batch_size,
                        shuffle=False, **kw)
    counts = tr.label.value_counts().reindex(CLASSES).values.astype(np.float64)
    weights = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)
    return train_dl, val_dl, weights, {"train": len(tr), "val": len(va)}


@torch.no_grad()
def evaluate(model, dl, device, loss_fn):
    model.eval()
    ys, ps, tot = [], [], 0.0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        out = model(x)
        tot += loss_fn(out, y).item() * len(y)
        ys.append(y.cpu()), ps.append(out.argmax(1).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return {"loss": tot / len(y), "acc": float((y == p).mean()),
            "macro_f1": float(f1_score(y, p, average="macro", labels=list(range(len(CLASSES)))))}


def smoke_test(args, device):
    data_dir = resolve_data_dir(args.data_dir)
    train_dl, _, weights, sizes = make_loaders(data_dir, args.batch_size, 0, args.seed)
    x, y = next(iter(train_dl))
    print(f"split sizes: {sizes}")
    print(f"batch x: {tuple(x.shape)} {x.dtype} range [{x.min():.2f}, {x.max():.2f}]")
    print(f"batch y: {y.tolist()}")
    print(f"labels: {[CLASSES[i] for i in y.tolist()]}")
    assert x.shape[1:] == (3, PREPROCESS["image_size"], PREPROCESS["image_size"])
    assert y.min() >= 0 and y.max() < len(CLASSES)
    model = build_model(args.arch, pretrained=args.arch == "resnet18").to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=DEFAULTS[args.arch]["lr"])
    model.train()
    out = model(x.to(device))
    loss = loss_fn(out, y.to(device))
    print(f"logits: {tuple(out.shape)}; initial loss {loss.item():.4f} (ln 4 = {np.log(4):.4f})")
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    CHECKPOINTS.mkdir(exist_ok=True)
    path = CHECKPOINTS / f"smoke_{args.arch}.pt"
    save_checkpoint(path, model, args.arch, args.seed, {"smoke_test": True})
    model.eval()
    reloaded, ckpt = load_checkpoint(path, device="cpu")
    with torch.no_grad():
        a = model.cpu()(x[:4])
        b = reloaded(x[:4])
    assert ckpt["classes"] == CLASSES and ckpt["preprocess"] == PREPROCESS
    assert torch.allclose(a, b, atol=1e-5), "reloaded checkpoint gives different logits"
    print(f"checkpoint round-trip OK ({path.name}); class map {ckpt['class_to_idx']}")
    path.unlink()
    print("SMOKE TEST PASSED")


def train(args, device):
    seed_everything(args.seed)
    data_dir = resolve_data_dir(args.data_dir)
    train_dl, val_dl, weights, sizes = make_loaders(data_dir, args.batch_size, args.workers, args.seed)
    epochs = args.epochs or DEFAULTS[args.arch]["epochs"]
    lr = args.lr or DEFAULTS[args.arch]["lr"]
    model = build_model(args.arch, pretrained=args.arch == "resnet18").to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_dl), pct_start=0.15)
    print(f"arch={args.arch} device={device} epochs={epochs} lr={lr} sizes={sizes} class_weights={weights.tolist()}")

    CHECKPOINTS.mkdir(exist_ok=True)
    best, history = -1.0, []
    best_path = CHECKPOINTS / f"{args.arch}_best.pt"
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        val = evaluate(model, val_dl, device, loss_fn)
        row = {"epoch": ep, "train_loss": tot / n, "val_loss": val["loss"], "val_acc": val["acc"],
               "val_macro_f1": val["macro_f1"], "seconds": round(time.time() - t0, 1)}
        history.append(row)
        improved = val["macro_f1"] > best
        if improved:
            best = val["macro_f1"]
            save_checkpoint(best_path, model, args.arch, args.seed,
                            {"epoch": ep, "val_macro_f1": best, "val_acc": val["acc"], "epochs": epochs, "lr": lr,
                             "batch_size": args.batch_size, "device": str(device), "split_file": "reports/splits.csv"})
        print(f"[{args.arch}] ep {ep:02d} train_loss {row['train_loss']:.4f} val_loss {val['loss']:.4f} "
              f"val_acc {val['acc']:.4f} val_macroF1 {val['macro_f1']:.4f} {row['seconds']}s{' *' if improved else ''}",
              flush=True)
        pd.DataFrame(history).to_csv(REPORTS / f"train_{args.arch}_history.csv", index=False)
    print(f"best val macro-F1 {best:.4f} -> {best_path}")


def select():
    rows = []
    for arch in DEFAULTS:
        p = CHECKPOINTS / f"{arch}_best.pt"
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            rows.append({"arch": arch, "path": p, **ck["extra"]})
    if not rows:
        raise SystemExit("No trained checkpoints found.")
    best = max(rows, key=lambda r: r["val_macro_f1"])
    shutil.copyfile(best["path"], CHECKPOINTS / "selected.pt")
    lines = ["# Model selection (validation set only)", "",
             "Selection criterion: highest validation macro-F1. The test set was not used.", "",
             "| model | best epoch | epochs run | val macro-F1 | val accuracy | device |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['arch']} | {r['epoch']} | {r['epochs']} | {r['val_macro_f1']:.4f} | {r['val_acc']:.4f} | {r['device']} |")
    lines += ["", f"**Selected: `{best['arch']}`** → `checkpoints/selected.pt` (copy of `{best['path'].name}`).",
              "The checkpoint bundles the weights, class order, preprocessing config and seed."]
    hists = {a: pd.read_csv(REPORTS / f"train_{a}_history.csv") for a in DEFAULTS
             if (REPORTS / f"train_{a}_history.csv").exists()}
    if hists:
        from braintumour.plots import training_curves_figure
        training_curves_figure(hists, REPORTS / "training_curves.png")
        lines += ["", "![Validation macro-F1 by epoch](training_curves.png)"]
    (REPORTS / "model_selection.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(DEFAULTS))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-dir")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--select", action="store_true")
    args = ap.parse_args()
    if args.select:
        return select()
    if not args.arch:
        ap.error("--arch is required unless --select")
    device = pick_device(args.device)
    smoke_test(args, device) if args.smoke_test else train(args, device)


if __name__ == "__main__":
    main()
