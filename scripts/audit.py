"""Milestone 1: audit the Brain Tumor MRI Dataset without modifying it.

Usage:
    python scripts/audit.py                    # download/resolve via kagglehub
    python scripts/audit.py --data-dir PATH    # use an existing local copy
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from braintumour.config import (CLASSES, DATASET_LOCATION, DISPLAY_NAMES, FOLDER_TO_LABEL, IMAGE_EXTS,
                                KAGGLE_HANDLE, REPORTS, ROOT, SEED, SPLIT_FOLDERS)
from braintumour.data import download_dataset

NEAR_DUP_HAMMING = 4  # pHash distance (of 64 bits) at or below which a pair is a candidate
CONFIRM_CORR = 0.95  # pixel correlation at or above which a candidate is treated as a confirmed duplicate
DOC_EVIDENCE = ROOT / "docs" / "patient_id_evidence.md"


def _display_path(p: Path) -> str:
    """Show paths under the home folder as ~/... so reports don't record the local username."""
    try:
        return "~/" + str(Path(p).resolve().relative_to(Path.home()))
    except ValueError:
        return str(p)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_text(root: Path) -> str:
    lines = [f"{root.name}/"]
    for d in sorted(p for p in root.rglob("*") if p.is_dir()):
        depth = len(d.relative_to(root).parts)
        n_files = sum(1 for f in d.iterdir() if f.is_file())
        lines.append("  " * depth + f"{d.name}/  ({n_files} files)")
    top_files = sorted(f.name for f in root.iterdir() if f.is_file())
    for f in top_files:
        lines.append(f"  {f}")
    return "\n".join(lines)


def inspect_file(path: Path, root: Path) -> dict:
    rel = path.relative_to(root)
    parts = rel.parts
    split_dir = parts[0] if len(parts) >= 3 else None
    class_dir = parts[1] if len(parts) >= 3 else None
    row = {
        "rel_path": rel.as_posix(),
        "orig_split_dir": split_dir,
        "orig_split": SPLIT_FOLDERS.get(split_dir),
        "orig_class_dir": class_dir,
        "orig_label": FOLDER_TO_LABEL.get(class_dir),
        "extension": path.suffix.lower(),
        "file_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "width": None, "height": None, "mode": None, "format": None, "phash": None,
        "decode_ok": False, "error": "",
    }
    problems = []
    if row["orig_split"] is None:
        problems.append(f"unrecognised split folder {split_dir!r}")
    if row["orig_label"] is None:
        problems.append(f"unrecognised class folder {class_dir!r}")
    if row["extension"] not in IMAGE_EXTS:
        problems.append(f"non-image extension {row['extension']!r}")
    try:
        with Image.open(path) as im:
            row["format"], row["mode"] = im.format, im.mode
            row["width"], row["height"] = im.size
            im.load()  # force a full decode
            row["phash"] = str(imagehash.phash(im.convert("L")))
        row["decode_ok"] = True
    except Exception as e:  # keep the row with the reason
        problems.append(f"decode failed: {type(e).__name__}: {e}")
    row["error"] = "; ".join(problems)
    return row


def exact_duplicate_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, g in df[df.sha256.notna()].groupby("sha256"):
        if len(g) < 2:
            continue
        splits, labels = sorted(set(g.orig_split.dropna())), sorted(set(g.orig_label.dropna()))
        kind = []
        kind.append("cross_split" if len(splits) > 1 else f"within_{splits[0] if splits else 'unknown'}")
        if len(labels) > 1:
            kind.append("label_conflict")
        rows.append({
            "sha256": h, "n_files": len(g), "splits": "|".join(splits), "labels": "|".join(labels),
            "kind": "+".join(kind), "rel_paths": "|".join(sorted(g.rel_path)),
        })
    return pd.DataFrame(rows, columns=["sha256", "n_files", "splits", "labels", "kind", "rel_paths"])


DIHEDRAL = {
    "identity": lambda im: im,
    "flip_lr": lambda im: im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
    "flip_tb": lambda im: im.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
    "rot90": lambda im: im.transpose(Image.Transpose.ROTATE_90),
    "rot180": lambda im: im.transpose(Image.Transpose.ROTATE_180),
    "rot270": lambda im: im.transpose(Image.Transpose.ROTATE_270),
    "transpose": lambda im: im.transpose(Image.Transpose.TRANSPOSE),
    "transverse": lambda im: im.transpose(Image.Transpose.TRANSVERSE),
}


def _grey(path: Path, size: int = 128) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("L").resize((size, size), Image.Resampling.BILINEAR)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def near_duplicate_report(df: pd.DataFrame, root: Path, threshold: int, confirm_corr: float) -> pd.DataFrame:
    """Candidate pairs of distinct-content images (one representative per SHA-256).

    A pair is a candidate when the pHash of A is within `threshold` bits of the pHash of B under any of the
    8 flips/rotations of B (catches flipped/rotated 'augmented' copies). Each candidate is then checked at
    pixel level: Pearson correlation of 128x128 greyscale versions (B in its best-matching orientation).
    `confirmed` = correlation >= confirm_corr. Lower-correlation candidates are kept for review only.
    """
    reps = df[df.decode_ok].drop_duplicates("sha256").reset_index(drop=True)
    greys = [_grey(root / p) for p in reps.rel_path]
    base = np.array([int(str(imagehash.phash(g)), 16) for g in greys], dtype=np.uint64)
    variants = {name: np.array([int(str(imagehash.phash(fn(g))), 16) for g in greys], dtype=np.uint64)
                for name, fn in DIHEDRAL.items()}
    names = list(DIHEDRAL)
    best = {}
    for vi, name in enumerate(names):
        hv = variants[name]
        for i in range(len(base)):
            d = np.bitwise_count(base[i] ^ hv)
            d[i] = 64
            for j in np.nonzero(d <= threshold)[0]:
                key = (min(i, int(j)), max(i, int(j)))
                cand = (int(d[j]), vi, i)  # distance, transform applied to the *other* image, anchor index
                if key not in best or cand[:2] < best[key][:2]:
                    best[key] = cand
    out = []
    for (i, j), (dist, vi, anchor) in sorted(best.items()):
        other = j if anchor == i else i
        a_img = np.asarray(greys[anchor], dtype=np.float32)
        b_img = np.asarray(DIHEDRAL[names[vi]](greys[other]), dtype=np.float32)
        corr = _corr(a_img, b_img)
        a, b = reps.iloc[i], reps.iloc[j]
        out.append({
            "rel_path_a": a.rel_path, "rel_path_b": b.rel_path, "hamming": dist, "transform": names[vi],
            "pixel_corr": round(corr, 5), "confirmed": corr >= confirm_corr,
            "split_a": a.orig_split, "split_b": b.orig_split, "label_a": a.orig_label, "label_b": b.orig_label,
            "sha256_a": a.sha256, "sha256_b": b.sha256,
            "cross_split": a.orig_split != b.orig_split, "label_differs": a.orig_label != b.orig_label,
        })
    return pd.DataFrame(out, columns=["rel_path_a", "rel_path_b", "hamming", "transform", "pixel_corr", "confirmed",
                                      "split_a", "split_b", "label_a", "label_b", "sha256_a", "sha256_b",
                                      "cross_split", "label_differs"])


def near_review_grid(near: pd.DataFrame, root: Path, out: Path, n: int = 12):
    """Visual check of confirmed cross-split / label-differing pairs (highest-risk first)."""
    if not len(near):
        return
    pick = pd.concat([
        near[near.confirmed & near.label_differs].head(4),
        near[near.confirmed & near.cross_split & ~near.label_differs].sample(frac=1, random_state=SEED).head(4),
        near[near.confirmed & (near["transform"] != "identity")].head(2),
        near[~near.confirmed].sample(frac=1, random_state=SEED).head(2),
    ]).drop_duplicates().head(n)
    fig, axes = plt.subplots(len(pick), 2, figsize=(5, 2.5 * len(pick)), squeeze=False)
    for r, (_, row) in enumerate(pick.iterrows()):
        for c, (p, lab) in enumerate([(row.rel_path_a, row.label_a), (row.rel_path_b, row.label_b)]):
            ax = axes[r][c]
            ax.imshow(_grey(root / p, 192), cmap="gray")
            ax.axis("off")
            ax.set_title(f"{Path(p).name} [{lab}]\nd={row.hamming} r={row.pixel_corr:.3f} {row["transform"]}"
                         f"{' CONFIRMED' if row.confirmed else ''}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def sample_grid(df: pd.DataFrame, root: Path, out: Path, per_class: int = 4):
    rng = random.Random(SEED)
    train = df[(df.orig_split == "train") & df.decode_ok]
    fig, axes = plt.subplots(len(CLASSES), per_class, figsize=(2.6 * per_class, 2.8 * len(CLASSES)))
    for r, c in enumerate(CLASSES):
        paths = sorted(train[train.orig_label == c].rel_path)
        picks = rng.sample(paths, min(per_class, len(paths)))
        for k in range(per_class):
            ax = axes[r][k]
            ax.axis("off")
            if k < len(picks):
                with Image.open(root / picks[k]) as im:
                    ax.imshow(im.convert("L"), cmap="gray")
                ax.set_title(f"{DISPLAY_NAMES[c]}\n{Path(picks[k]).name}", fontsize=8)
    fig.suptitle("Training samples by dataset label (seed 42)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", help="Existing local dataset root (contains Training/ and Testing/)")
    ap.add_argument("--near-dup-hamming", type=int, default=NEAR_DUP_HAMMING)
    ap.add_argument("--confirm-corr", type=float, default=CONFIRM_CORR)
    args = ap.parse_args()

    REPORTS.mkdir(exist_ok=True)
    if args.data_dir:
        root, source, version = Path(args.data_dir).expanduser().resolve(), "local directory", None
    else:
        root, source = download_dataset(), f"kagglehub:{KAGGLE_HANDLE}"
        m = re.search(r"versions/(\d+)", root.as_posix())
        version = int(m.group(1)) if m else None
    if not root.is_dir():
        sys.exit(f"Dataset directory not found: {root}")
    print(f"Dataset root: {root} (source={source}, version={version})")

    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    hidden = sorted(p for p in root.rglob("*") if p.is_file() and p.name.startswith("."))
    print(f"Discovered {len(files)} files (+{len(hidden)} hidden, ignored). Hashing and decoding...")
    df = pd.DataFrame([inspect_file(p, root) for p in files])
    df.to_csv(REPORTS / "manifest.csv", index=False)

    # Reconciliation
    n_ok, n_fail = int(df.decode_ok.sum()), int((~df.decode_ok).sum())
    assert len(df) == len(files), "manifest rows != discovered files"
    assert n_ok + n_fail == len(df), "decode counts do not reconcile"

    counts = (df[df.decode_ok].groupby(["orig_label", "orig_split"]).size()
              .unstack(fill_value=0).reindex(CLASSES, fill_value=0))
    counts = counts.reindex(columns=["train", "test"], fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts.loc["total"] = counts.sum()
    counts.to_csv(REPORTS / "class_counts.csv")

    dups = exact_duplicate_report(df)
    dups.to_csv(REPORTS / "duplicates.csv", index=False)
    print("Searching near-duplicates (pHash under 8 flips/rotations + pixel correlation)...")
    near = near_duplicate_report(df, root, args.near_dup_hamming, args.confirm_corr)
    near.to_csv(REPORTS / "near_duplicates.csv", index=False)
    near_review_grid(near, root, REPORTS / "near_duplicate_review.png")
    sample_grid(df, root, REPORTS / "sample_grid.png")

    DATASET_LOCATION.write_text(json.dumps({
        "data_dir": str(root), "source": source, "kaggle_version": version,
        "audited_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))

    # ---- summary numbers
    failed = df[~df.decode_ok]
    flagged = df[df.error != ""]
    cross = dups[dups.kind.str.contains("cross_split")]
    within_train = dups[dups.kind.str.startswith("within_train")]
    within_test = dups[dups.kind.str.startswith("within_test")]
    conflicts = dups[dups.kind.str.contains("label_conflict")]
    files_in_dup_groups = int(dups.n_files.sum()) if len(dups) else 0
    redundant_copies = files_in_dup_groups - len(dups)
    sizes = Counter(zip(df.width, df.height))
    modes = Counter(df["mode"].fillna("n/a"))
    prefixes = Counter(re.sub(r"[_ ]?\(?\d+\)?$", "", Path(p).stem) for p in df.rel_path)

    lines = [
        "# Dataset audit — Brain Tumor MRI Dataset",
        "",
        f"_Generated by `scripts/audit.py` on {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}._",
        "",
        "## Source",
        f"- Source: `{source}`",
        f"- Resolved Kaggle version: **{version if version is not None else 'n/a (local directory)'}**",
        f"- Local root: `{_display_path(root)}` (read-only; nothing in it was modified)",
        "",
        "## Directory tree (as found)",
        "```", tree_text(root), "```",
        "",
        "## Label mapping",
        "Folder names map to canonical labels as follows. The audit flags any folder outside this mapping.",
        "",
        md_table(pd.DataFrame([{"folder": k, "label": v} for k, v in FOLDER_TO_LABEL.items()])),
        "",
        "## Reconciliation",
        f"- Files discovered (non-hidden): **{len(files)}**; hidden files ignored: {len(hidden)}",
        f"- Manifest rows: **{len(df)}** (matches discovered files: {len(df) == len(files)})",
        f"- Decoded OK: **{n_ok}**; failed decodes: **{n_fail}**; {n_ok} + {n_fail} = {n_ok + n_fail}",
        f"- Rows with any flag (unknown folder, non-image extension, decode error): {len(flagged)}",
        f"- Sum of class-count table: {int(counts.loc['total', 'total'])} (= decoded OK images with a known split)",
        "",
        "## Class counts by original split (decoded images)",
        md_table(counts.reset_index().rename(columns={"orig_label": "label"})),
        "",
        "## Image properties",
        f"- Distinct (width, height) sizes: {len(sizes)}; most common: "
        + ", ".join(f"{w}×{h} ({n})" for (w, h), n in sizes.most_common(5)),
        f"- Widths range {int(df.width.min())}–{int(df.width.max())}, heights {int(df.height.min())}–{int(df.height.max())}",
        "- PIL modes: " + ", ".join(f"{m} ({n})" for m, n in modes.most_common()),
        "",
        "## Unreadable images",
        ("None. Every file decoded fully with Pillow." if n_fail == 0 else
         md_table(failed[["rel_path", "error"]])),
        "",
        "## Exact duplicates (identical SHA-256)",
        f"- Duplicate groups: **{len(dups)}**, covering {files_in_dup_groups} files ({redundant_copies} redundant copies)",
        f"- Groups spanning train and test: **{len(cross)}** "
        f"({int(cross.n_files.sum()) if len(cross) else 0} files)",
        f"- Groups within train only: {len(within_train)}; within test only: {len(within_test)}",
        f"- **Identical files with conflicting labels: {len(conflicts)}** "
        f"({int(conflicts.n_files.sum()) if len(conflicts) else 0} files)",
        "- Full list: `reports/duplicates.csv`",
        "",
    ]
    if len(conflicts):
        lines += ["### Label conflicts", md_table(conflicts[["labels", "splits", "rel_paths"]]), ""]
    if len(cross):
        lines += ["### Cross-split duplicate groups (first 15)",
                  md_table(cross[["labels", "n_files", "rel_paths"]].head(15)), ""]
    conf = near[near.confirmed] if len(near) else near
    lines += [
        "## Near-duplicates (different bytes, same picture)",
        f"- Candidate search: 64-bit pHash of greyscale images. Pairs of *different* files (distinct SHA-256) are "
        f"candidates when the distance is ≤ {args.near_dup_hamming} bits under any of 8 flips/rotations of one image.",
        f"- Confirmation: Pearson correlation of 128×128 greyscale pixels (best orientation) ≥ {args.confirm_corr}. "
        "A visual review found these are re-encoded, resized, filtered or flipped copies of one image. "
        "Below this threshold, pairs are often adjacent slices or similar anatomy, so they stay *candidates for review* only.",
        "",
        md_table(pd.DataFrame([
            {"pairs": "all candidates", "count": len(near), "cross train/test": int(near.cross_split.sum()) if len(near) else 0,
             "different labels": int(near.label_differs.sum()) if len(near) else 0},
            {"pairs": f"confirmed (r ≥ {args.confirm_corr})", "count": len(conf),
             "cross train/test": int(conf.cross_split.sum()) if len(conf) else 0,
             "different labels": int(conf.label_differs.sum()) if len(conf) else 0},
        ])),
        "",
        "- Confirmed pairs by matching transform: " + (", ".join(f"{k} ({v})" for k, v in conf["transform"].value_counts().items()) if len(conf) else "none"),
        "- Confirmed cross-split pairs by label: " + (", ".join(f"{k} ({v})" for k, v in conf[conf.cross_split].label_a.value_counts().items()) if len(conf) else "none"),
        "- Full list: `reports/near_duplicates.csv` (with `pixel_corr`, `transform`, `confirmed`); visual check: "
        "`reports/near_duplicate_review.png`.",
        "- **Finding:** the version 2 notes say train/test overlap was eliminated. That holds for byte-identical files, "
        "but not for re-encoded copies of the same picture.",
        "",
    ]
    if len(conf) and conf.label_differs.any():
        lines += ["### Confirmed near-duplicates with conflicting labels",
                  md_table(conf[conf.label_differs][["rel_path_a", "label_a", "rel_path_b", "label_b", "pixel_corr", "transform"]]), ""]
    lines += [
        "## Patient identifiers",
        "- Files in the download: only image files inside `<split>/<class>/`. The download contains no README, CSV, JSON, "
        f"DICOM or other metadata file (non-image extensions found: "
        f"{sorted(set(df.extension) - IMAGE_EXTS) or 'none'}).",
        "- Filename stems follow a per-split, per-class counter pattern. Observed prefixes: "
        + ", ".join(f"`{p}` ({n})" for p, n in prefixes.most_common(10)) + ".",
        "  These are sequential indices. They are **not** used to infer patient identity.",
    ]
    if DOC_EVIDENCE.exists():
        lines += ["", DOC_EVIDENCE.read_text().strip()]
    else:
        lines += ["- External documentation evidence: not recorded (see `docs/patient_id_evidence.md`)."]
    lines += [
        "",
        "## Sample grid",
        "![Training samples](sample_grid.png)",
        "",
        "![Near-duplicate review](near_duplicate_review.png)",
        "",
        "## Implications for splitting",
        "- No reliable patient identifiers are available, so the split groups only by image content (exact SHA-256 plus confirmed near-duplicates). "
        "It can't prevent the same patient appearing on both sides, and results are **image-level**.",
        f"- {len(cross)} cross-split exact-duplicate groups: remove their training-side copies so the supplied test set stays intact.",
        f"- {len(conflicts)} label-conflict groups: exclude from every split.",
        "- Confirmed near-duplicates are grouped like exact duplicates: training copies of test images are removed, and groups with conflicting labels are excluded. Unconfirmed candidates are not grouped. See `reports/splits_summary.md`.",
    ]
    (REPORTS / "audit.md").write_text("\n".join(lines) + "\n")
    print(f"manifest rows={len(df)} ok={n_ok} failed={n_fail} dup_groups={len(dups)} cross_split={len(cross)} "
          f"conflicts={len(conflicts)} near_pairs={len(near)} confirmed={int(near.confirmed.sum()) if len(near) else 0}")
    print(f"Wrote {REPORTS/'audit.md'}")


if __name__ == "__main__":
    main()
