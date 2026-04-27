"""Evaluate anomaly image generation quality and diversity.

Metrics:
    IS       - Inception Score. Quality; independent of reference data.
    IC-LPIPS - Intra-cluster pairwise LPIPS (Ojha et al. 2021). Diversity;
               averaged over per-class clusters.
    FID      - Frechet Inception Distance. Quality vs. reference set.
    KID      - Kernel Inception Distance (MMD, polynomial kernel).

Per the paper motivation (Duan et al. 2023), FID/KID are known to be
unreliable with limited anomaly data (overfitted models score best), so
IS + IC-LPIPS are the primary metrics. FID/KID are computed only when a
reference `--real_dir` is provided.

Expected layout for `--generated_dir` (Format A):
    generated_dir/
        <class>/
            image/   *.jpg|*.png
            mask/    (ignored)

Supported layouts for `--real_dir`:
    Format A:  same as above (<class>/image/*.{jpg,png})
    Labelme :  flat dir of <class>_<idx>.png (+ sibling .json ignored)

Templated paths: both flags may contain `{categories}` and `{classes}`
placeholders. The generated-side template is globbed to discover every
(category, class) pair, then each pair is substituted into the real-side
template directly. All classes belonging to the same category are pooled,
so metrics are keyed as `<category>`.

Example:
    python local/evaluate_generation.py \
        --generated_dir '/research/.../1-fold/{categories}/{classes}' \
        --real_dir '/mnt/datasets/.../fold1_labelme/{categories}_{classes}' \
        --output /research/.../metrics.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def _discover_format_a(root: Path) -> Dict[str, List[Path]]:
    """`<class>/image/*` layout used by AnomalyDiffusion / Seas outputs."""
    by_class: Dict[str, List[Path]] = {}
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        image_dir = cls_dir / "image"
        if not image_dir.is_dir():
            continue
        files = sorted(
            p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS
        )
        if files:
            by_class[cls_dir.name] = files
    return by_class


_LABELME_RE = re.compile(r"^(?P<cls>.+?)_\d+$")


def _discover_labelme_flat(root: Path) -> Dict[str, List[Path]]:
    """Flat directory of `<class>_<idx>.png` files."""
    by_class: Dict[str, List[Path]] = defaultdict(list)
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        m = _LABELME_RE.match(p.stem)
        if not m:
            continue
        by_class[m.group("cls")].append(p)
    return dict(by_class)


def discover_images(root: Path) -> Dict[str, List[Path]]:
    """Auto-detect layout and return {class_name: [image_paths]}."""
    by_class = _discover_format_a(root)
    if by_class:
        return by_class
    return _discover_labelme_flat(root)


# ---------------------------------------------------------------------------
# Templated-path discovery ({categories}/{classes})
# ---------------------------------------------------------------------------

_TEMPLATE_RE = re.compile(r"\{(?:categories|classes)\}")


def _collect_images_from_dir(d: Path) -> List[Path]:
    """Gather image files from a concrete per-(cat,cls) directory.

    Prefers `d/image/*.{ext}` (AnomalyDiffusion output); otherwise recurses
    into `d` so labelme-style dirs with a `train/` subdir of `*.png` (+ sibling
    `*.json`, filtered by extension) also work.
    """
    image_subdir = d / "image"
    if image_subdir.is_dir():
        return sorted(
            p for p in image_subdir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    return sorted(
        p for p in d.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def _are_placeholders_in_same_segment(template: str) -> bool:
    """Check if {categories} and {classes} appear in the same path segment."""
    for seg in template.split("/"):
        if "{categories}" in seg and "{classes}" in seg:
            return True
    return False


def _expand_template_pairs(template: str) -> List[Tuple[str, str, Path]]:
    """Glob a template with {categories}/{classes} placeholders and recover
    each (category, class) pair from matched paths.

    When placeholders are in separate path segments (e.g.
    ``{categories}/{classes}``), each is captured independently.

    When placeholders are in the *same* segment (e.g.
    ``{categories}_{classes}``), splitting is ambiguous because both names
    may contain ``_``.  In that case the whole segment is captured as a
    single token — ``cat`` gets the full segment and ``cls`` is left empty.
    The same token is substituted back into the real-side template for
    *both* ``{categories}`` and ``{classes}``, which reconstructs the
    original directory name correctly.
    """
    same_segment = _are_placeholders_in_same_segment(template)

    glob_pat = _TEMPLATE_RE.sub("*", template)

    if same_segment:
        # Replace the combined "{categories}<sep>{classes}" chunk with a
        # single capture group so we don't have to split ambiguously.
        regex_src = re.escape(template)
        # Find the segment that has both placeholders and replace it as a whole.
        for seg in template.split("/"):
            if "{categories}" in seg and "{classes}" in seg:
                regex_src = regex_src.replace(
                    re.escape(seg), r"(?P<catcls>[^/]+)"
                )
                break
        regex = re.compile(regex_src + r"/?$")

        pairs: List[Tuple[str, str, Path]] = []
        for m in sorted(glob.glob(glob_pat)):
            rm = regex.match(m)
            if rm is None:
                continue
            catcls = rm.group("catcls")
            # Store full token as cat; cls is empty.  _instantiate_template
            # will substitute catcls into both placeholders via the caller.
            pairs.append((catcls, "", Path(m)))
        return pairs
    else:
        regex_src = re.escape(template)
        regex_src = regex_src.replace(
            re.escape("{categories}"), r"(?P<cat>[^/]+)"
        )
        regex_src = regex_src.replace(
            re.escape("{classes}"), r"(?P<cls>[^/]+)"
        )
        regex = re.compile(regex_src + r"/?$")

        pairs = []
        for m in sorted(glob.glob(glob_pat)):
            rm = regex.match(m)
            if rm is None:
                continue
            d = rm.groupdict()
            pairs.append((d.get("cat", ""), d.get("cls", ""), Path(m)))
        return pairs


def _instantiate_template(template: str, cat: str, cls: str) -> Path:
    if _are_placeholders_in_same_segment(template) and not cls:
        # Same-segment mode: cat holds the full combined token (e.g.
        # "bottle_broken_large").  Replace the whole segment pattern
        # (e.g. "{categories}_{classes}") with the token.
        for seg in template.split("/"):
            if "{categories}" in seg and "{classes}" in seg:
                template = template.replace(seg, cat)
                break
        return Path(template)
    return Path(template.replace("{categories}", cat).replace("{classes}", cls))


def _discover_categories_from_dir(parent: Path) -> List[str]:
    """Discover category names from a directory that contains both bare
    category dirs (e.g. ``bottle/``) and ``category_class`` dirs (e.g.
    ``bottle_broken_large/``).

    A directory name is considered a category if other sibling directories
    start with ``<name>_`` **and** the name itself is not a sub-entry of
    another category (e.g. ``juice_bottle_misplaced`` starts with category
    ``juice_bottle_`` so it is a defect, not a category).

    Returns categories sorted longest-first so that ``metal_nut`` matches
    before ``metal``.
    """
    all_dirs = sorted(d.name for d in parent.iterdir() if d.is_dir())
    # First pass: candidates are dirs that are prefixes of other dirs.
    candidates = []
    for d in all_dirs:
        prefix = d + "_"
        if any(other.startswith(prefix) for other in all_dirs if other != d):
            candidates.append(d)
    # Second pass: remove candidates that are themselves children of another
    # candidate (e.g. juice_bottle_misplaced is a child of juice_bottle).
    categories = []
    for d in candidates:
        if not any(
            d.startswith(other + "_") for other in candidates if other != d
        ):
            categories.append(d)
    return sorted(categories, key=len, reverse=True)


def _split_catcls(catcls: str, categories: List[str]) -> Tuple[str, str]:
    """Split a combined ``category_class`` string using known categories.

    Tries the longest matching category first (so ``metal_nut`` wins over
    ``metal``).  Falls back to using the full string as the category.
    """
    for cat in categories:
        if catcls.startswith(cat + "_"):
            return cat, catcls[len(cat) + 1 :]
    return catcls, ""


def discover_paired_images(
    gen_template: str, real_template: Optional[str]
) -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]]]:
    """Return (gen_by_category, real_by_category) with matching category keys.

    If `gen_template` has no placeholders, falls back to plain-directory
    discovery (Format A or labelme-flat) for both sides. Otherwise the
    generated template is globbed to enumerate (cat, cls) pairs and each pair
    is substituted into `real_template` directly — avoiding the parsing
    ambiguity of `{categories}_{classes}` when class names contain `_`.

    When both placeholders are in the same path segment, categories are
    discovered from the real-side directory listing and all defect classes
    belonging to the same category are pooled together.
    """
    if not _TEMPLATE_RE.search(gen_template):
        gen_by_class = discover_images(Path(gen_template))
        real_by_class: Dict[str, List[Path]] = {}
        if real_template is not None:
            real_by_class = discover_images(Path(real_template))
        return gen_by_class, real_by_class

    same_segment = _are_placeholders_in_same_segment(gen_template)

    # When placeholders are in the same segment, discover valid category
    # names from the real-side directory so we can split unambiguously.
    categories: List[str] = []
    if same_segment and real_template is not None:
        real_parent = _instantiate_template(
            real_template, "__PROBE__", "__PROBE__"
        ).parent
        # Walk up until we find a directory that actually exists.
        while not real_parent.is_dir() and real_parent != real_parent.parent:
            real_parent = real_parent.parent
        if real_parent.is_dir():
            categories = _discover_categories_from_dir(real_parent)

    gen_by_class: Dict[str, List[Path]] = defaultdict(list)
    real_by_class: Dict[str, List[Path]] = defaultdict(list)
    for cat, cls, gen_path in _expand_template_pairs(gen_template):
        if same_segment and not cls and categories:
            # Resolve the real category from the combined token.
            real_cat, real_cls = _split_catcls(cat, categories)
            key = real_cat
        else:
            key = cat or cls
        gen_by_class[key].extend(_collect_images_from_dir(gen_path))
        if real_template is not None:
            real_path = _instantiate_template(real_template, cat, cls)
            if real_path.is_dir():
                real_by_class[key].extend(_collect_images_from_dir(real_path))
    return (
        {k: sorted(v) for k, v in gen_by_class.items() if v},
        {k: sorted(v) for k, v in real_by_class.items() if v},
    )


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_uint8_batch(paths: List[Path], size: int) -> torch.Tensor:
    """Load RGB images resized to (size, size) as uint8 [N, 3, H, W]."""
    out = torch.empty((len(paths), 3, size, size), dtype=torch.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = im.convert("RGB").resize((size, size), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8)  # (H, W, 3)
        out[i] = torch.from_numpy(arr).permute(2, 0, 1)
    return out


def _batched(tensor: torch.Tensor, batch_size: int):
    for i in range(0, tensor.shape[0], batch_size):
        yield tensor[i : i + batch_size]


# ---------------------------------------------------------------------------
# Metric wrappers
# ---------------------------------------------------------------------------

def compute_inception_score(
    images_uint8: torch.Tensor,
    device: torch.device,
    batch_size: int,
    splits: int = 10,
) -> Tuple[float, float]:
    from torchmetrics.image.inception import InceptionScore

    splits = max(1, min(splits, images_uint8.shape[0]))
    metric = InceptionScore(splits=splits, normalize=False).to(device)
    for batch in _batched(images_uint8, batch_size):
        metric.update(batch.to(device))
    mean, std = metric.compute()
    return float(mean), float(std)


def compute_fid(
    real_uint8: torch.Tensor,
    fake_uint8: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> float:
    from torchmetrics.image.fid import FrechetInceptionDistance

    metric = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    for batch in _batched(real_uint8, batch_size):
        metric.update(batch.to(device), real=True)
    for batch in _batched(fake_uint8, batch_size):
        metric.update(batch.to(device), real=False)
    return float(metric.compute())


def compute_kid(
    real_uint8: torch.Tensor,
    fake_uint8: torch.Tensor,
    device: torch.device,
    batch_size: int,
    subsets: int = 100,
) -> Tuple[float, float]:
    from torchmetrics.image.kid import KernelInceptionDistance

    subset_size = min(50, real_uint8.shape[0], fake_uint8.shape[0])
    if subset_size < 2:
        return float("nan"), float("nan")
    metric = KernelInceptionDistance(
        subset_size=subset_size, subsets=subsets, normalize=False
    ).to(device)
    for batch in _batched(real_uint8, batch_size):
        metric.update(batch.to(device), real=True)
    for batch in _batched(fake_uint8, batch_size):
        metric.update(batch.to(device), real=False)
    mean, std = metric.compute()
    return float(mean), float(std)


# ---------------------------------------------------------------------------
# IC-LPIPS (Ojha et al. 2021)
# ---------------------------------------------------------------------------

def _uint8_to_lpips(images_uint8: torch.Tensor) -> torch.Tensor:
    """Convert [0, 255] uint8 to [-1, 1] float as LPIPS expects."""
    return images_uint8.float().div_(127.5).sub_(1.0)


def compute_ic_lpips_cluster(
    lpips_net,
    images_uint8: torch.Tensor,
    device: torch.device,
    max_pairs: int,
    batch_size: int,
    rng: random.Random,
) -> float:
    """Mean pairwise LPIPS within one cluster (one anomaly class).

    If C(n, 2) <= max_pairs we compute all pairs; otherwise we sample
    `max_pairs` unordered pairs uniformly without replacement.
    """
    n = images_uint8.shape[0]
    if n < 2:
        return float("nan")

    all_pairs = n * (n - 1) // 2
    if all_pairs <= max_pairs:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        seen = set()
        pairs: List[Tuple[int, int]] = []
        while len(pairs) < max_pairs:
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            pairs.append((a, b))

    images_float = _uint8_to_lpips(images_uint8)

    total = 0.0
    count = 0
    with torch.no_grad():
        for k in range(0, len(pairs), batch_size):
            chunk = pairs[k : k + batch_size]
            idx_a = torch.tensor([p[0] for p in chunk])
            idx_b = torch.tensor([p[1] for p in chunk])
            a = images_float.index_select(0, idx_a).to(device)
            b = images_float.index_select(0, idx_b).to(device)
            d = lpips_net(a, b).view(-1)
            total += float(d.sum().item())
            count += d.shape[0]

    return total / max(count, 1)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generated_dir", type=str, default='/research/experiments/gwangyeol/MVTEC-AD/AnomalyDiffusion/1-fold/{categories}/{classes}')
    parser.add_argument(
        "--real_dir",
        type=str,
        default='/mnt/datasets/research/benchmarks/academic_labelme/generation/mvtec_anomaly_detection_metric/fold1_labelme/{categories}_{classes}',
        help="Reference real images for FID/KID. Omit to skip FID/KID.",
    )
    parser.add_argument("--output", type=str, default="test.json", help="JSON path for metrics.")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--lpips_net",
        type=str,
        default="alex",
        choices=["alex", "vgg", "squeeze"],
        help="Backbone for LPIPS. 'alex' matches Ojha et al. 2021.",
    )
    parser.add_argument(
        "--ic_lpips_max_pairs",
        type=int,
        default=10000,
        help="Per-class cap on sampled pairs for IC-LPIPS.",
    )
    parser.add_argument(
        "--is_splits",
        type=int,
        default=10,
        help="Number of splits for Inception Score.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[evaluate_generation] device={device}")

    gen_by_class, real_by_class = discover_paired_images(
        args.generated_dir, args.real_dir
    )
    if not gen_by_class:
        raise SystemExit(f"No generated images found under {args.generated_dir}")
    if args.real_dir is not None and not real_by_class:
        print(
            f"[warn] --real_dir given but no images found under {args.real_dir}; "
            "skipping FID/KID"
        )

    total_gen = sum(len(v) for v in gen_by_class.values())
    print(f"[evaluate_generation] generated: {len(gen_by_class)} classes, {total_gen} images")
    for cls, paths in gen_by_class.items():
        print(f"  gen/{cls}: {len(paths)}")
    if real_by_class:
        total_real = sum(len(v) for v in real_by_class.values())
        print(f"[evaluate_generation] real: {len(real_by_class)} classes, {total_real} images")
        for cls, paths in real_by_class.items():
            print(f"  real/{cls}: {len(paths)}")

    # Preload per-class image tensors (at target size, uint8).
    print("[evaluate_generation] loading generated images ...")
    gen_tensors: Dict[str, torch.Tensor] = {
        cls: load_uint8_batch(paths, args.image_size)
        for cls, paths in tqdm(gen_by_class.items(), desc="gen")
    }
    real_tensors: Dict[str, torch.Tensor] = {}
    if real_by_class:
        print("[evaluate_generation] loading real images ...")
        real_tensors = {
            cls: load_uint8_batch(paths, args.image_size)
            for cls, paths in tqdm(real_by_class.items(), desc="real")
        }

    results: Dict[str, Dict[str, float]] = {}

    # --- Inception Score (quality, no reference needed) ----------------------
    print("[evaluate_generation] computing Inception Score ...")
    is_per_class: Dict[str, Dict[str, float]] = {}
    for cls, tensor in tqdm(gen_tensors.items(), desc="is"):
        is_mean, is_std = compute_inception_score(
            tensor, device=device, batch_size=args.batch_size, splits=args.is_splits
        )
        is_per_class[cls] = {"mean": is_mean, "std": is_std}
    gen_all = torch.cat(list(gen_tensors.values()), dim=0)
    is_overall_mean, is_overall_std = compute_inception_score(
        gen_all, device=device, batch_size=args.batch_size, splits=args.is_splits
    )
    finite_is = [v["mean"] for v in is_per_class.values() if np.isfinite(v["mean"])]
    results["inception_score"] = {
        "overall": {"mean": is_overall_mean, "std": is_overall_std},
        "class_mean": float(np.mean(finite_is)) if finite_is else float("nan"),
        "per_class": is_per_class,
    }
    print(
        f"  IS (overall): {is_overall_mean:.4f} +/- {is_overall_std:.4f}  |  "
        f"class-mean: {results['inception_score']['class_mean']:.4f}"
    )
    for cls, v in is_per_class.items():
        print(f"    {cls}: {v['mean']:.4f} +/- {v['std']:.4f}")

    # --- IC-LPIPS (diversity) ------------------------------------------------
    print("[evaluate_generation] computing IC-LPIPS ...")
    import lpips as _lpips

    lpips_net = _lpips.LPIPS(net=args.lpips_net, verbose=False).to(device).eval()
    for p in lpips_net.parameters():
        p.requires_grad_(False)

    ic_lpips_per_class: Dict[str, float] = {}
    for cls, tensor in tqdm(gen_tensors.items(), desc="ic-lpips"):
        ic_lpips_per_class[cls] = compute_ic_lpips_cluster(
            lpips_net,
            tensor,
            device=device,
            max_pairs=args.ic_lpips_max_pairs,
            batch_size=args.batch_size,
            rng=rng,
        )
    finite_vals = [v for v in ic_lpips_per_class.values() if np.isfinite(v)]
    ic_lpips_mean = float(np.mean(finite_vals)) if finite_vals else float("nan")
    results["ic_lpips"] = {
        "mean": ic_lpips_mean,
        "per_class": ic_lpips_per_class,
    }
    print(f"  IC-LPIPS (mean over classes): {ic_lpips_mean:.4f}")
    for cls, v in ic_lpips_per_class.items():
        print(f"    {cls}: {v:.4f}")

    # --- FID / KID (quality vs. reference) -----------------------------------
    if real_tensors:
        print("[evaluate_generation] computing FID / KID ...")
        fid_per_class: Dict[str, float] = {}
        kid_per_class: Dict[str, Dict[str, float]] = {}
        for cls, gen_t in tqdm(gen_tensors.items(), desc="fid/kid"):
            real_t = real_tensors.get(cls)
            if real_t is None or real_t.shape[0] < 2:
                fid_per_class[cls] = float("nan")
                kid_per_class[cls] = {"mean": float("nan"), "std": float("nan")}
                continue
            fid_per_class[cls] = compute_fid(
                real_t, gen_t, device=device, batch_size=args.batch_size
            )
            kid_mean, kid_std = compute_kid(
                real_t, gen_t, device=device, batch_size=args.batch_size
            )
            kid_per_class[cls] = {"mean": kid_mean, "std": kid_std}

        # Aggregate over all classes (union of real/generated).
        shared_classes = [c for c in gen_tensors if c in real_tensors]
        if shared_classes:
            real_all = torch.cat([real_tensors[c] for c in shared_classes], dim=0)
            gen_shared = torch.cat([gen_tensors[c] for c in shared_classes], dim=0)
            fid_all = compute_fid(
                real_all, gen_shared, device=device, batch_size=args.batch_size
            )
            kid_all_mean, kid_all_std = compute_kid(
                real_all, gen_shared, device=device, batch_size=args.batch_size
            )
        else:
            fid_all = float("nan")
            kid_all_mean = kid_all_std = float("nan")

        finite_fid = [v for v in fid_per_class.values() if np.isfinite(v)]
        results["fid"] = {
            "overall": fid_all,
            "class_mean": float(np.mean(finite_fid)) if finite_fid else float("nan"),
            "per_class": fid_per_class,
        }
        finite_kid = [v["mean"] for v in kid_per_class.values() if np.isfinite(v["mean"])]
        results["kid"] = {
            "overall": {"mean": kid_all_mean, "std": kid_all_std},
            "class_mean": float(np.mean(finite_kid)) if finite_kid else float("nan"),
            "per_class": kid_per_class,
        }
        print(f"  FID (overall): {fid_all:.4f}  |  class-mean: {results['fid']['class_mean']:.4f}")
        print(
            f"  KID (overall): {kid_all_mean:.4f} +/- {kid_all_std:.4f}  |  "
            f"class-mean: {results['kid']['class_mean']:.4f}"
        )

    summary = {
        "generated_dir": args.generated_dir,
        "real_dir": args.real_dir,
        "image_size": args.image_size,
        "lpips_net": args.lpips_net,
        "metrics": results,
    }

    def _nan_to_null(obj):
        if isinstance(obj, dict):
            return {k: _nan_to_null(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_nan_to_null(v) for v in obj]
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        return obj

    serializable = _nan_to_null(summary)
    print("\n[evaluate_generation] summary:")
    print(json.dumps(serializable, indent=2))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(serializable, indent=2))
        print(f"[evaluate_generation] wrote {out_path}")


if __name__ == "__main__":
    main()
 