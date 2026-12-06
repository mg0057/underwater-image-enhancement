"""
Visual test: run every technique and pipeline on one image per dataset.

For each dataset this saves one grid figure to figures/techniques_test/
(original + 9 techniques + 3 pipelines + the adaptive pipeline's step list),
and prints how long each technique took and a quick check of every output
(same size as the input, uint8, mean brightness).

Run:  python test_techniques.py   (works from any folder)
"""

import textwrap
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

import techniques as T
from adaptive import PIPELINE_NAME, adaptive_enhance
from analyze import load_image, resize_to_max_width

SCRIPT_DIR = Path(__file__).resolve().parent
DATASETS_DIR = SCRIPT_DIR.parent / "datasets"
OUT_DIR = SCRIPT_DIR / "figures" / "techniques_test"

# Added to the figure file names. v1 (no suffix) = first version of the
# techniques; "_v2" = after fixing UDCP over-correction and adding limits to
# the adaptive pipeline. Old figures are kept for the before/after in the
# report. "_v3" = WB gain cap in params, adaptive dehaze omega 0.85.
# "_final" = final parameter choices from the Step 3.4 experiments
# (see PARAMETER_CHOICES.md). Change this for the next version.
FIGURE_SUFFIX = "_final"

# One test image per dataset, chosen to show that dataset's main problems
# (see problems.csv from Task 1).
TEST_IMAGES = {
    "UODD": "uodd_01.jpg",  # green cast, low contrast, blur
    "RUOD": "ruod_05.jpg",  # heavy haze, low contrast, blur
    "UDD": "udd_10.jpg",    # green cast, haze, low contrast, blur
}

# (title shown on the figure, function). Every function: BGR in -> BGR out.
TECHNIQUES = [
    ("White balance (Gray World)", T.white_balance_grayworld),
    ("Histogram equalization (Y)", T.histogram_equalization),
    ("CLAHE (L, clip 2, 8x8)", T.clahe),
    ("Gamma correction (auto)", T.gamma_correction),
    ("Contrast stretch (1-99%)", T.contrast_stretch),
    ("Denoise (NL-means, h=5)", T.denoise),
    ("Sharpen (unsharp, amount 1)", T.sharpen),
    ("Dehaze (UDCP + guided filter,\nomega 0.9, red <= 1.5x, t_min 0.2)",
     T.dehaze_udcp),
    ("Fusion (Ancuti, sharpen 1.5)\n+ 1-99% stretch (all channels)", T.fusion),
    ("UODD pipeline: WB > CLAHE 2.0\n> Denoise h=3 > Sharpen 0.5",
     T.uodd_pipeline),
    ("UDD pipeline\nFusion (gamma 1.3, sharpen 1.5)", T.udd_pipeline),
]


def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def run_dataset(dataset, filename):
    # Resize to max 1280px wide first: same size as in the analysis, and
    # much faster (denoising a 4K image takes very long).
    img = resize_to_max_width(load_image(DATASETS_DIR / dataset / filename))
    h, w = img.shape[:2]
    print(f"\n{dataset}: {filename} ({w}x{h})")
    print(f"  {'Technique':<34}{'Time (s)':>9}{'Mean':>8}  Check")

    results = [("Original", img)]
    for title, func in TECHNIQUES:
        start = time.perf_counter()
        out = func(img)
        secs = time.perf_counter() - start
        ok = (out.shape == img.shape and out.dtype == np.uint8)
        name = title.replace("\n", " ")
        print(f"  {name:<34}{secs:>9.2f}{out.mean():>8.1f}  "
              f"{'OK' if ok else 'FAILED: ' + str(out.shape) + str(out.dtype)}")
        results.append((title, out))

    start = time.perf_counter()
    adaptive_out, steps = adaptive_enhance(img)
    secs = time.perf_counter() - start
    ok = adaptive_out.shape == img.shape and adaptive_out.dtype == np.uint8
    print(f"  {PIPELINE_NAME:<34}{secs:>9.2f}{adaptive_out.mean():>8.1f}  "
          f"{'OK' if ok else 'FAILED'}")
    results.append((f"{PIPELINE_NAME}\n(RUOD pipeline)", adaptive_out))
    print("  Adaptive steps:")
    for s in steps:
        print(f"    - {s}")

    # Grid: 3 rows x 5 columns. 13 images, the last two cells hold the
    # adaptive pipeline's step list.
    fig = plt.figure(figsize=(22, 10.5))
    grid = GridSpec(3, 5, figure=fig, hspace=0.35, wspace=0.05)
    for k, (title, im) in enumerate(results):
        ax = fig.add_subplot(grid[k // 5, k % 5])
        ax.imshow(bgr_to_rgb(im))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    ax_text = fig.add_subplot(grid[2, 3:])
    ax_text.axis("off")
    # Long step descriptions are wrapped so they stay inside the figure.
    wrapped = "\n".join(
        textwrap.fill(s, width=78, initial_indent="- ",
                      subsequent_indent="  ")
        for s in steps)
    ax_text.text(0.02, 0.95, f"{PIPELINE_NAME} - steps:\n\n" + wrapped,
                 va="top", ha="left", fontsize=8, family="monospace",
                 transform=ax_text.transAxes)
    fig.suptitle(f"{dataset} - {filename}: all techniques and pipelines"
                 f" ({FIGURE_SUFFIX.strip('_') or 'v1'})",
                 fontsize=14)
    out_path = OUT_DIR / f"{dataset.lower()}_techniques{FIGURE_SUFFIX}.png"
    fig.savefig(out_path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for dataset, filename in TEST_IMAGES.items():
        run_dataset(dataset, filename)


if __name__ == "__main__":
    main()
