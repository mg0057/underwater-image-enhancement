"""
Run all techniques on all 30 images (Phase 4 / Task 3:
Original -> Technique -> Enhanced comparison).

For every image of UODD, RUOD and UDD this script:
  1. applies 8 techniques: White Balance, Histogram Equalization, CLAHE,
     Gamma, Dehaze (UDCP), Fusion, UODD pipeline, Adaptive. One of them is
     the dataset's MAIN technique:
         UODD -> UODD pipeline
         RUOD -> Adaptive Color Correction (Mehak)
         UDD  -> Fusion
  2. saves full-size results  -> enhancement/output/<DATASET>/<slug>/<image>.jpg
  3. saves web copies (max 1280px wide, JPEG quality 85)
                              -> web/public/images/<dataset>/original/<image>.jpg
                              -> web/public/images/<dataset>/<slug>/<image>.jpg
  4. computes metrics for the original and every result, and marks
     Color / Contrast / Brightness / Visibility / Sharpness / Overall as
     "Improved" or "Not improved" compared with the original
  5. saves the adaptive pipeline's steps and reasons for every image
  6. writes web/src/data/imageData.json for the React app
  7. saves results.csv and results_summary.csv
  8. saves comparison figures to figures/comparison/

Images are processed at FULL size. Metrics are measured on the image
resized to max 1280px wide (same as the analysis and the experiments), so
all images are compared at a similar scale.

Run:  python run_all.py   (works from any folder; uses all CPU cores but one)
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import techniques as T
from adaptive import PIPELINE_NAME, adaptive_enhance
from analyze import brightness, contrast, load_image, resize_to_max_width
from metrics import all_metrics

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATASETS_DIR = PROJECT_DIR / "datasets"
OUTPUT_DIR = SCRIPT_DIR / "output"
WEB_IMAGES_DIR = PROJECT_DIR / "web" / "public" / "images"
WEB_DATA_JSON = PROJECT_DIR / "web" / "src" / "data" / "imageData.json"
FIG_DIR = SCRIPT_DIR / "figures" / "comparison"

DATASETS = ["UODD", "RUOD", "UDD"]

FULL_JPEG_QUALITY = 95  # full-size deliverable
WEB_JPEG_QUALITY = 85   # web copies (smaller files, loads fast)
WEB_MAX_WIDTH = 1280

# Comfortable brightness range (mean V of HSV, 0-255). Brightness counts as
# "Improved" if the result is closer to this range than the original.
GOOD_BRIGHTNESS = (100, 170)

# (display name, slug, function). Every function: BGR in -> BGR out.
TECHNIQUES = [
    ("White Balance", "white_balance", T.white_balance_grayworld),
    ("Histogram Equalization", "histogram_equalization",
     T.histogram_equalization),
    ("CLAHE", "clahe", T.clahe),
    ("Gamma Correction", "gamma", T.gamma_correction),
    ("Dehaze (UDCP)", "dehaze_udcp", T.dehaze_udcp),
    ("Fusion", "fusion", T.udd_pipeline),
    ("UODD Pipeline", "uodd_pipeline", T.uodd_pipeline),
    (PIPELINE_NAME, "adaptive", None),  # handled separately (returns steps)
]

MAIN_TECHNIQUE = {"UODD": "uodd_pipeline", "RUOD": "adaptive",
                  "UDD": "fusion"}

DATASET_INFO = {
    "UODD": {
        "name": "UODD",
        "fullName": "Underwater Object Detection Dataset",
        "totalImages": 3194,
        "description": ("From the paper \"Underwater Species Detection "
                        "using Channel Sharpening Attention\"; COCO-format "
                        "annotations."),
    },
    "RUOD": {
        "name": "RUOD",
        "fullName": "Real-world Underwater Object Detection dataset",
        "totalImages": 14000,
        "description": ("Real-world underwater scenes for general underwater "
                        "object detection."),
    },
    "UDD": {
        "name": "UDD",
        "fullName": "Underwater open-sea farm object Detection Dataset",
        "totalImages": 2227,
        "description": ("3 classes (sea cucumber, sea urchin, scallop); "
                        "collected in a real open-sea farm for underwater "
                        "robot picking."),
    },
}

METRIC_COLS = ["uiqm", "uicm", "uism", "uiconm", "uciqe", "entropy",
               "avg_gradient", "colorfulness", "brightness", "contrast"]

# Which metric decides each "Improved" flag (higher = better for all,
# except brightness, which is handled separately).
FLAG_METRICS = {
    "color": "uicm",          # colorfulness part of UIQM
    "contrast": "uiconm",     # contrast part of UIQM
    "visibility": "entropy",  # amount of visible detail/information
    "sharpness": "avg_gradient",
    "overall": "uiqm",
}
FLAG_NAMES = ["color", "contrast", "brightness", "visibility", "sharpness",
              "overall"]


# ---------------------------------------------------------------------------
# Measuring and comparing
# ---------------------------------------------------------------------------
def measure(img):
    """All metrics, measured on the image resized to max 1280px wide."""
    small = resize_to_max_width(img)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    m = all_metrics(small)
    m["brightness"] = brightness(small)
    m["contrast"] = contrast(gray)
    return m


def brightness_distance(b):
    """How far the brightness is from the comfortable range (0 = inside)."""
    low, high = GOOD_BRIGHTNESS
    return max(low - b, 0.0, b - high)


def improved_flags(before, after):
    """True/False per quality aspect: is the result better than the original?

    Color, contrast, visibility, sharpness, overall: the metric went up.
    Brightness: the result is closer to the 100-170 range than the
    original. If the original was already inside the range, brightness
    cannot move closer, so it is "Not improved" (it did not need fixing).
    """
    flags = {k: bool(after[m] > before[m]) for k, m in FLAG_METRICS.items()}
    flags["brightness"] = bool(brightness_distance(after["brightness"])
                               < brightness_distance(before["brightness"]))
    return {k: flags[k] for k in FLAG_NAMES}


# ---------------------------------------------------------------------------
# Saving images
# ---------------------------------------------------------------------------
def save_jpeg(path, img, quality):
    """Save as JPEG. imencode + tofile also works with any path on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"Could not encode {path}")
    buf.tofile(str(path))


def web_path(dataset, slug, filename):
    return WEB_IMAGES_DIR / dataset.lower() / slug / filename


def web_url(dataset, slug, filename):
    """Path as the React app sees it (files in public/ are served from /)."""
    return f"/images/{dataset.lower()}/{slug}/{filename}"


# ---------------------------------------------------------------------------
# Worker: one image, all techniques
# ---------------------------------------------------------------------------
def process_image(task):
    dataset, path = task
    img = load_image(path)
    name = path.name

    save_jpeg(web_path(dataset, "original", name),
              resize_to_max_width(img, WEB_MAX_WIDTH), WEB_JPEG_QUALITY)
    before = measure(img)
    rows = [{"dataset": dataset, "image": name, "technique": "Original",
             "slug": "original", "is_main": False, **before,
             **{f"improved_{k}": None for k in FLAG_NAMES}}]
    steps = []

    for display, slug, func in TECHNIQUES:
        if slug == "adaptive":
            out, steps = adaptive_enhance(img)
        else:
            out = func(img)
        save_jpeg(OUTPUT_DIR / dataset / slug / name, out, FULL_JPEG_QUALITY)
        save_jpeg(web_path(dataset, slug, name),
                  resize_to_max_width(out, WEB_MAX_WIDTH), WEB_JPEG_QUALITY)
        after = measure(out)
        flags = improved_flags(before, after)
        rows.append({"dataset": dataset, "image": name,
                     "technique": display, "slug": slug,
                     "is_main": slug == MAIN_TECHNIQUE[dataset], **after,
                     **{f"improved_{k}": v for k, v in flags.items()}})

    h, w = img.shape[:2]
    return dataset, name, (w, h), rows, steps


# ---------------------------------------------------------------------------
# JSON for the web app
# ---------------------------------------------------------------------------
def rounded_metrics(row):
    return {m: round(float(row[m]), 4) for m in METRIC_COLS}


def build_json(df, steps_by_image, sizes):
    problems = pd.read_csv(SCRIPT_DIR / "problems.csv")
    mapping = pd.read_csv(DATASETS_DIR / "filename_mapping.csv")
    original_names = dict(zip(mapping["new_filename"],
                              mapping["original_filename"]))
    names = {slug: display for display, slug, _ in TECHNIQUES}

    datasets = []
    for ds in DATASETS:
        ds_problems = problems[problems["dataset"] == ds]
        total = len(ds_problems)
        counts = {}
        for text in ds_problems["problems"]:
            for p in ([] if text == "None" else text.split("; ")):
                counts[p] = counts.get(p, 0) + 1
        problem_list = [{"problem": p, "images": c, "total": total,
                         "main": c / total >= 0.5}
                        for p, c in sorted(counts.items(),
                                           key=lambda pc: -pc[1])]

        images = []
        for name in sorted(df[df["dataset"] == ds]["image"].unique()):
            rows = df[(df["dataset"] == ds) & (df["image"] == name)]
            orig = rows[rows["slug"] == "original"].iloc[0]
            techs = []
            for _, r in rows[rows["slug"] != "original"].iterrows():
                t = {
                    "name": r["technique"],
                    "slug": r["slug"],
                    "path": web_url(ds, r["slug"], name),
                    "isMain": bool(r["is_main"]),
                    "metrics": rounded_metrics(r),
                    "improved": {k: ("Improved" if r[f"improved_{k}"]
                                     else "Not improved")
                                 for k in FLAG_NAMES},
                }
                if r["slug"] == "adaptive":
                    t["steps"] = steps_by_image[(ds, name)]
                techs.append(t)
            best = max(techs, key=lambda t: t["metrics"]["uiqm"])
            img_problems = ds_problems[ds_problems["image"] == name][
                "problems"].iloc[0]
            w, h = sizes[(ds, name)]
            images.append({
                "id": Path(name).stem,
                "file": name,
                "originalDatasetFile": original_names.get(name),
                "width": w,
                "height": h,
                "problems": ([] if img_problems == "None"
                             else img_problems.split("; ")),
                "original": {"path": web_url(ds, "original", name),
                             "metrics": rounded_metrics(orig)},
                "techniques": techs,
                "bestTechnique": {"name": best["name"], "slug": best["slug"],
                                  "uiqm": best["metrics"]["uiqm"]},
            })

        datasets.append({
            "id": ds.lower(),
            **DATASET_INFO[ds],
            "problems": problem_list,
            "mainTechnique": {"name": names[MAIN_TECHNIQUE[ds]],
                              "slug": MAIN_TECHNIQUE[ds]},
            "images": images,
        })

    data = {
        "project": "Underwater Image Enhancement & Web-Based Visualization",
        "metricsNote": ("UIQM and UCIQE are no-reference underwater quality "
                        "metrics (higher = better). Improved flags compare "
                        "each result with its original: color = UICM, "
                        "contrast = UIConM, brightness = closer to the "
                        f"{GOOD_BRIGHTNESS[0]}-{GOOD_BRIGHTNESS[1]} range, "
                        "visibility = entropy, sharpness = average gradient, "
                        "overall = UIQM."),
        "techniques": [{"name": d, "slug": s} for d, s, _ in TECHNIQUES],
        "datasets": datasets,
    }
    WEB_DATA_JSON.parent.mkdir(parents=True, exist_ok=True)
    WEB_DATA_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def build_summary(df):
    """Average per technique per dataset, % of images improved, and the best
    technique per dataset (highest mean UIQM)."""
    order = ["Original"] + [d for d, _, _ in TECHNIQUES]
    flag_cols = [f"improved_{k}" for k in FLAG_NAMES]
    tech = df[df["slug"] != "original"].copy()
    tech[flag_cols] = tech[flag_cols].astype(float)

    means = df.groupby(["dataset", "technique"])[METRIC_COLS].mean()
    pct = (tech.groupby(["dataset", "technique"])[flag_cols].mean() * 100)
    pct.columns = [c.replace("improved_", "pct_improved_") for c in pct.columns]
    summary = means.join(pct).reset_index()
    summary["is_main"] = summary.apply(
        lambda r: any(s == MAIN_TECHNIQUE[r["dataset"]] and d == r["technique"]
                      for d, s, _ in TECHNIQUES), axis=1)
    best = (summary[summary["technique"] != "Original"]
            .sort_values("uiqm", ascending=False)
            .groupby("dataset")["technique"].first())
    summary["best_in_dataset"] = summary.apply(
        lambda r: best[r["dataset"]] == r["technique"], axis=1)
    summary["dataset"] = pd.Categorical(summary["dataset"], DATASETS, ordered=True)
    summary["technique"] = pd.Categorical(summary["technique"], order,
                                          ordered=True)
    return summary.sort_values(["dataset", "technique"]).reset_index(drop=True)


def print_summary(summary):
    cols = ["uiqm", "uciqe", "entropy", "avg_gradient", "colorfulness",
            "brightness", "contrast", "pct_improved_overall"]
    for ds in DATASETS:
        s = summary[summary["dataset"] == ds].copy()
        s["mark"] = np.where(s["is_main"], "main", "") + np.where(
            s["best_in_dataset"], " best", "")
        print(f"\n{ds} - mean over 10 images (main = dataset's main "
              f"technique, best = highest mean UIQM)")
        print("-" * 118)
        table = s.set_index("technique")[cols + ["mark"]]
        table = table.rename(columns={"avg_gradient": "avg_grad",
                                      "colorfulness": "colorful",
                                      "brightness": "bright",
                                      "pct_improved_overall": "%UIQM up"})
        print(table.round(3).to_string())


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
TEXT, TEXT2, GRID, AXIS = "#0b0b0b", "#5e5e5e", "#e7e7e7", "#c2c2c2"
MAIN_COLOR, OTHER_COLOR = "#257de0", "#b6b6b6"


def read_web_image(dataset, slug, name):
    img = load_image(web_path(dataset, slug, name))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def plot_comparison(df, ds):
    """4 images: Original | arrow + main technique name | Enhanced."""
    slug = MAIN_TECHNIQUE[ds]
    names = sorted(df[df["dataset"] == ds]["image"].unique())
    picks = [names[i] for i in np.linspace(0, len(names) - 1, 4)
             .round().astype(int)]
    tech_name = df[(df["dataset"] == ds) & (df["slug"] == slug)][
        "technique"].iloc[0]

    fig, axes = plt.subplots(4, 3, figsize=(11, 10.5),
                             gridspec_kw={"width_ratios": [1, 0.32, 1]})
    for r, name in enumerate(picks):
        rows = df[(df["dataset"] == ds) & (df["image"] == name)]
        u0 = rows[rows["slug"] == "original"]["uiqm"].iloc[0]
        u1 = rows[rows["slug"] == slug]["uiqm"].iloc[0]
        for c, (s, label, u) in enumerate([("original", "Original", u0),
                                           (None, None, None),
                                           (slug, "Enhanced", u1)]):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if s is None:
                ax.annotate("", xy=(0.92, 0.5), xytext=(0.08, 0.5),
                            xycoords="axes fraction",
                            arrowprops={"arrowstyle": "-|>", "lw": 2,
                                        "color": MAIN_COLOR})
                ax.text(0.5, 0.62, tech_name, ha="center", va="bottom",
                        fontsize=8, color=TEXT, wrap=True,
                        transform=ax.transAxes)
                continue
            ax.imshow(read_web_image(ds, s, name))
            if r == 0:
                ax.set_title(label, fontsize=11, color=TEXT)
            if c == 0:
                ax.set_ylabel(name, fontsize=9, color=TEXT)
            change = "" if s == "original" else f"  ({u1 - u0:+.2f})"
            ax.set_xlabel(f"UIQM {u:.2f}{change}", fontsize=9, color=TEXT2)
    fig.suptitle(f"{ds}: Original -> {tech_name} -> Enhanced",
                 fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{ds.lower()}_comparison.png", dpi=120,
                facecolor="white")
    plt.close(fig)


def plot_uodd_main_choice(df):
    """All 10 UODD images x the 4 strongest candidates for UODD's main
    technique, with UIQM under each, to choose the main technique by eye."""
    ds = "UODD"
    cols = [("original", "Original"), ("uodd_pipeline", "UODD Pipeline"),
            ("fusion", "Fusion"), ("adaptive", "Adaptive (Mehak)"),
            ("clahe", "CLAHE")]
    names = sorted(df[df["dataset"] == ds]["image"].unique())
    fig, axes = plt.subplots(len(names), len(cols),
                             figsize=(3.3 * len(cols), 2.55 * len(names)))
    for r, name in enumerate(names):
        rows = df[(df["dataset"] == ds) & (df["image"] == name)]
        u0 = rows[rows["slug"] == "original"]["uiqm"].iloc[0]
        u_all = {s: rows[rows["slug"] == s]["uiqm"].iloc[0] for s, _ in cols}
        best = max((s for s, _ in cols[1:]), key=lambda s: u_all[s])
        for c, (slug, title) in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(read_web_image(ds, slug, name))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=11, color=TEXT)
            if c == 0:
                ax.set_ylabel(name, fontsize=9, color=TEXT)
            u = u_all[slug]
            text = f"UIQM {u:.2f}"
            if slug != "original":
                text += f" ({u - u0:+.2f})"
            if slug == best:
                text += "  highest"
            ax.set_xlabel(text, fontsize=8.5,
                          color=TEXT if slug == best else TEXT2,
                          fontweight="bold" if slug == best else "normal")
    fig.suptitle("UODD: choosing the main technique by eye "
                 "(UIQM under each image; 'highest' = best UIQM in the row)",
                 fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(FIG_DIR / "uodd_main_choice.png", dpi=100, facecolor="white")
    plt.close(fig)


def plot_uiqm_bars(summary, ds):
    """Average UIQM per technique; main technique highlighted, original as
    a dashed reference line."""
    s = summary[summary["dataset"] == ds]
    orig = s[s["technique"] == "Original"]["uiqm"].iloc[0]
    s = s[s["technique"] != "Original"].sort_values("uiqm")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    colors = [MAIN_COLOR if m else OTHER_COLOR for m in s["is_main"]]
    bars = ax.barh(s["technique"].astype(str), s["uiqm"], color=colors,
                   height=0.7, edgecolor="white", linewidth=2)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color=TEXT)
    ax.axvline(orig, color=TEXT2, linestyle="--", linewidth=1.2)
    # Label the reference line in an empty strip below the lowest bar, so it
    # does not collide with the title or the bars.
    ax.set_ylim(-1.2, len(s) - 0.5)
    ax.text(orig, -0.95, f" Original {orig:.2f}", fontsize=8,
            color=TEXT2, va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(s["uiqm"].max(), orig) * 1.15)
    ax.set_xlabel("Mean UIQM over 10 images (higher = better)", fontsize=9,
                  color=TEXT2)
    ax.set_title(f"{ds}: mean UIQM per technique (blue = main technique)",
                 fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{ds.lower()}_uiqm_bars.png", dpi=130,
                facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(ds, p) for ds in DATASETS
             for p in sorted((DATASETS_DIR / ds).glob("*.jpg"))]
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"Processing {len(tasks)} images x {len(TECHNIQUES)} techniques "
          f"with {workers} processes...")

    rows, steps_by_image, sizes = [], {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for ds, name, size, r, steps in pool.map(process_image, tasks):
            rows.extend(r)
            steps_by_image[(ds, name)] = steps
            sizes[(ds, name)] = size

    df = pd.DataFrame(rows)
    df.round(5).to_csv(SCRIPT_DIR / "results.csv", index=False)

    steps_out = {f"{ds}/{name}": s for (ds, name), s in
                 sorted(steps_by_image.items())}
    (OUTPUT_DIR / "adaptive_steps.json").write_text(
        json.dumps(steps_out, indent=2), encoding="utf-8")

    summary = build_summary(df)
    summary.round(4).to_csv(SCRIPT_DIR / "results_summary.csv", index=False)
    build_json(df, steps_by_image, sizes)

    for ds in DATASETS:
        plot_comparison(df, ds)
        plot_uiqm_bars(summary, ds)
    plot_uodd_main_choice(df)

    print_summary(summary)
    print("\nBest technique per dataset (highest mean UIQM):")
    for ds in DATASETS:
        s = summary[(summary["dataset"] == ds) & summary["best_in_dataset"]]
        main = summary[(summary["dataset"] == ds) & summary["is_main"]]
        print(f"  {ds}: {s['technique'].iloc[0]} ({s['uiqm'].iloc[0]:.3f}); "
              f"main technique {main['technique'].iloc[0]} "
              f"({main['uiqm'].iloc[0]:.3f})")
    print(f"\nSaved: {SCRIPT_DIR / 'results.csv'}")
    print(f"Saved: {SCRIPT_DIR / 'results_summary.csv'}")
    print(f"Saved: {OUTPUT_DIR / 'adaptive_steps.json'}")
    print(f"Saved: {WEB_DATA_JSON}")
    print(f"Saved images to: {OUTPUT_DIR} and {WEB_IMAGES_DIR}")
    print(f"Saved figures to: {FIG_DIR}")


if __name__ == "__main__":
    main()
