"""
Parameter experiments (Step 3.4).

For every dataset (all 10 images each) we change ONE parameter at a time,
keep all others at their default, enhance every image, and score the
result with the no-reference metrics in metrics.py.

Where each parameter is tested:
    Each dataset has a main pipeline:
        UODD -> uodd_pipeline   (WB > CLAHE > denoise > sharpen)
        RUOD -> adaptive_enhance (Adaptive Color Correction (Mehak))
        UDD  -> udd_pipeline    (fusion)
    If the pipeline uses the parameter, it is changed INSIDE the pipeline.
    If not, the step is applied on the white-balanced image instead
    (mode "on WB image").
    The adaptive pipeline only runs a step when the image needs it. If, with
    the default settings, it never runs that step on any RUOD image, the
    parameter cannot change anything there, so it is tested on the
    white-balanced image instead.

Outputs:
    experiments.csv                     one row per image x parameter x value
    figures/experiments/<param>_lines.png  value vs mean UIQM and UCIQE
    figures/experiments/<param>_grid.png   one image per dataset at each value
The script also prints summary tables, the best value per parameter and a
warning when the best value is at the end of the tested range.

Run:  python experiments.py   (works from any folder; uses all CPU cores)
"""

import math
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
from adaptive import PARAMS as ADAPTIVE_PARAMS
from adaptive import adaptive_enhance
from analyze import load_image, resize_to_max_width
from metrics import all_metrics

SCRIPT_DIR = Path(__file__).resolve().parent
DATASETS_DIR = SCRIPT_DIR.parent / "datasets"
FIG_DIR = SCRIPT_DIR / "figures" / "experiments"
CSV_PATH = SCRIPT_DIR / "experiments.csv"
DATASETS = ["UODD", "RUOD", "UDD"]

# One image per dataset for the visual grids (same as test_techniques.py).
GRID_IMAGES = {"UODD": "uodd_01.jpg", "RUOD": "ruod_05.jpg",
               "UDD": "udd_10.jpg"}
GRID_WIDTH = 480  # grid thumbnails are shrunk to this width

NO_LIMIT = math.inf

# Values whose mean score is within this distance of the best score count
# as "tied" for best: such tiny differences are not meaningful (about 0.2%
# of a typical UIQM of 2.5 and of a typical UCIQE of 0.35).
TIE_TOLERANCE = {"uiqm": 0.005, "uciqe": 0.001}

# ---------------------------------------------------------------------------
# The experiments. strong_end = which end of the list is the strongest
# processing ("first", "last" or "both"); used for the over-enhancement
# warning.
# ---------------------------------------------------------------------------
SWEEPS = {
    "clahe_clip": {
        "title": "CLAHE clip limit (tile 8x8)",
        "values": [1.0, 1.5, 2.0, 3.0, 4.0], "strong_end": "last"},
    "clahe_tile": {
        "title": "CLAHE tile size (clip 2.0)",
        # smaller tiles = more local = stronger effect
        "values": [4, 8, 16], "strong_end": "first"},
    "gamma": {
        "title": "Gamma",
        # 0.6 brightens strongly, 1.5 darkens strongly
        "values": [0.6, 0.8, 1.0, 1.2, 1.5], "strong_end": "both"},
    "sharpen_amount": {
        "title": "Sharpen amount (unsharp masking)",
        "values": [0.5, 1.0, 1.5, 2.0], "strong_end": "last"},
    "denoise_h": {
        "title": "Denoise strength h (Non-Local Means)",
        "values": [3, 5, 7, 10], "strong_end": "last"},
    "wb_max_gain": {
        "title": "White balance max gain",
        "values": [2.0, 2.5, 3.0, 4.0, NO_LIMIT], "strong_end": "last"},
    "dehaze_omega": {
        "title": "Dehaze omega (UDCP)",
        "values": [0.7, 0.8, 0.85, 0.9, 0.95], "strong_end": "last"},
    "dehaze_t_min": {
        "title": "UDCP t_min",
        # smaller t_min = stronger boost of hazy areas
        "values": [0.1, 0.2, 0.3], "strong_end": "first"},
}

PIPELINE_NAMES = {"UODD": "UODD pipeline", "RUOD": "Adaptive (Mehak)",
                  "UDD": "Fusion"}

# Which parameters each pipeline uses, and the current default value there.
IN_PIPELINE_DEFAULTS = {
    "UODD": {
        "clahe_clip": T.UODD_PIPELINE_PARAMS["clahe_clip"],
        "clahe_tile": T.UODD_PIPELINE_PARAMS["clahe_tile"],
        "sharpen_amount": T.UODD_PIPELINE_PARAMS["sharpen_amount"],
        "denoise_h": T.UODD_PIPELINE_PARAMS["denoise_strength"],
        "wb_max_gain": T.UODD_PIPELINE_PARAMS["wb_max_gain"],
    },
    "RUOD": {
        "clahe_clip": ADAPTIVE_PARAMS["clahe_clip"],
        "clahe_tile": ADAPTIVE_PARAMS["clahe_tile"],
        "sharpen_amount": ADAPTIVE_PARAMS["sharpen_amount"],
        "denoise_h": ADAPTIVE_PARAMS["denoise_strength"],
        "wb_max_gain": ADAPTIVE_PARAMS["wb_max_gain"],
        "dehaze_omega": ADAPTIVE_PARAMS["dehaze_omega"],
        "dehaze_t_min": ADAPTIVE_PARAMS["dehaze_t_min"],
    },
    "UDD": {
        "gamma": T.FUSION_PARAMS["gamma"],
        "sharpen_amount": T.FUSION_PARAMS["sharpen_amount"],
        "wb_max_gain": T.WB_PARAMS["max_gain"],
    },
}

# Defaults when a step is applied on the white-balanced image instead.
# (Gamma has no fixed default there - the plain technique is automatic -
# so 1.0, "no change", is used as the reference.)
WB_IMAGE_DEFAULTS = {
    "clahe_clip": 2.0, "clahe_tile": 8, "gamma": 1.0, "sharpen_amount": 1.0,
    "denoise_h": 5, "wb_max_gain": T.WB_PARAMS["max_gain"],
    "dehaze_omega": T.DEHAZE_PARAMS["omega"],
    "dehaze_t_min": T.DEHAZE_PARAMS["t_min"],
}

# Text that the adaptive pipeline writes when it RUNS each step.
ADAPTIVE_STEP_TEXT = {
    "clahe_clip": "CLAHE (", "clahe_tile": "CLAHE (",
    "sharpen_amount": "Sharpen applied", "denoise_h": "Denoise applied",
    "wb_max_gain": "White balance applied",
    "dehaze_omega": "UDCP dehaze (", "dehaze_t_min": "UDCP dehaze (",
}


def value_label(v):
    if v == NO_LIMIT:
        return "no limit"
    return f"{v:g}"


# ---------------------------------------------------------------------------
# Running one setting
# ---------------------------------------------------------------------------
def run_in_pipeline(dataset, img, param, value):
    """Run the dataset's main pipeline with one parameter changed."""
    if dataset == "UODD":
        key = {"denoise_h": "denoise_strength"}.get(param, param)
        return T.uodd_pipeline(img, params={key: value})
    if dataset == "UDD":
        return T.udd_pipeline(img, **{param: value})
    # RUOD: adaptive pipeline
    if param == "clahe_clip":
        # The adaptive pipeline uses a lower clip after dehazing
        # (1.5 instead of 2.0). Keep that same ratio (x0.75) so only the
        # overall clip strength changes.
        ratio = (ADAPTIVE_PARAMS["clahe_clip_after_dehaze"]
                 / ADAPTIVE_PARAMS["clahe_clip"])
        override = {"clahe_clip": value,
                    "clahe_clip_after_dehaze": value * ratio}
    else:
        key = {"denoise_h": "denoise_strength"}.get(param, param)
        override = {key: value}
    return adaptive_enhance(img, params=override)[0]


def run_on_wb_image(img, param, value):
    """Apply only this one step, on the white-balanced image."""
    wb = T.white_balance_grayworld(img)
    if param == "clahe_clip":
        return T.clahe(wb, clip_limit=value, tile_size=8)
    if param == "clahe_tile":
        return T.clahe(wb, clip_limit=2.0, tile_size=value)
    if param == "gamma":
        return T.gamma_correction(wb, gamma=value)
    if param == "sharpen_amount":
        return T.sharpen(wb, amount=value)
    if param == "denoise_h":
        return T.denoise(wb, strength=value)
    if param == "dehaze_omega":
        return T.dehaze_udcp(wb, omega=value)
    if param == "dehaze_t_min":
        return T.dehaze_udcp(wb, t_min=value)
    if param == "wb_max_gain":
        return T.white_balance_grayworld(img, max_gain=value)
    raise ValueError(param)


def thumbnail(img):
    h, w = img.shape[:2]
    if w <= GRID_WIDTH:
        return img
    return cv2.resize(img, (GRID_WIDTH, round(h * GRID_WIDTH / w)),
                      interpolation=cv2.INTER_AREA)


def process_image(task):
    """Worker: all experiments for ONE image. Runs in its own process."""
    dataset, path, modes = task
    img = resize_to_max_width(load_image(path))
    keep_images = path.name == GRID_IMAGES[dataset]
    rows, thumbs = [], {}

    base = {"dataset": dataset, "image": path.name}
    rows.append({**base, "parameter": "original", "value": "-",
                 "mode": "original", "is_default": False,
                 **all_metrics(img)})
    if keep_images:
        thumbs[("original", "-")] = thumbnail(img)

    for param, sweep in SWEEPS.items():
        in_pipeline = modes[(dataset, param)] == "in pipeline"
        default = (IN_PIPELINE_DEFAULTS[dataset][param] if in_pipeline
                   else WB_IMAGE_DEFAULTS[param])
        for v in sweep["values"]:
            out = (run_in_pipeline(dataset, img, param, v) if in_pipeline
                   else run_on_wb_image(img, param, v))
            rows.append({**base, "parameter": param, "value": value_label(v),
                         "mode": modes[(dataset, param)],
                         "is_default": v == default, **all_metrics(out)})
            if keep_images:
                thumbs[(param, value_label(v))] = thumbnail(out)
    return dataset, rows, thumbs


def decide_modes(image_paths):
    """Decide for each (dataset, parameter) where it is tested.

    For RUOD, run the adaptive pipeline once with defaults on all 10 images
    and count how often each step actually runs.
    """
    modes, ruod_counts = {}, {}
    ruod_steps = []
    for p in image_paths["RUOD"]:
        img = resize_to_max_width(load_image(p))
        ruod_steps.append(adaptive_enhance(img)[1])

    for ds in DATASETS:
        for param in SWEEPS:
            if param not in IN_PIPELINE_DEFAULTS[ds]:
                modes[(ds, param)] = "on WB image"
                continue
            if ds == "RUOD":
                text = ADAPTIVE_STEP_TEXT[param]
                n = sum(any(s.startswith(text) for s in steps)
                        for steps in ruod_steps)
                ruod_counts[param] = n
                if n == 0:
                    modes[(ds, param)] = "on WB image"
                    continue
            modes[(ds, param)] = "in pipeline"
    return modes, ruod_counts


# ---------------------------------------------------------------------------
# Tables, best values, warnings
# ---------------------------------------------------------------------------
def tied_best(series, tol):
    """All values whose score is within `tol` of the best score, best first."""
    ordered = series.sort_values(ascending=False)
    return [label for label, v in ordered.items()
            if v >= ordered.iloc[0] - tol]


def describe_best(series, tied, decimals):
    text = f"{tied[0]} ({series.max():.{decimals}f})"
    if len(tied) > 1:
        text += f" [tied with {', '.join(tied[1:])}]"
    return text


def summarize(df, modes, ruod_counts):
    """Print one table per parameter plus best values and warnings."""
    summary = []
    for param, sweep in SWEEPS.items():
        labels = [value_label(v) for v in sweep["values"]]
        sub = df[df["parameter"] == param]
        means = (sub.groupby(["dataset", "value"])[["uiqm", "uciqe"]]
                 .mean())
        print("\n" + "=" * 92)
        print(f"{sweep['title']}   (parameter: {param})")
        for ds in DATASETS:
            where = (f"inside {PIPELINE_NAMES[ds]}"
                     if modes[(ds, param)] == "in pipeline"
                     else "on the white-balanced image")
            extra = ""
            if ds == "RUOD" and param in ruod_counts:
                extra = (f" (step runs on {ruod_counts[param]}/10 images "
                         f"with defaults)")
            print(f"  {ds}: tested {where}{extra}")
        print("-" * 92)
        header = f"{'value':>10} |" + "".join(
            f"{ds + ' UIQM':>12}{ds + ' UCIQE':>12} |" for ds in DATASETS)
        print(header)
        for label in labels:
            line = f"{label:>10} |"
            for ds in DATASETS:
                dflt = sub[(sub["dataset"] == ds) & (sub["value"] == label)
                           ]["is_default"].any()
                u, c = means.loc[(ds, label)]
                star = "*" if dflt else " "
                line += f"{u:>11.3f}{star}{c:>12.4f} |"
            print(line)
        print("  (* = current default)")

        for ds in DATASETS:
            u = means.loc[ds]["uiqm"].reindex(labels)
            c = means.loc[ds]["uciqe"].reindex(labels)
            tied_u = tied_best(u, TIE_TOLERANCE["uiqm"])
            tied_c = tied_best(c, TIE_TOLERANCE["uciqe"])
            msg = (f"  {ds}: best by UIQM = {describe_best(u, tied_u, 3)}, "
                   f"best by UCIQE = {describe_best(c, tied_c, 4)}")
            warning = ""
            if u.max() - u.min() <= TIE_TOLERANCE["uiqm"]:
                warning = (f"no meaningful effect on UIQM: all values within "
                           f"{TIE_TOLERANCE['uiqm']} of each other")
            else:
                end = sweep["strong_end"]
                first, last = labels[0], labels[-1]
                strong = ({first, last} if end == "both"
                          else {first if end == "first" else last})
                weak = {first, last} - strong
                # Only warn if ALL values tied for best are at that end.
                if set(tied_u) <= strong:
                    warning = (f"WARNING: best UIQM is the most extreme "
                               f"value tested ({tied_u[0]}) - possible "
                               f"over-enhancement, check the grid by eye")
                elif weak and set(tied_u) <= weak:
                    warning = (f"NOTE: best UIQM is the weakest value "
                               f"tested ({tied_u[0]}) - this step may not "
                               f"help here, or an even weaker value may be "
                               f"better")
            print(msg + (f"\n        {warning}" if warning else ""))
            summary.append({"parameter": param, "dataset": ds,
                            "tested": modes[(ds, param)],
                            "best_uiqm": " / ".join(tied_u),
                            "best_uciqe": " / ".join(tied_c),
                            "warning": warning})
    return pd.DataFrame(summary)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
DATASET_COLORS = {"UODD": "#257de0", "RUOD": "#f47230", "UDD": "#00b894"}
TEXT, TEXT2, GRID, AXIS = "#0b0b0b", "#5e5e5e", "#e7e7e7", "#c2c2c2"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_lines(df, param, modes):
    """Two panels (UIQM, UCIQE), x = tested values, one line per dataset.
    Two panels instead of one chart with two y-axes, because UIQM and
    UCIQE have very different scales."""
    sweep = SWEEPS[param]
    labels = [value_label(v) for v in sweep["values"]]
    x = np.arange(len(labels))
    sub = df[df["parameter"] == param]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, name in zip(axes, ["uiqm", "uciqe"], ["UIQM", "UCIQE"]):
        for ds in DATASETS:
            d = sub[sub["dataset"] == ds]
            y = d.groupby("value")[metric].mean().reindex(labels).values
            where = ("in " + PIPELINE_NAMES[ds]
                     if modes[(ds, param)] == "in pipeline" else "on WB image")
            ax.plot(x, y, color=DATASET_COLORS[ds], linewidth=2,
                    marker="o", markersize=6, label=f"{ds} ({where})")
            # ring around the current default value
            dflt = d.groupby("value")["is_default"].any().reindex(labels)
            for xi, yi, is_d in zip(x, y, dflt.values):
                if is_d:
                    ax.plot(xi, yi, marker="o", markersize=12,
                            markerfacecolor="none",
                            markeredgecolor=DATASET_COLORS[ds],
                            markeredgewidth=1.5)
        ax.set_xticks(x, labels)
        ax.set_xlabel(sweep["title"], fontsize=9, color=TEXT2)
        ax.set_title(f"Mean {name} (higher = better)", fontsize=10,
                     color=TEXT, loc="left")
        style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(f"{sweep['title']} - mean over 10 images per dataset "
                 f"(ring = current default)", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{param}_lines.png", dpi=130, facecolor="white")
    plt.close(fig)


def plot_grid(df, param, thumbs, modes):
    """Rows = datasets (one image each), columns = original + each value."""
    sweep = SWEEPS[param]
    labels = [value_label(v) for v in sweep["values"]]
    cols = ["-"] + labels
    fig, axes = plt.subplots(len(DATASETS), len(cols),
                             figsize=(3.1 * len(cols), 2.35 * len(DATASETS)))
    for r, ds in enumerate(DATASETS):
        name = GRID_IMAGES[ds]
        rows = df[(df["dataset"] == ds) & (df["image"] == name)]
        for c, label in enumerate(cols):
            ax = axes[r, c]
            key = ("original", "-") if label == "-" else (param, label)
            ax.imshow(cv2.cvtColor(thumbs[ds][key], cv2.COLOR_BGR2RGB))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            p = "original" if label == "-" else param
            row = rows[(rows["parameter"] == p) & (rows["value"] == label)]
            star = " *" if bool(row["is_default"].iloc[0]) else ""
            title = "Original" if label == "-" else f"{label}{star}"
            ax.set_title(title, fontsize=9, color=TEXT)
            ax.set_xlabel(f"UIQM {row['uiqm'].iloc[0]:.2f} | "
                          f"UCIQE {row['uciqe'].iloc[0]:.3f}",
                          fontsize=7.5, color=TEXT2)
            if c == 0:
                where = ("in " + PIPELINE_NAMES[ds]
                         if modes[(ds, param)] == "in pipeline"
                         else "on WB image")
                ax.set_ylabel(f"{ds}\n{name}\n({where})", fontsize=8,
                              color=TEXT)
    fig.suptitle(f"{sweep['title']} (* = current default)", fontsize=12,
                 color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{param}_grid.png", dpi=110, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    image_paths = {ds: sorted((DATASETS_DIR / ds).glob("*.jpg"))
                   for ds in DATASETS}

    modes, ruod_counts = decide_modes(image_paths)

    tasks = [(ds, p, modes) for ds in DATASETS for p in image_paths[ds]]
    rows, thumbs = [], {ds: {} for ds in DATASETS}
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"Running {len(SWEEPS)} parameter sweeps on {len(tasks)} images "
          f"with {workers} processes...")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for ds, r, th in pool.map(process_image, tasks):
            rows.extend(r)
            thumbs[ds].update(th)

    df = pd.DataFrame(rows)
    df.round(5).to_csv(CSV_PATH, index=False)

    print("\nOriginal images (no enhancement), mean per dataset:")
    orig = (df[df["parameter"] == "original"].groupby("dataset", sort=False)
            [["uiqm", "uciqe", "entropy", "avg_gradient", "colorfulness"]]
            .mean())
    print(orig.round(3).to_string())

    summary = summarize(df, modes, ruod_counts)

    for param in SWEEPS:
        plot_lines(df, param, modes)
        plot_grid(df, param, thumbs, modes)

    print("\n" + "=" * 92)
    print("SUMMARY: best value(s) by UIQM per parameter and dataset")
    print(f"(values within {TIE_TOLERANCE['uiqm']} UIQM of the best are "
          f"listed as tied; ! = warning above)")
    print("=" * 92)
    summary["cell"] = summary["best_uiqm"] + np.where(
        summary["warning"].str.startswith("WARNING"), " !", "")
    print(summary.pivot(index="parameter", columns="dataset",
                        values="cell").reindex(list(SWEEPS))[DATASETS]
          .rename(columns=lambda c: f"{c} best UIQM").to_string())
    summary.drop(columns="cell").to_csv(
        SCRIPT_DIR / "experiments_summary.csv", index=False)
    print(f"\nSaved: {SCRIPT_DIR / 'experiments_summary.csv'}")
    print(f"\nSaved: {CSV_PATH}")
    print(f"Saved figures to: {FIG_DIR}")


if __name__ == "__main__":
    main()
