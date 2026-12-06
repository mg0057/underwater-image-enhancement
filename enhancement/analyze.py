"""
Dataset analysis for underwater images (Task 1).

Goal: identify the major visual problems in each dataset (UODD, RUOD, UDD).

For every image we measure 8 things (color, brightness, contrast, haze, noise,
sharpness, illumination). Then we compare each measurement with a threshold
to decide which problems the image has.

Outputs (all inside the enhancement/ folder):
    analysis.csv                  - all measurements, one row per image
    problems.csv                  - detected problems, one row per image
    figures/analysis/*.png        - sample images with histograms + bar chart

Run:  python analyze.py   (works from any folder)
"""

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # save figures to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.restoration import estimate_sigma


# ---------------------------------------------------------------------------
# THRESHOLDS: an image "has" a problem when its value crosses the limit below.
# All values are on the normal 0-255 pixel scale unless written otherwise.
# ---------------------------------------------------------------------------
THRESHOLDS = {
    # Color cast: max channel mean minus min channel mean. A neutral image has
    # R, G and B close together. Above this gap, the image is tinted.
    "color_cast": 30,
    # Contrast: std of grayscale. Below this, the image looks flat / washed out.
    "low_contrast": 45,
    # Brightness: mean of V (HSV). Below this, the image looks too dark.
    "low_brightness": 100,
    # Haze: mean of the UNDERWATER dark channel (UDCP, G and B only). Clear
    # images have a dark channel near 0 (some pixel in every patch is dark).
    # Above this, the image looks foggy. (The normal DCP value is saved too,
    # for comparison, but it is not used for detection - see below.)
    "haze": 60,
    # Noise: estimated standard deviation of the noise. Above this, the noise
    # (grain) becomes visible.
    "noise": 2.0,
    # Sharpness: variance of the Laplacian. Below this, edges are weak and
    # fine details are lost (blurry image).
    "blur": 100,
    # Uneven illumination: std of a heavily blurred grayscale image. Above
    # this, some areas are much brighter than others (e.g. a light spot in the
    # middle and dark corners).
    "uneven_illumination": 40,
    # A problem is listed for a whole dataset if at least this fraction of its
    # images have it (0.5 = half of the images).
    "dataset_min_fraction": 0.5,
}

# Images wider than this are resized before measuring, so a 4K image and a
# 400px image are compared fairly (sharpness and noise depend on image size).
MAX_WIDTH = 1280

# Patch size for the dark channel (from the Dark Channel Prior paper, He et al.)
DARK_CHANNEL_PATCH = 15

# All paths are built from this file's location, so the script works no
# matter which folder you run it from.
SCRIPT_DIR = Path(__file__).resolve().parent
DATASETS_DIR = SCRIPT_DIR.parent / "datasets"
DATASETS = ["UODD", "RUOD", "UDD"]
FIGURES_DIR = SCRIPT_DIR / "figures" / "analysis"

PROBLEM_ORDER = [
    "Green color cast",
    "Blue color cast",
    "Red/yellow color cast",
    "Low contrast",
    "Poor brightness",
    "Haze",
    "Noise",
    "Loss of details (blur)",
    "Uneven illumination",
]


# ---------------------------------------------------------------------------
# Loading and resizing
# ---------------------------------------------------------------------------
def load_image(path):
    """Read an image as BGR (OpenCV's channel order: Blue, Green, Red).

    np.fromfile + imdecode also works for paths with special characters on
    Windows, where cv2.imread can fail.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def resize_to_max_width(img, max_width=MAX_WIDTH):
    """Shrink the image to max_width pixels wide, keeping its shape.

    Small images are not enlarged. INTER_AREA is the best method for shrinking
    (it averages pixels instead of skipping them).
    """
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    new_h = round(h * max_width / w)
    return cv2.resize(img, (max_width, new_h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------
def color_means(img):
    """Mean of each color channel (0-255).

    Water absorbs red light first, then green, then blue. So underwater
    images usually have a low red mean and a high green or blue mean.
    """
    b, g, r = cv2.split(img.astype(np.float64))
    return r.mean(), g.mean(), b.mean()


def color_cast_score(mean_r, mean_g, mean_b):
    """How far apart the R, G and B means are: largest mean minus smallest.

    In a natural, balanced image the three means are close, so the score is
    small. A big score means one color dominates the whole image (a cast).
    """
    means = [mean_r, mean_g, mean_b]
    return max(means) - min(means)


def brightness(img):
    """Mean of the V (Value) channel in HSV color space (0-255).

    V = the brightest of R, G, B at each pixel, so it shows how much light
    the image has. Low value = dark image.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return hsv[:, :, 2].mean()


def contrast(gray):
    """Standard deviation of the grayscale image.

    It measures how spread out the pixel values are. A high value means
    there are both dark and bright areas (good contrast). A low value means
    most pixels have similar gray levels (flat, low-contrast image).
    """
    return gray.std()


def dark_channel_mean(img, patch=DARK_CHANNEL_PATCH):
    """Mean of the normal dark channel, DCP (0-255). Saved as "haze_dcp".

    Dark channel = for each pixel, take the smallest of R, G, B, then take the
    smallest value in the 15x15 patch around it. In a clear image almost every
    patch has some very dark pixel (shadows, dark objects, strong colors),
    so the dark channel is close to 0. Haze adds a whitish/bluish veil of
    scattered light, which lifts the dark pixels, so the dark channel
    becomes bright. Higher mean = more haze.

    Note: underwater, the red channel is almost always low (red light is
    absorbed), which pulls the dark channel down. So this measure can
    underestimate haze in strongly tinted images. That is why we also
    compute the underwater dark channel below, and use that one to detect
    haze.
    """
    min_rgb = img.min(axis=2)  # smallest of B, G, R at each pixel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark = cv2.erode(min_rgb, kernel)  # erode = minimum filter over the patch
    return dark.mean()


def underwater_dark_channel_mean(img, patch=DARK_CHANNEL_PATCH):
    """Mean of the underwater dark channel, UDCP (0-255). Saved as "haze_udcp".

    Same idea as the normal dark channel, but it ignores the red channel and
    uses only green and blue. (Drews et al., "Transmission Estimation in
    Underwater Single Images", 2013.)

    Why: underwater, red light is absorbed after a few meters, so red is
    dark almost everywhere - even in hazy areas. With red included, the
    minimum is always small and the image looks "clear" when it is not.
    Green and blue travel further in water, so they still show the foggy
    veil. Higher mean = more haze.
    """
    min_gb = img[:, :, :2].min(axis=2)  # OpenCV order is B, G, R -> take B, G
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark = cv2.erode(min_gb, kernel)  # minimum filter over the 15x15 patch
    return dark.mean()


def noise_level(gray):
    """Estimated noise standard deviation (in 0-255 gray levels).

    skimage's estimate_sigma looks at the finest details of the image
    (wavelet coefficients) where real content is rare and mostly noise is
    left, and estimates how strong that noise is. Higher = noisier image.
    """
    return float(estimate_sigma(gray.astype(np.float64), channel_axis=None))


def sharpness(gray):
    """Variance of the Laplacian (sharpness / amount of detail).

    The Laplacian is an edge detector: it gives large values at edges and
    near 0 in flat areas. A sharp image has many strong edges, so the
    Laplacian values vary a lot (high variance). A blurry image has weak
    edges, so the variance is low.
    """
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def illumination_unevenness(gray):
    """Std of a heavily blurred grayscale image.

    Very strong blurring removes all objects and details and leaves only the
    large-scale lighting pattern. If the light is even, the blurred image is
    almost one flat gray (low std). If one part is lit and another is dark
    (e.g. artificial light in deep water), the std is high.

    The blur size is relative to the image size, so it works the same for
    small and large images.
    """
    sigma = max(gray.shape) / 20
    blurred = cv2.GaussianBlur(gray.astype(np.float64), (0, 0), sigma)
    return blurred.std()


def measure(img):
    """Run every measurement on one image and return them as a dictionary."""
    img = resize_to_max_width(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_r, mean_g, mean_b = color_means(img)
    return {
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        "color_cast": color_cast_score(mean_r, mean_g, mean_b),
        "brightness": brightness(img),
        "contrast": contrast(gray),
        "haze_dcp": dark_channel_mean(img),
        "haze_udcp": underwater_dark_channel_mean(img),
        "noise": noise_level(gray),
        "sharpness": sharpness(gray),
        "illumination_std": illumination_unevenness(gray),
    }


# ---------------------------------------------------------------------------
# Problem detection
# ---------------------------------------------------------------------------
def detect_problems(row, t=THRESHOLDS):
    """Compare one image's measurements with the thresholds.

    Returns a list of problem names. For color cast, the dominant channel
    (the one with the highest mean) tells us which color the tint is.
    """
    problems = []

    if row["color_cast"] > t["color_cast"]:
        means = {"R": row["mean_r"], "G": row["mean_g"], "B": row["mean_b"]}
        dominant = max(means, key=means.get)
        problems.append({
            "G": "Green color cast",
            "B": "Blue color cast",
            "R": "Red/yellow color cast",
        }[dominant])

    if row["contrast"] < t["low_contrast"]:
        problems.append("Low contrast")
    if row["brightness"] < t["low_brightness"]:
        problems.append("Poor brightness")
    if row["haze_udcp"] > t["haze"]:  # UDCP, not DCP (see function above)
        problems.append("Haze")
    if row["noise"] > t["noise"]:
        problems.append("Noise")
    if row["sharpness"] < t["blur"]:
        problems.append("Loss of details (blur)")
    if row["illumination_std"] > t["uneven_illumination"]:
        problems.append("Uneven illumination")

    return problems


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
# Line colors for the channel histograms (the color IS the channel name).
CHANNEL_COLORS = {"R": "#e03131", "G": "#2f9e44", "B": "#1971c2"}
# One fixed color per dataset, used in the bar chart.
DATASET_COLORS = {"UODD": "#257de0", "RUOD": "#f47230", "UDD": "#00b894"}
TEXT_COLOR = "#0b0b0b"
TEXT_SECONDARY = "#5e5e5e"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"


def style_axis(ax):
    """Light, quiet axes so the data stands out."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_samples_with_histograms(dataset, paths, out_path):
    """Grid of 4 sample images, each with its RGB histogram under it.

    The histogram shows how many pixels have each brightness (0-255) in each
    channel. Underwater, the red curve is usually squeezed to the left
    (little red light) and green/blue curves are shifted right.
    """
    fig, axes = plt.subplots(
        2, len(paths), figsize=(4 * len(paths), 6.5),
        gridspec_kw={"height_ratios": [1.3, 1]},
    )
    for col, path in enumerate(paths):
        img = resize_to_max_width(load_image(path))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        ax_img = axes[0, col]
        ax_img.imshow(rgb)
        ax_img.set_title(path.name, fontsize=10, color=TEXT_COLOR)
        ax_img.axis("off")

        ax_hist = axes[1, col]
        y_max = 0
        clipped = []
        for i, ch in enumerate("RGB"):
            hist = cv2.calcHist([rgb], [i], None, [256], [0, 256]).ravel()
            hist = hist / hist.sum()  # fraction of pixels, so sizes compare
            ax_hist.plot(hist, color=CHANNEL_COLORS[ch], linewidth=1.5, label=ch)
            # Pixels stuck at exactly 0 or 255 are "saturated" (too dark or
            # too bright to record). They can make one huge spike that hides
            # the rest of the histogram, so the y-axis ignores those two end
            # bins and we write their share as text instead.
            y_max = max(y_max, hist[1:255].max())
            for value in (0, 255):
                if hist[value] > 0.02:
                    clipped.append(f"{ch}={value}: {hist[value]:.0%}")
        ax_hist.set_xlim(0, 255)
        ax_hist.set_ylim(0, y_max * 1.15)
        if clipped:
            ax_hist.text(0.5, 0.97, "Saturated pixels (spike cut off): "
                         + ", ".join(clipped),
                         transform=ax_hist.transAxes, ha="center", va="top",
                         fontsize=7, color=TEXT_SECONDARY)
        ax_hist.set_xlabel("Pixel value", fontsize=8, color=TEXT_SECONDARY)
        if col == 0:
            ax_hist.set_ylabel("Fraction of pixels", fontsize=8,
                               color=TEXT_SECONDARY)
        style_axis(ax_hist)

    axes[1, 0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"{dataset}: sample images and RGB histograms",
                 fontsize=13, color=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_dataset_comparison(averages, out_path):
    """Grouped bar chart: average brightness, contrast, haze and color cast.

    Both haze measures are shown side by side, so the report can compare
    the normal dark channel (DCP) with the underwater one (UDCP).
    All five are on the same 0-255 pixel scale, so one y-axis is fair.
    """
    metrics = [
        ("brightness", "Brightness\n(mean V)"),
        ("contrast", "Contrast\n(gray std)"),
        ("haze_dcp", "Haze - DCP\n(dark channel, R G B)"),
        ("haze_udcp", "Haze - UDCP\n(dark channel, G B only)"),
        ("color_cast", "Color cast\n(max - min RGB mean)"),
    ]
    datasets = list(averages.index)
    x = np.arange(len(metrics))
    bar_w = 0.26

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, ds in enumerate(datasets):
        values = [averages.loc[ds, key] for key, _ in metrics]
        offset = (i - (len(datasets) - 1) / 2) * bar_w
        bars = ax.bar(x + offset, values, width=bar_w,
                      color=DATASET_COLORS[ds], label=ds,
                      edgecolor="white", linewidth=2)
        # Value on top of every bar, so the chart can be read exactly.
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8,
                     color=TEXT_COLOR)

    ax.set_xticks(x, [label for _, label in metrics], fontsize=9,
                  color=TEXT_COLOR)
    ax.set_ylabel("Average value (0-255 pixel scale)", fontsize=9,
                  color=TEXT_SECONDARY)
    ax.set_title("Average image quality measures per dataset",
                 fontsize=13, color=TEXT_COLOR, loc="left")
    ax.legend(frameon=False, fontsize=9, ncols=3, loc="upper right")
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)


def pick_samples(paths, n=4):
    """Pick n images spread evenly over the sorted list (e.g. 01, 04, 07, 10)."""
    idx = np.linspace(0, len(paths) - 1, n).round().astype(int)
    return [paths[i] for i in idx]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Measure every image
    rows = []
    image_paths = {}
    for ds in DATASETS:
        paths = sorted(p for p in (DATASETS_DIR / ds).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        image_paths[ds] = paths
        for path in paths:
            img = load_image(path)
            h, w = img.shape[:2]
            row = {"dataset": ds, "image": path.name,
                   "original_width": w, "original_height": h}
            row.update(measure(img))
            rows.append(row)

    df = pd.DataFrame(rows)
    df.round(3).to_csv(SCRIPT_DIR / "analysis.csv", index=False)

    # 2. Average values per dataset
    metric_cols = ["mean_r", "mean_g", "mean_b", "color_cast", "brightness",
                   "contrast", "haze_dcp", "haze_udcp", "noise", "sharpness",
                   "illumination_std"]
    averages = df.groupby("dataset", sort=False)[metric_cols].mean()
    print("\nAverage values per dataset")
    print("=" * 100)
    print(averages.round(2).to_string())

    # 3. Problems per image
    df["problems"] = df.apply(detect_problems, axis=1)
    problems_df = df[["dataset", "image"]].copy()
    problems_df["num_problems"] = df["problems"].apply(len)
    problems_df["problems"] = df["problems"].apply(
        lambda p: "; ".join(p) if p else "None")
    problems_df.to_csv(SCRIPT_DIR / "problems.csv", index=False)

    print("\nProblems per image")
    print("=" * 100)
    print(problems_df.to_string(index=False))

    # 4. Problems per dataset
    print("\nProblems per dataset")
    print(f"(listed as a main problem if found in at least "
          f"{THRESHOLDS['dataset_min_fraction']:.0%} of the images)")
    print("=" * 100)
    for ds in DATASETS:
        ds_problems = df.loc[df["dataset"] == ds, "problems"]
        total = len(ds_problems)
        counts = {p: sum(p in lst for lst in ds_problems)
                  for p in PROBLEM_ORDER}
        found = sorted(((p, c) for p, c in counts.items() if c > 0),
                       key=lambda pc: -pc[1])
        main_problems = [p for p, c in found
                         if c / total >= THRESHOLDS["dataset_min_fraction"]]
        summary = ", ".join(f"{p} ({c}/{total} images)" for p, c in found)
        print(f"{ds}: {summary or 'No problems detected'}")
        print(f"  -> Main problems: {', '.join(main_problems) or 'None'}")

    # 5. Figures
    for ds in DATASETS:
        plot_samples_with_histograms(
            ds, pick_samples(image_paths[ds]),
            FIGURES_DIR / f"{ds.lower()}_samples_histograms.png")
    plot_dataset_comparison(averages, FIGURES_DIR / "dataset_comparison.png")

    print(f"\nSaved: {SCRIPT_DIR / 'analysis.csv'}")
    print(f"Saved: {SCRIPT_DIR / 'problems.csv'}")
    print(f"Saved figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
