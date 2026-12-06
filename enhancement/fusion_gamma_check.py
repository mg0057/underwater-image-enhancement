"""
Fusion gamma check (follow-up to Step 3.4).

The main experiment did not test gamma = 1.3 (the fusion default), so this
script tests the UDD fusion pipeline at gamma 0.8, 1.0, 1.2, 1.3 and 1.5,
on all 10 UDD images, with all other settings at their FINAL defaults.

Outputs:
    fusion_gamma_check.csv                              one row per image x gamma
    figures/experiments/fusion_gamma_check_grid.png     4 UDD images x 5 gammas

Run:  python fusion_gamma_check.py   (works from any folder)
"""

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import techniques as T
from analyze import load_image, resize_to_max_width
from metrics import uciqe, uiqm

SCRIPT_DIR = Path(__file__).resolve().parent
UDD_DIR = SCRIPT_DIR.parent / "datasets" / "UDD"
GAMMAS = [0.8, 1.0, 1.2, 1.3, 1.5]
GRID_IMAGES = ["udd_01.jpg", "udd_04.jpg", "udd_07.jpg", "udd_10.jpg"]


def main():
    rows, outputs = [], {}
    for path in sorted(UDD_DIR.glob("*.jpg")):
        img = resize_to_max_width(load_image(path))
        for g in GAMMAS:
            out = T.udd_pipeline(img, gamma=g)
            rows.append({"image": path.name, "gamma": g,
                         "uiqm": uiqm(out), "uciqe": uciqe(out)})
            if path.name in GRID_IMAGES:
                outputs[(path.name, g)] = out

    df = pd.DataFrame(rows)
    df.round(5).to_csv(SCRIPT_DIR / "fusion_gamma_check.csv", index=False)
    means = df.groupby("gamma")[["uiqm", "uciqe"]].mean()
    print("UDD fusion, mean over 10 images (current default gamma = "
          f"{T.FUSION_PARAMS['gamma']}):")
    print(means.round(4).to_string())
    diff = means.loc[1.0, "uiqm"] - means.loc[1.3, "uiqm"]
    print(f"\nUIQM(1.0) - UIQM(1.3) = {diff:+.4f}")

    fig, axes = plt.subplots(len(GRID_IMAGES), len(GAMMAS),
                             figsize=(3.4 * len(GAMMAS),
                                      2.2 * len(GRID_IMAGES)))
    for r, name in enumerate(GRID_IMAGES):
        for c, g in enumerate(GAMMAS):
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(outputs[(name, g)], cv2.COLOR_BGR2RGB))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            row = df[(df["image"] == name) & (df["gamma"] == g)].iloc[0]
            if r == 0:
                ax.set_title(f"gamma {g:g}", fontsize=10)
            ax.set_xlabel(f"UIQM {row['uiqm']:.2f} | UCIQE {row['uciqe']:.3f}",
                          fontsize=7.5, color="#5e5e5e")
            if c == 0:
                ax.set_ylabel(name, fontsize=9)
    fig.suptitle("UDD fusion pipeline at different gamma values "
                 "(sharpen 1.5, other settings final)", fontsize=12)
    fig.tight_layout()
    out_path = SCRIPT_DIR / "figures" / "experiments" / "fusion_gamma_check_grid.png"
    fig.savefig(out_path, dpi=110, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
