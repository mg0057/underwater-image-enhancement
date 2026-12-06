"""
Adaptive Color Correction (Mehak) - the main pipeline for RUOD.

Why adaptive: Task 1 showed that RUOD is the most mixed dataset. Some images
are green, some blue, some hazy, some dark, some fine. One fixed pipeline
would over-process the good images and under-process the bad ones.

So instead of always running the same steps, this pipeline MEASURES the
image (with the same functions as analyze.py), and only applies a step when
its measurement crosses a threshold. It also records WHY each step was
applied or skipped, e.g.
    "CLAHE applied because contrast = 31.2 < 45"

Order of the steps (and why):
    1. UDCP dehaze      - the haze model describes the raw underwater image,
                          so it is removed before colors are changed.
                          Only if haze is high AND contrast is low (clear
                          open water can look "hazy" to UDCP).
                          Undone if it makes the image too dark (safety check).
    2. White balance    - remove the color cast.
    3. Gamma            - fix brightness before contrast, so CLAHE works on a
                          well-exposed image.
    4. CLAHE            - fix local contrast. Small JPEGs get a light
                          bilateral filter first (see below).
    5. Denoise          - remove noise (including noise boosted by steps 1-4)
                          BEFORE sharpening, otherwise sharpening boosts it.
    6. Sharpen          - recover details last.

Each decision is made on the image as it is AT THAT MOMENT (re-measured
after every step). Example: if dehazing already raised the contrast enough,
CLAHE is skipped.
"""

import cv2

from analyze import (brightness, color_cast_score, color_means, contrast,
                     noise_level, resize_to_max_width, sharpness,
                     underwater_dark_channel_mean)
from techniques import (DEHAZE_PARAMS, WB_PARAMS, auto_gamma_value, clahe,
                        dehaze_udcp, denoise, gamma_correction, sharpen,
                        white_balance_grayworld)

PIPELINE_NAME = "Adaptive Color Correction (Mehak)"

# ---------------------------------------------------------------------------
# THRESHOLDS: when is a step needed?
# Same limits as THRESHOLDS in analyze.py, so a problem found in Task 1 is
# exactly the problem fixed here.
# ---------------------------------------------------------------------------
THRESHOLDS = {
    "color_cast": 30,      # max - min of R, G, B means; above -> white balance
    "haze_udcp": 60,       # underwater dark channel mean; above -> dehaze
    "low_brightness": 100, # mean V (HSV); below -> gamma correction
    "low_contrast": 45,    # std of grayscale; below -> CLAHE
    "noise": 2.0,          # estimated noise sigma; above -> denoise
    "blur": 100,           # variance of Laplacian; below -> sharpen
}

# ---------------------------------------------------------------------------
# PARAMS: how strong is each step, and the safety limits (v2).
# (Dehaze settings such as t_min and red_max_gain are in DEHAZE_PARAMS in
# techniques.py.)
# FINAL VALUES were chosen from the Step 3.4 experiments (mean UIQM over the
# 10 RUOD images, run inside this pipeline) and a visual check of the grids
# in figures/experiments/. See PARAMETER_CHOICES.md.
# ---------------------------------------------------------------------------
PARAMS = {
    # How much haze the adaptive pipeline removes (omega in UDCP). The
    # original DCP paper uses 0.95; 0.85 keeps some natural haze, so far
    # water does not become blocky or over-colored (v3).
    # 0.85 (unchanged): UIQM 2.472, almost equal to the best, 0.9 (2.478,
    # 0.2% higher); 0.95 makes RUOD too dark and blue.
    "dehaze_omega": 0.85,
    # Lowest transmission and white-balance gain cap. Same values as the
    # plain techniques (DEHAZE_PARAMS / WB_PARAMS in techniques.py); listed
    # here so experiments can change them for this pipeline only.
    "dehaze_t_min": DEHAZE_PARAMS["t_min"],
    "wb_max_gain": WB_PARAMS["max_gain"],

    # Safety check: if dehazing makes the mean brightness fall below this
    # fraction of the brightness before dehazing, the dehaze is undone.
    "dehaze_min_brightness_ratio": 0.7,

    # Gamma is limited to this range. Without a limit, a very dark image got
    # gamma = 0.37, which brightened it so much that JPEG blocks and noise
    # became clearly visible.
    # 0.6-1.5, automatic (unchanged): the gamma value is computed per image
    # from its brightness and only used for dark images. Fixed gamma on the
    # white-balanced RUOD images scored best at 0.6 (1.938), the brightest
    # extreme, but gamma alone cannot remove haze (RUOD stays foggy).
    "gamma_min": 0.6,
    "gamma_max": 1.5,

    # CLAHE clip limit. Lower after dehazing, because dehazing already
    # increased the contrast, and two strong contrast steps in a row
    # amplify artifacts.
    # 2.0 (unchanged): tied best UIQM (2.472, with 2.474 at 4.0); clip 3-4
    # makes the sand grainy.
    "clahe_clip": 2.0,
    "clahe_clip_after_dehaze": 1.5,
    # 8 (unchanged): best UIQM (2.472, tied with 16x16 at 2.468).
    "clahe_tile": 8,

    # Light bilateral filter before CLAHE for small JPEG images.
    "small_image_width": 800,     # images narrower than this are "small"
    "bilateral_diameter": 5,      # neighbourhood size in pixels (small)
    "bilateral_sigma_color": 20,  # only differences below ~20 gray levels
                                  # are smoothed; real edges are kept
    "bilateral_sigma_space": 5,   # how far (in pixels) the smoothing reaches

    # Light Non-Local Means. 3 (was 5): best UIQM (2.494 vs 2.472 at 5).
    # Denoising only ran on 1/10 RUOD images (most are not noisy), and
    # h=10 makes textures (e.g. urchin spines) look plastic.
    "denoise_strength": 3,
    # Unsharp-mask strength. 1.5 (was 1.0): UIQM 2.516 vs 2.472 at 1.0.
    # 2.0 scored highest (2.543) but shows JPEG blocks in the water.
    "sharpen_amount": 1.5,
}


def measure_now(img):
    """Measure the image the same way as analyze.py (resized to max 1280px
    wide first, so thresholds mean the same thing as in Task 1)."""
    small = resize_to_max_width(img)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return {
        "color_cast": color_cast_score(*color_means(small)),
        "haze_udcp": underwater_dark_channel_mean(small),
        "brightness": brightness(small),
        "contrast": contrast(gray),
        "noise": noise_level(gray),
        "sharpness": sharpness(gray),
    }


def adaptive_enhance(img, thresholds=THRESHOLDS, params=PARAMS):
    """Enhance one BGR image, choosing the steps from its measurements.

    Returns:
        out   - the enhanced BGR image
        steps - list of strings, one per step, saying whether it was applied
                or skipped and why (with the measured value and the limit)
    """
    t = thresholds
    p = {**PARAMS, **params}  # params may override only some settings
    out = img.copy()
    steps = []
    dehazed = False

    # 1. Haze -> UDCP dehazing (with a brightness safety check)
    #
    # Dehaze only if haze_udcp is high AND contrast is low (the same
    # low_contrast threshold used for CLAHE). Real haze is a foggy veil over
    # the whole scene, so it always LOWERS contrast. A high UDCP value with
    # good contrast comes from bright open water instead: large areas of
    # bright blue/green water have high G and B everywhere, which UDCP reads
    # as haze (false positive). Dehazing such clear images over-processes
    # them (grainy, wrongly colored water).
    # Effect on the 10 RUOD samples: ruod_06 (contrast 69.5) and ruod_10
    # (turtles, contrast 49.2) are now skipped. The hazy ruod_05 (20.5) is
    # still dehazed; ruod_08 (28.1) passes this rule but the brightness
    # safety check below undoes its dehaze (as before). ruod_04 (diver in
    # clear blue water) is a borderline case: its contrast is 44.5, just
    # below 45, so it is still dehazed.
    m = measure_now(out)
    haze_high = m["haze_udcp"] > t["haze_udcp"]
    contrast_low = m["contrast"] < t["low_contrast"]
    if haze_high and not contrast_low:
        steps.append(f"Dehaze skipped: haze_udcp = {m['haze_udcp']:.1f} > "
                     f"{t['haze_udcp']} but contrast = {m['contrast']:.1f} "
                     f">= {t['low_contrast']}, so the brightness comes from "
                     f"open water, not haze")
    elif haze_high:
        candidate = dehaze_udcp(out, omega=p["dehaze_omega"],
                                t_min=p["dehaze_t_min"])
        before = m["brightness"]
        after = measure_now(candidate)["brightness"]
        min_allowed = p["dehaze_min_brightness_ratio"] * before
        if after < min_allowed:
            # Keep `out` as it was (the dehazed candidate is thrown away).
            steps.append(
                f"Dehaze undone because it made the image too dark "
                f"(haze_udcp = {m['haze_udcp']:.1f} > {t['haze_udcp']}, but "
                f"brightness {before:.1f} -> {after:.1f}, below "
                f"{p['dehaze_min_brightness_ratio']:.0%} of the original)")
        else:
            out = candidate
            dehazed = True
            steps.append(f"UDCP dehaze (omega {p['dehaze_omega']}) applied "
                         f"because haze_udcp = {m['haze_udcp']:.1f} > "
                         f"{t['haze_udcp']} and contrast = "
                         f"{m['contrast']:.1f} < {t['low_contrast']} "
                         f"(brightness {before:.1f} -> {after:.1f})")
    else:
        steps.append(f"UDCP dehaze skipped: haze_udcp = "
                     f"{m['haze_udcp']:.1f} <= {t['haze_udcp']}")

    # 2. Color cast -> Gray World white balance
    m = measure_now(out)
    if m["color_cast"] > t["color_cast"]:
        out = white_balance_grayworld(out, max_gain=p["wb_max_gain"])
        steps.append(f"White balance applied because color cast = "
                     f"{m['color_cast']:.1f} > {t['color_cast']}")
    else:
        steps.append(f"White balance skipped: color cast = "
                     f"{m['color_cast']:.1f} <= {t['color_cast']}")

    # 3. Too dark -> automatic gamma correction, limited to a safe range
    m = measure_now(out)
    if m["brightness"] < t["low_brightness"]:
        auto_g = auto_gamma_value(out)
        g = min(max(auto_g, p["gamma_min"]), p["gamma_max"])
        out = gamma_correction(out, gamma=g)
        limited = (f" (auto value {auto_g:.2f} limited to "
                   f"{p['gamma_min']}-{p['gamma_max']})" if g != auto_g else "")
        steps.append(f"Gamma correction (gamma = {g:.2f}){limited} applied "
                     f"because brightness = {m['brightness']:.1f} < "
                     f"{t['low_brightness']}")
    else:
        steps.append(f"Gamma correction skipped: brightness = "
                     f"{m['brightness']:.1f} >= {t['low_brightness']}")

    # 4. Low contrast -> (light bilateral for small JPEGs) + CLAHE
    m = measure_now(out)
    if m["contrast"] < t["low_contrast"]:
        # Why the bilateral filter: JPEG compresses an image in 8x8 pixel
        # blocks, and at low quality each block becomes almost flat, with
        # small brightness steps at the block borders. In a small image
        # (e.g. 720x405) these blocks are large compared to the objects.
        # CLAHE boosts small local differences - including those block
        # steps - so the blocks become clearly visible. A bilateral filter
        # smooths only SMALL differences (below sigma_color) and keeps big
        # ones, so it softens the block steps but keeps real object edges.
        # It is very light (5px, sigma 20) so details are not lost.
        width = img.shape[1]
        if width < p["small_image_width"]:
            out = cv2.bilateralFilter(out, p["bilateral_diameter"],
                                      p["bilateral_sigma_color"],
                                      p["bilateral_sigma_space"])
            steps.append(f"Light bilateral filter applied before CLAHE "
                         f"because the image is small (width {width} < "
                         f"{p['small_image_width']}) and JPEG blocks would "
                         f"be amplified")
        clip = p["clahe_clip_after_dehaze"] if dehazed else p["clahe_clip"]
        out = clahe(out, clip_limit=clip, tile_size=p["clahe_tile"])
        why_clip = " (lower clip, image already dehazed)" if dehazed else ""
        steps.append(f"CLAHE (clip {clip}){why_clip} applied because "
                     f"contrast = {m['contrast']:.1f} < {t['low_contrast']}")
    else:
        steps.append(f"CLAHE skipped: contrast = "
                     f"{m['contrast']:.1f} >= {t['low_contrast']}")

    # 5. Noisy -> light denoising (always before sharpening)
    m = measure_now(out)
    if m["noise"] > t["noise"]:
        out = denoise(out, strength=p["denoise_strength"])
        steps.append(f"Denoise applied because noise = "
                     f"{m['noise']:.2f} > {t['noise']}")
    else:
        steps.append(f"Denoise skipped: noise = "
                     f"{m['noise']:.2f} <= {t['noise']}")

    # 6. Blurry -> unsharp masking
    m = measure_now(out)
    if m["sharpness"] < t["blur"]:
        out = sharpen(out, amount=p["sharpen_amount"])
        steps.append(f"Sharpen applied because sharpness = "
                     f"{m['sharpness']:.1f} < {t['blur']}")
    else:
        steps.append(f"Sharpen skipped: sharpness = "
                     f"{m['sharpness']:.1f} >= {t['blur']}")

    return out, steps


def ruod_pipeline(img):
    """RUOD main pipeline = adaptive_enhance (returns only the image)."""
    return adaptive_enhance(img)[0]
