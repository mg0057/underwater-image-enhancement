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
    2. White balance    - remove the color cast.
    3. Gamma            - fix brightness before contrast, so CLAHE works on a
                          well-exposed image.
    4. CLAHE            - fix local contrast.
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
from techniques import (clahe, dehaze_udcp, denoise, gamma_correction,
                        auto_gamma_value, sharpen, white_balance_grayworld)

PIPELINE_NAME = "Adaptive Color Correction (Mehak)"

# Same limits as THRESHOLDS in analyze.py, so a problem found in Task 1 is
# exactly the problem fixed here.
THRESHOLDS = {
    "color_cast": 30,      # max - min of R, G, B means; above -> white balance
    "haze_udcp": 60,       # underwater dark channel mean; above -> dehaze
    "low_brightness": 100, # mean V (HSV); below -> gamma correction
    "low_contrast": 45,    # std of grayscale; below -> CLAHE
    "noise": 2.0,          # estimated noise sigma; above -> denoise
    "blur": 100,           # variance of Laplacian; below -> sharpen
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


def adaptive_enhance(img, thresholds=THRESHOLDS):
    """Enhance one BGR image, choosing the steps from its measurements.

    Returns:
        out   - the enhanced BGR image
        steps - list of strings, one per step, saying whether it was applied
                or skipped and why (with the measured value and the limit)
    """
    t = thresholds
    out = img.copy()
    steps = []

    # 1. Haze -> UDCP dehazing
    m = measure_now(out)
    if m["haze_udcp"] > t["haze_udcp"]:
        out = dehaze_udcp(out)
        steps.append(f"UDCP dehaze applied because haze_udcp = "
                     f"{m['haze_udcp']:.1f} > {t['haze_udcp']}")
    else:
        steps.append(f"UDCP dehaze skipped: haze_udcp = "
                     f"{m['haze_udcp']:.1f} <= {t['haze_udcp']}")

    # 2. Color cast -> Gray World white balance
    m = measure_now(out)
    if m["color_cast"] > t["color_cast"]:
        out = white_balance_grayworld(out)
        steps.append(f"White balance applied because color cast = "
                     f"{m['color_cast']:.1f} > {t['color_cast']}")
    else:
        steps.append(f"White balance skipped: color cast = "
                     f"{m['color_cast']:.1f} <= {t['color_cast']}")

    # 3. Too dark -> automatic gamma correction
    m = measure_now(out)
    if m["brightness"] < t["low_brightness"]:
        g = auto_gamma_value(out)
        out = gamma_correction(out, gamma=g)
        steps.append(f"Gamma correction (gamma = {g:.2f}) applied because "
                     f"brightness = {m['brightness']:.1f} < "
                     f"{t['low_brightness']}")
    else:
        steps.append(f"Gamma correction skipped: brightness = "
                     f"{m['brightness']:.1f} >= {t['low_brightness']}")

    # 4. Low contrast -> CLAHE
    m = measure_now(out)
    if m["contrast"] < t["low_contrast"]:
        out = clahe(out, clip_limit=2.0, tile_size=8)
        steps.append(f"CLAHE applied because contrast = "
                     f"{m['contrast']:.1f} < {t['low_contrast']}")
    else:
        steps.append(f"CLAHE skipped: contrast = "
                     f"{m['contrast']:.1f} >= {t['low_contrast']}")

    # 5. Noisy -> light denoising (always before sharpening)
    m = measure_now(out)
    if m["noise"] > t["noise"]:
        out = denoise(out, strength=5)
        steps.append(f"Denoise applied because noise = "
                     f"{m['noise']:.2f} > {t['noise']}")
    else:
        steps.append(f"Denoise skipped: noise = "
                     f"{m['noise']:.2f} <= {t['noise']}")

    # 6. Blurry -> unsharp masking
    m = measure_now(out)
    if m["sharpness"] < t["blur"]:
        out = sharpen(out, amount=1.0)
        steps.append(f"Sharpen applied because sharpness = "
                     f"{m['sharpness']:.1f} < {t['blur']}")
    else:
        steps.append(f"Sharpen skipped: sharpness = "
                     f"{m['sharpness']:.1f} >= {t['blur']}")

    return out, steps


def ruod_pipeline(img):
    """RUOD main pipeline = adaptive_enhance (returns only the image)."""
    return adaptive_enhance(img)[0]
