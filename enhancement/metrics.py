"""
No-reference image quality metrics for underwater images (Step 3.4).

"No-reference" means the metric looks only at the enhanced image itself.
We need this because underwater datasets have no clean "ground-truth"
version of each photo to compare against (so PSNR/SSIM cannot be used).

All metrics: higher = better. All take a BGR uint8 image (as from OpenCV).

    uiqm          Underwater Image Quality Measure (Panetta et al. 2016)
                  = 0.0282*UICM + 0.2953*UISM + 3.5753*UIConM
    uciqe         Underwater Color Image Quality Evaluation
                  (Yang & Sowmya 2015)
    entropy       amount of information / detail (bits)
    avg_gradient  sharpness (average edge strength)
    colorfulness  how colorful the image is (Hasler & Suesstrunk 2003)

IMPORTANT for the viva: these metrics are not perfect. They reward
contrast, edges and color, so an over-enhanced image (too much CLAHE,
too much sharpening, noise) can score HIGHER than a natural-looking one.
Noise looks like "detail" to entropy and gradient, and a strong color cast
can look "colorful". So numbers must always be checked by eye.

Run this file directly for a sanity test:  python metrics.py
"""

from pathlib import Path

import cv2
import numpy as np

# Block size for the block-based parts of UIQM (UISM and UIConM).
BLOCK_SIZE = 8


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _split_rgb(img):
    """BGR uint8 -> R, G, B as float64 arrays (0-255)."""
    b, g, r = cv2.split(img.astype(np.float64))
    return r, g, b


def _blocks(channel, size=BLOCK_SIZE):
    """Cut a 2-D image into size x size blocks (extra rows/columns at the
    border are dropped). Returns an array of shape (n_blocks, size*size)."""
    h, w = channel.shape
    h, w = h - h % size, w - w % size
    c = channel[:h, :w]
    return (c.reshape(h // size, size, w // size, size)
             .swapaxes(1, 2).reshape(-1, size * size))


def _trimmed_mean_var(x, alpha=0.1):
    """Alpha-trimmed mean and variance: sort the values, drop the lowest and
    highest 10%, then compute mean and variance of the rest. This ignores a
    few extreme pixels (glare, black spots) that would distort the result."""
    x = np.sort(x.ravel())
    k = int(alpha * x.size)
    core = x[k:x.size - k] if x.size > 2 * k else x
    mean = core.mean()
    return mean, ((core - mean) ** 2).mean()


# ---------------------------------------------------------------------------
# UIQM (Panetta, Gao & Agaian, 2016)
# ---------------------------------------------------------------------------
def uicm(img):
    """UICM - colorfulness part of UIQM.

    Uses two "opponent color" channels, like human vision:
        RG = R - G          (red vs green)
        YB = (R + G)/2 - B  (yellow vs blue)
    A good image has a WIDE spread of colors (high variance) and no strong
    overall tint (mean near 0). A green cast makes the RG mean strongly
    negative, which lowers the score a little.

        UICM = -0.0268 * sqrt(mean_RG^2 + mean_YB^2)
               + 0.1586 * sqrt(var_RG + var_YB)
    (means and variances are alpha-trimmed, see _trimmed_mean_var)
    """
    r, g, b = _split_rgb(img)
    m_rg, v_rg = _trimmed_mean_var(r - g)
    m_yb, v_yb = _trimmed_mean_var((r + g) / 2 - b)
    return (-0.0268 * np.sqrt(m_rg ** 2 + m_yb ** 2)
            + 0.1586 * np.sqrt(v_rg + v_yb))


def _eme(channel):
    """EME (measure of enhancement): average over blocks of
    log(max / min) inside the block. A block with strong edges has a big
    max/min ratio. Zeros are replaced by 1 to avoid dividing by 0."""
    blocks = _blocks(channel)
    bmax = blocks.max(axis=1)
    bmin = blocks.min(axis=1)
    bmax = np.where(bmax == 0, 1, bmax)
    bmin = np.where(bmin == 0, 1, bmin)
    return 2.0 / blocks.shape[0] * np.log(bmax / bmin).sum()


def uism(img):
    """UISM - sharpness part of UIQM.

    For each color channel:
      1. Sobel edge detector -> edge strength at every pixel.
      2. Multiply edge strength by the channel itself ("grayscale edge
         map"), so edges in visible (bright) areas count more.
      3. EME of that map: how strong the edges are, block by block.
    The three channels are combined with the usual luminance weights
    (R 0.299, G 0.587, B 0.114), because the eye is most sensitive to green.
    """
    total = 0.0
    for ch, weight in zip(_split_rgb(img), (0.299, 0.587, 0.114)):
        gx = cv2.Sobel(ch, cv2.CV_64F, 1, 0)
        gy = cv2.Sobel(ch, cv2.CV_64F, 0, 1)
        mag = np.hypot(gx, gy)
        mag = mag * 255.0 / max(mag.max(), 1e-6)  # scale edges to 0-255
        total += weight * _eme(ch * mag / 255.0)
    return total


def uiconm(img):
    """UIConM - contrast part of UIQM.

    Uses the "logAMEE" contrast measure on the grayscale image. For each
    block: c = (max - min) / (max + min), the local contrast (Michelson
    contrast). The block's score is c * log(c). These are averaged and
    negated, so blocks with more contrast give a higher UIConM.
    Flat blocks (max = min) give 0.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    blocks = _blocks(gray)
    bmax = blocks.max(axis=1)
    bmin = blocks.min(axis=1)
    top, bot = bmax - bmin, bmax + bmin
    ok = (top > 0) & (bot > 0)
    c = top[ok] / bot[ok]
    return -(c * np.log(c)).sum() / blocks.shape[0]


def uiqm_parts(img):
    """Return UIQM and its three parts as a dictionary."""
    c, s, k = uicm(img), uism(img), uiconm(img)
    return {
        "uiqm": 0.0282 * c + 0.2953 * s + 3.5753 * k,
        "uicm": c,
        "uism": s,
        "uiconm": k,
    }


def uiqm(img):
    """UIQM = 0.0282*UICM + 0.2953*UISM + 3.5753*UIConM (higher = better).
    The weights come from the paper, where they were fitted so that UIQM
    agrees with how people rated underwater images."""
    return uiqm_parts(img)["uiqm"]


# ---------------------------------------------------------------------------
# UCIQE (Yang & Sowmya, 2015)
# ---------------------------------------------------------------------------
def uciqe(img):
    """UCIQE = 0.4680*sigma_c + 0.2745*con_l + 0.2576*mu_s  (higher = better)

    Computed in CIELab color space (L = lightness, a/b = color):
      sigma_c = standard deviation of chroma. Chroma C = sqrt(a^2 + b^2)
                is "how much color" a pixel has. A wide spread of chroma
                means varied colors, not one flat tint.
      con_l   = luminance contrast: mean of the brightest 1% of L minus
                mean of the darkest 1% of L.
      mu_s    = mean saturation, s = C / sqrt(C^2 + L^2) (between 0 and 1).
    L is scaled to 0-1 and a, b to about -1..1, so all three terms have a
    similar range. The weights are from the paper (fitted to human ratings).
    """
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lum = lab[:, :, 0] / 100.0
    a = lab[:, :, 1] / 128.0
    b = lab[:, :, 2] / 128.0
    chroma = np.sqrt(a ** 2 + b ** 2)

    sigma_c = chroma.std()

    flat = np.sort(lum.ravel())
    n = max(1, int(0.01 * flat.size))
    con_l = flat[-n:].mean() - flat[:n].mean()

    sat = chroma / np.maximum(np.sqrt(chroma ** 2 + lum ** 2), 1e-6)
    mu_s = sat.mean()

    return 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s


# ---------------------------------------------------------------------------
# Simple general metrics
# ---------------------------------------------------------------------------
def entropy(img):
    """Shannon entropy of the grayscale histogram, in bits (0 to 8).

    It measures how much information the image has: an image that uses many
    different gray levels evenly has high entropy (lots of detail); a flat,
    foggy image that uses only a few gray levels has low entropy.
        entropy = - sum( p(i) * log2 p(i) )  over gray levels i
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def avg_gradient(img):
    """Average gradient: mean edge strength over the whole image.

    At each pixel, measure how fast brightness changes horizontally (gx) and
    vertically (gy). Sharp images have many fast changes (strong edges) and
    a high average; blurry images change slowly and score low.
        AG = mean( sqrt((gx^2 + gy^2) / 2) )
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = np.diff(gray, axis=1)[:-1, :]  # neighbour differences, same size
    gy = np.diff(gray, axis=0)[:, :-1]
    return float(np.sqrt((gx ** 2 + gy ** 2) / 2).mean())


def colorfulness(img):
    """Colorfulness (Hasler & Suesstrunk, 2003).

    Uses the same opponent channels as UICM:  rg = R - G,
    yb = (R + G)/2 - B.
        colorfulness = sqrt(std_rg^2 + std_yb^2) + 0.3 * sqrt(mean_rg^2 + mean_yb^2)
    The first part = variety of colors, the second = overall color strength.
    Note: a strong green cast also raises the second part, so a tinted
    image can look "colorful" to this metric.
    """
    r, g, b = _split_rgb(img)
    rg = r - g
    yb = (r + g) / 2 - b
    std = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(std + 0.3 * mean)


def all_metrics(img):
    """All metrics for one image, as a dictionary."""
    out = uiqm_parts(img)
    out.update({
        "uciqe": uciqe(img),
        "entropy": entropy(img),
        "avg_gradient": avg_gradient(img),
        "colorfulness": colorfulness(img),
    })
    return out


# ---------------------------------------------------------------------------
# Sanity test
# ---------------------------------------------------------------------------
def degrade(img):
    """Make a clearly WORSE version: blur it and remove most of its color
    (70% gray). Every metric should score this lower than the original."""
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    gray = cv2.cvtColor(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY),
                        cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(blurred, 0.3, gray, 0.7, 0)


def sanity_test():
    """Check that each metric prefers a good image over a blurred, gray copy.
    Uses the first image of each dataset."""
    from analyze import load_image, resize_to_max_width

    datasets_dir = Path(__file__).resolve().parent.parent / "datasets"
    names = ["uiqm", "uciqe", "entropy", "avg_gradient", "colorfulness"]
    all_ok = True
    print(f"{'Image':<14}{'Metric':<14}{'Original':>10}{'Degraded':>10}  Result")
    for ds, name in [("UODD", "uodd_01.jpg"), ("RUOD", "ruod_01.jpg"),
                     ("UDD", "udd_01.jpg")]:
        img = resize_to_max_width(load_image(datasets_dir / ds / name))
        good, bad = all_metrics(img), all_metrics(degrade(img))
        for m in names:
            ok = good[m] > bad[m]
            all_ok &= ok
            print(f"{name:<14}{m:<14}{good[m]:>10.3f}{bad[m]:>10.3f}  "
                  f"{'PASS' if ok else 'FAIL'}")
    print("\nSanity test:", "ALL PASSED" if all_ok else "SOME FAILED")
    return all_ok


if __name__ == "__main__":
    sanity_test()
