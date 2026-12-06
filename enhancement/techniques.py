"""
Enhancement techniques for underwater images (Task 2).

Every function takes a BGR image (uint8, the format cv2.imread gives) and
returns a new BGR image (uint8). The input image is never changed.

Techniques and the problem each one fixes:
    white_balance_grayworld  -> color cast (green / blue tint)
    histogram_equalization   -> low contrast
    clahe                    -> low contrast (local, without over-boosting)
    gamma_correction         -> poor brightness (too dark / too bright)
    contrast_stretch         -> low contrast + color cast (per channel)
    denoise                  -> noise
    sharpen                  -> loss of details (blur)
    dehaze_udcp              -> haze (foggy veil from light scattering)
    fusion                   -> color cast + low contrast + blur together

Pipelines (one per dataset, based on the Task 1 analysis):
    uodd_pipeline  = White balance -> CLAHE -> light denoise -> sharpen
    udd_pipeline   = Fusion
    RUOD uses adaptive_enhance() in adaptive.py
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# PARAMETERS: all tunable settings in one place. The functions below use
# these as their default values, so changing a number here changes the
# technique everywhere (test script, pipelines, web outputs).
#
# FINAL VALUES were chosen from the Step 3.4 experiments (experiments.py,
# mean UIQM over the 10 images of each dataset) AND a visual check of the
# grids in figures/experiments/. See PARAMETER_CHOICES.md for the full table.
# ---------------------------------------------------------------------------
WB_PARAMS = {
    # Largest gain (multiplier) any channel may get in Gray World white
    # balance. Red is weak underwater, so it gets the largest gain; red also
    # carries the most noise and JPEG color artifacts, and a big gain turns
    # them into red speckle and pink tints. 3.0 = red may be at most
    # tripled. (Example: udd_10 needs gain 2.07 on red, uodd_01 needs 1.22,
    # so 3.0 only stops extreme cases.) Use float("inf") for no limit.
    # 3.0 (unchanged): no meaningful UIQM effect on UODD (all within 0.005);
    # on RUOD "no limit" scored higher (2.512 vs 2.472) and on UDD 3.0 was
    # tied best, but no visible difference by eye - so the cap is kept as a
    # safety limit for images with almost no red.
    "max_gain": 3.0,
}

DEHAZE_PARAMS = {
    # Patch size for the dark channel (He et al. used 15x15).
    "patch": 15,
    # omega = how much haze to remove (1.0 = all of it). 0.95 is the value
    # from the original Dark Channel Prior paper (He et al.). The adaptive
    # pipeline uses its own, gentler value (PARAMS["dehaze_omega"] = 0.85).
    # 0.9 (was 0.95): best UIQM on UDD (2.347) and tied best on UODD (2.835
    # vs 2.837); 0.95 made images too dark and blue.
    "omega": 0.9,
    # Lowest allowed transmission. Very hazy areas have t near 0, and
    # dividing by a tiny t blows up colors and noise. Raised from 0.1 to
    # 0.2 (v2) because 0.1 over-boosted hazy areas and JPEG blocks.
    # 0.2 (unchanged): tied best UIQM on all three datasets; 0.1 adds color
    # noise in dark UDD water.
    "t_min": 0.2,
    # Red may become at most this many times its original value (v2).
    # UDCP estimates haze from G and B only, then applies the same
    # correction to red. Red is very weak underwater, so without this
    # limit it was boosted far too much (e.g. a turtle turned bright red).
    "red_max_gain": 1.5,
    # Guided filter (refines the transmission map along object edges):
    # radius = window size in pixels, eps = smoothness (bigger = smoother).
    "guided_radius": 40,
    "guided_eps": 1e-3,
}

FUSION_PARAMS = {
    # Gamma for input 1 (> 1 darkens a little, increasing global contrast).
    # 1.0 (was 1.3, UDD pipeline): fusion gamma check (fusion_gamma_check.py,
    # final settings, 10 UDD images) gave UIQM 2.685 at 1.0 vs 2.641 at 1.3
    # (+0.044, more than the 0.01 limit for keeping 1.3), the best of
    # 0.8-1.5. UCIQE was 0.400 vs 0.404 (tiny difference). By eye the gammas
    # look almost the same; 1.3 only darkens shadows a little (rock in
    # udd_04). With 1.0, input 1 is the white-balanced image itself.
    "gamma": 1.0,
    # Unsharp-mask strength for input 2.
    # 1.5 (was 1.0, UDD pipeline): UIQM 2.641 vs 2.603 at 1.0, and tied best
    # UCIQE (0.4037). 2.0 scored highest UIQM (2.679) but shows JPEG blocks
    # in the water.
    "sharpen_amount": 1.5,
    # Small value added to every weight so no pixel gets weight 0 (paper).
    "delta": 0.1,
    # Final light contrast stretch after blending (v2), in percent. Fusion
    # results looked dull/grey; stretching 1%-99% restores contrast. One
    # stretch for all channels together, so colors do not shift.
    "stretch_low": 1.0,
    "stretch_high": 99.0,
}

UODD_PIPELINE_PARAMS = {
    # CLAHE clip limit. 2.0 (unchanged): UIQM keeps rising up to 4.0 (2.827),
    # but clip 3-4 makes the sand grainy (over-enhancement).
    "clahe_clip": 2.0,
    # CLAHE grid: 8x8 tiles. 8 (unchanged): tied best UIQM (2.686, same as
    # 4x4 at 2.685).
    "clahe_tile": 8,
    # Non-Local Means strength. 3 (was 5): best UIQM (2.792 vs 2.686 at 5);
    # stronger values remove texture, and h=10 makes urchin spines look
    # plastic.
    "denoise_strength": 3,
    # Unsharp-mask strength. 0.5 (was 1.0): tied best UIQM (2.722, with
    # 2.721 at 2.0); higher values amplify JPEG noise in these small
    # (mostly 400x300) images, and 2.0 shows JPEG blocks in the water.
    "sharpen_amount": 0.5,
    # Same cap as the plain white balance (3.0, see WB_PARAMS).
    "wb_max_gain": WB_PARAMS["max_gain"],
    # No gamma step in this pipeline: Task 1 found only 2/10 UODD images too
    # dark, and gamma on the white-balanced image scored best at 1.0
    # (= no change).
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def to_float(img):
    """uint8 (0-255) -> float32 (0.0-1.0). Most math is easier on 0-1."""
    return img.astype(np.float32) / 255.0


def to_uint8(img):
    """float32 (0.0-1.0) -> uint8 (0-255), cutting off values outside 0-1."""
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. White balance (Gray World)
# ---------------------------------------------------------------------------
def white_balance_grayworld(img, max_gain=WB_PARAMS["max_gain"]):
    """Remove a color cast with the Gray World assumption.

    Fixes: color cast (green or blue tint).

    Idea: in a normal scene, the average color of the whole image is gray
    (R, G and B means are equal). Underwater, red is absorbed, so the red
    mean is much lower than green/blue and the image looks green/blue.

    How:
      1. Compute the mean of each channel (mean_B, mean_G, mean_R).
      2. Compute the overall gray level = average of the three means.
      3. Multiply each channel by  gray / channel_mean.
         Weak channels (red) are boosted, strong ones (green) are reduced,
         so all three means become equal -> the tint is removed.

    max_gain limits how much one channel can be boosted. If red is almost
    zero, a huge gain would only amplify noise and JPEG blocks (red speckle,
    pink tints). With the cap, a very weak red is only partly corrected.
    """
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)          # [mean_B, mean_G, mean_R]
    gray = means.mean()
    gains = np.minimum(gray / np.maximum(means, 1e-6), max_gain)
    return np.clip(f * gains, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Histogram equalization (Y of YCrCb)
# ---------------------------------------------------------------------------
def histogram_equalization(img):
    """Global histogram equalization on the brightness (Y) channel.

    Fixes: low contrast.

    How:
      1. Convert BGR to YCrCb. Y = brightness, Cr and Cb = color.
      2. Equalize only Y: pixel values are spread out so that every
         brightness level is used about equally (flat histogram).
         Dark-to-bright differences become much larger.
      3. Convert back to BGR. Because Cr/Cb are untouched, colors do not
         shift - only brightness and contrast change.

    Weakness: it uses ONE mapping for the whole image, so it can
    over-brighten some areas and amplify noise in flat areas (water).
    """
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


# ---------------------------------------------------------------------------
# 3. CLAHE (L of LAB)
# ---------------------------------------------------------------------------
def clahe(img, clip_limit=2.0, tile_size=8):
    """Contrast Limited Adaptive Histogram Equalization on the L channel.

    Fixes: low contrast (local), without the problems of global equalization.

    How:
      1. Convert BGR to LAB. L = lightness, A and B = color.
      2. Split L into a grid of tile_size x tile_size tiles and equalize
         each tile separately ("adaptive" = local). Dark areas and bright
         areas each get their own contrast boost.
      3. "Contrast limited": before equalizing, any histogram bin taller
         than clip_limit is cut and the extra is spread over all bins. This
         stops CLAHE from over-amplifying noise in flat areas.
      4. Neighbouring tiles are blended (bilinear interpolation) so no tile
         borders are visible. Convert back to BGR.

    clip_limit: higher = stronger contrast (2-3 is a common choice).
    tile_size:  number of tiles per side (8 -> 8x8 grid).
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    op = cv2.createCLAHE(clipLimit=clip_limit,
                         tileGridSize=(tile_size, tile_size))
    lab[:, :, 0] = op.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# 4. Gamma correction (automatic or manual)
# ---------------------------------------------------------------------------
def auto_gamma_value(img):
    """Gamma that moves the mean brightness to the middle (0.5).

    Gamma correction is   output = input ^ gamma   (on 0-1 values).
    We want  mean ^ gamma = 0.5,  so  gamma = log(0.5) / log(mean).
    Dark image  (mean < 0.5) -> gamma < 1 -> brightens.
    Bright image (mean > 0.5) -> gamma > 1 -> darkens.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = np.clip(gray.mean() / 255.0, 0.01, 0.99)
    gamma = np.log(0.5) / np.log(mean)
    return float(np.clip(gamma, 0.3, 3.0))  # avoid extreme values


def gamma_correction(img, gamma=None):
    """Brighten or darken the image with a power curve.

    Fixes: poor brightness.

    Unlike adding a constant, gamma changes dark tones a lot and bright
    tones only a little (gamma < 1), so dark details become visible without
    turning bright areas white.

    gamma=None -> chosen automatically from the mean brightness
                  (see auto_gamma_value).
    gamma=0.5  -> manual: brighter.   gamma=1.5 -> manual: darker.

    A look-up table (LUT) with all 256 results is computed once, then every
    pixel is replaced by its table value (fast).
    """
    if gamma is None:
        gamma = auto_gamma_value(img)
    table = ((np.arange(256) / 255.0) ** gamma * 255.0 + 0.5)
    return cv2.LUT(img, np.clip(table, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# 5. Contrast stretching (percentile based)
# ---------------------------------------------------------------------------
def contrast_stretch(img, low_percent=1.0, high_percent=99.0,
                     per_channel=True):
    """Stretch pixel values so they fill the whole 0-255 range.

    Fixes: low contrast (and, with per_channel=True, also color cast).

    How:
      1. Find the value below which low_percent of pixels lie (low) and the
         value below which high_percent lie (high). Using percentiles
         instead of min/max ignores a few extreme pixels (noise, glare).
      2. Map  low -> 0  and  high -> 255  linearly; everything in between
         is spread out evenly.

    per_channel=True:  each channel B, G, R gets its own low/high. A weak red
                       channel is stretched more than green, which also
                       balances the colors (changes the color!).
    per_channel=False: one low/high for all three channels together, so all
                       channels get the SAME mapping. Contrast increases but
                       the color balance stays the same. Use this after white
                       balance, so the cast does not come back.
    """
    if not per_channel:
        low, high = np.percentile(img, [low_percent, high_percent])
        if high - low < 1:
            return img.copy()
        f = img.astype(np.float32)
        return np.clip((f - low) * 255.0 / (high - low), 0,
                       255).astype(np.uint8)

    out = np.empty_like(img)
    for c in range(3):
        ch = img[:, :, c].astype(np.float32)
        low, high = np.percentile(ch, [low_percent, high_percent])
        if high - low < 1:  # flat channel: nothing to stretch
            out[:, :, c] = img[:, :, c]
            continue
        out[:, :, c] = np.clip((ch - low) * 255.0 / (high - low), 0, 255)
    return out


# ---------------------------------------------------------------------------
# 6. Denoising (Non-Local Means)
# ---------------------------------------------------------------------------
def denoise(img, strength=5):
    """Remove noise with Non-Local Means (cv2.fastNlMeansDenoisingColored).

    Fixes: noise (grain, sensor noise, also some JPEG artifacts).

    How: for each small patch, the algorithm searches the area around it for
    other patches that look similar, and averages them. Real details repeat
    (texture, edges) and survive the averaging; random noise does not repeat
    and is averaged away. This keeps edges much better than a normal blur.

    strength (h): how strong the filtering is. 5 is light (keeps details);
    10+ is strong (can make the image look smooth / painted).
    7 = patch size, 21 = search window size (OpenCV's recommended values).
    """
    return cv2.fastNlMeansDenoisingColored(img, None, strength, strength,
                                           7, 21)


# ---------------------------------------------------------------------------
# 7. Sharpening (unsharp masking)
# ---------------------------------------------------------------------------
def sharpen(img, amount=1.0, sigma=2.0):
    """Unsharp masking: add back the image's fine details, made stronger.

    Fixes: loss of details (blur).

    How:
      1. blurred = Gaussian blur of the image (only large shapes remain).
      2. details = image - blurred  (only edges and fine texture remain;
         this "mask" is the unsharp part).
      3. result  = image + amount * details.
    Edges get a stronger dark/bright step, so they look sharper.

    amount: 0.5 = gentle, 1.0 = normal, 2.0 = strong (can create halos and
    boost noise - that is why noise should be removed first).
    """
    f = img.astype(np.float32)
    blurred = cv2.GaussianBlur(f, (0, 0), sigma)
    return np.clip(f + amount * (f - blurred), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 8. Dehazing with the Underwater Dark Channel Prior (UDCP)
# ---------------------------------------------------------------------------
def dark_channel(img_float, channels, patch=15):
    """Min over the chosen channels, then min over a patch x patch window."""
    min_c = img_float[:, :, channels].min(axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(min_c, kernel)


def guided_filter(guide, src, radius=40, eps=1e-3):
    """Edge-preserving smoothing of `src`, following the edges of `guide`.

    (He et al., "Guided Image Filtering", 2010.)
    Inside every window, the output is modelled as a straight line of the
    guide:  output = a * guide + b.  a and b are chosen so the output is as
    close as possible to src. Where the guide has an edge (high variance),
    a is large and the edge is kept; in flat areas a is ~0 and the output
    is just a smooth average. eps controls this: bigger eps = smoother.
    """
    ksize = (2 * radius + 1, 2 * radius + 1)

    def box(x):  # mean over a window
        return cv2.boxFilter(x, -1, ksize)

    mean_i = box(guide)
    mean_p = box(src)
    cov_ip = box(guide * src) - mean_i * mean_p
    var_i = box(guide * guide) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return box(a) * guide + box(b)


def dehaze_udcp(img,
                patch=DEHAZE_PARAMS["patch"],
                omega=DEHAZE_PARAMS["omega"],
                t_min=DEHAZE_PARAMS["t_min"],
                red_max_gain=DEHAZE_PARAMS["red_max_gain"],
                radius=DEHAZE_PARAMS["guided_radius"],
                eps=DEHAZE_PARAMS["guided_eps"]):
    """Remove haze with the Underwater Dark Channel Prior (Drews et al. 2013).

    Fixes: haze (low contrast, foggy veil caused by light scattering).

    The haze model (how a hazy image is formed):
        I(x) = J(x) * t(x) + A * (1 - t(x))
      I = the hazy image we have
      J = the clear scene we want
      t = transmission: how much light from the object reaches the camera
          (1 = no haze, 0 = completely hidden by haze; far objects -> low t)
      A = background light: the color of the water far away

    Steps:
      1. Underwater dark channel: min of G and B (red is ignored, because
         red is dark everywhere underwater), then min over a 15x15 patch.
      2. Background light A: take the 0.1% of pixels with the BRIGHTEST
         dark channel (the most hazy / farthest area) and use their mean
         color as A.
      3. Transmission: divide the image by A, take its dark channel again,
         then  t = 1 - omega * dark_channel(I / A).
         omega (how much haze to remove: 0.95 in the original paper)
         keeps a little haze so the result looks natural. Lower omega
         (e.g. 0.85) keeps more haze, but also boosts the water less, so
         there are fewer blocky / over-colored areas.
      4. Refine t with a guided filter (guided by the grayscale image).
         The raw t is blocky (15x15 patches); the guided filter makes it
         follow the real object edges, which prevents halos.
      5. Recover the scene by solving the model for J:
             J = (I - A) / max(t, t_min) + A
         t_min (0.2) avoids dividing by ~0, which would explode noise in
         very hazy areas.
      6. Limit red: keep the dehazed G and B, but red may be at most
         red_max_gain (1.5x) its original value. t was estimated from G and
         B only, so it is wrong for red; without this limit red explodes.

    Note: UDCP removes haze but does not fully fix the color cast; it is
    usually combined with white balance.
    """
    gb = [0, 1]  # OpenCV channel order is B, G, R -> B=0, G=1
    i = to_float(img)

    # Step 1: underwater dark channel
    dark = dark_channel(i, gb, patch)

    # Step 2: background light A from the haziest 0.1% of pixels
    n = max(1, dark.size // 1000)
    haziest = np.argpartition(dark.ravel(), -n)[-n:]
    a_light = i.reshape(-1, 3)[haziest].mean(axis=0)
    a_light = np.maximum(a_light, 1e-3)

    # Step 3: raw transmission map
    t = 1.0 - omega * dark_channel(i / a_light, gb, patch)

    # Step 4: refine with guided filter (guide = grayscale image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    t = guided_filter(gray, t.astype(np.float32), radius, eps)

    # Step 5: recover the haze-free image
    t = np.maximum(t, t_min)[:, :, None]
    j = (i - a_light) / t + a_light

    # Step 6: red may not grow more than red_max_gain times (R = channel 2)
    j[:, :, 2] = np.minimum(j[:, :, 2], i[:, :, 2] * red_max_gain)
    return to_uint8(j)


# ---------------------------------------------------------------------------
# 9. Multi-scale fusion (Ancuti et al.)
# ---------------------------------------------------------------------------
def weight_laplacian_contrast(img_float):
    """Laplacian contrast weight: strong edges and texture get high weight.

    The absolute value of the Laplacian of the luminance is large where
    there are edges/details, and ~0 in flat areas.
    """
    lum = cv2.cvtColor(img_float, cv2.COLOR_BGR2GRAY)
    return np.abs(cv2.Laplacian(lum, cv2.CV_32F))


def weight_saliency(img_float):
    """Saliency weight: regions that stand out from the rest get high weight.

    (Achanta et al. 2009.) In LAB color space, salient pixels are far from
    the average color of the whole image. We blur the image a little (to
    ignore noise) and measure the distance of each pixel's LAB color from
    the mean LAB color. Normalised to 0-1.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(img_float, (5, 5), 0),
                       cv2.COLOR_BGR2LAB)
    mean = lab.reshape(-1, 3).mean(axis=0)
    sal = np.linalg.norm(lab - mean, axis=2)
    return sal / max(sal.max(), 1e-6)


def weight_saturation(img_float):
    """Saturation weight: colorful pixels get high weight.

    For each pixel: standard deviation of R, G, B around the luminance.
    Gray pixels (R = G = B) get 0; strongly colored pixels get a high value.
    This helps keep the colors that the white balance brought back.
    """
    lum = cv2.cvtColor(img_float, cv2.COLOR_BGR2GRAY)[:, :, None]
    return np.sqrt(((img_float - lum) ** 2).mean(axis=2))


def gaussian_pyramid(x, levels):
    """List of images, each half the size of the previous (blurred)."""
    pyr = [x]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def laplacian_pyramid(x, levels):
    """Each level keeps only the details lost when going to the next size.

    level k = gaussian[k] - upsample(gaussian[k+1]); the last level is the
    smallest gaussian image (the coarse base).
    """
    g = gaussian_pyramid(x, levels)
    pyr = []
    for k in range(levels - 1):
        h, w = g[k].shape[:2]
        pyr.append(g[k] - cv2.pyrUp(g[k + 1], dstsize=(w, h)))
    pyr.append(g[-1])
    return pyr


def collapse_pyramid(pyr):
    """Rebuild the image: start from the smallest, upsample and add details."""
    img = pyr[-1]
    for level in reversed(pyr[:-1]):
        h, w = level.shape[:2]
        img = cv2.pyrUp(img, dstsize=(w, h)) + level
    return img


def fusion(img,
           gamma=FUSION_PARAMS["gamma"],
           sharpen_amount=FUSION_PARAMS["sharpen_amount"],
           levels=None,
           delta=FUSION_PARAMS["delta"],
           stretch_low=FUSION_PARAMS["stretch_low"],
           stretch_high=FUSION_PARAMS["stretch_high"],
           wb_max_gain=WB_PARAMS["max_gain"]):
    """Multi-scale fusion (Ancuti et al., "Color Balance and Fusion for
    Underwater Image Enhancement", 2018).

    Fixes: color cast + low contrast + blur, all in one method.

    Idea: create two improved versions of the image, each good at something
    different, then blend them, taking from each one the pixels where it is
    best.

    Steps:
      1. White balance (Gray World) to remove the color cast.
      2. Input 1 = gamma-corrected white-balanced image (gamma > 1 makes it a
         bit darker and increases global contrast between dark and bright
         areas). Our final default is gamma 1.0 (no change): on UDD it scored
         higher UIQM than 1.3, so input 1 is the white-balanced image itself
         (see FUSION_PARAMS).
         Input 2 = sharpened white-balanced image (recovers edges and fine
         details).
      3. For each input compute three weight maps (where is it good?):
           - Laplacian contrast: edges and texture
           - Saliency: objects that stand out
           - Saturation: colorful areas
         Weight of an input = sum of its three maps.
      4. Normalize: at every pixel, divide each input's weight by the sum of
         both, so the weights add up to 1. (delta is a small value added to
         every weight, from the paper, so no pixel has weight 0.)
      5. Multi-scale blending: a simple weighted sum would create halos at
         sharp weight changes. Instead:
           - Laplacian pyramid of each input (details at many sizes)
           - Gaussian pyramid of each weight map (smooth weights)
           - at every level: fused = sum(weight_level * input_level)
           - collapse the fused pyramid back into one image.
         Large-scale features are blended smoothly, fine details sharply.
      6. Light contrast stretch (1%-99%). Blending two inputs averages them,
         which leaves the result a bit dull/grey; the stretch restores
         the full 0-255 range (our addition, not from the paper).
         The SAME stretch is used for all three channels (per_channel=False):
         stretching each channel separately brought the color cast back
         (e.g. UDD turned red, RUOD turned cyan).
    """
    # Step 1: white balance
    wb = white_balance_grayworld(img, max_gain=wb_max_gain)

    # Step 2: two inputs
    inputs = [
        to_float(gamma_correction(wb, gamma=gamma)),
        to_float(sharpen(wb, amount=sharpen_amount)),
    ]

    # Step 3: weight maps per input
    weights = [
        weight_laplacian_contrast(x) + weight_saliency(x) + weight_saturation(x)
        for x in inputs
    ]

    # Step 4: normalize so the weights sum to 1 at every pixel
    total = sum(w + delta for w in weights)
    weights = [(w + delta) / total for w in weights]

    # Step 5: Laplacian pyramid blending
    if levels is None:  # about 5 levels, fewer for small images
        levels = int(np.clip(np.log2(min(img.shape[:2])) - 4, 1, 5))
    fused = None
    for x, w in zip(inputs, weights):
        lap = laplacian_pyramid(x, levels)
        gw = gaussian_pyramid(w.astype(np.float32), levels)
        blended = [l * g[:, :, None] for l, g in zip(lap, gw)]
        fused = blended if fused is None else [
            f + b for f, b in zip(fused, blended)]
    fused_img = to_uint8(collapse_pyramid(fused))

    # Step 6: light percentile contrast stretch
    return contrast_stretch(fused_img, stretch_low, stretch_high,
                            per_channel=False)


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------
def uodd_pipeline(img, params=None):
    """UODD: White balance -> CLAHE -> light denoise -> gentle sharpen.

    Task 1 found: green color cast, low contrast, blur, some noise
    (small 400x300 JPEGs).
      1. White balance removes the green cast first, so CLAHE works on
         correct colors.
      2. CLAHE fixes the low contrast.
      3. Light denoising removes noise (and noise boosted by CLAHE)...
      4. ...before sharpening, so sharpening boosts details, not noise.
    """
    # params: optional {name: value} to override UODD_PIPELINE_PARAMS for
    # one call (used by experiments.py); the defaults are not changed.
    p = {**UODD_PIPELINE_PARAMS, **(params or {})}
    out = white_balance_grayworld(img, max_gain=p["wb_max_gain"])
    out = clahe(out, clip_limit=p["clahe_clip"], tile_size=p["clahe_tile"])
    out = denoise(out, strength=p["denoise_strength"])
    return sharpen(out, amount=p["sharpen_amount"])


def udd_pipeline(img, **fusion_args):
    """UDD: multi-scale fusion.

    Task 1 found: green cast (10/10), blur (10/10), low contrast (7/10).
    Fusion fixes all three together: white balance for the cast, the gamma
    input for contrast and the sharpened input for detail.
    """
    # fusion_args: optional overrides, e.g. gamma=1.0 (used by experiments.py)
    return fusion(img, **fusion_args)
