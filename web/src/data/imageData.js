// =============================================================================
// imageData.js - all data and all editable TEXT for the web app.
//
// - imageData.json is created by enhancement/run_all.py (Python). It holds the
//   datasets, image paths, metrics, "Improved" flags and adaptive steps.
//   Do not edit it by hand - rerun run_all.py instead.
// - techniqueInfo below holds the human-written texts (descriptions, why each
//   technique was selected, results). Edit these freely.
// =============================================================================
import rawData from "./imageData.json";

export const projectTitle = rawData.project;

// Note explaining how the metrics and "Improved" flags work (from Python).
export const metricsNote = rawData.metricsNote;

// Extra explanation for the brightness flag, shown under the badges.
export const brightnessNote =
  "Brightness counts as \"Improved\" only if the result moves closer to the " +
  "comfortable 100–170 range. Most originals are already inside this range, " +
  "so \"Not improved\" for brightness usually means it did not need fixing, " +
  "not that it got worse.";

// The three datasets: id, name, description, problems found, main technique
// and the 10 images with all technique results.
export const datasets = rawData.datasets;

// All 8 techniques in display order: [{ name, slug }]
export const techniques = rawData.techniques;

// Button labels for the dataset selector.
export const datasetLabels = {
  uodd: "Dataset 1: UODD",
  ruod: "Dataset 2: RUOD",
  udd: "Dataset 3: UDD",
};

// -----------------------------------------------------------------------------
// techniqueInfo: one entry per technique (key = slug).
//   name         - name shown in the app
//   description  - what it does, in simple English
//   whySelected  - why it was used/tested, per dataset (uodd / ruod / udd)
//   result       - what we observed, per dataset (numbers = mean UIQM over the
//                  10 images; original UIQM: UODD 2.654, RUOD 1.696, UDD 2.125)
// -----------------------------------------------------------------------------
export const techniqueInfo = {
  white_balance: {
    name: "White Balance (Gray World)",
    description:
      "Assumes the average colour of a scene should be grey. It boosts the " +
      "weak colour channel (usually red underwater) and reduces the strong " +
      "one (green or blue), so the colour tint is removed.",
    whySelected: {
      uodd: "Basic colour correction to compare against: UODD has a green cast in 9 of 10 images.",
      ruod: "Basic colour correction to compare against: RUOD has blue (5/10) and green (3/10) casts.",
      udd: "Basic colour correction to compare against: UDD has a green cast in all 10 images.",
    },
    result: {
      uodd: "Removes the green tint (UIQM 2.654 → 2.735), but images look flat and greyish, and bright objects can turn pink.",
      ruod: "Removes the tint (UIQM 1.696 → 1.863) but does not fix haze or low contrast on its own.",
      udd: "Removes the green tint (UIQM 2.125 → 2.195); images stay blurry and low in contrast.",
    },
  },
  histogram_equalization: {
    name: "Histogram Equalization",
    description:
      "Spreads the brightness values over the whole 0–255 range using one " +
      "mapping for the whole image (on the Y brightness channel, so colours " +
      "do not shift). Contrast increases strongly.",
    whySelected: {
      uodd: "Classic global contrast method, tested because all 10 UODD images have low contrast.",
      ruod: "Classic global contrast method, tested for the low-contrast RUOD images (8/10).",
      udd: "Classic global contrast method, tested for the low-contrast UDD images (7/10).",
    },
    result: {
      uodd: "Much stronger contrast (UIQM 2.871) but the green cast stays, and flat water shows banding.",
      ruod: "UIQM 1.696 → 2.105, but images become too bright (mean brightness 166) with blocky bands in the water.",
      udd: "UIQM 2.125 → 2.420, but over-brightens and keeps the green cast.",
    },
  },
  clahe: {
    name: "CLAHE",
    description:
      "Contrast Limited Adaptive Histogram Equalization: equalizes small " +
      "tiles (8×8 grid) separately on the lightness channel, with a clip " +
      "limit (2.0) so noise in flat areas is not over-amplified.",
    whySelected: {
      uodd: "Local contrast method for the low contrast found in all 10 UODD images.",
      ruod: "Local contrast method for the low-contrast RUOD images (8/10).",
      udd: "Local contrast method for the low-contrast UDD images (7/10).",
    },
    result: {
      uodd: "Clear local contrast gain (UIQM 2.937) but the green cast remains.",
      ruod: "Good contrast gain (UIQM 2.302) without the banding of global equalization; colour cast remains.",
      udd: "UIQM 2.125 → 2.608; details are clearer but the image is still green.",
    },
  },
  gamma: {
    name: "Gamma Correction (automatic)",
    description:
      "Applies a power curve that moves the mean brightness to the middle. " +
      "Dark tones change a lot, bright tones only a little, so dark details " +
      "become visible without turning bright areas white.",
    whySelected: {
      uodd: "Tested for the dark UODD images (2/10 had poor brightness).",
      ruod: "Tested for the dark RUOD images (2/10 had poor brightness).",
      udd: "Tested for the dark UDD image (1/10 had poor brightness).",
    },
    result: {
      uodd: "Only changes brightness; UIQM slightly lower (2.620) because it cannot fix colour or contrast.",
      ruod: "Small gain (UIQM 1.861). Gamma alone cannot remove haze: RUOD images stay foggy.",
      udd: "Very small gain (UIQM 2.149); the green cast and blur remain.",
    },
  },
  dehaze_udcp: {
    name: "Dehaze (Underwater Dark Channel Prior)",
    description:
      "Estimates how much haze covers each pixel using only the green and " +
      "blue channels (red is absorbed underwater), refines the estimate with " +
      "a guided filter, and removes the haze. Red is limited to 1.5× so it " +
      "does not explode.",
    whySelected: {
      uodd: "Tested for the hazy UODD images (5/10 had haze).",
      ruod: "Tested for the hazy RUOD images (5/10 had haze).",
      udd: "Tested for the hazy UDD images (3/10 had haze).",
    },
    result: {
      uodd: "Removes some haze (UIQM 2.824) but makes images darker and dark green.",
      ruod: "Lowest gain of all techniques on RUOD (UIQM 1.791); images get darker and over-coloured.",
      udd: "UIQM 2.377 but images become dark (mean brightness 85) and red-brown, so it is not used on its own.",
    },
  },
  fusion: {
    name: "Fusion (multi-scale)",
    description:
      "Makes two improved versions of the white-balanced image (input 1: the " +
      "white-balanced image, input 2: a sharpened version), computes where " +
      "each is best (contrast, saliency and saturation weight maps) and " +
      "blends them with Laplacian pyramids, then applies a light 1–99% " +
      "contrast stretch.",
    whySelected: {
      uodd: "Strong all-in-one method, compared as a candidate main technique for UODD.",
      ruod: "Strong all-in-one method, compared against the adaptive pipeline.",
      udd:
        "Main technique for UDD. UDD has a green cast (10/10), blur (10/10) " +
        "and low contrast (7/10) together. Fusion fixes all three at once: it " +
        "blends a white-balanced and a sharpened version using weight maps.",
    },
    result: {
      uodd: "Highest UIQM on UODD (3.121), but over-enhances some images (e.g. uodd_07 turns strongly red and cyan).",
      ruod: "UIQM 1.696 → 2.266; good, but below the adaptive pipeline.",
      udd: "UIQM 2.125 → 2.702, improved on all 10 images; the green cast is removed and details are sharper.",
    },
  },
  uodd_pipeline: {
    name: "UODD Pipeline",
    description:
      "White Balance → CLAHE (clip 2.0) → light Denoise (h = 3) → gentle " +
      "Sharpen (0.5). Each step fixes one problem, in an order where each " +
      "step helps the next (denoise before sharpening, so noise is not " +
      "sharpened).",
    whySelected: {
      uodd:
        "Main technique for UODD. UODD has a green cast (9/10), low contrast " +
        "(10/10) and blur. Chosen for the most natural colours: Fusion and " +
        "Adaptive scored higher UIQM but over-enhanced some images (e.g. uodd_07).",
      ruod: "Fixed pipeline designed for UODD, compared on RUOD.",
      udd: "Fixed pipeline designed for UODD, compared on UDD.",
    },
    result: {
      uodd: "UIQM 2.654 → 2.862 (9/10 images improved) with the most natural-looking colours of all techniques.",
      ruod: "UIQM 1.696 → 2.234; colours are natural but haze is not removed.",
      udd: "UIQM 2.125 → 2.439; gentle result, details stay soft.",
    },
  },
  adaptive: {
    name: "Adaptive Color Correction (Mehak)",
    description:
      "Measures each image first (haze, colour cast, brightness, contrast, " +
      "noise, sharpness) and only applies the steps that image needs: " +
      "dehaze, white balance, gamma, CLAHE, denoise, sharpen. Every decision " +
      "is recorded with its reason.",
    whySelected: {
      uodd: "Compared on UODD as a candidate main technique.",
      ruod:
        "Main technique for RUOD. RUOD has mixed conditions (blue cast 5/10, " +
        "green cast 3/10, haze, dark images), so one fixed technique cannot " +
        "fit all. The adaptive pipeline checks each image and applies only " +
        "the needed steps. Best UIQM on RUOD.",
      udd: "Compared on UDD against Fusion.",
    },
    result: {
      uodd: "UIQM 3.115, almost equal to Fusion, but some colours look over-corrected.",
      ruod:
        "Best UIQM on RUOD (1.696 → 2.508, all 10 improved). Clear-water images " +
        "remain difficult: ruod_04 (diver) is still over-processed and ruod_10 " +
        "keeps a yellow-purple tint.",
      udd: "UIQM 2.722, about the same as Fusion (2.702).",
    },
  },
};

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

// Find a dataset by id ("uodd", "ruod", "udd").
export function getDataset(id) {
  return datasets.find((d) => d.id === id);
}

// Mean of every metric per technique over all images of a dataset.
// Returns { original: {uiqm, ...}, techniques: [{ slug, name, uiqm, ... }] }
export function getDatasetAverages(dataset) {
  const n = dataset.images.length;
  const keys = Object.keys(dataset.images[0].original.metrics);

  const mean = (values) => values.reduce((a, b) => a + b, 0) / n;
  const original = {};
  keys.forEach((k) => {
    original[k] = mean(dataset.images.map((img) => img.original.metrics[k]));
  });

  const perTechnique = techniques.map(({ slug, name }) => {
    const row = { slug, name };
    keys.forEach((k) => {
      row[k] = mean(
        dataset.images.map(
          (img) => img.techniques.find((t) => t.slug === slug).metrics[k]
        )
      );
    });
    return row;
  });
  return { original, techniques: perTechnique };
}
