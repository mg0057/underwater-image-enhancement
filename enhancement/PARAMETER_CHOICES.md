# Final Parameter Choices

Underwater Image Enhancement & Web-Based Visualization — SED327 Digital Image Processing
Mehak Gul (23FA-033-ST)

The final parameters of the three enhancement pipelines were chosen in Step 3.4 from two sources:

1. **Numbers:** the mean UIQM over all 10 images of each dataset (`experiments.py`, results in `experiments.csv` and `experiments_summary.csv`). One parameter was changed at a time; all others stayed at their defaults.
2. **Eyes:** the image grids in `figures/experiments/*_grid.png`, which show one image per dataset at every tested value.

When the two disagreed, the visual check decided. UIQM and UCIQE reward contrast, edges and colour, so they can prefer an over-enhanced image (see *Metric caveats*).

Values within 0.005 UIQM of the best (about 0.2%) are treated as **tied**. ⚠ marks a best value that is the most extreme value tested, i.e. possible over-enhancement.

## Final defaults

| Pipeline | Dataset | Steps and final parameters |
|---|---|---|
| UODD pipeline | UODD | White balance (max gain 3.0) → CLAHE (clip 2.0, 8×8) → Denoise (h = 3) → Sharpen (0.5). No gamma step. |
| Adaptive Color Correction (Mehak) | RUOD | Each step only runs if the image needs it: UDCP dehaze (omega 0.85, t_min 0.2) → White balance (max gain 3.0) → Gamma (auto, clamped 0.6–1.5) → CLAHE (clip 2.0, 1.5 after dehaze, 8×8) → Denoise (h = 3) → Sharpen (1.5) |
| Fusion | UDD | White balance (max gain 3.0) → inputs: gamma 1.0 (= the white-balanced image) and sharpen 1.5 → multi-scale fusion → 1–99% contrast stretch |
| Standalone `dehaze_udcp` | — | omega 0.9, t_min 0.2, red max gain 1.5 |

## Parameter table

| Parameter | Pipeline | Values tested | Best by UIQM (mean) | Final choice | Reason | Visual check |
|---|---|---|---|---|---|---|
| CLAHE clip limit | UODD pipeline | 1.0, 1.5, 2.0, 3.0, 4.0 | 4.0 (2.827) ⚠ | **2.0** (unchanged) | UIQM keeps rising with stronger CLAHE, so its maximum is over-enhancement, not quality. | Clip 3–4 makes sand grainy. |
| CLAHE clip limit | Adaptive (RUOD) | 1.0, 1.5, 2.0, 3.0, 4.0 | 4.0 / 2.0 tied (2.474 / 2.472) | **2.0** (unchanged) | Tied best with 4.0. | Clip 3–4 makes sand grainy. |
| CLAHE tile size | UODD pipeline, Adaptive (RUOD) | 4×4, 8×8, 16×16 | UODD: 8 / 4 tied (2.686); RUOD: 8 / 16 tied (2.472) | **8×8** (unchanged) | Tied best in both pipelines that use CLAHE. | — |
| Gamma | UODD pipeline | 0.6, 0.8, 1.0, 1.2, 1.5 (on WB image) | 1.0 (2.731) | **No gamma step** | The best value is 1.0, which means no change. Task 1 found only 2/10 UODD images too dark. | — |
| Gamma | Adaptive (RUOD) | 0.6, 0.8, 1.0, 1.2, 1.5 (on WB image) | 0.6 (1.938) ⚠ | **Automatic, clamped 0.6–1.5** (unchanged) | Gamma is computed per image from its brightness and only used when the image is dark. A fixed brightening gamma for all images is not wanted. | Gamma alone cannot remove haze (RUOD stays foggy). |
| Gamma | Fusion (UDD) | Step 3.4: 0.6, 0.8, 1.0, 1.2, 1.5. Follow-up check: 0.8, 1.0, 1.2, 1.3, 1.5 (final settings) | Step 3.4: 0.6 / 1.0 tied (2.645 / 2.644). Check: 1.0 (2.685) | **1.0** (was 1.3) | The old default 1.3 was not in the Step 3.4 list, so it was checked separately (`fusion_gamma_check.py`). UIQM at 1.0 was 0.044 higher than at 1.3 (2.685 vs 2.641). The rule was to keep 1.3 only if it was within 0.01 UIQM *and* looked better by eye, so it was changed to 1.0. UCIQE differed very little (0.400 vs 0.404). | Almost no visible difference between the gamma values; 1.3 only makes shadows a little darker (rock in `udd_04`). See `figures/experiments/fusion_gamma_check_grid.png`. |
| Sharpen amount | UODD pipeline | 0.5, 1.0, 1.5, 2.0 | 0.5 / 2.0 tied (2.722 / 2.721) | **0.5** (was 1.0) | Tied best. UODD images are small (mostly 400×300) JPEGs, and stronger sharpening amplifies their JPEG noise. | Sharpen 2.0 shows JPEG blocks in water. |
| Sharpen amount | Adaptive (RUOD) | 0.5, 1.0, 1.5, 2.0 | 2.0 (2.543) ⚠ | **1.5** (was 1.0) | Clear gain over 1.0 (2.516 vs 2.472) without going to the most extreme value. | Sharpen 2.0 shows JPEG blocks in water. |
| Sharpen amount | Fusion (UDD) | 0.5, 1.0, 1.5, 2.0 | 2.0 (2.679) ⚠ | **1.5** (was 1.0) | Gain over 1.0 (2.641 vs 2.603); tied best UCIQE (0.4037). | Sharpen 2.0 shows JPEG blocks in water. |
| Denoise strength h | UODD pipeline | 3, 5, 7, 10 | 3 (2.792) | **3** (was 5) | Best UIQM; stronger denoising removes real texture. | h = 10 makes urchin spines look plastic. |
| Denoise strength h | Adaptive (RUOD) | 3, 5, 7, 10 | 3 (2.494) | **3** (was 5) | Best UIQM. Denoising only runs on 1/10 RUOD images (most are not noisy). | h = 10 makes urchin spines look plastic. |
| WB max gain | All three pipelines | 2.0, 2.5, 3.0, 4.0, no limit | UODD: no meaningful effect (all 2.682–2.686); RUOD: no limit (2.512) ⚠; UDD: no limit / 4 / 3 tied (2.605) | **3.0** (unchanged) | No meaningful or visible difference, so the cap is kept as a safety limit for images with almost no red, where a large gain would amplify red noise. | WB max gain has no visible effect. |
| Dehaze omega | Adaptive (RUOD) | 0.7, 0.8, 0.85, 0.9, 0.95 | 0.9 (2.478) | **0.85** (unchanged) | Almost equal to the best (2.472, 0.24% lower). It keeps a little more natural haze in far water. | Omega 0.95 makes RUOD too dark and blue. |
| Dehaze omega | Standalone `dehaze_udcp` | 0.7, 0.8, 0.85, 0.9, 0.95 (on WB image) | UODD: 0.85 / 0.9 / 0.8 tied (2.837); UDD: 0.9 / 0.85 / 0.95 tied (2.347) | **0.9** (was 0.95) | Tied best on both datasets, and best on UDD. | Omega 0.95 makes RUOD too dark and blue. Dehaze makes UODD/UDD dark green/red-brown, so it is not used in their pipelines. |
| UDCP t_min | Adaptive (RUOD), standalone | 0.1, 0.2, 0.3 | UODD: 0.1 / 0.2 tied; RUOD: 0.1 / 0.2 tied; UDD: 0.3 / 0.2 tied | **0.2** (unchanged) | The only value tied for best on all three datasets. | t_min 0.1 adds colour noise in dark UDD water. |

## Metric caveats

- **UCIQE rewards the colour cast.** The original UODD images score UCIQE 0.342, but the white-balanced and enhanced versions score about 0.28. UCIQE measures chroma and saturation, and a strong green or blue tint counts as "colour". UIQM was therefore used as the main metric.
- **UIQM rewards over-enhancement.** The highest CLAHE clip and the strongest sharpening always scored best, even though they make sand grainy and show JPEG blocks.
- **Denoising always lowers UIQM.** Removing noise also removes small edges, which UIQM counts as detail. The weakest strength (h = 3) was chosen, and denoising is kept because it runs before sharpening.

## Limitations

- **RUOD water blockiness comes from JPEG compression in the original images**, not from the enhancement. JPEG stores each 8×8 pixel block separately. In smooth areas such as open water, each block becomes almost flat, with small steps at the block borders. Any step that increases contrast (dehazing, CLAHE, sharpening) makes these steps visible. The pipelines reduce this (bilateral filter before CLAHE for small images, lower CLAHE clip after dehazing, sharpen 1.5 instead of 2.0), but cannot remove it: the detail lost in compression cannot be recovered.
- **False haze detection in clear water.** UDCP reads large areas of bright blue/green open water as haze. The adaptive pipeline therefore only dehazes when haze_udcp > 60 **and** contrast < 45 (real haze lowers contrast). This skips `ruod_06` and `ruod_10`. It lowers their UIQM (1.495 → 1.186 and 2.350 → 2.090, still above the originals), because UIQM rewards the extra processing. Remaining cases: `ruod_04` (diver in clear water) has contrast 44.5, just under the limit, so it is still dehazed and over-processed. `ruod_10` keeps a yellow-purple tint from white balance and gamma on blue water, even without dehazing.
- Only 10 sample images per dataset were tested, so the best values may differ on the full datasets.
- Each parameter was tested on its own, with the other parameters at their **old** defaults. The final pipelines, with all final values together, are now scored on all 30 images in `results_summary.csv` (from `run_all.py`). Mean UIQM, original → main technique: UODD 2.654 → 2.862 (UODD pipeline), RUOD 1.696 → 2.508 (Adaptive; was 2.565 before dehaze was limited to low-contrast images, see below), UDD 2.125 → 2.702 (Fusion). On UODD, the UODD pipeline is not the highest-scoring technique: Fusion (3.121) and Adaptive (3.115) score higher.
- No ground-truth (clean) images exist, so only no-reference metrics (UIQM, UCIQE, entropy, average gradient, colourfulness) could be used.
