# Underwater Image Enhancement & Web-Based Visualization

**Course:** SED327 – Digital Image Processing
**University:** UIT University
**Student:** Mehak Gul
**Roll No.:** 23FA-033-ST

## Description

Underwater images often suffer from color casts (blue/green tint), low contrast, haze, and poor visibility caused by light absorption and scattering in water. This project applies digital image processing techniques in Python and OpenCV to enhance underwater images, and presents the original and enhanced results side by side in a React-based web application.

## Project Structure

```
underwater-project/
├── datasets/
│   ├── UODD/            # 10 samples: uodd_01.jpg … uodd_10.jpg
│   ├── RUOD/            # 10 samples: ruod_01.jpg … ruod_10.jpg
│   └── UDD/             # 10 samples: udd_01.jpg … udd_10.jpg
├── enhancement/         # Python + OpenCV enhancement code
│   └── figures/         # Output figures and comparisons
├── web/                 # React web app for visualization
├── .gitignore
└── README.md
```

## Datasets

Each folder under `datasets/` contains 10 sample images from the full dataset, renamed to `<dataset>_01.jpg` … `<dataset>_10.jpg`.

| Dataset | Full name | Images | Details |
|---------|-----------|--------|---------|
| **UODD** | Underwater Object Detection Dataset | 3,194 | From the paper *"Underwater Species Detection using Channel Sharpening Attention"*; COCO-format annotations |
| **RUOD** | Real-world Underwater Object Detection dataset | 14,000 | Real-world underwater scenes for general underwater object detection |
| **UDD** | Underwater open-sea farm object Detection Dataset | 2,227 | 3 classes (sea cucumber, sea urchin, scallop); collected in a real open-sea farm for underwater robot picking |

### Filename Mapping

The sample images were renamed from their original dataset filenames. The same mapping is in [`datasets/filename_mapping.csv`](datasets/filename_mapping.csv).

| Dataset | New filename | Original filename |
|---------|--------------|-------------------|
| UODD | `uodd_01.jpg` | `001130.jpg` |
| UODD | `uodd_02.jpg` | `001995.jpg` |
| UODD | `uodd_03.jpg` | `002118.jpg` |
| UODD | `uodd_04.jpg` | `002213.jpg` |
| UODD | `uodd_05.jpg` | `002221.jpg` |
| UODD | `uodd_06.jpg` | `003501.jpg` |
| UODD | `uodd_07.jpg` | `003545.jpg` |
| UODD | `uodd_08.jpg` | `003704.jpg` |
| UODD | `uodd_09.jpg` | `004089.jpg` |
| UODD | `uodd_10.jpg` | `004755.jpg` |
| RUOD | `ruod_01.jpg` | `000084.jpg` |
| RUOD | `ruod_02.jpg` | `003292.jpg` |
| RUOD | `ruod_03.jpg` | `003756.jpg` |
| RUOD | `ruod_04.jpg` | `004607.jpg` |
| RUOD | `ruod_05.jpg` | `004937.jpg` |
| RUOD | `ruod_06.jpg` | `005615.jpg` |
| RUOD | `ruod_07.jpg` | `006029.jpg` |
| RUOD | `ruod_08.jpg` | `010804.jpg` |
| RUOD | `ruod_09.jpg` | `010820.jpg` |
| RUOD | `ruod_10.jpg` | `011686.jpg` |
| UDD | `udd_01.jpg` | `0040.jpg` |
| UDD | `udd_02.jpg` | `0337.jpg` |
| UDD | `udd_03.jpg` | `0640.jpg` |
| UDD | `udd_04.jpg` | `16900.jpg` |
| UDD | `udd_05.jpg` | `18012.jpg` |
| UDD | `udd_06.jpg` | `18511.jpg` |
| UDD | `udd_07.jpg` | `18878.jpg` |
| UDD | `udd_08.jpg` | `2079.jpg` |
| UDD | `udd_09.jpg` | `2127.jpg` |
| UDD | `udd_10.jpg` | `2133.jpg` |
