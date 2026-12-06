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
