# Traffic Sign Detection — Independent Computer Vision Demo

A small CPU-runnable, AI-assisted portfolio experiment demonstrating candidate detection, crop classification and robustness evaluation with entirely generated graphics. It is a separate educational exercise, not a reproduction of the original UTS group assignment, its trained detectors, or its benchmark results.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square) ![OpenCV](https://img.shields.io/badge/OpenCV-Vision-0E7490?style=flat-square) ![Data](https://img.shields.io/badge/Data-Synthetic-475569?style=flat-square)

## At a glance

![Clean versus artificially shifted image evaluation](docs/robustness-comparison.svg)

The chart summarises the committed [metrics](results/metrics.json), not a fresh run. Clean synthetic graphics are deliberately easy; degraded graphics expose the limitations of the colour-and-shape approach.

## Pipeline

```mermaid
flowchart TD
    A["Generated training images"] --> B["HOG crop features"]
    B --> C["Linear SVM"]
    D["Independent clean or shifted images"] --> E["HSV + morphology"]
    E --> F["Candidate boxes"]
    F --> G["Crop classification"]
    C --> G
    G --> H["IoU matching and evaluation"]
```


1. Generate fictional signs on random backgrounds in three categories: prohibitory, mandatory and danger.
2. Detect candidate regions with HSV colour masks, morphological closing and contour geometry.
3. Extract histogram of oriented gradients (HOG) features from training crops and fit a linear support vector classifier.
4. Evaluate complete detection and classification on two independent sets, using intersection-over-union (IoU) >= 0.5 for matching.
5. Compare clean images against an artificial shift with smaller signs, colour distractors, blur, noise and lower brightness.

Each evaluation image contains one target. At most one predicted box is matched to that target; unmatched predictions are false positives. Classification accuracy is conditional on a successful match. The demo does not calculate average precision or measure real-world road performance.

## Reproduced results

360 training images; 120 independently generated images in each test condition. Seeds are fixed.

| Metric | Clean | Artificial shift |
|---|---:|---:|
| Precision | 100.00% | 40.89% |
| Recall | 100.00% | 99.17% |
| F1 | 100.00% | 57.91% |
| Conditional category accuracy | 100.00% | 31.93% |

The clean task is deliberately simple. The shifted results expose substantial false positives and category confusion. These numbers cannot be compared to real traffic-sign benchmarks.

## Repository guide

| File | Purpose |
| --- | --- |
| `demo.py` | Synthetic generation, training and inference |
| `results/metrics.json` | Recorded clean and shifted metrics |
| `docs/robustness-comparison.svg` | Visual summary of recorded metrics |
| `tests/test_demo.py` | IoU and candidate detection tests |
| `requirements.txt` | Dependency versions |

## Run locally

Use Python 3.11 or a compatible newer version. No GPU, network downloads or private credentials are required after installing dependencies.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

The script fits a new classifier and regenerates metrics and sample galleries in `results/`. Green outlines indicate targets; orange outlines indicate candidate detections and predicted categories. Galleries are generated locally rather than committed.

The package intentionally excludes the original group assignment, benchmark images, shared model weights, personal information and credentials.

## Limitations

Synthetic geometry and colour are not representative of real roads. This experiment is not suitable for driving, road safety or autonomous vehicle deployment. A real system would require appropriately licensed data, independent test labels, robust evaluation across conditions and extensive safety validation.
