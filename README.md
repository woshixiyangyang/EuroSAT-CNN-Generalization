# EuroSAT CNN Generalization Study

**Effects of Data Augmentation and L2 Regularization on CNN Generalization**

An undergraduate computer-vision course project investigating how two standard training techniques affect overfitting and held-out classification performance. The experiment uses a small custom CNN on the **EuroSAT RGB** satellite-image dataset and emphasizes controlled comparisons and error analysis rather than state-of-the-art accuracy.

> **Scope:** Educational experimental study, not a peer-reviewed publication or a new deep-learning algorithm. The reported metrics are from **one recorded run** and should not be interpreted as statistically robust improvements.

## Research question

Can random horizontal/vertical flips and SGD L2 regularization improve a CNN's generalization on a limited, stratified subset of EuroSAT satellite images?

## Dataset and protocol

- **Dataset:** EuroSAT RGB: 27,000 labeled images, 10 land-cover classes, 64 × 64 pixels.
- **Study subset:** 7,000 images sampled with stratification, `random_state=42`.
- **Train / validation / test:** 4,900 / 1,050 / 1,050 images (70% / 15% / 15% of the subset), with no overlapping sample indices.
- **Preprocessing:** `ToTensor()` followed by `Normalize(mean=[0.5]*3, std=[0.5]*3)`.
- **Train-time augmentation:** independent horizontal and vertical flips, each with probability 0.5. **No augmentation** for validation or test.
- **Selection protocol:** save the epoch with the **lowest validation cross-entropy loss**. Evaluation uses the saved best checkpoint for each experiment, not necessarily the last training epoch. The held-out test set was not used for training or checkpoint selection.

**Dataset references:** [EuroSAT authors' dataset repository](https://github.com/phelber/EuroSAT) · [Torchvision EuroSAT RGB loader documentation](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EuroSAT.html). The original authors should be cited in academic reports using the citation provided by the dataset repository.

## Model and controlled experiments

The same CNN architecture was used across runs: three `Conv2d → ReLU → MaxPool2d` blocks (3→32→64→128 channels), followed by `Flatten → Linear(8192, 256) → ReLU → Linear(256, 10)`.

| Setting | Baseline | Augmentation | Augmentation + L2 |
|---|---:|---:|---:|
| Training images | 4,900 | 4,900 | 4,900 |
| Random flips | No | Yes | Yes |
| SGD weight decay | 0 | 0 | 0.0001 |
| Epochs | 20 | 20 | 20 |
| Batch size | 64 | 64 | 64 |
| Learning rate / momentum | 0.01 / 0.9 | 0.01 / 0.9 | 0.01 / 0.9 |
| Checkpoint selection | Lowest val loss | Lowest val loss | Lowest val loss |

All runs used the same indices and network structure; each run reinitialized model weights using seed 42. GPU and PyTorch operations may still introduce reproducibility differences. The `weight_decay` setting here refers to conventional SGD L2-style weight decay, not AdamW.

## Results from the recorded run

| Metric | Baseline | Augmentation | Augmentation + L2 |
|---|---:|---:|---:|
| Best epoch (minimum validation loss) | 15 | 18 | 18 |
| Minimum validation loss | 0.6273 | 0.5267 | **0.5138** |
| Unaugmented training accuracy | 89.24% | 83.12% | 84.31% |
| Validation accuracy | 78.29% | 81.62% | **82.29%** |
| Train − validation gap | 10.96 pp | 1.50 pp | 2.02 pp |
| **Held-out test accuracy** | **77.14%** | **79.62%** | **80.95%** |
| Test macro F1 | 0.7632 | 0.7879 | **0.8007** |

The full comparison in `results/final_model_comparison_displayed.csv` is **rounded to the precision printed in the original notebook**. The original (higher precision) CSV is created by the notebook when it is executed and was saved separately in the author's private project Drive.

**Observed held-out improvement:** from 77.14% to 80.95% test accuracy (**+3.81 percentage points**), with a smaller additional gain from adding L2 on top of augmentation (**+1.33 points**). These differences are descriptive results from one training seed, not estimates of causal certainty across runs.

![Validation curves](results/comparison_validation_curves.png)

## Class-level error analysis

Not every class benefited equally. Comparing the baseline with augmentation + L2:

- **River recall:** 60.20% → 79.59% (**+19.39 pp**).
- **Highway recall:** 57.14% → 48.98% (**−8.16 pp**).
- **Highway → River** mistakes increased from 13 to 19 images.
- The improved model corrected **23** River images previously misclassified by the baseline, while **18** Highway images previously classified correctly by the baseline became incorrect.

This suggests the combined approach improved overall generalization in this evaluation without uniformly improving every class. Some visually elongated river and highway regions may be confused in low-resolution imagery; determining the actual learned features would require additional interpretation methods beyond these qualitative examples.

![Selected before-and-after error examples](results/error_case_comparison.png)

Individual confusion matrices: [Baseline](results/baseline_confusion_matrix.png) · [Augmentation](results/augmentation_confusion_matrix.png) · [Augmentation + L2](results/augmentation_l2_confusion_matrix.png).

## Reproduce the analysis

**Option A — Google Colab (recommended):** Open `EuroSAT_CNN_Generalization.ipynb` in Colab and select a GPU runtime if available. Execute cells **top to bottom**. The notebook downloads EuroSAT using Torchvision, creates the same stratified split, runs all three 20-epoch training sessions, saves checkpoints and histories, evaluates the best checkpoints, and generates plots.

**Option B — local Python 3 environment:**

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
jupyter notebook                       # install jupyter if not already present
```

When running the public notebook, **the default output location is `./run_outputs/`**, not the user's personal Google Drive. You can change it by setting `EUROSAT_OUTPUT_DIR` in the environment before starting the notebook. The output folder is gitignored because downloaded images and model checkpoints can be large.

The original run reported Python 3.13.18, PyTorch 2.14.1+cpu, Torchvision 0.29.1+cpu, NumPy 2.4.6, Pandas 2.2.3, scikit-learn 1.6.1, and Matplotlib 3.10.0; see `environment_versions.json`. Those are **reported versions**, not a requirement to use the CPU build or a guarantee of exact numerical equivalence.

**Reproducibility status:** In the original environment, saved split files and all three checkpoints passed a reload/forward-pass smoke test. A clean-environment end-to-end re-training run has **not yet been independently verified**. Exact results can vary with the package versions, data ordering, hardware and nondeterministic operations.

## Repository contents

```text
EuroSAT-CNN-Generalization/
├── EuroSAT_CNN_Generalization.ipynb  # public, output-cleared, portable paths
├── README.md
├── requirements.txt
├── environment_versions.json        # versions recorded in original run
├── .gitignore
└── results/
    ├── comparison_validation_curves.png
    ├── baseline_curves.png
    ├── eurosat_samples.png
    ├── error_case_comparison.png
    ├── *_confusion_matrix.png
    ├── final_model_comparison_displayed.csv
    ├── per_class_recall_displayed.csv
    └── training_logs/               # original 20-epoch console logs
```

**Provenance:** Result images and log files were extracted from the original executed notebook provided by the project author. The two `*_displayed.csv` tables were transcribed from the notebook's printed, rounded values. No metrics or images in this repository were synthesized. The public notebook intentionally has no saved cell outputs or hard-coded private Drive path.

## Limitations and future work

1. Each condition was trained **once** with one seed; the small L2 gain may not be stable across reruns.
2. A random image-level split does not guarantee geographic independence; conclusions should not be generalized to new locations, acquisition times, or sensors.
3. Data augmentation here uses only flipping, not a broader transform search; L2 was tested at one strength.
4. Class-wise trade-offs remain: River improves substantially while Highway recall declines.
5. Re-running the notebook has not yet been tested in a clean second environment; archived weights are not included in this lightweight repository.

## Acknowledgments

Dataset: Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. See the dataset repository for publication citation and license details.
