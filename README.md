# Synthetic T1ce for glioma segmentation: a pre-specified, cross-fitted evaluation on BraTS 2020

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25070565.svg)](https://doi.org/10.5281/zenodo.25070565)

Code and results for the article

> Varghese, J. (2026). *Does synthetic contrast enhancement help glioma segmentation? A pre-specified, cross-fitted evaluation of transformer-GAN T1ce synthesis on BraTS 2020.* Manuscript submitted.

The study asks whether a contrast-enhanced T1 (T1ce) image synthesised from T1, T2 and FLAIR can stand in for the real one when segmenting gliomas. A transformer-GAN (AA-ViT-GAN: residual dense edge blocks, a transformer bottleneck, and edge and Fourier losses) generates T1ce on all 369 BraTS 2020 training subjects. Three U-Nets are compared under 5-fold subject-level cross-validation:

- **REAL**: trained and tested with real T1ce;
- **SYNTH**: trained and tested with synthetic T1ce. The generator is cross-fitted, so every synthetic image the U-Net sees was made by a generator that never trained on that subject;
- **NOCE**: no contrast channel at all.

The design, the endpoints and the decision rule (Wilcoxon signed-rank tests with Holm correction over 9 primary tests) were fixed in `DESIGN.md` before the run.

## Main result

| Region | REAL | SYNTH | NOCE | SYNTH − NOCE (Holm p) |
|---|---|---|---|---|
| Whole tumour | 0.887 | 0.883 | 0.884 | −0.000 (1) |
| Tumour core | 0.802 | 0.645 | 0.645 | +0.000 (1) |
| Enhancing tumour | 0.775 | 0.424 | 0.432 | −0.008 (0.80) |

Mean per-subject Dice. Synthetic T1ce gives no measurable benefit over having no contrast channel, while real T1ce is far better for tumour core and enhancing tumour (Holm p < 1e-40). Full statistics are in `RESULTS_SUMMARY.md` and `results/summary.json`.

## Contents

| Path | What it is |
|---|---|
| `aavit_rerun.ipynb` / `aavit_rerun.py` | The [Kaggle notebook](https://www.kaggle.com/code/jobinvarghese1/vision-transformer-vit-on-brats2020-dataset) that produced every result (NVIDIA Tesla T4, 4.24 h). The `.py` file holds the same code. |
| `DESIGN.md` | The pre-specified design, written before the run. |
| `HOW_TO_RUN.md` | How the notebook is set up on Kaggle, the outputs it writes, and the checks made before the run. |
| `RESULTS_SUMMARY.md` | Run checks, primary endpoints, paired tests and the ablation. |
| `results/` | Raw outputs: per-subject Dice for every condition (`dice_per_subject.csv`), per-slice fidelity (`fidelity_per_slice.csv`), Grad-CAM and generator saliency, the 6-arm ablation (`ablation.csv`), pre-specified statistics (`summary.json`), training histories, fold assignments, data and run information, example slices (`examples_fold*.npz`), the run log, and the fold-1 weights of both GANs and the three U-Nets (`weights_fold1.pt`, 56 MB). |
| `manuscript/make_assets.py` | Builds the article's figures and `assets/manuscript_data.json`, which holds every number quoted in the article. |
| `manuscript/make_3d_assets.py` | Adds the 3-D, forest, lesion-size and ablation figures (run after `make_assets.py`). |
| `manuscript/assets/` | All figures (PNG and PDF) and the JSON number files. |

## Reproducing

1. **Data.** Add the Kaggle dataset *BraTS2020 Dataset (Training + Validation)* (`awsaf49/brats20-dataset-training-validation`) as notebook input. The BraTS 2020 data are subject to the BraTS data usage terms.
2. **Run.** Import `aavit_rerun.ipynb` into Kaggle, choose a GPU and use *Save & Run All*. The run took 4.24 h on a T4. Seeds are fixed, but cuDNN autotuning was on, so a rerun will not match every number to the last digit.
3. **Figures and numbers.** From the repository root:
   ```
   pip install -r requirements.txt
   python manuscript/make_assets.py
   python manuscript/make_3d_assets.py
   ```

## Acknowledgements

Nirmal Gaud (Founder & CEO, Cognitia Research, Think(AI), Madhya Pradesh, India) helped with the Python coding of the Kaggle notebooks, including the exploratory AA-ViT notebook from which this pipeline was developed.

## Licence

MIT (see `LICENSE`). The BraTS data are not redistributed here.
