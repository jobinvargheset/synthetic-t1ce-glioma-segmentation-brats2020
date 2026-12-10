# Paper 6 rerun on real BraTS 2020: how to run it on Kaggle

The notebook is **`aavit_rerun.ipynb`**, made from `aavit_rerun.py` (same code). The design was fixed before any result and is in `DESIGN.md`.

## Steps (you do these; they use your Kaggle account)
1. Import the notebook.
   - On kaggle.com, choose **Create → New Notebook → File → Import Notebook** and pick `aavit_rerun.ipynb`.
   - Name it, for example, "AA-ViT rerun BraTS2020 Paper6".
2. Add the data.
   - Choose **Add Input** and add the dataset **"BraTS2020 Dataset (Training + Validation)"** (slug `brats20-dataset-training-validation`, by awsaf49).
   - It is the same dataset the original `nirmalgaud/brats-dataset-aa-vit` notebook used.
   - The notebook finds the `MICCAI_BraTS2020_TrainingData` folder by itself.
3. Settings:
   - Accelerator **GPU T4 x2** or P100. Only one GPU is used.
   - Internet is not needed.
4. Run it.
   - Choose **Save Version → Save & Run All (Commit)**.
   - I expect about 5 to 8 hours: 5 folds × (2 GANs + 3 U-Nets), plus 6 ablation GANs. This is an estimate only, as it has not been timed on a GPU.
   - The notebook stops starting new folds or ablation arms once it would pass 11 hours (Kaggle's limit is 12), and it writes results after every fold.
   - The log prints seconds per epoch early on, so the first 15 minutes show whether the estimate holds.
5. When it finishes, tell me.
   - I will download the output with the Kaggle CLI (after asking) into `rerun/results/`, then analyse it and rewrite the paper.

## Outputs (in /kaggle/working)

| File | What it holds |
|---|---|
| `dice_per_subject.csv` | WT/TC/ET Dice per subject and condition (REAL, SYNTH, NOCE, the two drop-in conditions, the ablation drop-in conditions), with the voxel count of each true region |
| `fidelity_per_slice.csv` | PSNR, SSIM, MAE, tumour SSIM and MAE, and ET MAE per slice (test slices and cross-fitted training slices) |
| `gradcam_per_slice.csv`, `generator_saliency.csv` | Explainability |
| `ablation.csv` | Six generator variants: parameter counts, fidelity, drop-in Dice |
| `summary.json` | Pre-specified statistics: Wilcoxon + Holm, t-test, d_z, bootstrap CI, correlations |
| `histories.json` | Losses per epoch for every model |
| `folds.json`, `data_info.json`, `run_info.json` | Splits, subjects used and skipped, crop loss, settings, GPU, SSIM check against skimage |
| `examples_fold*.npz` | 6 test slices per fold: inputs, real and synthetic T1ce, predictions per arm (for figures) |
| `weights_fold1.pt` | Both GANs and the three U-Nets of fold 1, about 60 MB. These were not saved in Paper 5, so they are saved this time. |

## What was checked here (6 Dec 2026, laptop CPU, smoke mode)
- **Test data:** 8 fake subjects, written as real NIfTI-1 files (240 × 240 × 40). One subject has no ET; one has the BraTS-355-style label file name (`W39_1998.09.19_Segm.nii`).
- **Test-only reader:** nibabel is not installed on this laptop, so a small stand-in reader was used. Kaggle has nibabel.
- **End-to-end run:** the script runs end to end and writes every output listed above.
- **Sanity check:** with 15 GAN epochs and 40 U-Net epochs on the fake data, the REAL network depends on T1ce. Fed zeros or synthetic contrast instead, its ET Dice drops to 0. This confirms the arms get the intended inputs.
  - ET with no T1ce at all stays high on this fake data only because the fake tumours are easy to read from the other channels. This says nothing about real MRI.
- **Parameter-matched ablation variants:** 1.421 M (full) vs 1.422 M (no RDEB) vs 1.459 M (no Transformer) vs 1.460 M (all off).
- **Not tested here:**
  - the GPU and mixed precision;
  - real BraTS files;
  - the time per epoch;
  - the SSIM check against skimage, which runs automatically on Kaggle and is logged in `run_info.json`.
