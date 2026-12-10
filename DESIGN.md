# Paper 6 rerun on real BraTS 2020: design (fixed 6 Dec 2026, before any result)

Everything below was decided before the run. Any later change will be listed as a deviation in the paper.

## Question
Does T1ce synthesised by AA-ViT-GAN from T1, T2 and FLAIR help a downstream segmentation network delineate glioma sub-regions?

Two comparisons answer it:
- Against real T1ce, which is the ceiling.
- Against simply having no contrast channel (NOCE), which is the honest baseline.

The phantom-based numbers in the July manuscript are not used anywhere.

## Data
- **Source:** BraTS 2020 training set, all subjects with T1, T2, FLAIR, T1ce and a label file, as on Kaggle (`brats20-dataset-training-validation`), 369 subjects.
  - Subject 355's label file has a non-standard name. It is found by matching "seg" in the file name.
- **Normalisation:** each volume and modality is clipped to its 0.5–99.5 brain-voxel percentiles and scaled to [0, 1]. Background stays 0.
- **Slices:** 24 axial slices per subject, evenly spaced across the tumour's z-range.
- **Crop and resize:** a centre crop of 192 × 192 is resized to 128 × 128. Images use area interpolation; labels use nearest neighbour.
  - The share of tumour voxels lost by the crop is logged.
- **Labels:** 0 background, 1 NCR/NET, 2 ED, 3 ET (from BraTS label 4).
- **Regions:** WT = {1, 2, 3}, TC = {1, 3}, ET = {3}.

## Splits
- **Outer loop:** 5-fold cross-validation by subject (seed 2026). Every subject is tested exactly once.
- **Cross-fitting:** inside each outer fold, the training subjects are split at random into halves A and B.
  - G_A is trained on A and synthesises B's training slices; G_B is trained on B and synthesises A's.
  - So the SYNTH segmentation network is trained on out-of-sample synthetic contrast, as it will meet at test time.
  - Test subjects are split in half: one half is synthesised by G_A and the other by G_B.
  - This removes the train/test mismatch that comes from feeding a GAN's outputs on its own training data to the next model.

## Models
- **Generator: AA-ViT-GAN, as described in the July manuscript.**
  - 7×7 stem, base width 32.
  - 3 × (RDEB + strided 4×4 down-convolution).
  - Transformer bottleneck: 2 layers, 4 heads, learned positional embeddings, pre-norm, residual. The residual is an implementation choice; the manuscript does not say.
  - 3 transposed-convolution up-blocks, then a 7×7 convolution and a sigmoid.
- **Discriminator:** conditional PatchGAN (4 stride-2 blocks, base 32), least-squares loss.
- **Loss weights:** λ_L1 100, λ_adv 1, λ_edge 10 (Sobel), λ_FFT 5 (high-frequency magnitude above 0.2 of the Nyquist radius).
  - The source notebook's extra "error-map" term (λ 10) is the same as L1, so it is dropped.
- **Training:** Adam (0.5, 0.999), learning rate 2e-4, batch 16, 25 epochs, random horizontal flips, mixed precision.
- **Segmentation:** 2-D U-Net (4 levels, base 32, BatchNorm).
  - Input: T1, T2, FLAIR + C, where C is REAL T1ce, SYNTH T1ce or zeros (NOCE).
  - Loss: 0.3 × weighted cross-entropy (weights 0.2/1/1/3) + 0.7 × soft Dice over classes 1–3.
  - Training: Adam, learning rate 1e-3 with cosine decay, batch 32, 30 epochs, flips.
  - Fixed epochs and no model selection on test data.

## Endpoints
- **Primary:** per-subject Dice for TC and ET.
  - Voxels are pooled over that subject's 24 test slices.
  - Only subjects whose sampled slices contain that region are included.
  - Compared SYNTH vs NOCE, REAL vs SYNTH and REAL vs NOCE.
- **Also reported:** WT Dice, and all subjects under the BraTS empty-region convention (Dice 1 if both prediction and truth are empty).
- **Tests:** two-sided Wilcoxon signed-rank (paired by subject), Holm-corrected across the 9 primary tests (3 regions × 3 pairs).
  - Also reported: paired t-test, Cohen's d_z, and a bootstrap 95 % CI of the mean difference (10,000 resamples).
- **Drop-in substitution (secondary):** the REAL-trained network tested with SYNTH or zero contrast, which is the deployment scenario.
- **Fidelity:** PSNR, SSIM (7×7 uniform window, skimage default) and MAE per test slice.
  - SSIM and MAE are also computed inside the tumour (WT) and MAE inside ET, then averaged per subject.
  - Spearman correlation between per-subject tumour SSIM and the SYNTH − NOCE ET gain.
- **Explainability:**
  - **Grad-CAM:** on the U-Net bottleneck, for the ET logit. Reported as the share of CAM mass inside true ET and inside WT, on up to 200 test slices per fold with ET ≥ 20 pixels, per arm.
  - **Generator saliency:** mean |∂(synthetic intensity summed over true ET)/∂input| per channel.
- **Ablation (fold 1 only):**
  - Six arms: full, no RDEB (parameter-matched residual block), no Transformer (parameter-matched convolutional bottleneck), no edge loss, no FFT loss, and all four off.
  - Each is trained on the fold's full training set.
  - Each reports PSNR/SSIM/MAE and drop-in Dice with the fold's REAL network.
  - Parameter counts are recorded.

## Run safety
- A time budget of 11 h (the Kaggle limit is 12 h). Folds and ablation arms that would not fit are skipped and logged.
- Results are written after every fold.
- `cudnn.benchmark` is on, so GPU runs are not bit-for-bit reproducible. As Paper 5 showed, report this rather than hide it.

## What would change the paper's story
- **The July claim holds** if SYNTH is not better than NOCE for TC and ET while REAL is clearly better.
- **The claim does not hold** if SYNTH beats NOCE significantly. The paper then reports a real benefit and how large it is.
- Either way, the paper is rewritten from these numbers.
