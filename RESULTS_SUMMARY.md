# Paper 6 rerun on real BraTS 2020: results summary

- **Run:** Kaggle notebook `jobinvarghese1/vision-transformer-vit-on-brats2020-dataset`, Tesla T4, torch 2.11, started 2026-12-06 15:38 UTC, 4.24 h. All 5 folds and all 6 ablation arms ran; nothing was skipped by the time guard.
- **Output:** `rerun/results/` (downloaded 7 Dec 2026), including the run log.
- **Design:** `DESIGN.md`, fixed before the run. No deviations from it.

## Run checks
- 369 subjects loaded, none skipped, 8,855 slices.
- The crop lost almost no tumour: mean 0.0000, max 0.0003 of a subject's tumour voxels.
- SSIM implementation matches skimage (0.946594 vs 0.946594).
- Folds: 295/295/295/295/296 training subjects; each fold took 35.7–36.3 min.
- GAN and U-Net losses fell smoothly in every fold. No instability.
- Parameters: generator 1,445,729; U-Net 3,699,300.
- `cudnn.benchmark` was on, so a rerun will not reproduce the numbers bit for bit.

## Primary endpoints (per-subject Dice, region present; 5-fold CV, every subject tested once)

| Region | n | REAL | SYNTH | NOCE |
|---|---|---|---|---|
| WT | 369 | 0.887 ± 0.086 | 0.883 ± 0.078 | 0.884 ± 0.079 |
| TC | 369 | 0.802 ± 0.217 | 0.645 ± 0.223 | 0.645 ± 0.223 |
| ET | 342 | 0.775 ± 0.192 | 0.424 ± 0.230 | 0.432 ± 0.229 |

Mean ± SD. 27 subjects have no ET in their sampled slices.

| Comparison | Region | Mean diff [bootstrap 95 % CI] | Wilcoxon p | Holm p | d_z |
|---|---|---|---|---|---|
| SYNTH − NOCE | WT | −0.000 [−0.003, +0.002] | 0.52 | 1 | −0.02 |
| SYNTH − NOCE | TC | +0.000 [−0.009, +0.010] | 0.87 | 1 | 0.00 |
| SYNTH − NOCE | ET | −0.008 [−0.020, +0.003] | 0.27 | 0.80 | −0.07 |
| REAL − SYNTH | WT | +0.004 [−0.001, +0.009] | 1.6e-8 | 7.9e-8 | 0.08 |
| REAL − SYNTH | TC | +0.157 [+0.138, +0.176] | 1.2e-42 | 6.9e-42 | 0.85 |
| REAL − SYNTH | ET | +0.351 [+0.331, +0.371] | 5.9e-57 | 5.4e-56 | 1.85 |
| REAL − NOCE | WT | +0.003 [−0.001, +0.008] | 1.1e-7 | 4.5e-7 | 0.08 |
| REAL − NOCE | TC | +0.157 [+0.138, +0.176] | 7.6e-43 | 5.3e-42 | 0.82 |
| REAL − NOCE | ET | +0.343 [+0.322, +0.363] | 8.1e-57 | 6.4e-56 | 1.78 |

**Verdict against the pre-specified rule: the July claim holds.**
- Synthetic T1ce gives no measurable benefit over having no contrast channel, for any region. The CIs rule out a gain larger than about 0.01 Dice for TC and 0.003 for ET.
- Real T1ce is far better for TC (+0.16) and ET (+0.35).
- **WT note:** the REAL vs SYNTH/NOCE WT difference is "significant" by Wilcoxon but tiny (0.004, d_z 0.08), and the t-test and bootstrap CI include zero. Report it as negligible: Wilcoxon picks up a consistent but very small shift in the median.
- **All-subjects convention** (BraTS empty = 1): the same picture. ET is SYNTH 0.401 vs NOCE 0.409 (p 0.27); REAL is 0.732.

## Drop-in substitution (REAL-trained U-Net, contrast channel swapped at test time)

| Input to REAL U-Net | WT | TC | ET |
|---|---|---|---|
| Real T1ce (reference) | 0.887 | 0.802 | 0.775 |
| Synthetic T1ce | 0.876 | 0.510 | 0.280 |
| Zeros | 0.720 | 0.176 | 0.000 |

- Synthetic T1ce is much better than zeros for a network that expects a contrast channel (ET +0.28, p 1.5e-53). Its ET Dice of 0.28 is still well below a network trained without contrast (NOCE, 0.43).
- So the synthetic image works as a stand-in for the input format, not as a source of new information.
- Retraining on synthetic input (SYNTH arm) beats drop-in by +0.14 ET (p 1.4e-32), but only back up to the NOCE level.

## Image fidelity (test slices, n = 8,855)

| Metric | Mean ± SD |
|---|---|
| PSNR (dB) | 22.84 ± 3.15 |
| SSIM, whole slice | 0.826 ± 0.056 |
| MAE, whole slice | 0.037 ± 0.021 |
| SSIM inside WT | 0.454 ± 0.196 |
| MAE inside WT | 0.129 ± 0.072 |
| MAE inside ET (n = 4,952 slices) | 0.247 ± 0.103 |

- Whole-slice scores look good; the tumour, and above all the enhancing rim, is where the synthesis fails. ET MAE is about 7 times the whole-slice MAE.
- **Fidelity does not predict benefit:** Spearman ρ between per-subject SSIM and the SYNTH − NOCE ET gain is 0.09 (p 0.09), and 0.05 for tumour SSIM (p 0.35). Higher PSNR goes with higher SYNTH ET Dice (ρ 0.22, p 5e-5), but not with any gain over NOCE (ρ 0.08, p 0.13).

## Explainability
- **Grad-CAM** (U-Net bottleneck, ET logit; 1,000 slices per arm with ET ≥ 20 px):
  - Share of CAM mass inside ET: REAL 0.053, SYNTH 0.065, NOCE 0.055.
  - Share inside WT: 0.161 / 0.185 / 0.168.
  - ET covers 1.5 % of the slice, so all arms concentrate attention on ET about 3.5–4.5 times above chance. The arms barely differ.
  - Limitation: bottleneck Grad-CAM is coarse (8 × 8 at 128 px), so this is weak evidence either way.
- **Generator saliency** (|∂ synthetic ET intensity / ∂ input|, normalised share): T1 0.39, T2 0.34, FLAIR 0.26. The generator draws its ET intensity mostly from T1, which carries no enhancement information.

## Ablation (fold 1, each generator trained on all 295 training subjects; drop-in Dice with the fold-1 REAL U-Net)

| Arm | Params | PSNR | SSIM | SSIM (WT) | MAE (ET) | Drop-in TC | Drop-in ET |
|---|---|---|---|---|---|---|---|
| Full AA-ViT-GAN | 1.446 M | 23.27 | 0.841 | 0.480 | 0.245 | 0.534 | 0.289 |
| No RDEB | 1.447 M | 23.10 | 0.833 | 0.462 | 0.262 | 0.514 | 0.277 |
| No Transformer | 1.459 M | 23.06 | 0.834 | 0.473 | 0.258 | 0.535 | 0.288 |
| No edge loss | 1.446 M | 22.87 | 0.827 | 0.453 | 0.234 | 0.549 | 0.314 |
| No FFT loss | 1.446 M | 23.32 | 0.839 | 0.485 | 0.244 | 0.549 | 0.303 |
| All four off | 1.460 M | 22.74 | 0.820 | 0.437 | 0.258 | 0.491 | 0.234 |

- For image fidelity the full model is better than the all-off baseline (+0.53 dB PSNR, +0.021 SSIM), and removing RDEB, the Transformer or the edge loss each costs a little. Removing the FFT loss changes nothing.
- For downstream use the ranking does not follow fidelity: removing the edge loss or the FFT loss gives slightly *higher* drop-in ET than the full model.
- All arms stay far below REAL (ET 0.775) and below NOCE.
- **Limitation:** one fold, one seed, no test. Differences of 0.01–0.03 Dice here are within what reseeding could change. Report it as descriptive only.

## What this means for the paper
1. The paper's main conclusion survives on real data and is now evidence, not an artefact of the phantom: synthetic T1ce from T1/T2/FLAIR does not help segment TC or ET beyond having no contrast at all, while real contrast adds +0.16 TC and +0.35 ET Dice.
2. The paper becomes a well-powered negative result (369 subjects, cross-fitted, pre-specified, Holm-corrected) with an explanation: good whole-image fidelity, poor fidelity at the enhancing rim, and no link between fidelity and benefit.
3. All phantom numbers (REAL ET 1.000, SYNTH 0.481, NOCE 0.468, and the July ablation) must be replaced. The built-in-result caveat in Section 3.2 goes away.
4. The ablation claim must change from "each component matters" to "components improve image fidelity a little but not downstream segmentation".
5. Limitations to state: 2-D slices at 128 px; one generator family; fixed epochs; single-seed ablation; coarse Grad-CAM; non-deterministic GPU kernels; BraTS 2020 training set only (no external test set).

## Still open before Step 4
- Authorship with Nirmal Gaud (do not assume the Paper 5 arrangement).
- Whether anyone holds the phantom-pipeline code (only matters if the phantom is kept as a supplementary illustration).
