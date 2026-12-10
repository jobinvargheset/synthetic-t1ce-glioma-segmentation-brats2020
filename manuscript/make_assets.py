"""Paper 6: figures and tables for the manuscript, from rerun/results/ (Kaggle run of 6 Dec 2026).
Run with the venv python (numpy, scipy, matplotlib):  python make_assets.py
Writes assets/*.png (300 dpi), assets/*.pdf and assets/manuscript_data.json.
Every number in the manuscript comes from results/summary.json or from this script."""
import csv, json, os, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "assets"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#666666", "axes.titlesize": 10, "axes.titleweight": "bold", "savefig.dpi": 300})
COL = {"REAL": "#0072B2", "SYNTH": "#E69F00", "NOCE": "#009E73", "DROP": "#CC79A7", "GREY": "#8c8c8c"}
REG = ["WT", "TC", "ET"]


def rcsv(name):
    with open(os.path.join(RES, name), newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x); return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


S = json.load(open(os.path.join(RES, "summary.json")))
RI = json.load(open(os.path.join(RES, "run_info.json")))
DICE = rcsv("dice_per_subject.csv")
FID = rcsv("fidelity_per_slice.csv")
CAM = rcsv("gradcam_per_slice.csv")
SAL = rcsv("generator_saliency.csv")
ABL = rcsv("ablation.csv")
HIST = json.load(open(os.path.join(RES, "histories.json")))["history"]

# per-subject Dice by condition
D = {}
for r in DICE:
    D.setdefault(r["condition"], {})[r["subject"]] = r
SUBJ = sorted(D["REAL"])
FOLD = {s: int(D["REAL"][s]["fold"]) for s in SUBJ}


def vec(cond, reg, present=True):
    out = []
    for s in SUBJ:
        r = D[cond][s]
        if present and fnum(r[f"gt_{reg}_vox"]) <= 0:
            continue
        out.append(fnum(r[reg]))
    return np.array(out)


def subjects_present(reg):
    return [s for s in SUBJ if fnum(D["REAL"][s][f"gt_{reg}_vox"]) > 0]


data = {"run": {"gpu": RI["gpu"], "torch": RI["torch"], "started_utc": RI["started"], "hours": S["total_hours"],
                "fold_minutes": S["fold_minutes"], "params": S["params"], "ssim_check": RI["ssim_check"]}}

# ---------------------------------------------------------------- fold table: subjects, Dice per arm, fidelity
folds = json.load(open(os.path.join(RES, "folds.json")))
fold_rows = []
fid_test = [r for r in FID if r["split"] == "test"]
fid_tr = [r for r in FID if r["split"] == "train_crossfit"]
for k in range(1, 6):
    ss = [s for s in SUBJ if FOLD[s] == k]
    row = [str(k), str(len(ss))]
    for arm in ["REAL", "SYNTH", "NOCE"]:
        et = [fnum(D[arm][s]["ET"]) for s in ss if fnum(D[arm][s]["gt_ET_vox"]) > 0]
        tc = [fnum(D[arm][s]["TC"]) for s in ss if fnum(D[arm][s]["gt_TC_vox"]) > 0]
        row.append(f"{np.mean(tc):.3f} / {np.mean(et):.3f}")
    fr = [r for r in fid_test if int(r["fold"]) == k]
    row.append(f"{np.mean([fnum(r['psnr']) for r in fr]):.2f}")
    row.append(f"{np.mean([fnum(r['ssim']) for r in fr]):.3f}")
    fold_rows.append(row)
data["fold_table"] = fold_rows


def ms(a, d=3):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return f"{a.mean():.{d}f} ± {a.std(ddof=1):.{d}f}"


# fidelity: test vs cross-fitted training slices (checks that cross-fitting gives the SYNTH network test-like inputs)
fid = {}
for name, rows in [("test", fid_test), ("train_crossfit", fid_tr)]:
    fid[name] = {m: ms([fnum(r[m]) for r in rows], 2 if m == "psnr" else 3) for m in ["psnr", "ssim", "mae", "ssim_wt", "mae_wt", "mae_et"]}
    fid[name]["n"] = len(rows)
    fid[name]["n_et"] = int(np.sum([np.isfinite(fnum(r["mae_et"])) for r in rows]))
data["fidelity"] = fid

# primary / secondary tables
def fmt_p(p):
    if p >= 0.001: return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    e = int(np.floor(np.log10(p))); m = p / 10 ** e
    return f"{m:.1f} × 10^{e}"


prim = []
for r in S["primary"]:
    prim.append([r["region"], f"{r['a']} − {r['b']}", str(r["n"]), f"{r['diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]",
                 fmt_p(r["p_wilcoxon"]), fmt_p(min(1.0, r["p_holm"])), fmt_p(r["p_ttest"]), f"{r['d_z']:.2f}"])
data["primary_table"] = prim
data["primary"] = S["primary"]
data["descriptive"] = S["descriptive"]
data["secondary"] = S["secondary"]
data["all_subjects"] = S["all_subjects"]
desc = []
for reg in REG:
    n = S["descriptive"][f"REAL_{reg}"]["n"]
    row = [reg, str(n)]
    for c in ["REAL", "SYNTH", "NOCE", "REALmodel_SYNTHinput", "REALmodel_NOCEinput"]:
        d = S["descriptive"][f"{c}_{reg}"]
        row.append(f"{d['mean']:.3f} ± {d['sd']:.3f}")
    desc.append(row)
data["dice_table"] = desc
data["all_subjects_ET"] = {c: float(np.mean([fnum(D[c][s]["ET"]) for s in SUBJ])) for c in ["REAL", "SYNTH", "NOCE"]}

# ---------------------------------------------------------------- exploratory (post hoc): ET gain by tumour-SSIM half and by ET size
sub_fid = {}
for r in fid_test:
    sub_fid.setdefault(r["subject"], []).append(r)
ssim_wt_sub = {s: np.nanmean([fnum(r["ssim_wt"]) for r in sub_fid[s]]) for s in SUBJ}
ets = subjects_present("ET")
gain = np.array([fnum(D["SYNTH"][s]["ET"]) - fnum(D["NOCE"][s]["ET"]) for s in ets])
sw = np.array([ssim_wt_sub[s] for s in ets])
med = np.nanmedian(sw)
expl = {}
for lab, m in [("high_ssim", sw >= med), ("low_ssim", sw < med)]:
    g = gain[m]; p = stats.wilcoxon(g).pvalue
    expl[lab] = {"n": int(m.sum()), "synth": float(np.mean([fnum(D["SYNTH"][s]["ET"]) for s, k in zip(ets, m) if k])),
                 "noce": float(np.mean([fnum(D["NOCE"][s]["ET"]) for s, k in zip(ets, m) if k])), "gain": float(g.mean()), "p": float(p)}
etv = np.array([fnum(D["REAL"][s]["gt_ET_vox"]) for s in ets])
rho, prho = stats.spearmanr(etv, gain)
expl["et_volume_vs_gain"] = {"rho": float(rho), "p": float(prho)}
expl["median_tumour_ssim"] = float(med)
data["exploratory"] = expl
data["correlation"] = S["correlation"]

# ---------------------------------------------------------------- Grad-CAM, saliency, ablation
cam = {}
for arm in ["REAL", "SYNTH", "NOCE"]:
    rr = [r for r in CAM if r["arm"] == arm]
    cam[arm] = {"n": len(rr), "in_et": float(np.mean([fnum(r["cam_in_ET"]) for r in rr])),
                "in_wt": float(np.mean([fnum(r["cam_in_WT"]) for r in rr])), "et_area": float(np.mean([fnum(r["et_area_frac"]) for r in rr]))}
# paired by slice: SYNTH vs NOCE, REAL vs NOCE
key = lambda r: (r["fold"], r["subject"], r["slice"])
cm = {arm: {key(r): fnum(r["cam_in_ET"]) for r in CAM if r["arm"] == arm} for arm in ["REAL", "SYNTH", "NOCE"]}
common = sorted(set(cm["REAL"]) & set(cm["SYNTH"]) & set(cm["NOCE"]))
for a, b in [("SYNTH", "NOCE"), ("REAL", "NOCE"), ("REAL", "SYNTH")]:
    x = np.array([cm[a][k] for k in common]); y = np.array([cm[b][k] for k in common])
    cam[f"{a}_vs_{b}"] = {"diff": float(np.mean(x - y)), "p": float(stats.wilcoxon(x, y).pvalue), "n": len(common)}
data["gradcam"] = cam
sal = {c: float(np.mean([fnum(r[c]) for r in SAL])) for c in ["T1", "T2", "FLAIR"]}
tot = sum(sal.values()); data["saliency_share"] = {c: v / tot for c, v in sal.items()}; data["saliency_n"] = len(SAL)
abl = []
names = {"full": "Full AA-ViT-GAN", "no_RDEB": "Without RDEB", "no_Transformer": "Without Transformer", "no_edge_loss": "Without edge loss",
         "no_FFT_loss": "Without FFT loss", "baseline_all_off": "All four removed"}
for r in ABL:
    abl.append([names[r["arm"]], f"{int(r['params']) / 1e6:.3f}", f"{fnum(r['psnr']):.2f}", f"{fnum(r['ssim']):.3f}", f"{fnum(r['ssim_wt']):.3f}",
                f"{fnum(r['mae_et']):.3f}", f"{fnum(r['dropin_TC']):.3f}", f"{fnum(r['dropin_ET']):.3f}"])
data["ablation_table"] = abl
data["ablation"] = S["ablation"]
# fold-1 reference values for the ablation
f1 = [s for s in SUBJ if FOLD[s] == 1]
data["fold1_ref"] = {c: {reg: float(np.mean([fnum(D[c][s][reg]) for s in f1 if fnum(D[c][s][f"gt_{reg}_vox"]) > 0])) for reg in REG}
                     for c in ["REAL", "SYNTH", "NOCE", "REALmodel_SYNTHinput"]}

# ================================================================ FIGURES
# Fig 1: study design
fig, ax = plt.subplots(figsize=(7.4, 3.9)); ax.set_axis_off(); ax.set_xlim(0, 148); ax.set_ylim(0, 78)
def box(x, y, w, h, t, fc="#f2f2f2", ec="#555555", fs=7, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", linespacing=1.25)
def arr(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.9, shrinkA=0, shrinkB=0))
box(1, 30, 20, 18, "BraTS 2020\n369 subjects\n24 slices each\n(8,855 slices)")
box(28, 52, 24, 16, "Outer 5-fold CV\n(split by subject)\nTest: 73–74 subjects")
box(28, 10, 24, 18, "Training subjects\n(295–296), split\nat random into\nhalves A and B")
arr(21, 42, 28, 60); arr(21, 36, 28, 19)
box(59, 52, 26, 16, "Test subjects:\nhalf synthesised by G_A,\nhalf by G_B", fc="#fdf0d5")
box(59, 24, 26, 12, "G_A: trained on A,\nsynthesises B", fc="#fdf0d5")
box(59, 4, 26, 12, "G_B: trained on B,\nsynthesises A", fc="#fdf0d5")
arr(52, 60, 59, 60); arr(52, 21, 59, 30); arr(52, 17, 59, 10)
box(92, 54, 26, 14, "REAL U-Net\nT1, T2, FLAIR\n+ real T1ce", fc="#d9e8f5", ec=COL["REAL"])
box(92, 32, 26, 14, "SYNTH U-Net\nT1, T2, FLAIR\n+ synthetic T1ce", fc="#fdf0d5", ec=COL["SYNTH"])
box(92, 10, 26, 14, "NOCE U-Net\nT1, T2, FLAIR\n+ zeros", fc="#d6efe6", ec=COL["NOCE"])
arr(85, 30, 92, 37); arr(85, 10, 92, 36)
box(124, 18, 23, 42, "Scored on the\nheld-out test\nsubjects:\n\nper-subject Dice\n(WT, TC, ET)\n\nDrop-in: REAL\nU-Net given\nsynthetic T1ce\nor zeros", fs=6.8)
for y in (61, 39, 17): arr(118, y, 124, 39)
ax.text(74, 75, "Cross-fitting: every synthetic image the SYNTH U-Net sees, in training or at test, comes from a generator that never saw that subject",
        ha="center", fontsize=7, style="italic", color="#333333")
save(fig, "fig_design")

# Fig 2: examples (one slice per fold where ET is clear)
ex = []
for k in range(1, 6):
    z = np.load(os.path.join(RES, f"examples_fold{k}.npz"))
    et_px = [(z["y"][i] == 3).sum() for i in range(len(z["y"]))]
    i = int(np.argsort(et_px)[-2])
    ex.append((k, z, i))
ex = [e for e in ex if e[0] != 2][:4]
cols = ["FLAIR", "Real\nT1ce", "Synthetic\nT1ce", "|Real −\nsynthetic|", "Ground\ntruth", "REAL\nU-Net", "SYNTH\nU-Net", "NOCE\nU-Net"]
from matplotlib.colors import ListedColormap
lab_cmap = ListedColormap(["black", "#d62728", "#2ca02c", "#ffdd00"])
fig, axs = plt.subplots(len(ex), 8, figsize=(7.4, 0.98 * len(ex) + 0.3))
for r, (k, z, i) in enumerate(ex):
    x, y, syn = z["x"][i], z["y"][i], z["syn"][i, 0]
    panels = [(x[2], "gray", (0, 1)), (x[3], "gray", (0, 1)), (syn, "gray", (0, 1)), (np.abs(x[3] - syn), "magma", (0, 0.5)),
              (y, lab_cmap, (0, 3)), (z["pred_REAL"][i], lab_cmap, (0, 3)), (z["pred_SYNTH"][i], lab_cmap, (0, 3)), (z["pred_NOCE"][i], lab_cmap, (0, 3))]
    for c, (im, cm_, (lo, hi)) in enumerate(panels):
        a = axs[r, c]; a.imshow(im, cmap=cm_, vmin=lo, vmax=hi, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values(): sp.set_visible(False)
        if r == 0: a.set_title(cols[c], fontsize=6.6, weight="bold")
    axs[r, 0].set_ylabel(f"Fold {k}", fontsize=7)
from matplotlib.patches import Patch as _P
fig.legend(handles=[_P(fc="#d62728", label="NCR/NET"), _P(fc="#2ca02c", label="Oedema (ED)"), _P(fc="#ffdd00", label="Enhancing tumour (ET)")],
           loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.03))
save(fig, "fig_examples")

# Fig 3: Dice by region and arm, plus paired SYNTH − NOCE
rng = np.random.default_rng(0)
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1, 1, 1, 1.05]})
for j, reg in enumerate(REG):
    a = axs[j]
    for i, arm in enumerate(["REAL", "SYNTH", "NOCE"]):
        v = vec(arm, reg)
        a.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=3, color=COL[arm], alpha=0.35, lw=0)
        a.boxplot(v, positions=[i], widths=0.5, showfliers=False, medianprops=dict(color="black", lw=1.2),
                  boxprops=dict(color="#333333", lw=0.8), whiskerprops=dict(color="#333333", lw=0.8), capprops=dict(color="#333333", lw=0.8))
    a.set_xticks([0, 1, 2]); a.set_xticklabels(["REAL", "SYNTH", "NOCE"], fontsize=7.5); a.set_ylim(-0.02, 1.02)
    a.set_title(f"{reg} (n = {len(vec('REAL', reg))})")
    if j == 0: a.set_ylabel("Per-subject Dice")
a = axs[3]
for i, reg in enumerate(REG):
    g = vec("SYNTH", reg) - vec("NOCE", reg)
    a.scatter(i + rng.uniform(-0.22, 0.22, len(g)), g, s=3, color=COL["SYNTH"], alpha=0.35, lw=0)
    r = [p for p in S["primary"] if p["region"] == reg and p["a"] == "SYNTH" and p["b"] == "NOCE"][0]
    a.errorbar(i, r["diff"], yerr=[[r["diff"] - r["ci_lo"]], [r["ci_hi"] - r["diff"]]], fmt="o", color="black", ms=3.5, capsize=3, lw=1)
a.axhline(0, color="#444444", lw=0.8); a.set_xticks([0, 1, 2]); a.set_xticklabels(REG); a.set_ylim(-0.45, 0.45)
a.set_title("SYNTH − NOCE"); a.set_ylabel("Paired difference in Dice")
fig.tight_layout(); save(fig, "fig_dice")

# Fig 4: drop-in substitution
fig, ax = plt.subplots(figsize=(6.4, 2.7))
conds = [("REAL", "REAL U-Net,\nreal T1ce", COL["REAL"]), ("REALmodel_SYNTHinput", "REAL U-Net,\nsynthetic T1ce", COL["DROP"]),
         ("REALmodel_NOCEinput", "REAL U-Net,\nzeros", COL["GREY"]), ("SYNTH", "SYNTH U-Net", COL["SYNTH"]), ("NOCE", "NOCE U-Net", COL["NOCE"])]
w = 0.16
for i, (c, lab, colr) in enumerate(conds):
    m = [S["descriptive"][f"{c}_{reg}"]["mean"] for reg in REG]
    ci = []
    for reg in REG:
        v = vec(c, reg); b = rng.choice(v, (2000, len(v))).mean(1); ci.append((np.mean(v) - np.percentile(b, 2.5), np.percentile(b, 97.5) - np.mean(v)))
    ci = np.array(ci).T
    xs = np.arange(3) + (i - 2) * (w + 0.01)
    ax.bar(xs, m, w, color=colr, label=lab.replace("\n", " "), edgecolor="white", lw=0.6)
    ax.errorbar(xs, m, yerr=ci, fmt="none", ecolor="#222222", lw=0.7, capsize=1.5)
ax.set_xticks(range(3)); ax.set_xticklabels(REG); ax.set_ylabel("Mean per-subject Dice"); ax.set_ylim(0, 1)
ax.legend(fontsize=6.8, ncol=1, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); save(fig, "fig_dropin")

# Fig 5: fidelity by region, and fidelity vs gain
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"width_ratios": [0.9, 1, 1]})
a = axs[0]
vals = [[fnum(r["mae"]) for r in fid_test], [fnum(r["mae_wt"]) for r in fid_test], [fnum(r["mae_et"]) for r in fid_test]]
vals = [np.array(v)[np.isfinite(v)] for v in vals]
a.boxplot(vals, positions=[0, 1, 2], widths=0.5, showfliers=False, medianprops=dict(color="black"), boxprops=dict(color="#333333"),
          whiskerprops=dict(color="#333333"), capprops=dict(color="#333333"))
a.set_xticks([0, 1, 2]); a.set_xticklabels(["Whole\nslice", "Inside\nWT", "Inside\nET"]); a.set_ylabel("MAE of synthetic T1ce (per slice)")
a.set_title("Where synthesis fails")
sub_psnr = {s: np.mean([fnum(r["psnr"]) for r in sub_fid[s]]) for s in SUBJ}
for a, (xs_, lab) in zip(axs[1:], [(sw, "Tumour (WT) SSIM, per subject"), (np.array([sub_psnr[s] for s in ets]), "PSNR (dB), per subject")]):
    a.scatter(xs_, gain, s=5, color=COL["SYNTH"], alpha=0.6, lw=0)
    a.axhline(0, color="#444444", lw=0.8); a.set_xlabel(lab); a.set_ylim(-0.6, 0.6)
    k = "ssim_wt" if "SSIM" in lab else "psnr"
    c = S["correlation"][k]; a.set_title(f"ρ = {c['rho_vs_gain']:.2f}, p = {c['p_vs_gain']:.2f}")
axs[1].set_ylabel("ET Dice gain, SYNTH − NOCE")
fig.tight_layout(); save(fig, "fig_fidelity")

# Fig 6: ablation
fig, ax = plt.subplots(figsize=(5.6, 3.0))
lab = [names[r["arm"]].replace("Without ", "w/o ").replace("Full AA-ViT-GAN", "Full").replace("All four removed", "All off") for r in ABL]
ps = np.array([fnum(r["psnr"]) for r in ABL]); de = np.array([fnum(r["dropin_ET"]) for r in ABL]); dt = np.array([fnum(r["dropin_TC"]) for r in ABL])
off = {"Full": (4, 4), "w/o RDEB": (-8, -12), "w/o Transformer": (-62, 5), "w/o edge loss": (5, 3), "w/o FFT loss": (-20, 7), "All off": (5, -3)}
ax.scatter(ps, dt, s=24, color=COL["REAL"], marker="s", zorder=3, label="TC (drop-in)")
ax.scatter(ps, de, s=24, color=COL["DROP"], zorder=3, label="ET (drop-in)")
for x_, y_, t in zip(ps, de, lab): ax.annotate(t, (x_, y_), xytext=off.get(t, (4, 4)), textcoords="offset points", fontsize=6.6)
ref = data["fold1_ref"]
ax.axhline(ref["NOCE"]["ET"], color=COL["NOCE"], lw=0.9, ls="--"); ax.text(ps.min(), ref["NOCE"]["ET"] + 0.007, f"NOCE U-Net, ET ({ref['NOCE']['ET']:.2f})", fontsize=6.6)
ax.axhline(ref["NOCE"]["TC"], color=COL["NOCE"], lw=0.9, ls=":"); ax.text(ps.min(), ref["NOCE"]["TC"] + 0.007, f"NOCE U-Net, TC ({ref['NOCE']['TC']:.2f})", fontsize=6.6)
ax.set_xlabel("PSNR of synthetic T1ce (dB), fold-1 test slices"); ax.set_ylabel("Dice of REAL U-Net given synthetic T1ce"); ax.set_ylim(0.2, 0.72)
ax.legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout(); save(fig, "fig_ablation")

# Fig 7: explainability
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1.3, 1]})
a = axs[0]
for i, arm in enumerate(["REAL", "SYNTH", "NOCE"]):
    a.bar(i - 0.18, cam[arm]["in_et"], 0.34, color=COL[arm], edgecolor="white")
    a.bar(i + 0.18, cam[arm]["in_wt"], 0.34, color=COL[arm], alpha=0.45, edgecolor="white", hatch="///")
a.axhline(cam["REAL"]["et_area"], color="#333333", lw=0.8, ls=":"); a.text(2.45, cam["REAL"]["et_area"] + 0.004, "ET area", fontsize=6.5, ha="right")
a.set_xticks(range(3)); a.set_xticklabels(["REAL", "SYNTH", "NOCE"]); a.set_ylabel("Share of Grad-CAM mass")
a.set_title("Grad-CAM (ET logit)")
from matplotlib.patches import Patch
a.legend(handles=[Patch(fc="#777777", label="inside ET"), Patch(fc="#bbbbbb", hatch="///", label="inside WT")], fontsize=6.8, frameon=False, loc="upper left")
a = axs[1]
sh = data["saliency_share"]
a.bar(range(3), [sh["T1"], sh["T2"], sh["FLAIR"]], color=COL["GREY"], width=0.55)
for i, c in enumerate(["T1", "T2", "FLAIR"]): a.text(i, sh[c] + 0.01, f"{sh[c]:.2f}", ha="center", fontsize=7)
a.set_xticks(range(3)); a.set_xticklabels(["T1", "T2", "FLAIR"]); a.set_ylabel("Share of generator saliency"); a.set_ylim(0, 0.5)
a.set_title("Generator input saliency")
fig.tight_layout(); save(fig, "fig_xai")

# Supplementary figure: training curves (fold 1)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
for nm, c in [("fold1_GAN_A", "#555555"), ("fold1_GAN_B", "#999999")]:
    h = HIST[nm]; axs[0].plot([e["epoch"] for e in h], [e["L1"] for e in h], color=c, label=nm.split("_")[-1].replace("A", "G_A").replace("B", "G_B"))
axs[0].set_xlabel("Epoch"); axs[0].set_ylabel("Generator L1 (training)"); axs[0].legend(frameon=False, fontsize=7); axs[0].set_title("AA-ViT-GAN, fold 1")
for arm in ["REAL", "SYNTH", "NOCE"]:
    h = HIST[f"fold1_UNet_{arm}"]
    axs[1].plot(range(1, len(h) + 1), h, color=COL[arm], label=arm)
axs[1].set_xlabel("Epoch"); axs[1].set_ylabel("Segmentation loss (training)"); axs[1].legend(frameon=False, fontsize=7); axs[1].set_title("U-Nets, fold 1")
fig.tight_layout(); save(fig, "figS_training")
data["history_keys"] = list(HIST.keys())

json.dump(data, open(os.path.join(OUT, "manuscript_data.json"), "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
print(json.dumps({k: data[k] for k in ["fidelity", "exploratory", "gradcam", "saliency_share", "fold1_ref", "all_subjects_ET"]}, indent=1, default=float))
print("folds", data["fold_table"]); print("hist", data["history_keys"][:12])
