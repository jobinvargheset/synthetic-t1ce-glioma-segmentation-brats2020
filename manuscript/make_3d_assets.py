"""Paper 6: 3D and additional analysis figures (added 7 Dec 2026, at the author's request).
Run after make_assets.py, with the venv python:  python make_3d_assets.py
Writes assets/fig_*.png/.pdf and adds the numbers it reports to assets/extra_data.json."""
import csv, json, os
import numpy as np
from scipy import stats, ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "assets")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "savefig.dpi": 300})
COL = {"REAL": "#0072B2", "SYNTH": "#E69F00", "NOCE": "#009E73", "DROP": "#CC79A7", "GREY": "#8c8c8c"}
REG = ["WT", "TC", "ET"]
S = json.load(open(os.path.join(RES, "summary.json")))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fnum(x):
    try:
        v = float(x); return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


D = {}
with open(os.path.join(RES, "dice_per_subject.csv"), newline="") as f:
    for r in csv.DictReader(f):
        D.setdefault(r["condition"], {})[r["subject"]] = r
SUBJ = sorted(D["REAL"])
fid = {}
with open(os.path.join(RES, "fidelity_per_slice.csv"), newline="") as f:
    for r in csv.DictReader(f):
        if r["split"] == "test":
            fid.setdefault(r["subject"], []).append(r)
ABL = list(csv.DictReader(open(os.path.join(RES, "ablation.csv"), newline="")))
extra = {}

# ------------------------------------------------------------------ Fig A: 3D intensity surfaces, real vs synthetic T1ce
z = np.load(os.path.join(RES, "examples_fold1.npz"))
i = int(np.argsort([(z["y"][k] == 3).sum() for k in range(len(z["y"]))])[-2])
real, syn, lab = z["x"][i, 3], z["syn"][i, 0], z["y"][i]
cy, cx = [int(round(v)) for v in ndimage.center_of_mass(lab > 0)]
h = 26
sl = (slice(max(cy - h, 0), cy + h), slice(max(cx - h, 0), cx + h))
R, Sy, L = ndimage.gaussian_filter(real[sl], 0.6), ndimage.gaussian_filter(syn[sl], 0.6), lab[sl]
yy, xx = np.mgrid[0:R.shape[0], 0:R.shape[1]]
fig = plt.figure(figsize=(7.6, 2.9))
panels = [(R, "Real T1ce", "viridis"), (Sy, "Synthetic T1ce", "viridis"), (np.abs(R - Sy), "|Real − synthetic|", "magma")]
for j, (Z, title, cmap) in enumerate(panels):
    ax = fig.add_subplot(1, 3, j + 1, projection="3d")
    ax.plot_surface(xx, yy, Z, cmap=cmap, vmin=0, vmax=1 if j < 2 else 0.6, rstride=1, cstride=1, linewidth=0, antialiased=True, alpha=0.95)
    ax.contour(xx, yy, (L == 3).astype(float), levels=[0.5], zdir="z", offset=0, colors="#ff3b30", linewidths=1.0)
    ax.contour(xx, yy, (L > 0).astype(float), levels=[0.5], zdir="z", offset=0, colors="white", linewidths=0.7)
    ax.set_zlim(0, 1); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([0, 0.5, 1])
    ax.set_title(title, pad=0); ax.view_init(elev=38, azim=-60)
    ax.xaxis.pane.set_facecolor((0.15, 0.15, 0.15, 1)); ax.yaxis.pane.set_facecolor((0.95, 0.95, 0.95, 1)); ax.zaxis.pane.set_facecolor((0.95, 0.95, 0.95, 1))
fig.text(0.5, 0.06, "Floor contours: red = enhancing tumour (ground truth), white = whole tumour. Fold-1 test slice, 52 × 52-pixel window around the tumour.",
         ha="center", fontsize=7, color="#333333")
save(fig, "fig_surface3d")
et = L == 3; ring_real, ring_syn = float(R[et].mean()), float(Sy[et].mean())
bg = (L == 0)
extra["surface"] = {"subject": str(z["subjects"][i]), "et_mean_real": ring_real, "et_mean_syn": ring_syn,
                    "contrast_real": ring_real - float(R[bg].mean()), "contrast_syn": ring_syn - float(Sy[bg].mean())}

# ------------------------------------------------------------------ Fig B: 3D per-subject Dice space (NOCE, SYNTH, REAL)
ets = [s for s in SUBJ if fnum(D["REAL"][s]["gt_ET_vox"]) > 0]
n_, s_, r_ = [np.array([fnum(D[c][s]["ET"]) for s in ets]) for c in ["NOCE", "SYNTH", "REAL"]]
vol = np.array([fnum(D["REAL"][s]["gt_ET_vox"]) for s in ets])
fig = plt.figure(figsize=(6.4, 5.0))
ax = fig.add_subplot(111, projection="3d")
g = np.linspace(0, 1, 2); G1, G2 = np.meshgrid(g, g)
ax.plot_surface(G1, G1 * 0 + G1, G2 * 0 + G2, alpha=0.0)  # keeps limits
xx_, zz_ = np.meshgrid(np.linspace(0, 1, 10), np.linspace(0, 1, 10))
ax.plot_surface(xx_, xx_, zz_, color="#999999", alpha=0.10, linewidth=0)       # plane SYNTH = NOCE
ax.scatter(n_, s_, np.zeros_like(n_), color="#9a9a9a", s=3, alpha=0.45, depthshade=False)  # floor shadow: SYNTH vs NOCE
ax.plot([0, 1], [0, 1], [0, 0], color="#444444", lw=0.9, ls="--")
sc = ax.scatter(n_, s_, r_, c=np.log10(vol), cmap="cividis", s=9, alpha=0.85, depthshade=False)
ax.set_xlabel("NOCE ET Dice"); ax.set_ylabel("SYNTH ET Dice"); ax.set_zlabel("REAL ET Dice")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1); ax.view_init(elev=24, azim=-58)
cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.12); cb.set_label("ET volume in test slices (log₁₀ voxels)")
ax.text(0.62, 0.48, 0.0, "floor: SYNTH vs NOCE", color="#444444", fontsize=6.8)
save(fig, "fig_dice3d")
extra["dice3d"] = {"n": len(ets), "spearman_synth_noce": float(stats.spearmanr(s_, n_)[0]),
                   "share_real_above_both": float(np.mean(r_ > np.maximum(s_, n_))),
                   "share_abs_gap_lt_0.05": float(np.mean(np.abs(s_ - n_) < 0.05))}

# ------------------------------------------------------------------ Fig C: 3D bar overview, region x condition
conds = [("REAL", "REAL"), ("REALmodel_SYNTHinput", "REAL+syn"), ("REALmodel_NOCEinput", "REAL+0"), ("SYNTH", "SYNTH"), ("NOCE", "NOCE")]
cc = [COL["REAL"], COL["DROP"], COL["GREY"], COL["SYNTH"], COL["NOCE"]]
fig = plt.figure(figsize=(6.6, 4.4))
ax = fig.add_subplot(111, projection="3d")
for xi, (c, _) in enumerate(conds):
    for yi, reg in enumerate(REG):
        m = S["descriptive"][f"{c}_{reg}"]["mean"]
        ax.bar3d(xi - 0.3, yi - 0.3, 0, 0.6, 0.6, m, color=cc[xi], alpha=0.92, shade=True, edgecolor="white", linewidth=0.3)
ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l in conds], fontsize=7, rotation=0, ha="center")
ax.set_yticks(range(3)); ax.set_yticklabels(REG); ax.set_zlim(0, 1); ax.set_zlabel("Mean per-subject Dice")
ax.view_init(elev=26, azim=-50)
save(fig, "fig_bars3d")

# ------------------------------------------------------------------ Fig D: forest plot of all paired effects
rows = []
lab_ = {"REALmodel_SYNTHinput": "REAL net + synthetic", "REALmodel_NOCEinput": "REAL net + zeros"}
for r in S["primary"]:
    rows.append(("Primary", r["region"], f"{lab_.get(r['a'], r['a'])} − {lab_.get(r['b'], r['b'])}", r["diff"], r["ci_lo"], r["ci_hi"], r["d_z"], min(1, r["p_holm"])))
for r in S["secondary"]:
    rows.append(("Secondary", r["region"], f"{lab_.get(r['a'], r['a'])} − {lab_.get(r['b'], r['b'])}", r["diff"], r["ci_lo"], r["ci_hi"], r["d_z"], None))
fig, ax = plt.subplots(figsize=(7.2, 5.4))
ypos = np.arange(len(rows))[::-1].astype(float)
for k, (grp, reg, cmp_, d, lo, hi, dz, ph) in enumerate(rows):
    colr = COL["SYNTH"] if "SYNTH − NOCE" in cmp_ else COL["REAL"] if cmp_.startswith("REAL −") else COL["DROP"]
    ax.errorbar(d, ypos[k], xerr=[[d - lo], [hi - d]], fmt="o", color=colr, ms=4, capsize=2, lw=1.1)
    ax.text(0.62, ypos[k], f"{d:+.3f}  [{lo:+.3f}, {hi:+.3f}]   d_z {dz:+.2f}" + (f"   Holm p {ph:.2g}" if ph is not None else ""), va="center", fontsize=6.6, family="DejaVu Sans Mono")
ax.set_yticks(ypos); ax.set_yticklabels([f"{reg}: {cmp_}" for _, reg, cmp_, *_ in rows], fontsize=7)
ax.axvline(0, color="#444444", lw=0.8); ax.axhline(ypos[8] - 0.5, color="#bbbbbb", lw=0.8, ls="--")
ax.text(-0.18, ypos[0] + 0.6, "Pre-specified primary comparisons (Holm, 9 tests)", fontsize=7.2, weight="bold")
ax.text(-0.18, ypos[9] + 0.6, "Secondary: drop-in substitution", fontsize=7.2, weight="bold")
ax.set_xlim(-0.2, 0.6); ax.set_ylim(ypos[-1] - 0.8, ypos[0] + 1.3); ax.set_xlabel("Mean paired difference in per-subject Dice (bootstrap 95 % CI)")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color="#e5e5e5")
save(fig, "fig_forest")

# ------------------------------------------------------------------ Fig E: Dice by enhancing-tumour size (quintiles)
q = np.quantile(vol, [0, 0.2, 0.4, 0.6, 0.8, 1.0]); bins = np.clip(np.searchsorted(q, vol, side="right") - 1, 0, 4)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
size_rows = []
for a, reg in zip(axs, ["TC", "ET"]):
    for c in ["REAL", "SYNTH", "NOCE"]:
        v = np.array([fnum(D[c][s][reg]) for s in ets])
        m = [v[bins == b].mean() for b in range(5)]; se = [v[bins == b].std(ddof=1) / np.sqrt((bins == b).sum()) for b in range(5)]
        a.errorbar(np.arange(5) + {"REAL": -0.08, "SYNTH": 0, "NOCE": 0.08}[c], m, yerr=1.96 * np.array(se), marker="o", ms=4, lw=1.4, capsize=2, color=COL[c], label=c)
        if reg == "ET": size_rows.append((c, [float(x) for x in m]))
    a.set_xticks(range(5)); a.set_xticklabels([f"Q{b + 1}\n{int(q[b]):,}–{int(q[b + 1]):,}" for b in range(5)], fontsize=6.4)
    a.set_title(f"{reg} Dice by ET-volume quintile"); a.set_ylim(0, 1); a.grid(color="#e5e5e5"); a.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Mean per-subject Dice (95 % CI)"); axs[1].legend(frameon=False, fontsize=7, loc="lower right")
fig.text(0.5, -0.04, "ET voxels in the 24 test slices per subject (n = 342 subjects with ET; about 68 per quintile)", ha="center", fontsize=7)
fig.tight_layout(); save(fig, "fig_size")
gains = []
for b in range(5):
    sel = bins == b; g_ = s_[sel] - n_[sel]
    gains.append({"q": b + 1, "n": int(sel.sum()), "synth": float(s_[sel].mean()), "noce": float(n_[sel].mean()), "real": float(r_[sel].mean()),
                  "gain": float(g_.mean()), "p": float(stats.wilcoxon(g_).pvalue)})
extra["size"] = {"edges": [float(x) for x in q], "quintiles": gains}

# ------------------------------------------------------------------ Fig F: Bland-Altman SYNTH vs NOCE (ET, TC)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
ba = {}
for a, reg in zip(axs, ["TC", "ET"]):
    ss = [s for s in SUBJ if fnum(D["REAL"][s][f"gt_{reg}_vox"]) > 0]
    A = np.array([fnum(D["SYNTH"][s][reg]) for s in ss]); B = np.array([fnum(D["NOCE"][s][reg]) for s in ss])
    m, d = (A + B) / 2, A - B; bias, sd = d.mean(), d.std(ddof=1)
    a.scatter(m, d, s=6, color=COL["SYNTH"], alpha=0.5, lw=0)
    for y_, ls in [(bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")]: a.axhline(y_, color="#333333", lw=0.9, ls=ls)
    a.text(1.0, bias + 1.96 * sd + 0.01, f"+1.96 SD {bias + 1.96 * sd:+.2f}", ha="right", fontsize=6.6); a.text(1.0, bias - 1.96 * sd - 0.05, f"−1.96 SD {bias - 1.96 * sd:+.2f}", ha="right", fontsize=6.6)
    a.set_title(f"{reg}: SYNTH vs NOCE (bias {bias:+.3f})"); a.set_xlabel("Mean of SYNTH and NOCE Dice"); a.set_xlim(0, 1)
    a.grid(color="#e5e5e5"); a.spines[["top", "right"]].set_visible(False)
    ba[reg] = {"bias": float(bias), "loa_lo": float(bias - 1.96 * sd), "loa_hi": float(bias + 1.96 * sd)}
axs[0].set_ylabel("SYNTH − NOCE Dice")
fig.tight_layout(); save(fig, "figS_bland")
extra["bland_altman"] = ba

# ------------------------------------------------------------------ Fig G: 3D ablation space
names = {"full": "Full", "no_RDEB": "w/o RDEB", "no_Transformer": "w/o Transformer", "no_edge_loss": "w/o edge loss", "no_FFT_loss": "w/o FFT loss", "baseline_all_off": "All off"}
P = np.array([fnum(r["psnr"]) for r in ABL]); W = np.array([fnum(r["ssim_wt"]) for r in ABL]); E = np.array([fnum(r["dropin_ET"]) for r in ABL])
fig = plt.figure(figsize=(6.2, 4.6))
ax = fig.add_subplot(111, projection="3d")
mk = ["o", "s", "^", "D", "v", "X"]
for k, r in enumerate(ABL):
    ax.plot([P[k], P[k]], [W[k], W[k]], [0.2, E[k]], color="#999999", lw=0.8)
    ax.scatter(P[k], W[k], E[k], s=55, marker=mk[k], color=plt.cm.tab10(k), depthshade=False, label=names[r["arm"]], edgecolor="black", linewidth=0.4)
ref = json.load(open(os.path.join(OUT, "manuscript_data.json"), encoding="utf-8"))["fold1_ref"]
xs, ys = np.meshgrid(np.linspace(P.min() - 0.05, P.max() + 0.05, 2), np.linspace(W.min() - 0.005, W.max() + 0.005, 2))
ax.plot_surface(xs, ys, xs * 0 + ref["NOCE"]["ET"], color=COL["NOCE"], alpha=0.18, linewidth=0)
ax.text(P.min(), W.max(), ref["NOCE"]["ET"] + 0.01, f"NOCE U-Net ET = {ref['NOCE']['ET']:.2f}", color="#00684a", fontsize=7)
ax.set_xlabel("PSNR (dB)", labelpad=6); ax.set_ylabel("Tumour SSIM", labelpad=6); ax.set_zlabel("Drop-in ET Dice"); ax.set_zlim(0.2, 0.5)
ax.set_xticks([22.8, 23.0, 23.2]); ax.set_yticks([0.44, 0.46, 0.48])
ax.view_init(elev=20, azim=-62); ax.legend(fontsize=6.8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.95))
save(fig, "fig_ablation3d")
extra["ablation_corr"] = {"rho_psnr_et": float(stats.spearmanr(P, E)[0]), "rho_ssimwt_et": float(stats.spearmanr(W, E)[0])}

json.dump(extra, open(os.path.join(OUT, "extra_data.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(extra, indent=1, ensure_ascii=False))
