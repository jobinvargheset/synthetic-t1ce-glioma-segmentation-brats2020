# %% [markdown]
# # Paper 6 rerun: does synthetic T1ce help glioma sub-region segmentation? (real BraTS 2020)
# Design fixed on 6 Dec 2026 before any result (see DESIGN.md). Outputs go to /kaggle/working.
# Arms: REAL, SYNTH (AA-ViT-GAN, cross-fitted) and NOCE (zero contrast), 5-fold subject-level CV,
# plus drop-in substitution, Grad-CAM, generator saliency and a 6-arm ablation on fold 1.

# %%
import os, sys, glob, json, time, math, random, platform
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import nibabel as nib
from scipy import stats

T0 = time.time()
SMOKE = os.environ.get("AAVIT_SMOKE", "0") == "1"
OUT = os.environ.get("AAVIT_OUT") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("aavit_out"))
os.makedirs(OUT, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda"
torch.backends.cudnn.benchmark = True

CFG = dict(seed=2026, n_folds=5, crop=192, img=128, n_slices=24,
           gan_base=32, tf_depth=2, tf_heads=4, gan_epochs=25, gan_bs=16, gan_lr=2e-4,
           lam_l1=100.0, lam_adv=1.0, lam_edge=10.0, lam_fft=5.0, fft_r=0.2,
           seg_base=32, seg_epochs=30, seg_bs=32, seg_lr=1e-3, ce_w=[0.2, 1.0, 1.0, 3.0],
           cam_max_slices=200, cam_min_et_px=20, ablation_fold=0, time_budget_h=11.0,
           n_boot=10000)
if SMOKE:
    CFG.update(n_folds=2, img=64, n_slices=4, gan_epochs=1, gan_bs=4, seg_epochs=1, seg_bs=4,
               cam_max_slices=6, cam_min_et_px=1, n_boot=200)
for _k in ["gan_epochs", "seg_epochs"]:  # test-only overrides
    if os.environ.get("AAVIT_" + _k.upper()):
        CFG[_k] = int(os.environ["AAVIT_" + _k.upper()])


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


def elapsed_h():
    return (time.time() - T0) / 3600


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def autocast():
    return torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=AMP)


def grad_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=AMP)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=AMP)


def save_json(obj, name):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)


run_info = dict(cfg=CFG, smoke=SMOKE, torch=torch.__version__, python=platform.python_version(),
                device=str(DEV), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                cudnn_benchmark=True, started=time.strftime("%Y-%m-%d %H:%M:%S"))
save_json(run_info, "run_info.json")
log("device", DEV, run_info["gpu"], "smoke" if SMOKE else "")

# %% [markdown]
# ## Data: BraTS 2020 training subjects -> 24 tumour-range axial slices each, 128 x 128

# %%
MODS = ["t1", "t2", "flair", "t1ce"]


def find_root():
    if os.environ.get("BRATS_ROOT"):
        return os.environ["BRATS_ROOT"]
    for pat in ["/kaggle/input/*/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData",
                "/kaggle/input/**/MICCAI_BraTS2020_TrainingData"]:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError("BraTS 2020 training folder not found: add the Kaggle dataset "
                            "'brats20-dataset-training-validation' as an input.")


def subject_files(d):
    sid = os.path.basename(d)
    f = {}
    for m in MODS:
        p = os.path.join(d, f"{sid}_{m}.nii")
        if not os.path.exists(p):
            p += ".gz"
            if not os.path.exists(p):
                return None
        f[m] = p
    segs = [p for p in sorted(glob.glob(os.path.join(d, "*.nii*"))) if "seg" in os.path.basename(p).lower()]
    if not segs:
        return None
    f["seg"] = segs[0]
    return f


def norm_vol(v):
    brain = v > 0
    if brain.sum() < 50:
        return np.zeros_like(v, dtype=np.float32)
    lo, hi = np.percentile(v[brain], [0.5, 99.5])
    out = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
    return (out * brain).astype(np.float32)


def load_subject(f):
    seg = np.asarray(nib.load(f["seg"]).dataobj).astype(np.int16)
    zt = np.where((seg > 0).any(axis=(0, 1)))[0]
    if len(zt) == 0:
        return None
    zs = np.unique(np.round(np.linspace(zt.min(), zt.max(), CFG["n_slices"])).astype(int))
    vols = [norm_vol(np.asarray(nib.load(f[m]).dataobj).astype(np.float32))[:, :, zs] for m in MODS]
    x = np.stack(vols, 0)
    y = seg[:, :, zs]
    H, W = y.shape[:2]
    c = min(CFG["crop"], H, W)
    t, l = (H - c) // 2, (W - c) // 2
    tum_all = int((y > 0).sum())
    x = x[:, t:t + c, l:l + c]
    y = y[t:t + c, l:l + c]
    lost = 1 - (y > 0).sum() / max(tum_all, 1)
    xt = torch.from_numpy(np.ascontiguousarray(x.transpose(3, 0, 1, 2)))
    yt = torch.from_numpy(np.ascontiguousarray(y.transpose(2, 0, 1))).float()[:, None]
    s = CFG["img"]
    xt = F.interpolate(xt, size=(s, s), mode="area")
    yt = F.interpolate(yt, size=(s, s), mode="nearest")[:, 0].long()
    yt[yt == 4] = 3
    return xt.half(), yt.to(torch.uint8), zs, float(lost)


ROOT = find_root()
DIRS = sorted(glob.glob(os.path.join(ROOT, "BraTS20_Training_*")))
DIRS = [d for d in DIRS if os.path.isdir(d)]
log("root", ROOT, "subject folders", len(DIRS))
Xl, Yl, Sl, SUBJ, SKIP, LOST = [], [], [], [], [], []
for d in DIRS:
    f = subject_files(d)
    if f is None:
        SKIP.append((os.path.basename(d), "missing file")); continue
    r = load_subject(f)
    if r is None:
        SKIP.append((os.path.basename(d), "empty label")); continue
    x, y, zs, lost = r
    Xl.append(x); Yl.append(y); Sl.append(torch.full((len(zs),), len(SUBJ), dtype=torch.long))
    SUBJ.append(os.path.basename(d)); LOST.append(lost)
    if len(SUBJ) % 50 == 0:
        log("loaded", len(SUBJ))
X = torch.cat(Xl).to(DEV)              # (N,4,H,W) half: T1, T2, FLAIR, T1ce
Y = torch.cat(Yl).to(DEV)              # (N,H,W) uint8 0..3
SIDX = torch.cat(Sl).to(DEV)           # slice -> subject index
del Xl, Yl, Sl
NSUB = len(SUBJ)
log(f"subjects {NSUB}, slices {len(X)}, skipped {SKIP}, tumour voxels lost by crop: "
    f"mean {np.mean(LOST):.4f}, max {np.max(LOST):.4f}")
save_json(dict(subjects=SUBJ, skipped=SKIP, crop_loss_mean=float(np.mean(LOST)),
               crop_loss_max=float(np.max(LOST)), n_slices=int(len(X))), "data_info.json")


def slices_of(subs):
    m = torch.isin(SIDX, torch.as_tensor(np.asarray(subs), device=DEV))
    return torch.nonzero(m).flatten()


rng = np.random.RandomState(CFG["seed"])
FOLDS = [np.sort(a) for a in np.array_split(rng.permutation(NSUB), CFG["n_folds"])]
save_json({f"fold{k + 1}": [SUBJ[i] for i in f] for k, f in enumerate(FOLDS)}, "folds.json")

# %% [markdown]
# ## Models: AA-ViT-GAN (RDEB + Transformer bottleneck), PatchGAN, 2-D U-Net

# %%
def sobel(x):
    c = x.shape[1]
    kx = torch.tensor([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]], dtype=x.dtype, device=x.device)
    kx = kx.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    ky = kx.transpose(2, 3)
    return F.conv2d(x, kx, padding=1, groups=c), F.conv2d(x, ky, padding=1, groups=c)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


class RDEB(nn.Module):
    def __init__(self, c, g=16, n=3):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(c + i * g, g, 3, padding=1) for i in range(n)])
        self.edge = nn.Conv2d(c, g, 1)
        self.fuse = nn.Conv2d(c + n * g + g, c, 1)

    def forward(self, x):
        gx, gy = sobel(x)
        e = self.edge(torch.sqrt(gx * gx + gy * gy + 1e-4))
        feats = [x]
        for conv in self.convs:
            feats.append(F.relu(conv(torch.cat(feats, 1))))
        return x + self.fuse(torch.cat(feats + [e], 1))


class ResBlock(nn.Module):
    def __init__(self, c, h):
        super().__init__()
        self.c1 = nn.Conv2d(c, h, 3, padding=1)
        self.c2 = nn.Conv2d(h, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(x)))


def matched_res(c):
    target = nparams(RDEB(c))
    h = min(range(1, 4 * c + 1), key=lambda h: abs((9 * c * h + h) + (9 * h * c + c) - target))
    return ResBlock(c, h)


class TFBottleneck(nn.Module):
    def __init__(self, d, tokens, depth, heads):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, tokens, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        try:
            self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        except TypeError:
            self.enc = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        b, c, h, w = x.shape
        t = self.norm(self.enc(x.flatten(2).transpose(1, 2) + self.pos))
        return x + t.transpose(1, 2).reshape(b, c, h, w)


class ConvBottleneck(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.InstanceNorm2d(d),
                                                   nn.ReLU(True)) for _ in range(n)])

    def forward(self, x):
        for b in self.blocks:
            x = x + b(x)
        return x


def down(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.InstanceNorm2d(o), nn.LeakyReLU(0.2, True))


def up(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.InstanceNorm2d(o), nn.ReLU(True))


class Generator(nn.Module):
    def __init__(self, use_rdeb=True, use_tf=True):
        super().__init__()
        b, img = CFG["gan_base"], CFG["img"]
        blk = RDEB if use_rdeb else matched_res
        self.stem = nn.Sequential(nn.Conv2d(3, b, 7, padding=3), nn.InstanceNorm2d(b), nn.ReLU(True))
        self.e1, self.d1 = blk(b), down(b, 2 * b)
        self.e2, self.d2 = blk(2 * b), down(2 * b, 4 * b)
        self.e3, self.d3 = blk(4 * b), down(4 * b, 4 * b)
        d, tokens = 4 * b, (img // 8) ** 2
        tf = TFBottleneck(d, tokens, CFG["tf_depth"], CFG["tf_heads"])
        self.mid = tf if use_tf else ConvBottleneck(d, max(1, round(nparams(tf) / (9 * d * d + d))))
        self.u0, self.u1, self.u2 = up(4 * b, 4 * b), up(4 * b, 2 * b), up(2 * b, b)
        self.out = nn.Sequential(nn.Conv2d(b, 1, 7, padding=3), nn.Sigmoid())

    def forward(self, x):
        x = self.d1(self.e1(self.stem(x)))
        x = self.d3(self.e3(self.d2(self.e2(x))))
        return self.out(self.u2(self.u1(self.u0(self.mid(x)))))


class PatchD(nn.Module):
    def __init__(self, b=32):
        super().__init__()
        def blk(i, o, norm=True):
            return [nn.Conv2d(i, o, 4, 2, 1)] + ([nn.InstanceNorm2d(o)] if norm else []) + [nn.LeakyReLU(0.2, True)]
        self.m = nn.Sequential(*blk(4, b, False), *blk(b, 2 * b), *blk(2 * b, 4 * b), *blk(4 * b, 8 * b),
                               nn.Conv2d(8 * b, 1, 3, padding=1))

    def forward(self, y, cond):
        return self.m(torch.cat([y, cond], 1))


def edge_loss(a, b):
    ax, ay = sobel(a); bx, by = sobel(b)
    return F.l1_loss(ax, bx) + F.l1_loss(ay, by)


_MASKS = {}


def fft_loss(a, b):
    h, w = a.shape[-2:]
    key = (h, w, str(a.device))
    if key not in _MASKS:
        yy, xx = torch.meshgrid(torch.arange(h, device=a.device), torch.arange(w, device=a.device), indexing="ij")
        rad = torch.sqrt(((yy - h // 2) ** 2 + (xx - w // 2) ** 2).float()) / (min(h, w) / 2)
        _MASKS[key] = (rad > CFG["fft_r"]).float()
    m = _MASKS[key]
    fa = torch.fft.fftshift(torch.fft.fft2(a.float(), norm="ortho"), dim=(-2, -1)).abs()
    fb = torch.fft.fftshift(torch.fft.fft2(b.float(), norm="ortho"), dim=(-2, -1)).abs()
    return ((fa - fb).abs() * m).sum() / (m.sum() * a.shape[0] * a.shape[1])


def flip_pair(x, y=None):
    f = torch.rand(x.shape[0], device=x.device) < 0.5
    x = torch.where(f[:, None, None, None], x.flip(-1), x)
    if y is not None:
        y = torch.where(f[:, None, None], y.flip(-1), y)
    return x, y


def train_gan(idx, seed, use_rdeb=True, use_tf=True, lam_edge=None, lam_fft=None, tag=""):
    set_seed(seed)
    lam_edge = CFG["lam_edge"] if lam_edge is None else lam_edge
    lam_fft = CFG["lam_fft"] if lam_fft is None else lam_fft
    G, D = Generator(use_rdeb, use_tf).to(DEV), PatchD().to(DEV)
    oG = torch.optim.Adam(G.parameters(), CFG["gan_lr"], betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), CFG["gan_lr"], betas=(0.5, 0.999))
    sG, sD = grad_scaler(), grad_scaler()
    bs, n, hist = CFG["gan_bs"], len(idx), []
    t0 = time.time()
    for ep in range(CFG["gan_epochs"]):
        G.train(); D.train()
        perm = idx[torch.randperm(n, device=DEV)]
        tot = dict(G=0.0, D=0.0, L1=0.0, n=0)
        for i in range(0, n - bs + 1, bs):
            x, _ = flip_pair(X[perm[i:i + bs]].float())
            inp, tgt = x[:, :3], x[:, 3:4]
            with autocast():
                fake = G(inp)
                pr, pf = D(tgt, inp), D(fake.detach(), inp)
                ld = 0.5 * (F.mse_loss(pr.float(), torch.ones_like(pr, dtype=torch.float32)) +
                            F.mse_loss(pf.float(), torch.zeros_like(pf, dtype=torch.float32)))
            oD.zero_grad(set_to_none=True); sD.scale(ld).backward(); sD.step(oD); sD.update()
            with autocast():
                pg = D(fake, inp)
                ladv = F.mse_loss(pg.float(), torch.ones_like(pg, dtype=torch.float32))
                l1 = F.l1_loss(fake.float(), tgt)
                le = edge_loss(fake.float(), tgt) if lam_edge > 0 else torch.zeros((), device=DEV)
            lf = fft_loss(fake, tgt) if lam_fft > 0 else torch.zeros((), device=DEV)
            lg = CFG["lam_l1"] * l1 + CFG["lam_adv"] * ladv + lam_edge * le + lam_fft * lf
            oG.zero_grad(set_to_none=True); sG.scale(lg).backward(); sG.step(oG); sG.update()
            tot["G"] += lg.item(); tot["D"] += ld.item(); tot["L1"] += l1.item(); tot["n"] += 1
        k = max(tot["n"], 1)
        hist.append(dict(epoch=ep + 1, G=tot["G"] / k, D=tot["D"] / k, L1=tot["L1"] / k))
        if ep == 0 or (ep + 1) % 5 == 0 or ep + 1 == CFG["gan_epochs"]:
            log(f"  GAN {tag} epoch {ep + 1}/{CFG['gan_epochs']} G {hist[-1]['G']:.3f} D {hist[-1]['D']:.3f} "
                f"L1 {hist[-1]['L1']:.4f} ({(time.time() - t0) / (ep + 1):.1f} s/epoch)")
    G.eval()
    return G, hist, nparams(G)


@torch.no_grad()
def synthesize(G, idx, bs=64):
    out = []
    for i in range(0, len(idx), bs):
        with autocast():
            out.append(G(X[idx[i:i + bs], :3].float()).float())
    return torch.cat(out).clamp(0, 1)


def ssim_map(a, b):
    k, C1, C2 = 7, 0.01 ** 2, 0.03 ** 2
    w = torch.ones(1, 1, k, k, device=a.device) / (k * k)
    cn = (k * k) / (k * k - 1)
    ma, mb = F.conv2d(a, w), F.conv2d(b, w)
    vaa = (F.conv2d(a * a, w) - ma * ma) * cn
    vbb = (F.conv2d(b * b, w) - mb * mb) * cn
    vab = (F.conv2d(a * b, w) - ma * mb) * cn
    return ((2 * ma * mb + C1) * (2 * vab + C2)) / ((ma * ma + mb * mb + C1) * (vaa + vbb + C2))


@torch.no_grad()
def fidelity(idx, syn, bs=128):
    rows = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        r, s = X[j, 3:4].float(), syn[i:i + bs]
        y = Y[j]
        mse = ((r - s) ** 2).mean((1, 2, 3))
        mae = (r - s).abs().mean((1, 2, 3))
        sm = ssim_map(r, s)
        wt = (y > 0).float()[:, None, 3:-3, 3:-3]
        et = (y == 3).float()[:, None]
        ad = (r - s).abs()
        for q in range(len(j)):
            nwt, net = wt[q].sum().item(), et[q].sum().item()
            rows.append(dict(slice=int(j[q]), subject=SUBJ[int(SIDX[j[q]])],
                             psnr=float(10 * torch.log10(1 / mse[q].clamp_min(1e-10))), mae=float(mae[q]),
                             ssim=float(sm[q].mean()),
                             ssim_wt=float((sm[q] * wt[q]).sum() / nwt) if nwt > 0 else float("nan"),
                             mae_wt=float((ad[q][:, 3:-3, 3:-3] * wt[q]).sum() / nwt) if nwt > 0 else float("nan"),
                             mae_et=float((ad[q] * et[q]).sum() / net) if net > 0 else float("nan")))
    return rows


try:  # check the torch SSIM against skimage (present on Kaggle)
    from skimage.metrics import structural_similarity as _sk_ssim
    _g = np.random.RandomState(1)
    _a = _g.rand(96, 96).astype(np.float32)
    _b = np.clip(_a + 0.1 * _g.randn(96, 96), 0, 1).astype(np.float32)
    _mine = float(ssim_map(torch.from_numpy(_a)[None, None], torch.from_numpy(_b)[None, None]).mean())
    run_info["ssim_check"] = dict(skimage=float(_sk_ssim(_a, _b, data_range=1.0)), torch=_mine)
    save_json(run_info, "run_info.json")
    log("SSIM check vs skimage", run_info["ssim_check"])
except ImportError:
    log("skimage not available: SSIM check skipped")


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, b=32):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = cbr(4, b), cbr(b, 2 * b), cbr(2 * b, 4 * b), cbr(4 * b, 8 * b)
        self.mid = cbr(8 * b, 8 * b)
        self.u4, self.d4 = nn.ConvTranspose2d(8 * b, 8 * b, 2, 2), cbr(16 * b, 4 * b)
        self.u3, self.d3 = nn.ConvTranspose2d(4 * b, 4 * b, 2, 2), cbr(8 * b, 2 * b)
        self.u2, self.d2 = nn.ConvTranspose2d(2 * b, 2 * b, 2, 2), cbr(4 * b, b)
        self.u1, self.d1 = nn.ConvTranspose2d(b, b, 2, 2), cbr(2 * b, b)
        self.head = nn.Conv2d(b, 4, 1)
        self.feat = None

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2)); e4 = self.e4(F.max_pool2d(e3, 2))
        m = self.mid(F.max_pool2d(e4, 2)); self.feat = m
        d = self.d4(torch.cat([self.u4(m), e4], 1))
        d = self.d3(torch.cat([self.u3(d), e3], 1))
        d = self.d2(torch.cat([self.u2(d), e2], 1))
        d = self.d1(torch.cat([self.u1(d), e1], 1))
        return self.head(d)


SYN = torch.zeros(len(X), 1, CFG["img"], CFG["img"], dtype=torch.float16, device=DEV)


def make_input(idx, arm):
    x = X[idx].float()
    if arm == "SYNTH":
        x[:, 3:4] = SYN[idx].float()
    elif arm == "NOCE":
        x[:, 3] = 0
    return x


def seg_loss(logits, y, w):
    logits = logits.float()
    ce = F.cross_entropy(logits, y, weight=w)
    p = logits.softmax(1)
    oh = F.one_hot(y, 4).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    dice = (2 * inter + 1) / (den + 1)
    return 0.3 * ce + 0.7 * (1 - dice[1:].mean())


def train_unet(idx, arm, seed, tag=""):
    set_seed(seed)
    U = UNet(CFG["seg_base"]).to(DEV)
    opt = torch.optim.Adam(U.parameters(), CFG["seg_lr"])
    bs, n = CFG["seg_bs"], len(idx)
    steps = CFG["seg_epochs"] * max(n // bs, 1)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    sc = grad_scaler()
    w = torch.tensor(CFG["ce_w"], device=DEV)
    t0, hist = time.time(), []
    for ep in range(CFG["seg_epochs"]):
        U.train()
        perm = idx[torch.randperm(n, device=DEV)]
        tl, nb = 0.0, 0
        for i in range(0, n - bs + 1, bs):
            j = perm[i:i + bs]
            x, y = flip_pair(make_input(j, arm), Y[j].long())
            with autocast():
                loss = seg_loss(U(x), y, w)
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step()
            tl += loss.item(); nb += 1
        hist.append(tl / max(nb, 1))
        if ep == 0 or (ep + 1) % 10 == 0 or ep + 1 == CFG["seg_epochs"]:
            log(f"  U-Net {tag} {arm} epoch {ep + 1}/{CFG['seg_epochs']} loss {hist[-1]:.4f} "
                f"({(time.time() - t0) / (ep + 1):.1f} s/epoch)")
    U.eval()
    return U, hist


@torch.no_grad()
def predict(U, idx, arm, bs=128):
    out = []
    for i in range(0, len(idx), bs):
        with autocast():
            out.append(U(make_input(idx[i:i + bs], arm)).argmax(1).to(torch.uint8))
    return torch.cat(out)


REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}


def subject_dice(idx, pred):
    gt = Y[idx]
    rows = []
    for s in torch.unique(SIDX[idx]).tolist():
        m = SIDX[idx] == s
        row = dict(subject=SUBJ[s])
        for r, labs in REGIONS.items():
            g = torch.isin(gt[m], torch.tensor(labs, device=DEV, dtype=gt.dtype))
            p = torch.isin(pred[m], torch.tensor(labs, device=DEV, dtype=pred.dtype))
            ng, npd, inter = int(g.sum()), int(p.sum()), int((g & p).sum())
            row[r] = 1.0 if ng + npd == 0 else 2 * inter / (ng + npd)
            row[f"gt_{r}_vox"] = ng
        rows.append(row)
    return rows


def gradcam_et(U, idx, arm, bs=16):
    res = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        x = make_input(j, arm)
        with torch.enable_grad():
            out = U(x)
            g, = torch.autograd.grad(out[:, 3].sum(), U.feat)
        cam = F.relu((g.mean((2, 3), keepdim=True) * U.feat).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach()
        tot = cam.sum((1, 2)) + 1e-8
        et, wt = (Y[j] == 3).float(), (Y[j] > 0).float()
        for q in range(len(j)):
            res.append(dict(slice=int(j[q]), subject=SUBJ[int(SIDX[j[q]])], arm=arm,
                            cam_in_ET=float((cam[q] * et[q]).sum() / tot[q]),
                            cam_in_WT=float((cam[q] * wt[q]).sum() / tot[q]),
                            et_area_frac=float(et[q].mean())))
    return res


def gen_saliency(G, idx):
    res = []
    for k in idx.tolist():
        x = X[k:k + 1, :3].float().clone().requires_grad_(True)
        et = (Y[k:k + 1] == 3).float()[:, None]
        g, = torch.autograd.grad((G(x) * et).sum(), x)
        brain = (X[k, 3] > 0).float()
        a = (g[0].abs() * brain).sum((1, 2)) / brain.sum().clamp_min(1)
        res.append(dict(slice=k, subject=SUBJ[int(SIDX[k])], T1=float(a[0]), T2=float(a[1]), FLAIR=float(a[2])))
    return res


def cam_slices(test_idx):
    et_px = (Y[test_idx] == 3).sum((1, 2))
    cand = test_idx[et_px >= CFG["cam_min_et_px"]]
    if len(cand) > CFG["cam_max_slices"]:
        sel = np.linspace(0, len(cand) - 1, CFG["cam_max_slices"]).round().astype(int)
        cand = cand[torch.as_tensor(sel, device=DEV)]
    return cand


def write_csv(rows, name):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, name), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")

# %% [markdown]
# ## Main loop: 5 outer folds; GAN cross-fitting; REAL / SYNTH / NOCE U-Nets; drop-in; XAI

# %%
DICE, FID, CAM, SAL, HIST, PARAMS, FOLD_TIMES = [], [], [], [], {}, {}, []
REAL_UNETS = {}
for k, test_sub in enumerate(FOLDS):
    fs = time.time()
    if FOLD_TIMES and elapsed_h() + np.mean(FOLD_TIMES) / 3600 > CFG["time_budget_h"]:
        log(f"fold {k + 1} skipped: time budget"); continue
    seed = CFG["seed"] + 100 * (k + 1)
    train_sub = np.setdiff1d(np.arange(NSUB), test_sub)
    rs = np.random.RandomState(seed)
    sh, th = rs.permutation(train_sub), rs.permutation(test_sub)
    A, B = sh[:len(sh) // 2], sh[len(sh) // 2:]
    TA, TB = th[:len(th) // 2], th[len(th) // 2:]
    tr_idx, te_idx = slices_of(train_sub), slices_of(test_sub)
    log(f"=== fold {k + 1}/{len(FOLDS)}: train {len(train_sub)} subj ({len(tr_idx)} slices), "
        f"test {len(test_sub)} subj ({len(te_idx)} slices)")
    GA, hA, pG = train_gan(slices_of(A), seed + 1, tag=f"f{k + 1}A")
    GB, hB, _ = train_gan(slices_of(B), seed + 2, tag=f"f{k + 1}B")
    PARAMS["generator_full"] = pG
    HIST[f"fold{k + 1}_GAN_A"], HIST[f"fold{k + 1}_GAN_B"] = hA, hB
    SYN.zero_()
    for G, idx in [(GA, slices_of(B)), (GB, slices_of(A)), (GA, slices_of(TA)), (GB, slices_of(TB))]:
        SYN[idx] = synthesize(G, idx).half()
    gen_of_test = {SUBJ[s]: "A" for s in TA} | {SUBJ[s]: "B" for s in TB}
    for r in fidelity(te_idx, SYN[te_idx].float()):
        r.update(fold=k + 1, split="test"); FID.append(r)
    for r in fidelity(tr_idx, SYN[tr_idx].float()):
        r.update(fold=k + 1, split="train_crossfit"); FID.append(r)
    units = {}
    for arm in ["REAL", "SYNTH", "NOCE"]:
        U, h = train_unet(tr_idx, arm, seed + 10, tag=f"f{k + 1}")
        HIST[f"fold{k + 1}_UNet_{arm}"] = h
        units[arm] = U
        for r in subject_dice(te_idx, predict(U, te_idx, arm)):
            r.update(fold=k + 1, condition=arm); DICE.append(r)
    for arm in ["SYNTH", "NOCE"]:
        for r in subject_dice(te_idx, predict(units["REAL"], te_idx, arm)):
            r.update(fold=k + 1, condition=f"REALmodel_{arm}input"); DICE.append(r)
    PARAMS["unet"] = nparams(units["REAL"])
    cs = cam_slices(te_idx)
    for arm in ["REAL", "SYNTH", "NOCE"]:
        for r in gradcam_et(units[arm], cs, arm):
            r.update(fold=k + 1); CAM.append(r)
    for G, half in [(GA, TA), (GB, TB)]:
        sel = cs[torch.isin(SIDX[cs], torch.as_tensor(half, device=DEV))]
        for r in gen_saliency(G, sel):
            r.update(fold=k + 1); SAL.append(r)
    # examples: 6 test slices with the largest ET, all arms
    et_px = (Y[te_idx] == 3).sum((1, 2))
    ex = te_idx[torch.argsort(et_px, descending=True)[:6]]
    np.savez_compressed(os.path.join(OUT, f"examples_fold{k + 1}.npz"),
                        x=X[ex].float().cpu().numpy(), y=Y[ex].cpu().numpy(), syn=SYN[ex].float().cpu().numpy(),
                        subjects=np.array([SUBJ[int(SIDX[i])] for i in ex]),
                        **{f"pred_{a}": predict(units[a], ex, a).cpu().numpy() for a in units})
    if k == CFG["ablation_fold"]:
        REAL_UNETS[k] = units["REAL"]
        torch.save({"GA": GA.state_dict(), "GB": GB.state_dict(),
                    **{f"UNet_{a}": u.state_dict() for a, u in units.items()}},
                   os.path.join(OUT, f"weights_fold{k + 1}.pt"))
    write_csv(DICE, "dice_per_subject.csv"); write_csv(FID, "fidelity_per_slice.csv")
    write_csv(CAM, "gradcam_per_slice.csv"); write_csv(SAL, "generator_saliency.csv")
    save_json(dict(history=HIST, params=PARAMS, gen_of_test=gen_of_test), f"histories.json")
    del GA, GB, units
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    FOLD_TIMES.append(time.time() - fs)
    log(f"fold {k + 1} done in {FOLD_TIMES[-1] / 60:.1f} min")

# %% [markdown]
# ## Ablation (fold 1): six generator variants, fidelity + drop-in Dice with the fold's REAL U-Net

# %%
ABL = []
ARMS = [("full", dict()), ("no_RDEB", dict(use_rdeb=False)), ("no_Transformer", dict(use_tf=False)),
        ("no_edge_loss", dict(lam_edge=0.0)), ("no_FFT_loss", dict(lam_fft=0.0)),
        ("baseline_all_off", dict(use_rdeb=False, use_tf=False, lam_edge=0.0, lam_fft=0.0))]
af = CFG["ablation_fold"]
if af in REAL_UNETS:
    test_sub = FOLDS[af]
    tr_idx, te_idx = slices_of(np.setdiff1d(np.arange(NSUB), test_sub)), slices_of(test_sub)
    arm_times = []
    for name, kw in ARMS:
        if arm_times and elapsed_h() + max(arm_times) / 3600 > CFG["time_budget_h"]:
            log(f"ablation {name} skipped: time budget"); ABL.append(dict(arm=name, skipped=True)); continue
        t0 = time.time()
        G, h, npar = train_gan(tr_idx, CFG["seed"] + 7, tag=f"abl-{name}", **kw)
        syn = synthesize(G, te_idx)
        fr = fidelity(te_idx, syn)
        SYN[te_idx] = syn.half()
        dr = subject_dice(te_idx, predict(REAL_UNETS[af], te_idx, "SYNTH"))
        row = dict(arm=name, params=npar, skipped=False,
                   psnr=float(np.mean([r["psnr"] for r in fr])), ssim=float(np.mean([r["ssim"] for r in fr])),
                   mae=float(np.mean([r["mae"] for r in fr])),
                   ssim_wt=float(np.nanmean([r["ssim_wt"] for r in fr])),
                   mae_et=float(np.nanmean([r["mae_et"] for r in fr])))
        for reg in REGIONS:
            present = [r[reg] for r in dr if r[f"gt_{reg}_vox"] > 0]
            row[f"dropin_{reg}"] = float(np.mean(present)) if present else float("nan")
        ABL.append(row)
        HIST[f"ablation_{name}"] = h
        for r in dr:
            r.update(fold=af + 1, condition=f"ablation_{name}_dropin"); DICE.append(r)
        arm_times.append(time.time() - t0)
        log(f"ablation {name}: {row}")
        write_csv(ABL, "ablation.csv"); write_csv(DICE, "dice_per_subject.csv")
        del G
else:
    log("ablation skipped: ablation fold not run")

# %% [markdown]
# ## Statistics (pre-specified): paired Wilcoxon + Holm over 9 primary tests, t-test, d_z, bootstrap CI

# %%
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    br = np.random.RandomState(0)
    boots = d[br.randint(0, len(d), (CFG["n_boot"], len(d)))].mean(1) if len(d) > 1 else np.array([np.nan])
    try:
        pw = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        pw = float("nan")
    pt = stats.ttest_rel(a, b).pvalue if len(d) > 1 and np.std(d) > 0 else float("nan")
    return dict(n=len(d), mean_a=a.mean(), mean_b=b.mean(), diff=d.mean(),
                ci_lo=np.percentile(boots, 2.5), ci_hi=np.percentile(boots, 97.5),
                p_wilcoxon=pw, p_ttest=pt, d_z=d.mean() / d.std(ddof=1) if len(d) > 1 and d.std(ddof=1) > 0 else float("nan"))


def by(cond, reg, present_only=True):
    return {r["subject"]: r[reg] for r in DICE
            if r["condition"] == cond and (not present_only or r[f"gt_{reg}_vox"] > 0)}


summary = dict(descriptive={}, primary=[], secondary=[], all_subjects=[], fidelity={}, correlation={}, gradcam={}, saliency={})
conds = ["REAL", "SYNTH", "NOCE", "REALmodel_SYNTHinput", "REALmodel_NOCEinput"]
for c in conds:
    for reg in REGIONS:
        v = list(by(c, reg).values())
        if v:
            summary["descriptive"][f"{c}_{reg}"] = dict(n=len(v), mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                                        median=float(np.median(v)))


def compare(c1, c2, reg, present_only=True):
    a, b = by(c1, reg, present_only), by(c2, reg, present_only)
    ks = sorted(set(a) & set(b))
    r = paired([a[s] for s in ks], [b[s] for s in ks]) if len(ks) > 1 else dict(n=len(ks))
    r.update(a=c1, b=c2, region=reg)
    return r


for reg in REGIONS:
    for c1, c2 in [("SYNTH", "NOCE"), ("REAL", "SYNTH"), ("REAL", "NOCE")]:
        summary["primary"].append(compare(c1, c2, reg))
        summary["all_subjects"].append(compare(c1, c2, reg, present_only=False))
    for c1, c2 in [("REALmodel_SYNTHinput", "REALmodel_NOCEinput"), ("SYNTH", "REALmodel_SYNTHinput")]:
        summary["secondary"].append(compare(c1, c2, reg))
ps = [r.get("p_wilcoxon", np.nan) for r in summary["primary"]]
ok = [i for i, p in enumerate(ps) if p == p]
if ok:
    adj = holm([ps[i] for i in ok])
    for i, a in zip(ok, adj):
        summary["primary"][i]["p_holm"] = float(a)

ft = [r for r in FID if r["split"] == "test"]
for m in ["psnr", "ssim", "mae", "ssim_wt", "mae_wt", "mae_et"]:
    v = np.array([r[m] for r in ft], float); v = v[~np.isnan(v)]
    if len(v):
        summary["fidelity"][m] = dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
for m in ["ssim", "ssim_wt", "psnr", "mae_et"]:
    per = {}
    for r in ft:
        if r[m] == r[m]:
            per.setdefault(r["subject"], []).append(r[m])
    per = {s: np.mean(v) for s, v in per.items()}
    syn, noc = by("SYNTH", "ET"), by("NOCE", "ET")
    ks = sorted(set(per) & set(syn) & set(noc))
    if len(ks) > 3:
        rho = stats.spearmanr([per[s] for s in ks], [syn[s] - noc[s] for s in ks])
        rho2 = stats.spearmanr([per[s] for s in ks], [syn[s] for s in ks])
        summary["correlation"][m] = dict(n=len(ks), rho_vs_gain=float(rho[0]), p_vs_gain=float(rho[1]),
                                         rho_vs_synthET=float(rho2[0]), p_vs_synthET=float(rho2[1]))
for arm in ["REAL", "SYNTH", "NOCE"]:
    per = {}
    for r in CAM:
        if r["arm"] == arm:
            per.setdefault(r["subject"], []).append(r["cam_in_ET"])
    summary["gradcam"][arm] = {s: float(np.mean(v)) for s, v in per.items()}
gc = summary["gradcam"]
for a1, a2 in [("REAL", "SYNTH"), ("REAL", "NOCE"), ("SYNTH", "NOCE")]:
    ks = sorted(set(gc.get(a1, {})) & set(gc.get(a2, {})))
    if len(ks) > 1:
        summary["gradcam"][f"{a1}_vs_{a2}"] = paired([gc[a1][s] for s in ks], [gc[a2][s] for s in ks])
if SAL:
    for ch in ["T1", "T2", "FLAIR"]:
        summary["saliency"][ch] = float(np.mean([r[ch] for r in SAL]))
summary["ablation"] = ABL
summary["params"] = PARAMS
summary["folds_done"] = len(FOLD_TIMES)
summary["fold_minutes"] = [t / 60 for t in FOLD_TIMES]
summary["total_hours"] = elapsed_h()
save_json(summary, "summary.json")
save_json(dict(history=HIST, params=PARAMS), "histories.json")

print("\n=== PRIMARY (ET/TC/WT present, subject-level) ===")
for r in summary["primary"]:
    if "diff" in r:
        print(f"{r['region']} {r['a']:>5} vs {r['b']:<5} n={r['n']:3d}  {r['mean_a']:.3f} vs {r['mean_b']:.3f}  "
              f"diff {r['diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]  p_W={r['p_wilcoxon']:.2g}  "
              f"p_Holm={r.get('p_holm', float('nan')):.2g}  d_z={r['d_z']:.2f}")
print("fidelity", json.dumps(summary["fidelity"], default=float))
print("ablation", json.dumps(ABL, default=float))
log("ALL DONE")
