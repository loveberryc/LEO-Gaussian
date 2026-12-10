"""
Experiment A: Plug-and-Play (PnP) Learned Denoiser Prior for 4D CT.

Pipeline:
  1. Train a small UNet denoiser on 2D axial slices from GT volumes
     (same supervision budget as the GNO baseline).
  2. Per-phase PnP reconstruction: alternate OSSART data-fidelity step
     with learned denoising step.
  3. Temporal TV post-refinement across phases.
  4. Evaluate against 4D GT.

This implements a learned-prior reconstruction baseline under a matched supervision budget.
"""

import argparse
import json
import os
import os.path as osp
import pickle
import sys
from typing import Dict

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

if "int" not in np.__dict__:
    np.int = int
if "float" not in np.__dict__:
    np.float = float
if "bool" not in np.__dict__:
    np.bool = bool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TIGRE-2.3", "Python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import time as _time
from tqdm import tqdm

import tigre
from tigre.utilities.geometry import Geometry
import tigre.algorithms as algs
from x2_gaussian.utils.image_utils import metric_vol


# ─── Geometry helpers (shared with run_non_gs_baselines.py) ───

def create_geometry_from_pickle(data: Dict) -> Geometry:
    geo = Geometry()
    geo.nDetector = np.array(data["nDetector"])
    geo.dDetector = np.array(data["dDetector"])
    geo.sDetector = geo.nDetector * geo.dDetector
    geo.nVoxel = np.array(data["nVoxel"])
    geo.dVoxel = np.array(data["dVoxel"])
    geo.sVoxel = geo.nVoxel * geo.dVoxel
    geo.DSD = data["DSD"]
    geo.DSO = data["DSO"]
    geo.offOrigin = np.array(data["offOrigin"])
    geo.offDetector = np.array(data["offDetector"])
    geo.mode = data["mode"]
    geo.accuracy = data.get("accuracy", 0.5)
    return geo


def ensure_angles_radians(angles):
    if np.max(angles) <= 2 * np.pi + 0.1:
        return angles.astype(np.float32)
    return np.deg2rad(angles).astype(np.float32)


def infer_phase_labels(train, num_phases):
    if "phase" in train:
        return np.clip(train["phase"].astype(np.int64), 0, num_phases - 1)
    if "time" in train:
        t = train["time"].astype(np.float32)
        return np.clip((np.clip(t, 0.0, 1.0 - 1e-6) * num_phases).astype(np.int64), 0, num_phases - 1)
    raise KeyError("Neither 'phase' nor 'time' in train split.")


def collect_phase_indices(phase_labels, phase_id, min_views=5):
    idx = np.where(phase_labels == phase_id)[0]
    if len(idx) >= min_views:
        return idx
    near = np.where(np.abs(phase_labels - phase_id) <= 1)[0]
    if len(near) >= min_views:
        return near
    return np.arange(len(phase_labels), dtype=np.int64)


def subset_geometry_by_views(geo, idx, total_views):
    geo_sub = Geometry()
    for name, value in geo.__dict__.items():
        if isinstance(value, np.ndarray):
            if value.ndim >= 1 and value.shape[0] == total_views:
                setattr(geo_sub, name, value[idx].copy())
            else:
                setattr(geo_sub, name, value.copy())
        else:
            setattr(geo_sub, name, value)
    return geo_sub


def normalize_01(v):
    p = np.percentile(v, 99.9)
    if p <= 0:
        return v
    return np.clip(v / p, 0.0, 1.0)


def evaluate_4d_against_gt(vols, data):
    if "image" not in data:
        return {}
    gt = data["image"].astype(np.float32)
    t_eval = min(vols.shape[0], gt.shape[0])
    if t_eval <= 0:
        return {}
    psnr_list, ssim_list = [], []
    for t in range(t_eval):
        p, _ = metric_vol(gt[t], vols[t], "psnr")
        s, _ = metric_vol(gt[t], vols[t], "ssim")
        psnr_list.append(float(p))
        ssim_list.append(float(s))
    return {"psnr3d_mean": float(np.mean(psnr_list)), "ssim3d_mean": float(np.mean(ssim_list))}


# ─── Small UNet for 2D denoising ───

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)


class SmallUNet(nn.Module):
    def __init__(self, base_ch=32):
        super().__init__()
        self.enc1 = DoubleConv(1, base_ch)
        self.enc2 = DoubleConv(base_ch, base_ch * 2)
        self.enc3 = DoubleConv(base_ch * 2, base_ch * 4)
        self.dec2 = DoubleConv(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.dec1 = DoubleConv(base_ch * 2 + base_ch, base_ch)
        self.out_conv = nn.Conv2d(base_ch, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([F.interpolate(e3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1))
        return self.out_conv(d1)


class SliceDataset(Dataset):
    """2D axial slices: noisy input + clean GT."""
    def __init__(self, noisy_vols, gt_vols, noise_sigma=0.05):
        # noisy_vols, gt_vols: [T, D, H, W]
        self.pairs = []
        for t in range(gt_vols.shape[0]):
            for z in range(gt_vols.shape[1]):
                self.pairs.append((noisy_vols[t, z], gt_vols[t, z]))
        self.noise_sigma = noise_sigma

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        noisy, clean = self.pairs[idx]
        # Add extra noise augmentation for robustness
        noisy_aug = noisy + np.random.randn(*noisy.shape).astype(np.float32) * self.noise_sigma * 0.5
        noisy_aug = np.clip(noisy_aug, 0.0, 1.0)
        return torch.from_numpy(noisy_aug[None]), torch.from_numpy(clean[None])


def train_denoiser(gt_vols, noisy_vols, num_epochs=30, lr=1e-3, batch_size=16, device="cuda"):
    """Train a small UNet denoiser on 2D slices."""
    print(f"  Training denoiser: {num_epochs} epochs, lr={lr}, bs={batch_size}")
    model = SmallUNet(base_ch=32).to(device)
    ds = SliceDataset(noisy_vols, gt_vols)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)

    for ep in range(num_epochs):
        total_loss = 0.0
        n = 0
        for inp, tgt in dl:
            inp, tgt = inp.to(device), tgt.to(device)
            pred = model(inp)
            loss = F.mse_loss(pred, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * inp.shape[0]
            n += inp.shape[0]
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"    Epoch {ep+1}/{num_epochs}  loss={total_loss/n:.6f}")

    model.eval()
    return model


def denoise_volume_3d(model, vol):
    """Apply 2D denoiser slice-by-slice on a 3D volume (CPU inference)."""
    vol = np.ascontiguousarray(vol, dtype=np.float32)
    out = np.zeros_like(vol)
    with torch.no_grad():
        for z in range(vol.shape[0]):
            slc = np.ascontiguousarray(vol[z:z+1], dtype=np.float32)
            inp = torch.from_numpy(slc).unsqueeze(0)  # [1,1,H,W] on CPU
            pred = model(inp)
            out[z] = pred.squeeze().numpy()
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ─── PnP reconstruction ───

def pnp_reconstruct_phase(projections, angles, geo, model,
                           niter_ossart=5, niter_pnp=10, denoise_weight=0.5,
                           fdk_scale=1.0):
    """PnP: alternate OSSART data-fidelity + learned denoising.
    
    All reconstruction is done in [0,1] space by scaling projections
    by fdk_scale, so OSSART output matches denoiser's training distribution.
    Linear property: proj/s = A * (vol/s).
    """
    proj_scaled = (projections / fdk_scale).astype(np.float32)

    # Initial OSSART reconstruction in [0,1] space
    vol = algs.ossart(
        proj_scaled, geo, angles.astype(np.float32),
        niter=niter_ossart, blocksize=min(10, max(1, projections.shape[0] // 2)),
        verbose=False,
    )
    vol = np.ascontiguousarray(np.clip(vol.astype(np.float32), 0.0, 1.0))

    # PnP iterations: denoise (CPU) → OSSART update (TIGRE CUDA) → blend
    # Everything in [0,1] space, consistent with denoiser training
    for it in tqdm(range(niter_pnp), desc="    PnP iters", leave=False, file=sys.stdout):
        vol_denoised = denoise_volume_3d(model, vol)

        # One more OSSART pass from denoised starting point
        init_vol = np.ascontiguousarray(vol_denoised.copy(), dtype=np.float32)
        vol_data = algs.ossart(
            proj_scaled, geo, angles.astype(np.float32),
            niter=2, blocksize=min(10, max(1, projections.shape[0] // 2)),
            verbose=False, init=init_vol,
        )
        vol_data = np.ascontiguousarray(np.clip(vol_data.astype(np.float32), 0.0, 1.0))

        # Blend data fidelity and denoised
        vol = (1.0 - denoise_weight) * vol_data + denoise_weight * vol_denoised
        vol = np.ascontiguousarray(np.clip(vol, 0.0, 1.0).astype(np.float32))

    return vol


def temporal_tv_refine(vols, weight=0.05, niter=10):
    out = vols.copy()
    if out.shape[0] < 3:
        return out
    for _ in range(niter):
        center = out[1:-1]
        lap_t = out[:-2] - 2.0 * center + out[2:]
        out[1:-1] = center + weight * lap_t
    return out


# ─── Main ───

def main():
    parser = argparse.ArgumentParser(description="PnP-UNet baseline for 4D CT")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_phases", type=int, default=10)
    parser.add_argument("--min_views_per_phase", type=int, default=5)
    # Denoiser training
    parser.add_argument("--denoiser_epochs", type=int, default=30)
    parser.add_argument("--denoiser_lr", type=float, default=1e-3)
    parser.add_argument("--denoiser_bs", type=int, default=16)
    # PnP
    parser.add_argument("--pnp_ossart_niter", type=int, default=5)
    parser.add_argument("--pnp_niter", type=int, default=8)
    parser.add_argument("--pnp_denoise_weight", type=float, default=0.5)
    # Temporal
    parser.add_argument("--temporal_tv_weight", type=float, default=0.05)
    parser.add_argument("--temporal_tv_iter", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    # Cross-case training: use OTHER cases' GT for denoiser training
    parser.add_argument("--train_pickles", type=str, nargs="+", default=None,
                        help="Pickle files of OTHER cases for denoiser training. "
                             "If not set, uses same-case GT (original behavior).")
    args = parser.parse_args()

    print("=" * 70)
    print("PnP-UNet Baseline for 4D CT Reconstruction")
    print("=" * 70)

    with open(args.input, "rb") as f:
        data = pickle.load(f)

    geo = create_geometry_from_pickle(data)
    train = data["train"]
    projections = train["projections"].astype(np.float32)
    angles = ensure_angles_radians(train["angles"])
    phase_labels = infer_phase_labels(train, args.num_phases)

    total_views = projections.shape[0]

    # ── Step 1: Compute test-case FDK scale (needed for PnP proj scaling) ──
    print("\n[1] Computing test-case FDK scale...")
    test_fdk_vols = []
    for t in range(args.num_phases):
        idx = collect_phase_indices(phase_labels, t, args.min_views_per_phase)
        geo_t = subset_geometry_by_views(geo, idx, total_views)
        vol_t = algs.fdk(projections[idx], geo_t, angles[idx], filter="ram_lak")
        vol_t = np.clip(vol_t.astype(np.float32), 0.0, None)
        test_fdk_vols.append(vol_t)
    test_fdk_vols = np.stack(test_fdk_vols, axis=0)
    fdk_scale = float(np.percentile(test_fdk_vols, 99.9))
    if fdk_scale <= 0:
        fdk_scale = float(test_fdk_vols.max()) + 1e-10
    print(f"  Test-case FDK physical scale (99.9th pct): {fdk_scale:.6f}")

    # ── Step 2: Build denoiser training data ──
    if args.train_pickles:
        # Cross-case: use OTHER cases' GT + FDK for denoiser training
        print(f"\n[2] Cross-case denoiser training from {len(args.train_pickles)} external cases")
        # Target slice width = test case's last axis (for consistent batching)
        target_w = data["image"].shape[-1]  # X dim of test case
        print(f"  Target slice width (test case): {target_w}")

        all_noisy_slices, all_gt_slices = [], []
        for pi, tp in enumerate(args.train_pickles):
            print(f"  Loading training case {pi+1}/{len(args.train_pickles)}: {tp}")
            with open(tp, "rb") as f:
                d_ext = pickle.load(f)
            geo_ext = create_geometry_from_pickle(d_ext)
            tr_ext = d_ext["train"]
            proj_ext = tr_ext["projections"].astype(np.float32)
            ang_ext = ensure_angles_radians(tr_ext["angles"])
            pl_ext = infer_phase_labels(tr_ext, args.num_phases)
            gt_ext = d_ext["image"].astype(np.float32)  # [T, Z, Y, X], already [0,1]
            tv_ext = proj_ext.shape[0]
            src_w = gt_ext.shape[-1]
            # Per-phase FDK for this case
            noisy_ext = []
            for t in range(args.num_phases):
                idx_e = collect_phase_indices(pl_ext, t, args.min_views_per_phase)
                geo_et = subset_geometry_by_views(geo_ext, idx_e, tv_ext)
                vol_e = algs.fdk(proj_ext[idx_e], geo_et, ang_ext[idx_e], filter="ram_lak")
                vol_e = np.clip(vol_e.astype(np.float32), 0.0, None)
                noisy_ext.append(vol_e)
            noisy_ext = np.stack(noisy_ext, axis=0)  # [T, Z, Y, X]
            noisy_ext = normalize_01(noisy_ext)  # normalize per-case to [0,1]
            # Collect 2D axial slices; pad/crop X to target_w
            n_z = noisy_ext.shape[1]  # Z slices
            for t in range(args.num_phases):
                for z in range(n_z):
                    ns = noisy_ext[t, z]  # [Y, X_src]
                    gs = gt_ext[t, z]     # [Y, X_src]
                    # Pad or crop last axis to target_w
                    if src_w < target_w:
                        pad = target_w - src_w
                        ns = np.pad(ns, ((0, 0), (pad // 2, pad - pad // 2)))
                        gs = np.pad(gs, ((0, 0), (pad // 2, pad - pad // 2)))
                    elif src_w > target_w:
                        off = (src_w - target_w) // 2
                        ns = ns[:, off:off + target_w]
                        gs = gs[:, off:off + target_w]
                    all_noisy_slices.append(ns)
                    all_gt_slices.append(gs)
            del d_ext, proj_ext, noisy_ext, gt_ext
            print(f"    Collected slices so far: {len(all_gt_slices)}")
        # Build dataset from collected slices
        print(f"  Total training slices: {len(all_gt_slices)}")
        noisy_arr = np.stack(all_noisy_slices, axis=0)  # [N, Y, X]
        gt_arr = np.stack(all_gt_slices, axis=0)        # [N, Y, X]
        # Reshape to fake [T=1, Z=N, Y, X] for SliceDataset compatibility
        noisy_vols = noisy_arr[np.newaxis]  # [1, N, Y, X]
        gt_vols = gt_arr[np.newaxis]        # [1, N, Y, X]
        del all_noisy_slices, all_gt_slices, noisy_arr, gt_arr
    else:
        # Same-case: use test case's own GT + FDK (original behavior)
        print("\n[2] Same-case denoiser training (test-case GT)")
        noisy_vols = normalize_01(test_fdk_vols)
        gt_vols = data["image"].astype(np.float32)

    print(f"  Denoiser training data: noisy {noisy_vols.shape}, gt {gt_vols.shape}")
    model = train_denoiser(
        gt_vols, noisy_vols,
        num_epochs=args.denoiser_epochs, lr=args.denoiser_lr,
        batch_size=args.denoiser_bs, device=args.device,
    )
    del noisy_vols, gt_vols, test_fdk_vols

    # ── Step 3: PnP reconstruction per phase ──
    # Move model to CPU to avoid TIGRE/PyTorch CUDA conflicts
    model = model.cpu()
    print("\n[3] PnP reconstruction per phase (denoiser on CPU)...")
    pnp_vols = []
    t0_pnp = _time.time()
    for t in tqdm(range(args.num_phases), desc="  Phases", file=sys.stdout):
        idx = collect_phase_indices(phase_labels, t, args.min_views_per_phase)
        geo_t = subset_geometry_by_views(geo, idx, total_views)
        tqdm.write(f"  Phase {t}: {len(idx)} views")
        vol_t = pnp_reconstruct_phase(
            projections[idx], angles[idx], geo_t, model,
            niter_ossart=args.pnp_ossart_niter,
            niter_pnp=args.pnp_niter,
            denoise_weight=args.pnp_denoise_weight,
            fdk_scale=fdk_scale,
        )
        pnp_vols.append(vol_t)
        elapsed = _time.time() - t0_pnp
        per_phase = elapsed / (t + 1)
        eta = per_phase * (args.num_phases - t - 1)
        tqdm.write(f"    Phase {t} done in {per_phase:.1f}s/phase, ETA remaining: {eta/60:.1f} min")

    pnp_vols = np.stack(pnp_vols, axis=0)

    # ── Step 4: Temporal TV ──
    print("\n[4] Temporal TV refinement...")
    pnp_vols = temporal_tv_refine(pnp_vols, weight=args.temporal_tv_weight, niter=args.temporal_tv_iter)
    pnp_vols = normalize_01(pnp_vols)

    # ── Step 5: Evaluate ──
    metrics = evaluate_4d_against_gt(pnp_vols, data)
    if metrics:
        print(f"\n  PSNR3D={metrics['psnr3d_mean']:.3f}, SSIM3D={metrics['ssim3d_mean']:.3f}")

    # ── Save ──
    os.makedirs(args.output_dir, exist_ok=True)
    np.save(osp.join(args.output_dir, "pnp_unet_volumes.npy"), pnp_vols)
    meta = {
        "method": "pnp_unet_ossart_learned_denoiser",
        "description": "PnP: OSSART data-fidelity + trained UNet denoiser prior (same GT supervision as GNO)",
        "denoiser_epochs": args.denoiser_epochs,
        "pnp_niter": args.pnp_niter,
        "pnp_denoise_weight": args.pnp_denoise_weight,
        "metrics": metrics,
    }
    with open(osp.join(args.output_dir, "pnp_unet_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n  Saved to {args.output_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
