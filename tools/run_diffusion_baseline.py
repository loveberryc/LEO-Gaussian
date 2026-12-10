"""
Experiment: Diffusion Prior (DPS/RED-diff style) for 4D CT Reconstruction.

Pipeline:
  1. Train a small DDPM on 2D axial slices from cross-case GT volumes.
  2. Per-phase reconstruction: interleave OSSART data-fidelity with
     diffusion-based denoising (partial reverse sampling from noise level).
  3. Temporal TV post-refinement across phases.
  4. Evaluate against 4D GT.

This provides a diffusion-prior comparison under a cross-case matched supervision budget.
"""

import argparse
import json
import math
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


# ─── Geometry helpers (shared with PnP baseline) ───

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


# ─── Sinusoidal time embedding ───

class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000.0) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


# ─── Time-conditioned UNet for DDPM ───

class TimeDoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x, t_emb):
        h = self.conv1(x)
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        return self.conv2(h)


class DiffusionUNet(nn.Module):
    """Small UNet with sinusoidal time conditioning for DDPM."""
    def __init__(self, base_ch=48, time_dim=128):
        super().__init__()
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )
        self.enc1 = TimeDoubleConv(1, base_ch, time_dim)
        self.enc2 = TimeDoubleConv(base_ch, base_ch * 2, time_dim)
        self.enc3 = TimeDoubleConv(base_ch * 2, base_ch * 4, time_dim)
        self.dec2 = TimeDoubleConv(base_ch * 4 + base_ch * 2, base_ch * 2, time_dim)
        self.dec1 = TimeDoubleConv(base_ch * 2 + base_ch, base_ch, time_dim)
        self.out_conv = nn.Conv2d(base_ch, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x, t):
        # t: [B] integer timesteps
        te = self.time_emb(t)
        e1 = self.enc1(x, te)
        e2 = self.enc2(self.pool(e1), te)
        e3 = self.enc3(self.pool(e2), te)
        d2 = self.dec2(torch.cat([F.interpolate(e3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1), te)
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1), te)
        return self.out_conv(d1)


# ─── Gaussian Diffusion (DDPM) ───

class GaussianDiffusion:
    """Simple DDPM with linear beta schedule."""
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device="cuda"):
        self.T = T
        self.device = device
        betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas.float().to(device)
        self.alphas = alphas.float().to(device)
        self.alphas_cumprod = alphas_cumprod.float().to(device)
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).float().to(device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).float().to(device)
        # For reverse sampling
        self.sqrt_recip_alphas = (1.0 / torch.sqrt(alphas)).float().to(device)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0], dtype=torch.float64), alphas_cumprod[:-1]])
        posterior_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.posterior_var = posterior_var.float().to(device)

    def q_sample(self, x0, t, noise=None):
        """Forward diffusion: add noise at timestep t."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ac = self.sqrt_alphas_cumprod[t]
        sqrt_omac = self.sqrt_one_minus_alphas_cumprod[t]
        if sqrt_ac.dim() == 0:
            sqrt_ac = sqrt_ac.unsqueeze(0)
        if sqrt_omac.dim() == 0:
            sqrt_omac = sqrt_omac.unsqueeze(0)
        while sqrt_ac.dim() < x0.dim():
            sqrt_ac = sqrt_ac.unsqueeze(-1)
            sqrt_omac = sqrt_omac.unsqueeze(-1)
        return sqrt_ac * x0 + sqrt_omac * noise, noise

    def p_sample_step(self, model, x_t, t_idx):
        """One reverse DDPM step: predict noise, compute x_{t-1}."""
        B = x_t.shape[0]
        t_tensor = torch.full((B,), t_idx, device=self.device, dtype=torch.long)
        with torch.no_grad():
            eps_pred = model(x_t, t_tensor)

        beta_t = self.betas[t_idx]
        sqrt_omac_t = self.sqrt_one_minus_alphas_cumprod[t_idx]
        sqrt_recip_a_t = self.sqrt_recip_alphas[t_idx]

        # Mean of p(x_{t-1} | x_t)
        mean = sqrt_recip_a_t * (x_t - beta_t / sqrt_omac_t * eps_pred)

        if t_idx > 0:
            noise = torch.randn_like(x_t)
            sigma = torch.sqrt(self.posterior_var[t_idx])
            return mean + sigma * noise
        else:
            return mean


# ─── DDPM Training Dataset ───

class DiffusionSliceDataset(Dataset):
    """2D clean slices for DDPM training (noise is added on-the-fly)."""
    def __init__(self, gt_slices):
        # gt_slices: [N, H, W] in [0, 1]
        self.slices = gt_slices

    def __len__(self):
        return self.slices.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(self.slices[idx:idx+1].astype(np.float32))  # [1, H, W]


def train_ddpm(gt_slices, diffusion, num_epochs=50, lr=2e-4, batch_size=16, device="cuda"):
    """Train DDPM noise prediction model on clean 2D slices."""
    print(f"  Training DDPM: {num_epochs} epochs, lr={lr}, bs={batch_size}, T={diffusion.T}")
    model = DiffusionUNet(base_ch=48, time_dim=128).to(device)
    ds = DiffusionSliceDataset(gt_slices)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2,
                    pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)

    model.train()
    for ep in range(num_epochs):
        total_loss = 0.0
        n = 0
        for x0 in dl:
            x0 = x0.to(device)
            B = x0.shape[0]
            # Random timestep per sample
            t = torch.randint(0, diffusion.T, (B,), device=device)
            noise = torch.randn_like(x0)
            x_t, _ = diffusion.q_sample(x0, t, noise=noise)
            eps_pred = model(x_t, t)
            loss = F.mse_loss(eps_pred, noise)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * B
            n += B
        sched.step()
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"    Epoch {ep+1}/{num_epochs}  loss={total_loss/n:.6f}")

    model.eval()
    return model


# ─── Diffusion-based volume denoising ───

def diffusion_denoise_volume_3d(model, diffusion, vol, t_start=200):
    """Denoise a 3D volume slice-by-slice using partial reverse diffusion.

    Start from noise level t_start and run reverse to t=0.
    This is the RED-diff / diffusion denoiser approach.
    """
    vol = np.ascontiguousarray(vol, dtype=np.float32)
    out = np.zeros_like(vol)

    with torch.no_grad():
        for z in range(vol.shape[0]):
            slc = torch.from_numpy(vol[z:z+1][np.newaxis]).float()  # [1, 1, H, W]
            # Add noise to level t_start
            noise = torch.randn_like(slc)
            t_tensor = torch.tensor([t_start - 1], dtype=torch.long)
            x_t, _ = diffusion.q_sample(slc, t_tensor, noise=noise)
            # Run reverse from t_start-1 down to 0
            for t_idx in range(t_start - 1, -1, -1):
                x_t = diffusion.p_sample_step(model, x_t, t_idx)
            out[z] = x_t.squeeze().cpu().numpy()

    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ─── DPS-style reconstruction ───

def dps_reconstruct_phase(projections, angles, geo, model, diffusion,
                          niter_ossart=5, niter_outer=8, denoise_weight=0.5,
                          fdk_scale=1.0, t_start=200):
    """DPS-style reconstruction: interleave OSSART + diffusion denoising.

    All reconstruction is done in [0,1] space by scaling projections
    by fdk_scale, so OSSART output matches diffusion model's training distribution.
    """
    proj_scaled = (projections / fdk_scale).astype(np.float32)

    # Initial OSSART reconstruction in [0,1] space
    vol = algs.ossart(
        proj_scaled, geo, angles.astype(np.float32),
        niter=niter_ossart, blocksize=min(10, max(1, projections.shape[0] // 2)),
        verbose=False,
    )
    vol = np.ascontiguousarray(np.clip(vol.astype(np.float32), 0.0, 1.0))

    # Outer iterations: diffusion denoise → OSSART data fidelity → blend
    for it in tqdm(range(niter_outer), desc="    DPS iters", leave=False, file=sys.stdout):
        # Diffusion denoising (CPU to avoid TIGRE/PyTorch CUDA conflict)
        vol_denoised = diffusion_denoise_volume_3d(model, diffusion, vol, t_start=t_start)

        # OSSART data fidelity step from denoised starting point
        init_vol = np.ascontiguousarray(vol_denoised.copy(), dtype=np.float32)
        vol_data = algs.ossart(
            proj_scaled, geo, angles.astype(np.float32),
            niter=2, blocksize=min(10, max(1, projections.shape[0] // 2)),
            verbose=False, init=init_vol,
        )
        vol_data = np.ascontiguousarray(np.clip(vol_data.astype(np.float32), 0.0, 1.0))

        # Blend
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
    parser = argparse.ArgumentParser(description="Diffusion prior baseline for 4D CT")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_phases", type=int, default=10)
    parser.add_argument("--min_views_per_phase", type=int, default=5)
    # DDPM training
    parser.add_argument("--ddpm_epochs", type=int, default=50)
    parser.add_argument("--ddpm_lr", type=float, default=2e-4)
    parser.add_argument("--ddpm_bs", type=int, default=16)
    parser.add_argument("--ddpm_T", type=int, default=1000,
                        help="Number of diffusion timesteps")
    # DPS reconstruction
    parser.add_argument("--dps_ossart_niter", type=int, default=5)
    parser.add_argument("--dps_niter", type=int, default=6,
                        help="Number of outer OSSART+diffusion iterations")
    parser.add_argument("--dps_denoise_weight", type=float, default=0.5)
    parser.add_argument("--dps_t_start", type=int, default=200,
                        help="Noise level for partial reverse diffusion (1-T)")
    # Temporal
    parser.add_argument("--temporal_tv_weight", type=float, default=0.05)
    parser.add_argument("--temporal_tv_iter", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    # Cross-case training
    parser.add_argument("--train_pickles", type=str, nargs="+", default=None,
                        help="Pickle files of OTHER cases for DDPM training.")
    args = parser.parse_args()

    print("=" * 70)
    print("Diffusion Prior (DPS-style) Baseline for 4D CT Reconstruction")
    print("=" * 70)

    with open(args.input, "rb") as f:
        data = pickle.load(f)

    geo = create_geometry_from_pickle(data)
    train = data["train"]
    projections = train["projections"].astype(np.float32)
    angles = ensure_angles_radians(train["angles"])
    phase_labels = infer_phase_labels(train, args.num_phases)

    total_views = projections.shape[0]

    # ── Step 1: Compute test-case FDK scale ──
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
    del test_fdk_vols

    # ── Step 2: Collect training slices ──
    if args.train_pickles:
        print(f"\n[2] Cross-case DDPM training from {len(args.train_pickles)} external cases")
        target_w = data["image"].shape[-1]
        print(f"  Target slice width (test case): {target_w}")

        all_gt_slices = []
        for pi, tp in enumerate(args.train_pickles):
            print(f"  Loading training case {pi+1}/{len(args.train_pickles)}: {tp}")
            with open(tp, "rb") as f:
                d_ext = pickle.load(f)
            gt_ext = d_ext["image"].astype(np.float32)
            src_w = gt_ext.shape[-1]
            n_z = gt_ext.shape[1]
            for t in range(args.num_phases):
                for z in range(n_z):
                    gs = gt_ext[t, z]
                    if src_w < target_w:
                        pad = target_w - src_w
                        gs = np.pad(gs, ((0, 0), (pad // 2, pad - pad // 2)))
                    elif src_w > target_w:
                        off = (src_w - target_w) // 2
                        gs = gs[:, off:off + target_w]
                    all_gt_slices.append(gs)
            del d_ext, gt_ext
            print(f"    Collected slices so far: {len(all_gt_slices)}")
        gt_slices = np.stack(all_gt_slices, axis=0)
        del all_gt_slices
    else:
        print("\n[2] Same-case DDPM training (test-case GT)")
        gt_vols = data["image"].astype(np.float32)
        gt_slices = gt_vols.reshape(-1, gt_vols.shape[2], gt_vols.shape[3])
        del gt_vols

    print(f"  Training slices: {gt_slices.shape}")

    # ── Step 3: Train DDPM ──
    print("\n[3] Training DDPM...")
    diffusion = GaussianDiffusion(T=args.ddpm_T, device=args.device)
    model = train_ddpm(
        gt_slices, diffusion,
        num_epochs=args.ddpm_epochs, lr=args.ddpm_lr,
        batch_size=args.ddpm_bs, device=args.device,
    )
    del gt_slices

    # ── Step 4: DPS reconstruction per phase ──
    # Move model to CPU to avoid TIGRE/PyTorch CUDA conflicts
    model = model.cpu()
    # Also move diffusion buffers to CPU
    diffusion_cpu = GaussianDiffusion(T=args.ddpm_T, device="cpu")

    print(f"\n[4] DPS reconstruction per phase (diffusion on CPU, t_start={args.dps_t_start})...")
    dps_vols = []
    t0 = _time.time()
    for t in tqdm(range(args.num_phases), desc="  Phases", file=sys.stdout):
        idx = collect_phase_indices(phase_labels, t, args.min_views_per_phase)
        geo_t = subset_geometry_by_views(geo, idx, total_views)
        tqdm.write(f"  Phase {t}: {len(idx)} views")
        vol_t = dps_reconstruct_phase(
            projections[idx], angles[idx], geo_t, model, diffusion_cpu,
            niter_ossart=args.dps_ossart_niter,
            niter_outer=args.dps_niter,
            denoise_weight=args.dps_denoise_weight,
            fdk_scale=fdk_scale,
            t_start=args.dps_t_start,
        )
        dps_vols.append(vol_t)
        elapsed = _time.time() - t0
        per_phase = elapsed / (t + 1)
        eta = per_phase * (args.num_phases - t - 1)

        # Per-phase metric against GT
        if "image" in data:
            gt_t = data["image"][t].astype(np.float32)
            vol_t_norm = normalize_01(vol_t.copy())
            p_t, _ = metric_vol(gt_t, vol_t_norm, "psnr")
            s_t, _ = metric_vol(gt_t, vol_t_norm, "ssim")
            tqdm.write(f"    Phase {t} done in {per_phase:.1f}s/phase, ETA {eta/60:.1f} min | PSNR3D={p_t:.3f}, SSIM3D={s_t:.3f}")
        else:
            tqdm.write(f"    Phase {t} done in {per_phase:.1f}s/phase, ETA remaining: {eta/60:.1f} min")

        # Save intermediate volumes after each phase
        os.makedirs(args.output_dir, exist_ok=True)
        np.save(osp.join(args.output_dir, f"diffusion_dps_vol_phase{t}.npy"), vol_t)

    dps_vols = np.stack(dps_vols, axis=0)

    # ── Step 5: Temporal TV ──
    print("\n[5] Temporal TV refinement...")
    dps_vols = temporal_tv_refine(dps_vols, weight=args.temporal_tv_weight, niter=args.temporal_tv_iter)
    dps_vols = normalize_01(dps_vols)

    # ── Step 6: Evaluate ──
    metrics = evaluate_4d_against_gt(dps_vols, data)
    if metrics:
        print(f"\n  PSNR3D={metrics['psnr3d_mean']:.3f}, SSIM3D={metrics['ssim3d_mean']:.3f}")

    # ── Save ──
    os.makedirs(args.output_dir, exist_ok=True)
    np.save(osp.join(args.output_dir, "diffusion_dps_volumes.npy"), dps_vols)
    meta = {
        "method": "diffusion_dps_ossart",
        "description": "DPS-style: OSSART data-fidelity + DDPM diffusion denoising prior (cross-case GT)",
        "ddpm_epochs": args.ddpm_epochs,
        "ddpm_T": args.ddpm_T,
        "dps_niter": args.dps_niter,
        "dps_t_start": args.dps_t_start,
        "dps_denoise_weight": args.dps_denoise_weight,
        "metrics": metrics,
    }
    with open(osp.join(args.output_dir, "diffusion_dps_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n  Saved to {args.output_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
