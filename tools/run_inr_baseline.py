"""
Experiment B: 4D Physics-Informed Neural Field (INR) for CT Reconstruction.

Two-stage pipeline:
  Stage 1: Per-phase OSSART-TV reconstruction from projections (physics-based).
  Stage 2: Fit a 4D coordinate-based MLP with Fourier encoding to the noisy
           per-phase volumes. The INR acts as a continuous regularizer via
           spectral bias + explicit 3D TV + temporal coherence.
  (Optional) Stage 3: Projection-consistency refinement via TIGRE Ax/Atb.

Uses ONLY the same projection data as LEO/X2 (no GT supervision).
Implements a continuous physics-informed neural-field baseline beyond Gaussian Splatting.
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

import tigre
from tigre.utilities.geometry import Geometry
import tigre.algorithms as algs
from x2_gaussian.utils.image_utils import metric_vol


# ─── Geometry helpers ───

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


# ─── Stage 1: Per-phase OSSART-TV reconstruction ───

def reconstruct_per_phase(data, geo, args):
    """Per-phase OSSART-TV reconstruction from projections."""
    train = data["train"]
    projections = train["projections"].astype(np.float32)
    angles = ensure_angles_radians(train["angles"])
    phase_labels = infer_phase_labels(train, args.num_phases)

    total_views = projections.shape[0]
    vols = []
    for t in range(args.num_phases):
        idx = collect_phase_indices(phase_labels, t, args.min_views_per_phase)
        geo_t = subset_geometry_by_views(geo, idx, total_views)
        print(f"    Phase {t}: {len(idx)} views")
        vol_t = algs.ossart_tv(
            projections[idx], geo_t, angles[idx],
            niter=args.recon_niter,
            blocksize=min(10, max(1, len(idx) // 2)),
            tvlambda=args.recon_tvlambda,
            tviter=args.recon_tviter,
            verbose=False,
        )
        vol_t = np.clip(vol_t.astype(np.float32), 0.0, None)
        vols.append(vol_t)
    vols = np.stack(vols, axis=0)  # [T, D, H, W]
    vols = normalize_01(vols)
    return vols


# ─── Fourier Feature INR ───

class FourierFeatureINR(nn.Module):
    """4D coordinate-based MLP: (x, y, z, t) -> density."""
    def __init__(self, num_frequencies=8, hidden_dim=256, num_layers=6):
        super().__init__()
        self.num_frequencies = num_frequencies
        input_dim = 4 + 4 * 2 * num_frequencies

        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        for i in range(num_layers - 2):
            if i == (num_layers - 2) // 2:
                # Skip connection: concat input features
                layers.append(nn.Linear(hidden_dim + input_dim, hidden_dim))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(hidden_dim, 1))

        self.layers = nn.ModuleList(layers)
        self.skip_at = 2 + ((num_layers - 2) // 2) * 2  # index of skip layer

        freqs = 2.0 ** torch.linspace(0, num_frequencies - 1, num_frequencies)
        self.register_buffer("freqs", freqs)

    def positional_encoding(self, coords):
        encoded = [coords]
        for f in self.freqs:
            encoded.append(torch.sin(f * math.pi * coords))
            encoded.append(torch.cos(f * math.pi * coords))
        return torch.cat(encoded, dim=-1)

    def forward(self, coords):
        """coords: [N, 4] in [-1, 1]. Returns [N, 1]."""
        pe = self.positional_encoding(coords)
        h = pe
        for i, layer in enumerate(self.layers):
            if i == self.skip_at:
                h = torch.cat([h, pe], dim=-1)
            h = layer(h)
        return torch.sigmoid(h)


def query_volume(model, nVoxel, t_val, device="cuda", chunk_size=131072):
    """Query INR for a full 3D volume at normalized time t_val."""
    D, H, W = nVoxel
    zz = torch.linspace(-1, 1, D, device=device)
    yy = torch.linspace(-1, 1, H, device=device)
    xx = torch.linspace(-1, 1, W, device=device)
    grid_z, grid_y, grid_x = torch.meshgrid(zz, yy, xx, indexing="ij")
    t_coord = torch.full_like(grid_z, t_val)
    coords = torch.stack([grid_x, grid_y, grid_z, t_coord], dim=-1).reshape(-1, 4)

    densities = []
    for i in range(0, coords.shape[0], chunk_size):
        with torch.no_grad():
            d = model(coords[i:i+chunk_size])
        densities.append(d)
    return torch.cat(densities, 0).reshape(D, H, W).cpu().numpy().astype(np.float32)


# ─── Stage 2: Fit INR to noisy recons ───

def train_inr(noisy_vols, data, args):
    """Train 4D INR to fit noisy per-phase volumes with TV + temporal regularization."""
    device = args.device
    T, D, H, W = noisy_vols.shape
    nVoxel = (D, H, W)

    # Put target volumes on GPU as a tensor for fast sampling
    target = torch.from_numpy(noisy_vols).to(device)  # [T, D, H, W]

    model = FourierFeatureINR(
        num_frequencies=args.num_frequencies,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.niter)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"\n  INR: {num_params} params")
    print(f"  Volume: {T}x{D}x{H}x{W}, training for {args.niter} iters...")

    # Precompute normalized coordinate grids
    zz = torch.linspace(-1, 1, D, device=device)
    yy = torch.linspace(-1, 1, H, device=device)
    xx = torch.linspace(-1, 1, W, device=device)

    for it in range(args.niter):
        # Random phase
        t_idx = np.random.randint(0, T)
        t_val = (2.0 * t_idx / (T - 1) - 1.0) if T > 1 else 0.0

        # Sample random spatial coordinates (subsampling for speed)
        n_pts = args.pts_per_iter
        zi = torch.randint(0, D, (n_pts,), device=device)
        yi = torch.randint(0, H, (n_pts,), device=device)
        xi = torch.randint(0, W, (n_pts,), device=device)

        coords = torch.stack([xx[xi], yy[yi], zz[zi],
                              torch.full((n_pts,), t_val, device=device)], dim=-1)

        # Target density at sampled points
        tgt = target[t_idx, zi, yi, xi].unsqueeze(-1)  # [n_pts, 1]

        pred = model(coords)  # [n_pts, 1]
        mse_loss = F.mse_loss(pred, tgt)

        # TV loss: query a small random sub-volume for spatial smoothness
        tv_loss = torch.tensor(0.0, device=device)
        if args.lambda_tv > 0:
            # Sample a small 3D patch for TV
            ps = args.tv_patch_size
            z0 = np.random.randint(0, max(1, D - ps))
            y0 = np.random.randint(0, max(1, H - ps))
            x0 = np.random.randint(0, max(1, W - ps))
            pz = torch.linspace(zz[z0].item(), zz[min(z0+ps, D-1)].item(), ps, device=device)
            py = torch.linspace(yy[y0].item(), yy[min(y0+ps, H-1)].item(), ps, device=device)
            px = torch.linspace(xx[x0].item(), xx[min(x0+ps, W-1)].item(), ps, device=device)
            gz, gy, gx = torch.meshgrid(pz, py, px, indexing="ij")
            tc = torch.full_like(gz, t_val)
            patch_coords = torch.stack([gx, gy, gz, tc], dim=-1).reshape(-1, 4)
            patch_den = model(patch_coords).reshape(ps, ps, ps)
            dz = torch.abs(patch_den[1:] - patch_den[:-1]).mean()
            dy = torch.abs(patch_den[:, 1:] - patch_den[:, :-1]).mean()
            dx = torch.abs(patch_den[:, :, 1:] - patch_den[:, :, :-1]).mean()
            tv_loss = dz + dy + dx

        # Temporal coherence: query same spatial points at neighboring time
        temp_loss = torch.tensor(0.0, device=device)
        if args.lambda_temporal > 0 and T > 1:
            t_nb = t_idx + np.random.choice([-1, 1])
            t_nb = max(0, min(T - 1, t_nb))
            t_val_nb = (2.0 * t_nb / (T - 1) - 1.0) if T > 1 else 0.0
            coords_nb = coords.clone()
            coords_nb[:, 3] = t_val_nb
            pred_nb = model(coords_nb)
            tgt_nb = target[t_nb, zi, yi, xi].unsqueeze(-1)
            temp_loss = F.mse_loss(pred_nb, tgt_nb)

        total_loss = mse_loss + args.lambda_tv * tv_loss + args.lambda_temporal * temp_loss

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if (it + 1) % args.log_every == 0 or it == 0:
            print(f"    ITER {it+1}/{args.niter}  mse={mse_loss.item():.6f}  "
                  f"tv={tv_loss.item():.6f}  temp={temp_loss.item():.6f}  "
                  f"total={total_loss.item():.6f}")

        if (it + 1) % args.eval_every == 0:
            vols = extract_all_volumes(model, nVoxel, T, device)
            vols = normalize_01(vols)
            metrics = evaluate_4d_against_gt(vols, data)
            if metrics:
                print(f"    [EVAL] PSNR3D={metrics['psnr3d_mean']:.3f}, "
                      f"SSIM3D={metrics['ssim3d_mean']:.3f}")

    return model


def extract_all_volumes(model, nVoxel, num_phases, device):
    vols = []
    for t in range(num_phases):
        t_val = (2.0 * t / (num_phases - 1) - 1.0) if num_phases > 1 else 0.0
        vol = query_volume(model, nVoxel, t_val, device)
        vols.append(vol)
    return np.stack(vols, axis=0)


def main():
    parser = argparse.ArgumentParser(description="4D INR baseline for CT")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_phases", type=int, default=10)
    parser.add_argument("--min_views_per_phase", type=int, default=5)
    # Stage 1: per-phase OSSART-TV
    parser.add_argument("--recon_niter", type=int, default=20)
    parser.add_argument("--recon_tvlambda", type=float, default=30.0)
    parser.add_argument("--recon_tviter", type=int, default=30)
    # INR architecture
    parser.add_argument("--num_frequencies", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=6)
    # Training
    parser.add_argument("--niter", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--pts_per_iter", type=int, default=65536)
    parser.add_argument("--lambda_tv", type=float, default=0.01)
    parser.add_argument("--lambda_temporal", type=float, default=0.1)
    parser.add_argument("--tv_patch_size", type=int, default=32)
    parser.add_argument("--log_every", type=int, default=200)
    parser.add_argument("--eval_every", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    print("=" * 70)
    print("4D Physics-Informed INR Baseline for CT Reconstruction")
    print("=" * 70)

    with open(args.input, "rb") as f:
        data = pickle.load(f)
    geo = create_geometry_from_pickle(data)

    # Stage 1: physics-based per-phase reconstruction
    print("\n[Stage 1] Per-phase OSSART-TV reconstruction...")
    noisy_vols = reconstruct_per_phase(data, geo, args)
    print(f"  Noisy vols shape: {noisy_vols.shape}")
    noisy_metrics = evaluate_4d_against_gt(noisy_vols, data)
    if noisy_metrics:
        print(f"  Noisy recon PSNR3D={noisy_metrics['psnr3d_mean']:.3f}, "
              f"SSIM3D={noisy_metrics['ssim3d_mean']:.3f}")

    # Stage 2: fit INR
    print("\n[Stage 2] Training 4D INR...")
    nVoxel = tuple(geo.nVoxel.astype(int))
    model = train_inr(noisy_vols, data, args)

    # Extract final volumes
    print("\n[Final] Extracting 4D volumes...")
    vols = extract_all_volumes(model, nVoxel, args.num_phases, args.device)
    vols = normalize_01(vols)

    metrics = evaluate_4d_against_gt(vols, data)
    if metrics:
        print(f"\n  Final PSNR3D={metrics['psnr3d_mean']:.3f}, SSIM3D={metrics['ssim3d_mean']:.3f}")

    os.makedirs(args.output_dir, exist_ok=True)
    np.save(osp.join(args.output_dir, "inr_4d_volumes.npy"), vols)
    np.save(osp.join(args.output_dir, "inr_noisy_recon_volumes.npy"), noisy_vols)
    torch.save(model.state_dict(), osp.join(args.output_dir, "inr_model.pth"))
    meta = {
        "method": "4d_inr_fourier_feature_mlp",
        "description": "Physics-informed 4D INR: OSSART-TV recon -> Fourier-MLP fitting with TV+temporal reg, no GT supervision",
        "num_frequencies": args.num_frequencies,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "niter": args.niter,
        "lambda_tv": args.lambda_tv,
        "lambda_temporal": args.lambda_temporal,
        "noisy_recon_metrics": noisy_metrics,
        "final_metrics": metrics,
    }
    with open(osp.join(args.output_dir, "inr_4d_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n  Saved to {args.output_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
