"""
Run non-GS strong baselines on 4D sparse-view pickle data.

Baselines:
1) Classical iterative + explicit prior:
   - Per-phase OS-ASD-POCS reconstruction (TIGRE)
   - Temporal TV refinement across phases (simple 4DTV proxy)

2) Low-rank / temporal prior:
   - Per-phase base reconstruction (FDK or OSSART-TV)
   - L+S decomposition via robust PCA (RPCA)
   - Optional temporal smoothing on sparse component

Example:
  python tools/run_non_gs_baselines.py \
    --input data/dir_4d_case2_sparse50.pickle \
    --output_dir output/non_gs_case2 \
    --method all
"""

import argparse
import json
import os
import os.path as osp
import pickle
import sys
from typing import Dict, List

import numpy as np

# Add repo root to path for local package imports
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Compatibility for legacy TIGRE code on NumPy>=1.24
if "int" not in np.__dict__:
    np.int = int
if "float" not in np.__dict__:
    np.float = float
if "bool" not in np.__dict__:
    np.bool = bool

# Add TIGRE to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TIGRE-2.3", "Python"))

import tigre  # noqa: F401
from tigre.utilities.geometry import Geometry
import tigre.algorithms as algs
from x2_gaussian.utils.image_utils import metric_vol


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


def ensure_angles_radians(angles: np.ndarray) -> np.ndarray:
    if np.max(angles) <= 2 * np.pi + 0.1:
        return angles.astype(np.float32)
    return np.deg2rad(angles).astype(np.float32)


def infer_phase_labels(train: Dict, num_phases: int) -> np.ndarray:
    if "phase" in train:
        phase = train["phase"].astype(np.int64)
        return np.clip(phase, 0, num_phases - 1)
    if "time" in train:
        time = train["time"].astype(np.float32)
        phase = (np.clip(time, 0.0, 1.0 - 1e-6) * num_phases).astype(np.int64)
        return np.clip(phase, 0, num_phases - 1)
    raise KeyError("Neither 'phase' nor 'time' found in train split.")


def collect_phase_indices(phase_labels: np.ndarray, phase_id: int, min_views: int) -> np.ndarray:
    idx = np.where(phase_labels == phase_id)[0]
    if len(idx) >= min_views:
        return idx

    # Fallback: include neighboring phases if current phase is too sparse
    near = np.where(np.abs(phase_labels - phase_id) <= 1)[0]
    if len(near) >= min_views:
        return near

    # Last fallback: use all views
    return np.arange(len(phase_labels), dtype=np.int64)


def subset_geometry_by_views(geo: Geometry, idx: np.ndarray, total_views: int) -> Geometry:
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


def temporal_tv_refine(vols: np.ndarray, weight: float = 0.05, niter: int = 10) -> np.ndarray:
    # vols: [T, D, H, W]
    out = vols.copy()
    if out.shape[0] < 3 or weight <= 0 or niter <= 0:
        return out

    for _ in range(niter):
        center = out[1:-1]
        lap_t = out[:-2] - 2.0 * center + out[2:]
        out[1:-1] = center + weight * lap_t
    return out


def robust_pca_lps(
    x: np.ndarray,
    max_iter: int = 100,
    lambda_sparse: float = 0.02,
    tol: float = 1e-4,
) -> (np.ndarray, np.ndarray):
    # x: [num_voxels, T]
    m, n = x.shape
    norm_x = np.linalg.norm(x, ord="fro") + 1e-8

    # PCP / IALM
    mu = (m * n) / (4.0 * np.sum(np.abs(x)) + 1e-8)
    lam = lambda_sparse / np.sqrt(max(m, n))

    l = np.zeros_like(x, dtype=np.float32)
    s = np.zeros_like(x, dtype=np.float32)
    y = np.zeros_like(x, dtype=np.float32)

    for _ in range(max_iter):
        # L update: singular value thresholding
        u, sigma, vt = np.linalg.svd(x - s + (1.0 / mu) * y, full_matrices=False)
        sigma_th = np.maximum(sigma - 1.0 / mu, 0.0)
        l = (u * sigma_th) @ vt

        # S update: soft thresholding
        temp = x - l + (1.0 / mu) * y
        s = np.sign(temp) * np.maximum(np.abs(temp) - lam / mu, 0.0)

        # Dual update
        z = x - l - s
        y = y + mu * z

        rel_err = np.linalg.norm(z, ord="fro") / norm_x
        if rel_err < tol:
            break

    return l.astype(np.float32), s.astype(np.float32)


def smooth_sparse_temporal(s: np.ndarray, alpha: float = 0.1, niter: int = 5) -> np.ndarray:
    # s: [num_voxels, T]
    out = s.copy()
    if out.shape[1] < 3 or alpha <= 0 or niter <= 0:
        return out

    for _ in range(niter):
        center = out[:, 1:-1]
        lap_t = out[:, :-2] - 2.0 * center + out[:, 2:]
        out[:, 1:-1] = center + alpha * lap_t
    return out


def reconstruct_phase_os_asd_pocs(
    projections: np.ndarray,
    angles: np.ndarray,
    geo: Geometry,
    niter: int,
    tviter: int,
    blocksize: int,
    alpha: float,
    lmbda: float,
    lmbda_red: float,
    rmax: float,
) -> np.ndarray:
    vol = algs.os_asd_pocs(
        projections.astype(np.float32),
        geo,
        angles.astype(np.float32),
        niter,
        tviter=tviter,
        alpha=alpha,
        lmbda=lmbda,
        lmbda_red=lmbda_red,
        rmax=rmax,
        blocksize=blocksize,
        verbose=False,
    )
    return np.clip(vol.astype(np.float32), 0.0, None)


def reconstruct_phase_ossart_tv(
    projections: np.ndarray,
    angles: np.ndarray,
    geo: Geometry,
    niter: int,
    blocksize: int,
    tvlambda: float,
    tviter: int,
) -> np.ndarray:
    vol = algs.ossart_tv(
        projections.astype(np.float32),
        geo,
        angles.astype(np.float32),
        niter,
        blocksize=blocksize,
        tvlambda=tvlambda,
        tviter=tviter,
        verbose=False,
    )
    return np.clip(vol.astype(np.float32), 0.0, None)


def reconstruct_phase_base(projections: np.ndarray, angles: np.ndarray, geo: Geometry, mode: str, niter: int) -> np.ndarray:
    if mode == "fdk":
        vol = algs.fdk(projections.astype(np.float32), geo, angles.astype(np.float32), filter="ram_lak")
    elif mode == "ossart_tv":
        vol = algs.ossart_tv(
            projections.astype(np.float32),
            geo,
            angles.astype(np.float32),
            niter,
            blocksize=10,
            tvlambda=30,
            tviter=30,
            verbose=False,
        )
    else:
        raise ValueError(f"Unknown base mode: {mode}")
    return np.clip(vol.astype(np.float32), 0.0, None)


def normalize_01(vols: np.ndarray) -> np.ndarray:
    p = np.percentile(vols, 99.9)
    if p <= 0:
        return vols
    return np.clip(vols / p, 0.0, 1.0)


def evaluate_4d_against_gt(vols: np.ndarray, data: Dict) -> Dict[str, float]:
    if "image" not in data:
        return {}

    gt = data["image"].astype(np.float32)
    t_eval = min(vols.shape[0], gt.shape[0])
    if t_eval <= 0:
        return {}

    psnr_list = []
    ssim_list = []
    for t in range(t_eval):
        psnr_3d, _ = metric_vol(gt[t], vols[t], "psnr")
        ssim_3d, _ = metric_vol(gt[t], vols[t], "ssim")
        psnr_list.append(float(psnr_3d))
        ssim_list.append(float(ssim_3d))

    return {
        "psnr3d_mean": float(np.mean(psnr_list)),
        "ssim3d_mean": float(np.mean(ssim_list)),
        "num_eval_phases": int(t_eval),
    }


def run_static_upper_baseline(data: Dict, args, geo: Geometry, solver: str) -> (np.ndarray, np.ndarray):
    train = data["train"]
    projections = train["projections"].astype(np.float32)
    angles = ensure_angles_radians(train["angles"])

    if solver == "os_asd_pocs":
        vol_static = reconstruct_phase_os_asd_pocs(
            projections,
            angles,
            geo,
            niter=args.classical_niter,
            tviter=args.classical_tviter,
            blocksize=args.classical_blocksize,
            alpha=args.classical_alpha,
            lmbda=args.classical_lmbda,
            lmbda_red=args.classical_lmbda_red,
            rmax=args.classical_rmax,
        )
    elif solver == "ossart_tv":
        vol_static = reconstruct_phase_ossart_tv(
            projections,
            angles,
            geo,
            niter=args.classical_sart_niter,
            blocksize=args.classical_sart_blocksize,
            tvlambda=args.classical_sart_tvlambda,
            tviter=args.classical_sart_tviter,
        )
    elif solver == "fdk":
        vol_static = reconstruct_phase_base(
            projections,
            angles,
            geo,
            mode="fdk",
            niter=1,
        )
    else:
        raise ValueError(f"Unknown static upper-bound solver: {solver}")

    vol_static = normalize_01(np.clip(vol_static.astype(np.float32), 0.0, None))

    target_t = int(data.get("image", np.zeros((args.num_phases,))).shape[0])
    if target_t <= 0:
        target_t = args.num_phases
    vols_4d = np.repeat(vol_static[None, ...], target_t, axis=0)
    return vol_static.astype(np.float32), vols_4d.astype(np.float32)


def run_classical_baseline(data: Dict, args, geo: Geometry) -> np.ndarray:
    train = data["train"]
    projections = train["projections"].astype(np.float32)
    angles = ensure_angles_radians(train["angles"])
    phase_labels = infer_phase_labels(train, args.num_phases)

    total_views = projections.shape[0]
    vols = []
    for t in range(args.num_phases):
        idx = collect_phase_indices(phase_labels, t, args.min_views_per_phase)
        geo_t = subset_geometry_by_views(geo, idx, total_views)
        vol_t = reconstruct_phase_os_asd_pocs(
            projections[idx],
            angles[idx],
            geo_t,
            niter=args.classical_niter,
            tviter=args.classical_tviter,
            blocksize=args.classical_blocksize,
            alpha=args.classical_alpha,
            lmbda=args.classical_lmbda,
            lmbda_red=args.classical_lmbda_red,
            rmax=args.classical_rmax,
        )
        vols.append(vol_t)

    vols = np.stack(vols, axis=0)  # [T, D, H, W]
    vols = temporal_tv_refine(vols, weight=args.temporal_tv_weight, niter=args.temporal_tv_iter)
    vols = normalize_01(vols)
    return vols.astype(np.float32)


def run_classical_sart_baseline(data: Dict, args, geo: Geometry) -> np.ndarray:
    train = data["train"]
    projections = train["projections"].astype(np.float32)
    angles = ensure_angles_radians(train["angles"])
    phase_labels = infer_phase_labels(train, args.num_phases)

    total_views = projections.shape[0]
    vols = []
    for t in range(args.num_phases):
        idx = collect_phase_indices(phase_labels, t, args.min_views_per_phase)
        geo_t = subset_geometry_by_views(geo, idx, total_views)
        vol_t = reconstruct_phase_ossart_tv(
            projections[idx],
            angles[idx],
            geo_t,
            niter=args.classical_sart_niter,
            blocksize=args.classical_sart_blocksize,
            tvlambda=args.classical_sart_tvlambda,
            tviter=args.classical_sart_tviter,
        )
        vols.append(vol_t)

    vols = np.stack(vols, axis=0)  # [T, D, H, W]
    vols = temporal_tv_refine(vols, weight=args.temporal_tv_weight, niter=args.temporal_tv_iter)
    vols = normalize_01(vols)
    return vols.astype(np.float32)


def run_lps_baseline(data: Dict, args, geo: Geometry) -> np.ndarray:
    train = data["train"]
    projections = train["projections"].astype(np.float32)
    angles = ensure_angles_radians(train["angles"])
    phase_labels = infer_phase_labels(train, args.num_phases)

    total_views = projections.shape[0]
    base_vols = []
    for t in range(args.num_phases):
        idx = collect_phase_indices(phase_labels, t, args.min_views_per_phase)
        geo_t = subset_geometry_by_views(geo, idx, total_views)
        vol_t = reconstruct_phase_base(
            projections[idx],
            angles[idx],
            geo_t,
            mode=args.lps_base_mode,
            niter=args.lps_base_niter,
        )
        base_vols.append(vol_t)

    base_vols = np.stack(base_vols, axis=0).astype(np.float32)  # [T, D, H, W]
    t, d, h, w = base_vols.shape
    x = base_vols.reshape(t, -1).T  # [voxels, T]

    l, s = robust_pca_lps(
        x,
        max_iter=args.lps_rpca_iters,
        lambda_sparse=args.lps_lambda_sparse,
        tol=args.lps_tol,
    )

    s = smooth_sparse_temporal(s, alpha=args.lps_temporal_alpha, niter=args.lps_temporal_iters)
    x_hat = l + s

    vols = x_hat.T.reshape(t, d, h, w)
    vols = normalize_01(np.clip(vols, 0.0, None))
    return vols.astype(np.float32)


def save_outputs(vols: np.ndarray, out_dir: str, name: str, meta: Dict):
    os.makedirs(out_dir, exist_ok=True)
    np.save(osp.join(out_dir, f"{name}_volumes.npy"), vols)

    # Also save per-phase files for easy downstream metric scripts
    per_phase_dir = osp.join(out_dir, f"{name}_per_phase")
    os.makedirs(per_phase_dir, exist_ok=True)
    for t in range(vols.shape[0]):
        np.save(osp.join(per_phase_dir, f"vol_pred_T{t}.npy"), vols[t])

    with open(osp.join(out_dir, f"{name}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run classical and low-rank non-Gaussian baseline reconstructions")
    parser.add_argument("--input", type=str, required=True, help="Path to 4D pickle")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--method",
        type=str,
        default="all",
        choices=["classical", "classical_sart", "lps", "static_upper", "static_upper_sart", "all"],
    )

    parser.add_argument("--num_phases", type=int, default=10)
    parser.add_argument("--min_views_per_phase", type=int, default=8)

    # Classical iterative + explicit prior
    parser.add_argument("--classical_niter", type=int, default=20)
    parser.add_argument("--classical_tviter", type=int, default=20)
    parser.add_argument("--classical_blocksize", type=int, default=10)
    parser.add_argument("--classical_alpha", type=float, default=0.002)
    parser.add_argument("--classical_lmbda", type=float, default=1.0)
    parser.add_argument("--classical_lmbda_red", type=float, default=0.995)
    parser.add_argument("--classical_rmax", type=float, default=0.94)
    parser.add_argument("--temporal_tv_weight", type=float, default=0.05)
    parser.add_argument("--temporal_tv_iter", type=int, default=10)

    # Classical strong variant: OSSART-TV (SART-TV style) + temporal TV
    parser.add_argument("--classical_sart_niter", type=int, default=20)
    parser.add_argument("--classical_sart_blocksize", type=int, default=10)
    parser.add_argument("--classical_sart_tvlambda", type=float, default=30.0)
    parser.add_argument("--classical_sart_tviter", type=int, default=30)

    # L+S / temporal prior baseline
    parser.add_argument("--lps_base_mode", type=str, default="fdk", choices=["fdk", "ossart_tv"])
    parser.add_argument("--lps_base_niter", type=int, default=20)
    parser.add_argument("--lps_rpca_iters", type=int, default=80)
    parser.add_argument("--lps_lambda_sparse", type=float, default=0.02)
    parser.add_argument("--lps_tol", type=float, default=1e-4)
    parser.add_argument("--lps_temporal_alpha", type=float, default=0.1)
    parser.add_argument("--lps_temporal_iters", type=int, default=5)

    args = parser.parse_args()

    print("=" * 70)
    print("Running non-GS baselines")
    print("=" * 70)
    print(f"Input: {args.input}")
    print(f"Output dir: {args.output_dir}")
    print(f"Method: {args.method}")

    with open(args.input, "rb") as f:
        data = pickle.load(f)

    geo = create_geometry_from_pickle(data)

    common_meta = {
        "input": args.input,
        "num_phases": args.num_phases,
        "min_views_per_phase": args.min_views_per_phase,
    }

    if args.method in ["classical", "all"]:
        print("\n[1/2] Classical iterative + explicit prior (OS-ASD-POCS + temporal TV)")
        vols_classical = run_classical_baseline(data, args, geo)
        meta = dict(common_meta)
        meta.update(
            {
                "method": "classical_os_asd_pocs_temporal_tv",
                "classical_niter": args.classical_niter,
                "classical_tviter": args.classical_tviter,
                "classical_blocksize": args.classical_blocksize,
                "temporal_tv_weight": args.temporal_tv_weight,
                "temporal_tv_iter": args.temporal_tv_iter,
            }
        )
        save_outputs(vols_classical, args.output_dir, "baseline_classical", meta)
        print(f"  Saved: {osp.join(args.output_dir, 'baseline_classical_volumes.npy')}")

    if args.method in ["classical_sart", "all"]:
        print("\n[2/3] Classical strong variant (OSSART-TV + temporal TV)")
        vols_classical_sart = run_classical_sart_baseline(data, args, geo)
        meta = dict(common_meta)
        meta.update(
            {
                "method": "classical_ossart_tv_temporal_tv",
                "classical_sart_niter": args.classical_sart_niter,
                "classical_sart_blocksize": args.classical_sart_blocksize,
                "classical_sart_tvlambda": args.classical_sart_tvlambda,
                "classical_sart_tviter": args.classical_sart_tviter,
                "temporal_tv_weight": args.temporal_tv_weight,
                "temporal_tv_iter": args.temporal_tv_iter,
            }
        )
        save_outputs(vols_classical_sart, args.output_dir, "baseline_classical_sart", meta)
        print(f"  Saved: {osp.join(args.output_dir, 'baseline_classical_sart_volumes.npy')}")

    if args.method in ["lps", "all"]:
        print("\n[3/3] Low-rank/temporal prior baseline (L+S)")
        vols_lps = run_lps_baseline(data, args, geo)
        meta = dict(common_meta)
        meta.update(
            {
                "method": "baseline_lps",
                "lps_base_mode": args.lps_base_mode,
                "lps_base_niter": args.lps_base_niter,
                "lps_rpca_iters": args.lps_rpca_iters,
                "lps_lambda_sparse": args.lps_lambda_sparse,
                "lps_temporal_alpha": args.lps_temporal_alpha,
                "lps_temporal_iters": args.lps_temporal_iters,
            }
        )
        save_outputs(vols_lps, args.output_dir, "baseline_lps", meta)
        print(f"  Saved: {osp.join(args.output_dir, 'baseline_lps_volumes.npy')}")

    if args.method in ["static_upper"]:
        print("\n[static-upper] Classical static upper bound (OS-ASD-POCS, all views, no phase split)")
        vol_static, vols_static_4d = run_static_upper_baseline(data, args, geo, solver="os_asd_pocs")
        metrics = evaluate_4d_against_gt(vols_static_4d, data)
        meta = dict(common_meta)
        meta.update(
            {
                "method": "classical_static_upper_os_asd_pocs",
                "description": "No phase split; reconstruct one static volume from all train views and repeat across phases",
                "classical_niter": args.classical_niter,
                "classical_tviter": args.classical_tviter,
                "classical_blocksize": args.classical_blocksize,
                "classical_alpha": args.classical_alpha,
                "classical_lmbda": args.classical_lmbda,
                "classical_lmbda_red": args.classical_lmbda_red,
                "classical_rmax": args.classical_rmax,
                "metrics": metrics,
            }
        )
        save_outputs(vols_static_4d, args.output_dir, "baseline_static_upper", meta)
        np.save(osp.join(args.output_dir, "baseline_static_upper_static_volume.npy"), vol_static)
        if metrics:
            print(
                "  Metrics (repeated-static vs 4D GT): "
                f"PSNR3D={metrics['psnr3d_mean']:.3f}, SSIM3D={metrics['ssim3d_mean']:.3f}"
            )
        print(f"  Saved: {osp.join(args.output_dir, 'baseline_static_upper_volumes.npy')}")

    if args.method in ["static_upper_sart"]:
        print("\n[static-upper] Classical static upper bound (OSSART-TV, all views, no phase split)")
        vol_static, vols_static_4d = run_static_upper_baseline(data, args, geo, solver="ossart_tv")
        metrics = evaluate_4d_against_gt(vols_static_4d, data)
        meta = dict(common_meta)
        meta.update(
            {
                "method": "classical_static_upper_ossart_tv",
                "description": "No phase split; reconstruct one static volume from all train views and repeat across phases",
                "classical_sart_niter": args.classical_sart_niter,
                "classical_sart_blocksize": args.classical_sart_blocksize,
                "classical_sart_tvlambda": args.classical_sart_tvlambda,
                "classical_sart_tviter": args.classical_sart_tviter,
                "metrics": metrics,
            }
        )
        save_outputs(vols_static_4d, args.output_dir, "baseline_static_upper_sart", meta)
        np.save(osp.join(args.output_dir, "baseline_static_upper_sart_static_volume.npy"), vol_static)
        if metrics:
            print(
                "  Metrics (repeated-static vs 4D GT): "
                f"PSNR3D={metrics['psnr3d_mean']:.3f}, SSIM3D={metrics['ssim3d_mean']:.3f}"
            )
        print(f"  Saved: {osp.join(args.output_dir, 'baseline_static_upper_sart_volumes.npy')}")

    print("\nDone.")
