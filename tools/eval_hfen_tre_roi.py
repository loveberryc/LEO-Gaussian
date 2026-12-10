#!/usr/bin/env python3
"""
Evaluate HFEN / TRE / ROI metrics from saved reconstruction volumes.

Input expected (from training save):
  output/<run_name>/point_cloud/iteration_<iter>/vol_gt_T{0..9}.npy
  output/<run_name>/point_cloud/iteration_<iter>/vol_pred_T{0..9}.npy

TRE / ROI modes:
1) With landmarks: pass --landmarks_path (.npy or .npz), shape [T, N, 3], voxel coords.
2) Without landmarks: auto-select landmarks on GT phase0 (high-gradient points) and
   track on each phase using local template matching. This gives a proxy TRE.
"""

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def load_volumes(point_cloud_iter_dir: str, num_phases: int = 10) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    gt_list: List[np.ndarray] = []
    pr_list: List[np.ndarray] = []
    for t in range(num_phases):
        gt_p = os.path.join(point_cloud_iter_dir, f"vol_gt_T{t}.npy")
        pr_p = os.path.join(point_cloud_iter_dir, f"vol_pred_T{t}.npy")
        if not (os.path.exists(gt_p) and os.path.exists(pr_p)):
            continue
        gt = np.load(gt_p).astype(np.float32)
        pr = np.load(pr_p).astype(np.float32)
        gt_list.append(gt)
        pr_list.append(pr)
    if not gt_list:
        raise FileNotFoundError(f"No vol_gt/vol_pred pairs found under {point_cloud_iter_dir}")
    return gt_list, pr_list


def parse_output_run_name_from_log(log_path: str) -> Optional[str]:
    if not os.path.exists(log_path):
        return None
    pat = re.compile(r"Output folder:\s+\.?/?output/(?P<run>[^\s\[]+)")
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    m = pat.search(txt)
    if m:
        return m.group("run")
    return None


def maybe_resolve_run_dir(run_dir: str, log_dir: Optional[str]) -> str:
    if os.path.isdir(run_dir):
        return run_dir

    base = os.path.basename(run_dir.rstrip("/"))
    if log_dir is None:
        guess = os.path.join("log", f"{base}.log")
    else:
        guess = os.path.join(log_dir, f"{base}.log")

    run_name = parse_output_run_name_from_log(guess)
    if run_name is None:
        return run_dir

    parent = os.path.dirname(run_dir.rstrip("/"))
    resolved = os.path.join(parent if parent else "output", run_name)
    if os.path.isdir(resolved):
        print(f"[Resolve] run_dir '{run_dir}' -> '{resolved}' from log '{guess}'")
        return resolved
    return run_dir


def find_available_iterations(point_cloud_dir: str) -> List[int]:
    if not os.path.isdir(point_cloud_dir):
        return []
    out: List[int] = []
    for name in os.listdir(point_cloud_dir):
        m = re.match(r"iteration_(\d+)$", name)
        if m:
            out.append(int(m.group(1)))
    out.sort()
    return out


def pick_iteration(available: List[int], requested: int) -> int:
    if requested in available:
        return requested
    le = [x for x in available if x <= requested]
    if le:
        return le[-1]
    return available[-1]


def normalize01(v: np.ndarray) -> np.ndarray:
    vmin = float(v.min())
    vmax = float(v.max())
    if vmax - vmin < 1e-8:
        return np.zeros_like(v)
    return (v - vmin) / (vmax - vmin)


def gaussian_kernel1d(sigma: float, radius: Optional[int] = None) -> np.ndarray:
    if radius is None:
        radius = max(1, int(3.0 * sigma + 0.5))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma)).astype(np.float32)
    k /= np.sum(k)
    return k


def convolve1d_reflect(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    pad = len(kernel) // 2
    pad_cfg = [(0, 0)] * arr.ndim
    pad_cfg[axis] = (pad, pad)
    x = np.pad(arr, pad_cfg, mode="reflect")
    x = np.moveaxis(x, axis, 0)
    out = np.empty((arr.shape[axis],) + x.shape[1:], dtype=np.float32)
    for i in range(out.shape[0]):
        sl = x[i : i + len(kernel)]
        out[i] = np.tensordot(kernel, sl, axes=(0, 0))
    out = np.moveaxis(out, 0, axis)
    return out


def gaussian_blur3d(arr: np.ndarray, sigma: float) -> np.ndarray:
    k = gaussian_kernel1d(sigma)
    y = convolve1d_reflect(arr, k, axis=0)
    y = convolve1d_reflect(y, k, axis=1)
    y = convolve1d_reflect(y, k, axis=2)
    return y


def compute_hfen(gt: np.ndarray, pr: np.ndarray, sigma: float = 1.5) -> float:
    gt_n = normalize01(gt)
    pr_n = normalize01(pr)
    hp_gt = gt_n - gaussian_blur3d(gt_n, sigma)
    hp_pr = pr_n - gaussian_blur3d(pr_n, sigma)
    num = np.linalg.norm((hp_gt - hp_pr).ravel())
    den = np.linalg.norm(hp_gt.ravel()) + 1e-8
    return float(num / den)


def gradient_magnitude(v: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(v)
    gy = np.zeros_like(v)
    gz = np.zeros_like(v)
    gx[1:-1] = (v[2:] - v[:-2]) * 0.5
    gy[:, 1:-1] = (v[:, 2:] - v[:, :-2]) * 0.5
    gz[:, :, 1:-1] = (v[:, :, 2:] - v[:, :, :-2]) * 0.5
    return np.sqrt(gx * gx + gy * gy + gz * gz)


def inside_margin(p: np.ndarray, shape: Tuple[int, int, int], margin: int) -> bool:
    return (
        margin <= p[0] < shape[0] - margin
        and margin <= p[1] < shape[1] - margin
        and margin <= p[2] < shape[2] - margin
    )


def non_max_select(points: np.ndarray, scores: np.ndarray, k: int, min_dist: float) -> np.ndarray:
    order = np.argsort(-scores)
    selected = []
    for idx in order:
        p = points[idx]
        ok = True
        for q in selected:
            if np.linalg.norm(p - q) < min_dist:
                ok = False
                break
        if ok:
            selected.append(p)
            if len(selected) >= k:
                break
    if not selected:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(selected, dtype=np.float32)


def auto_landmarks_phase0(gt0: np.ndarray, k: int, patch_radius: int, search_radius: int) -> np.ndarray:
    margin = patch_radius + search_radius + 1
    gmag = gradient_magnitude(normalize01(gt0))
    coords = np.argwhere(gmag > np.percentile(gmag, 97.0))
    if len(coords) == 0:
        coords = np.argwhere(gmag > 0)
    scores = gmag[coords[:, 0], coords[:, 1], coords[:, 2]]
    coords = np.asarray([c for c in coords if inside_margin(c, gt0.shape, margin)], dtype=np.float32)
    if len(coords) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    scores = gmag[coords[:, 0].astype(int), coords[:, 1].astype(int), coords[:, 2].astype(int)]
    return non_max_select(coords, scores, k=k, min_dist=float(2 * patch_radius + 2))


def get_patch(v: np.ndarray, c: np.ndarray, r: int) -> np.ndarray:
    x, y, z = [int(round(float(t))) for t in c]
    return v[x - r : x + r + 1, y - r : y + r + 1, z - r : z + r + 1]


def match_patch(
    template: np.ndarray,
    target: np.ndarray,
    center_guess: np.ndarray,
    patch_radius: int,
    search_radius: int,
) -> np.ndarray:
    cg = np.asarray(center_guess, dtype=np.float32)
    best = None
    best_score = 1e30
    for dx in range(-search_radius, search_radius + 1):
        for dy in range(-search_radius, search_radius + 1):
            for dz in range(-search_radius, search_radius + 1):
                c = cg + np.array([dx, dy, dz], dtype=np.float32)
                if not inside_margin(c, target.shape, patch_radius + 1):
                    continue
                p = get_patch(target, c, patch_radius)
                if p.shape != template.shape:
                    continue
                ssd = float(np.mean((p - template) ** 2))
                if ssd < best_score:
                    best_score = ssd
                    best = c
    if best is None:
        return cg
    return best


def load_landmarks(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        pts = np.load(path)
    else:
        data = np.load(path)
        if "landmarks" in data:
            pts = data["landmarks"]
        elif "points" in data:
            pts = data["points"]
        else:
            k = list(data.keys())[0]
            pts = data[k]
    pts = np.asarray(pts, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[-1] != 3:
        raise ValueError(f"Landmarks must be [T, N, 3], got {pts.shape}")
    return pts


def build_sphere_mask(shape: Tuple[int, int, int], centers: np.ndarray, radius: float) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    rr = int(math.ceil(radius))
    for c in centers:
        cx, cy, cz = [int(round(float(v))) for v in c]
        x0, x1 = max(0, cx - rr), min(shape[0], cx + rr + 1)
        y0, y1 = max(0, cy - rr), min(shape[1], cy + rr + 1)
        z0, z1 = max(0, cz - rr), min(shape[2], cz + rr + 1)
        if x0 >= x1 or y0 >= y1 or z0 >= z1:
            continue
        xx, yy, zz = np.ogrid[x0:x1, y0:y1, z0:z1]
        m = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2 <= radius * radius
        mask[x0:x1, y0:y1, z0:z1] |= m
    return mask


def roi_psnr(gt: np.ndarray, pr: np.ndarray, mask: np.ndarray) -> float:
    gv = gt[mask]
    pv = pr[mask]
    if gv.size == 0:
        return float("nan")
    mse = float(np.mean((gv - pv) ** 2))
    if mse < 1e-12:
        return 100.0
    mx = float(np.max(gv)) if float(np.max(gv)) > 0 else 1.0
    return 10.0 * math.log10((mx * mx) / mse)


def roi_ssim_global(gt: np.ndarray, pr: np.ndarray, mask: np.ndarray) -> float:
    gv = gt[mask]
    pv = pr[mask]
    if gv.size == 0:
        return float("nan")
    ux = float(np.mean(gv))
    uy = float(np.mean(pv))
    vx = float(np.var(gv))
    vy = float(np.var(pv))
    cxy = float(np.mean((gv - ux) * (pv - uy)))
    dr = max(float(np.max(gv) - np.min(gv)), 1e-6)
    c1 = (0.01 * dr) ** 2
    c2 = (0.03 * dr) ** 2
    num = (2 * ux * uy + c1) * (2 * cxy + c2)
    den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    return float(num / (den + 1e-12))


@dataclass
class PhaseMetrics:
    hfen: float
    tre_mean_voxel: float
    tre_p95_voxel: float
    roi_psnr: float
    roi_ssim: float


def evaluate_case(
    gt_list: List[np.ndarray],
    pr_list: List[np.ndarray],
    landmarks: Optional[np.ndarray],
    patch_radius: int,
    search_radius: int,
    num_auto_landmarks: int,
    roi_radius: float,
    dvoxel_xyz: Optional[np.ndarray],
) -> Dict:
    T = min(len(gt_list), len(pr_list))
    gt_list = gt_list[:T]
    pr_list = pr_list[:T]

    if landmarks is None:
        pts0 = auto_landmarks_phase0(gt_list[0], num_auto_landmarks, patch_radius, search_radius)
        if pts0.shape[0] == 0:
            raise RuntimeError("Auto landmark detection failed. Try smaller patch/search or provide --landmarks_path.")
        lm = np.repeat(pts0[None, ...], T, axis=0)
        landmark_mode = "auto"
    else:
        if landmarks.shape[0] < T:
            raise ValueError(f"Landmarks phases {landmarks.shape[0]} < available phases {T}")
        lm = landmarks[:T]
        landmark_mode = "provided"

    phase_metrics: List[PhaseMetrics] = []

    for t in range(T):
        gt = gt_list[t]
        pr = pr_list[t]

        # HFEN
        hfen_t = compute_hfen(gt, pr)

        # TRE by template matching around landmark coords
        dists = []
        gt_centers = []
        for p in lm[t]:
            if not inside_margin(p, gt.shape, patch_radius + search_radius + 1):
                continue
            templ = get_patch(gt, p, patch_radius)
            pg = match_patch(templ, gt, p, patch_radius, search_radius)
            pp = match_patch(templ, pr, p, patch_radius, search_radius)
            dist = float(np.linalg.norm(pp - pg))
            dists.append(dist)
            gt_centers.append(pg)

        if len(dists) == 0:
            tre_mean = float("nan")
            tre_p95 = float("nan")
            roi_psnr_t = float("nan")
            roi_ssim_t = float("nan")
        else:
            d = np.asarray(dists, dtype=np.float32)
            tre_mean = float(np.mean(d))
            tre_p95 = float(np.percentile(d, 95))

            # ROI around GT centers
            centers = np.asarray(gt_centers, dtype=np.float32)
            mask = build_sphere_mask(gt.shape, centers, roi_radius)
            roi_psnr_t = roi_psnr(gt, pr, mask)
            roi_ssim_t = roi_ssim_global(gt, pr, mask)

        phase_metrics.append(
            PhaseMetrics(
                hfen=hfen_t,
                tre_mean_voxel=tre_mean,
                tre_p95_voxel=tre_p95,
                roi_psnr=roi_psnr_t,
                roi_ssim=roi_ssim_t,
            )
        )

    def safe_mean(vals: List[float]) -> float:
        a = np.asarray(vals, dtype=np.float32)
        a = a[np.isfinite(a)]
        return float(np.mean(a)) if a.size else float("nan")

    hfen_mean = safe_mean([m.hfen for m in phase_metrics])
    tre_mean_voxel = safe_mean([m.tre_mean_voxel for m in phase_metrics])
    tre_p95_voxel = safe_mean([m.tre_p95_voxel for m in phase_metrics])
    roi_psnr_mean = safe_mean([m.roi_psnr for m in phase_metrics])
    roi_ssim_mean = safe_mean([m.roi_ssim for m in phase_metrics])

    out = {
        "landmark_mode": landmark_mode,
        "num_phases": T,
        "hfen_mean": hfen_mean,
        "tre_mean_voxel": tre_mean_voxel,
        "tre_p95_voxel": tre_p95_voxel,
        "roi_psnr_mean": roi_psnr_mean,
        "roi_ssim_mean": roi_ssim_mean,
        "per_phase": [
            {
                "phase": i,
                "hfen": m.hfen,
                "tre_mean_voxel": m.tre_mean_voxel,
                "tre_p95_voxel": m.tre_p95_voxel,
                "roi_psnr": m.roi_psnr,
                "roi_ssim": m.roi_ssim,
            }
            for i, m in enumerate(phase_metrics)
        ],
    }

    if dvoxel_xyz is not None and np.all(np.isfinite(dvoxel_xyz)):
        spacing = float(np.mean(dvoxel_xyz))
        out["dvoxel_xyz"] = [float(x) for x in dvoxel_xyz.tolist()]
        out["tre_mean_mm"] = float(out["tre_mean_voxel"] * spacing)
        out["tre_p95_mm"] = float(out["tre_p95_voxel"] * spacing)

    return out


def maybe_load_dvoxel(data_path: Optional[str]) -> Optional[np.ndarray]:
    if data_path is None:
        return None
    if not os.path.exists(data_path):
        return None
    try:
        import pickle

        with open(data_path, "rb") as f:
            d = pickle.load(f)
        if isinstance(d, dict) and "dVoxel" in d:
            return np.asarray(d["dVoxel"], dtype=np.float32)
    except Exception:
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HFEN/TRE/ROI for saved 4D reconstruction volumes")
    parser.add_argument("--run_dir", type=str, required=True, help="output/<run_name>")
    parser.add_argument("--iteration", type=int, required=True, help="iteration number")
    parser.add_argument("--log_dir", type=str, default="log", help="Log directory for resolving run_dir aliases")
    parser.add_argument("--data_path", type=str, default=None, help="Optional data pickle to read dVoxel for mm conversion")
    parser.add_argument("--landmarks_path", type=str, default=None, help="Optional .npy/.npz landmarks [T,N,3]")
    parser.add_argument("--patch_radius", type=int, default=2)
    parser.add_argument("--search_radius", type=int, default=4)
    parser.add_argument("--num_auto_landmarks", type=int, default=32)
    parser.add_argument("--roi_radius", type=float, default=6.0, help="ROI sphere radius in voxels")
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    run_dir = maybe_resolve_run_dir(args.run_dir, args.log_dir)
    pc_dir = os.path.join(run_dir, "point_cloud")
    available_iters = find_available_iterations(pc_dir)
    if not available_iters:
        raise FileNotFoundError(f"No iteration_* directories found under {pc_dir}")

    actual_iter = pick_iteration(available_iters, args.iteration)
    if actual_iter != args.iteration:
        print(f"[Resolve] iteration {args.iteration} not available, fallback to {actual_iter}")

    pdir = os.path.join(pc_dir, f"iteration_{actual_iter}")
    gt_list, pr_list = load_volumes(pdir)

    landmarks = None
    if args.landmarks_path:
        landmarks = load_landmarks(args.landmarks_path)

    dvox = maybe_load_dvoxel(args.data_path)

    out = evaluate_case(
        gt_list=gt_list,
        pr_list=pr_list,
        landmarks=landmarks,
        patch_radius=args.patch_radius,
        search_radius=args.search_radius,
        num_auto_landmarks=args.num_auto_landmarks,
        roi_radius=args.roi_radius,
        dvoxel_xyz=dvox,
    )

    out["run_dir"] = run_dir
    out["iteration_requested"] = args.iteration
    out["iteration"] = actual_iter

    print(json.dumps(out, indent=2))

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[OK] Saved: {args.out_json}")


if __name__ == "__main__":
    main()
