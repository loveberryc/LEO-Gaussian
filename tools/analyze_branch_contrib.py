import sys, os
sys.path.append("./")
import torch
import numpy as np
from argparse import ArgumentParser
from x2_gaussian.arguments import ModelParams, OptimizationParams, PipelineParams, ModelHiddenParams
from x2_gaussian.gaussian import GaussianModel, initialize_gaussian
from x2_gaussian.dataset import Scene


def build_args(extra):
    parser = ArgumentParser()
    lp = ModelParams(parser); op = OptimizationParams(parser)
    pp = PipelineParams(parser); hp = ModelHiddenParams(parser)
    args = parser.parse_args(["--source_path", "data/dir_4d_case1_sparse50.pickle"] + extra)
    return lp.extract(args), op.extract(args), pp.extract(args), hp.extract(args)


def spatial_grad_mag(positions, disp, k=8):
    """Mean displacement difference between each point and its k-NN — spatial roughness proxy."""
    # chunked kNN on N points
    N = positions.shape[0]
    rough = []
    bs = 4096
    for i in range(0, N, bs):
        p = positions[i:i+bs]
        d = torch.cdist(p, positions)          # [b, N]
        idx = d.topk(k + 1, largest=False).indices[:, 1:k + 1]  # skip self
        nn_disp = disp[idx]                    # [b, k, 3]
        rough.append((nn_disp - disp[i:i+bs].unsqueeze(1)).norm(dim=-1).mean(dim=1))
    return torch.cat(rough)                    # [N]


def temporal_grad(disp_by_phase):
    """Mean ||d(t+1)-d(t)|| across phases — temporal roughness."""
    diffs = []
    for t in range(len(disp_by_phase) - 1):
        diffs.append((disp_by_phase[t + 1] - disp_by_phase[t]).norm(dim=-1).mean().item())
    return np.mean(diffs)


def main():
    leo_extra = [
        "--use_anchor_deformation", "--use_boosted", "--num_anchors", "1024",
        "--anchor_k", "10", "--mask_ratio", "0.0",
        "--transformer_dim", "64", "--transformer_heads", "4", "--transformer_layers", "2",
        "--anchor_time_embed_dim", "16", "--anchor_pos_embed_dim", "32",
        "--lambda_phys", "0.0", "--lambda_anchor_smooth", "0.0",
        "--s4_dx_anchor_weight", "0.99", "--s4_ds_hex_weight", "1.0", "--s4_dr_hex_weight", "0.01",
    ]
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python tools/analyze_branch_contrib.py <point_cloud/iteration_XXXXX> [dataset.pickle]")
    model_path = sys.argv[1]
    if len(sys.argv) > 2:
        leo_extra += ["--source_path", sys.argv[2]]
    lp, op, pp, hp = build_args(leo_extra)
    scene = Scene(lp, shuffle=False)
    pc = GaussianModel(None, hp)
    initialize_gaussian(pc, lp, None)
    pc.load_from_model_path(model_path, op)
    import sys as _s; _s.path.insert(0,'tools'); from anchor_ckpt import restore_anchor; restore_anchor(pc, model_path)
    defm = pc._deformation_anchor
    defm.eval()

    N = pc.get_xyz.shape[0]
    print(f"N Gaussians: {N}")
    wT, ds_g, dr_g = defm.s4_dx_anchor_weight, defm.s4_ds_hex_weight, defm.s4_dr_hex_weight
    print(f"Gains: w_T={wT}, eta_s={ds_g}, eta_r={dr_g}")

    m3 = pc.get_xyz.detach(); sc = pc._scaling.detach()
    ro = pc._rotation.detach(); de = pc.get_density.detach()

    breath_cycle, num_phases, scanTime = 3.0, 10, 60.0
    dxA_list, dxE_list, dsE_list, drE_list = [], [], [], []
    with torch.no_grad():
        for t in range(num_phases):
            tv = (breath_cycle / num_phases / 2 + breath_cycle / num_phases * t) / scanTime
            tt = torch.tensor(tv, device=m3.device).repeat(N, 1)
            defm(m3, sc, ro, de, tt, is_training=False)
            dxA_list.append(defm._last_dx_anchor.clone())
            dxE_list.append(defm._last_dx_hex.clone())
            dsE_list.append(defm._last_ds_hex.clone())
            drE_list.append(defm._last_dr_hex.clone())

    print("\n=== Per-phase norms (mean ||.|| over N Gaussians, scene units) ===")
    print(f"{'phase':>6} {'wT*|dxA|':>12} {'(1-wT)*|dxE|':>14} {'|dsE|':>10} {'|drE|':>10} {'raw|dxA|':>10} {'raw|dxE|':>10}")
    stats = []
    for t in range(num_phases):
        dxA, dxE = dxA_list[t], dxE_list[t]
        dsE, drE = dsE_list[t], drE_list[t]
        row = [wT * dxA.norm(dim=-1).mean().item(),
               (1 - wT) * dxE.norm(dim=-1).mean().item(),
               dsE.norm(dim=-1).mean().item(),
               drE.norm(dim=-1).mean().item(),
               dxA.norm(dim=-1).mean().item(),
               dxE.norm(dim=-1).mean().item()]
        stats.append(row)
        print(f"{t:>6} " + " ".join(f"{v:>12.5f}" for v in row))
    a = np.array(stats)
    print(f"{'mean':>6} " + " ".join(f"{v:>12.5f}" for v in a.mean(0)))

    # fraction of transport magnitude attributed to anchor term
    frac = a[:, 0].mean() / (a[:, 0].mean() + a[:, 1].mean())
    print(f"\nAnchor share of fused transport magnitude: {frac*100:.1f}%")

    print("\n=== Spatial roughness (kNN displacement difference, k=8) ===")
    for t in [0, 5]:
        ra = spatial_grad_mag(m3, dxA_list[t]); re = spatial_grad_mag(m3, dxE_list[t])
        print(f"  phase {t}: anchor mean={ra.mean():.5f}  eulerian mean={re.mean():.5f}  ratio={re.mean()/ra.mean():.2f}x")

    print("\n=== Temporal roughness (mean ||d(t+1)-d(t)|| across phases) ===")
    print(f"  anchor   : {temporal_grad(dxA_list):.5f}")
    print(f"  eulerian : {temporal_grad(dxE_list):.5f}")
    print(f"  scale    : {temporal_grad(dsE_list):.5f}")
    print(f"  rotation : {temporal_grad(drE_list):.5f}")

    print("\n=== Cross-correlation of displacement fields ===")
    corrs = []
    for t in range(num_phases):
        xa = dxA_list[t].flatten(); xe = dxE_list[t].flatten()
        c = torch.corrcoef(torch.stack([xa, xe]))[0, 1].item()
        corrs.append(c)
    print(f"  corr(dxA, dxE) per phase: {np.mean(corrs):.4f} ± {np.std(corrs):.4f}")

    # redundancy: how much of eulerian transport lies along anchor direction
    proj = []
    for t in range(num_phases):
        a_hat = dxA_list[t] / (dxA_list[t].norm(dim=-1, keepdim=True) + 1e-8)
        p = (dxE_list[t] * a_hat).sum(-1).mean().item()
        proj.append(p)
    print(f"  mean <dxE, dxA_hat> (eulerian component along anchor dir): {np.mean(proj):.5f}")


if __name__ == "__main__":
    main()
