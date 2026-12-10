import os
import os.path as osp
import torch
import torch.nn.functional as F
from random import randint
import sys
from tqdm import tqdm
from argparse import ArgumentParser
import numpy as np
import yaml
import math
import pickle

sys.path.append("./")
from x2_gaussian.arguments import ModelParams, OptimizationParams, PipelineParams, ModelHiddenParams
from x2_gaussian.gaussian import GaussianModel, render, query, initialize_gaussian, render_prior_oneT
from x2_gaussian.utils.general_utils import safe_state
from x2_gaussian.utils.cfg_utils import load_config
from x2_gaussian.utils.log_utils import prepare_output_and_logger
from x2_gaussian.dataset import Scene
from x2_gaussian.utils.loss_utils import l1_loss, ssim, tv_3d_loss
from x2_gaussian.utils.image_utils import metric_vol, metric_proj
from x2_gaussian.utils.plot_utils import show_two_slice
from x2_gaussian.utils.static_reweighting import StaticReweightingManager, LearnableStaticReweighting, apply_s1_preset
from x2_gaussian.utils.phase_gated_static import PhaseGatedStatic, apply_s2_preset
from x2_gaussian.utils.dual_static_volume import DualStaticVolume, apply_s3_preset
from x2_gaussian.utils.temporal_ensemble_static import TemporalEnsembleStatic, apply_s4_preset, initialize_gaussians_from_avg_ct
from x2_gaussian.utils.operator_learning_prior import PointOperatorPrior


def _assert_finite(name: str, x: torch.Tensor, iteration: int):
    if x is None:
        return
    if not torch.is_tensor(x):
        return
    if not torch.isfinite(x).all():
        finite = torch.isfinite(x)
        finite_ratio = finite.float().mean().item() if finite.numel() > 0 else 0.0
        x_detached = x.detach()
        x_min = torch.nan_to_num(x_detached, nan=0.0, posinf=0.0, neginf=0.0).min().item() if x_detached.numel() > 0 else 0.0
        x_max = torch.nan_to_num(x_detached, nan=0.0, posinf=0.0, neginf=0.0).max().item() if x_detached.numel() > 0 else 0.0
        raise FloatingPointError(
            f"[iter={iteration}] Non-finite tensor: {name}, finite_ratio={finite_ratio:.6f}, min={x_min:.6f}, max={x_max:.6f}, shape={tuple(x.shape)}"
        )

def apply_leo_preset(opt, hyper):
    if not getattr(hyper, 'use_anchor_deformation', False):
        return

    print("=" * 60)
    print("LEO: ANCHOR-BASED SPACETIME TRANSFORMER ACTIVATED")
    print("=" * 60)
    print("Replacing HexPlane + MLP with Anchor Transformer:")
    print(f"  - num_anchors: {hyper.num_anchors}")
    print(f"  - anchor_k: {hyper.anchor_k}")
    print(f"  - mask_ratio: {hyper.mask_ratio}")
    print(f"  - transformer_dim: {hyper.transformer_dim}")
    print(f"  - transformer_heads: {hyper.transformer_heads}")
    print(f"  - transformer_layers: {hyper.transformer_layers}")
    print("")
    print("LEO regularization:")
    lambda_phys = getattr(hyper, 'lambda_phys', 0.1)
    lambda_anchor_smooth = getattr(hyper, 'lambda_anchor_smooth', 0.01)
    phys_warmup_steps = getattr(hyper, 'phys_warmup_steps', 2000)
    print(f"  - L_phys (physics completion): λ={lambda_phys}")
    print(f"  - L_anchor_smooth (anchor smoothness): λ={lambda_anchor_smooth}")
    print(f"  - Physics warmup steps: {phys_warmup_steps}")
    print("")
    print("Key Innovation:")
    print("  - Learn physical traction relationships via masked self-attention")
    print("  - Generalize to irregular breathing patterns without periodic assumption")
    print("=" * 60)


def apply_v7_preset(opt, hyper):
    """
    Apply v7 main model preset: Bidirectional Displacement + L_inv + L_cycle.

    v7 is the recommended configuration based on ablation study results showing that:
    - v1 (D_f + D_b + L_inv) + v3 (L_cycle) provides the best performance
    - v2 (L_sym), v4 (L_jac), v5 (velocity field), v6 (shared velocity) do not improve results

    When use_v7_bidirectional_displacement is enabled, this function:
    1. Force-enables L_inv (inverse consistency) with default lambda_inv=0.1
    2. Force-enables L_cycle (motion periodicity) with default lambda_cycle=0.01
    3. Force-disables L_sym (symmetry regularization)
    4. Force-disables L_jac (Jacobian regularization)
    5. Force-disables velocity_field mode
    6. Force-disables shared_velocity_inverse mode

    v8 (Phase-Conditioned) extends v7 by adding phase embedding to D_f/D_b heads:
    - When use_phase_conditioned_deformation is True, the deformation heads receive
      [sin(2π*t/T_hat), cos(2π*t/T_hat)] as additional input, making them explicitly
      aware of the breathing phase learned by SSRML.

    v9 (Low-Rank Motion Modes) extends v7/v8 by reparameterizing D_f/D_b as:
    - D_f(μ_i, t) = Σ_m a_m(t) * u_{i,m}
    - D_b(μ_i, t) = Σ_m b_m(t) * u_{i,m}
    where u_{i,m} are per-Gaussian motion modes and a(t)/b(t) are phase-dependent coefficients.
    """
    if not opt.use_v7_bidirectional_displacement:
        return


    use_phase = getattr(hyper, 'use_phase_conditioned_deformation', False)
    use_low_rank = getattr(hyper, 'use_low_rank_motion_modes', False)
    use_adaptive_gating = getattr(opt, 'use_adaptive_gating', False)
    use_traj_smoothing = getattr(opt, 'use_trajectory_smoothing', False)


    if use_low_rank and (use_adaptive_gating or use_traj_smoothing):
        version_str = "V10 ADAPTIVE GATED MOTION"
    elif use_low_rank:
        version_str = "V9 LOW-RANK MOTION MODES"
    elif use_phase:
        version_str = "V8 PHASE-ALIGNED"
    else:
        version_str = "V7"


    use_v7_2 = getattr(opt, 'use_v7_2_consistency', False)

    use_v7_2_1 = getattr(opt, 'use_v7_2_1_cycle_canon', False) and use_v7_2

    use_v7_3 = getattr(opt, 'use_v7_3_timewarp', False) and use_v7_2

    use_v7_3_1 = getattr(opt, 'use_v7_3_1_sigma_rho', False) and use_v7_2

    use_v7_4 = getattr(opt, 'use_v7_4_canonical_decode', False) and use_v7_2

    use_v7_5 = getattr(opt, 'use_v7_5_full_timewarp', False) and use_v7_2 and use_v7_4

    use_v7_5_1 = getattr(opt, 'use_v7_5_1_roundtrip_full_state', False) and use_v7_5

    if use_v7_5_1:
        version_str = "V7.5.1 FULL-STATE BIDIRECTIONAL TIME-WARP"
    elif use_v7_5:
        version_str = "V7.5 FULL TIME-WARP SIGMA/RHO"
    elif use_v7_4:
        version_str = "V7.4 CANONICAL DECODE SIGMA/RHO"
    elif use_v7_3_1:
        version_str = "V7.3.1 SIGMA/RHO TEMPORAL REGULARIZATION"
    elif use_v7_3:
        version_str = "V7.3 TEMPORAL BIDIRECTIONAL WARP"
    elif use_v7_2_1:
        version_str = "V7.2.1 END-TO-END + CANONICAL CYCLE"
    elif use_v7_2:
        version_str = "V7.2 END-TO-END CONSISTENCY-AWARE"

    print("=" * 60)
    print(f"{version_str} MAIN MODEL PRESET ACTIVATED")
    print("=" * 60)
    print("Using bidirectional displacement (D_f, D_b) with:")
    if use_v7_2:
        print("  - L_inv (inverse consistency): DISABLED (V7.2 uses D_b in rendering path)")
        print("  - L_b (backward magnitude reg): ENABLED (V7.2)")
        alpha_learnable = getattr(opt, 'v7_2_alpha_learnable', False)
        alpha_init = getattr(opt, 'v7_2_alpha_init', 0.3)
        print(f"  - V7.2 alpha: {alpha_init} ({'learnable' if alpha_learnable else 'fixed'})")
        if use_v7_2_1:
            lambda_cycle_canon = getattr(opt, 'v7_2_1_lambda_cycle_canon', 1e-3)
            print(f"  - L_cycle_canon (canonical cycle): ENABLED (V7.2.1, λ={lambda_cycle_canon})")
        if use_v7_3:
            lambda_fw = getattr(opt, 'v7_3_lambda_fw', 1e-3)
            lambda_bw = getattr(opt, 'v7_3_lambda_bw', 1e-3)
            lambda_fw_bw = getattr(opt, 'v7_3_lambda_fw_bw', 0.0)
            delta_frac = getattr(opt, 'v7_3_timewarp_delta_fraction', 0.1)
            print(f"  - L_fw (time-forward): ENABLED (V7.3, λ={lambda_fw})")
            print(f"  - L_bw (time-backward): ENABLED (V7.3, λ={lambda_bw})")
            if lambda_fw_bw > 0:
                print(f"  - L_fw_bw (round-trip): ENABLED (V7.3, λ={lambda_fw_bw})")
            print(f"  - Timewarp Δ fraction: {delta_frac}")

        use_v7_3_1 = getattr(opt, 'use_v7_3_1_sigma_rho', False) and use_v7_2
        if use_v7_3_1:
            lambda_tv_sigma = getattr(opt, 'v7_3_1_lambda_tv_sigma', 1e-4)
            lambda_tv_rho = getattr(opt, 'v7_3_1_lambda_tv_rho', 1e-4)
            lambda_cycle_sigma = getattr(opt, 'v7_3_1_lambda_cycle_sigma', 1e-4)
            lambda_cycle_rho = getattr(opt, 'v7_3_1_lambda_cycle_rho', 1e-4)
            delta_frac_sigma_rho = getattr(opt, 'v7_3_1_sigma_rho_delta_fraction', 0.1)
            print(f"  - L_tv_sigma (scale temporal TV): ENABLED (V7.3.1, λ={lambda_tv_sigma})")
            print(f"  - L_cycle_sigma (scale periodic): ENABLED (V7.3.1, λ={lambda_cycle_sigma})")
            print(f"  - L_tv_rho (density temporal TV): λ={lambda_tv_rho} (active if density is dynamic)")
            print(f"  - L_cycle_rho (density periodic): λ={lambda_cycle_rho} (active if density is dynamic)")
            print(f"  - Sigma/Rho Δ fraction: {delta_frac_sigma_rho}")

        if use_v7_4:
            lambda_cycle_canon_sigma = getattr(opt, 'v7_4_lambda_cycle_canon_sigma', 1e-4)
            lambda_cycle_canon_rho = getattr(opt, 'v7_4_lambda_cycle_canon_rho', 1e-4)
            lambda_prior_sigma = getattr(opt, 'v7_4_lambda_prior_sigma', 1e-4)
            lambda_prior_rho = getattr(opt, 'v7_4_lambda_prior_rho', 1e-4)
            print(f"  - L_cycle_canon_Sigma (canonical shape cycle): ENABLED (V7.4, λ={lambda_cycle_canon_sigma})")
            print(f"  - L_cycle_canon_rho (canonical density cycle): ENABLED (V7.4, λ={lambda_cycle_canon_rho})")
            print(f"  - L_prior_Sigma (shape anchor to base): ENABLED (V7.4, λ={lambda_prior_sigma})")
            print(f"  - L_prior_rho (density anchor to base): ENABLED (V7.4, λ={lambda_prior_rho})")
            print(f"  - Backward shape/density heads: ENABLED (V7.4)")

        if use_v7_5:
            lambda_fw_sigma = getattr(opt, 'v7_5_lambda_fw_sigma', 1e-5)
            lambda_fw_rho = getattr(opt, 'v7_5_lambda_fw_rho', 1e-5)
            lambda_bw_sigma = getattr(opt, 'v7_5_lambda_bw_sigma', 0.0)
            lambda_bw_rho = getattr(opt, 'v7_5_lambda_bw_rho', 0.0)
            lambda_rt_sigma = getattr(opt, 'v7_5_lambda_rt_sigma', 0.0)
            lambda_rt_rho = getattr(opt, 'v7_5_lambda_rt_rho', 0.0)
            delta_frac_v7_5 = getattr(opt, 'v7_5_timewarp_delta_fraction', 0.25)
            print(f"  - L_fw_Sigma (forward warp shape): ENABLED (V7.5, λ={lambda_fw_sigma})")
            print(f"  - L_fw_rho (forward warp density): ENABLED (V7.5, λ={lambda_fw_rho})")
            if lambda_bw_sigma > 0:
                print(f"  - L_bw_Sigma (backward warp shape): ENABLED (V7.5, λ={lambda_bw_sigma})")
            if lambda_bw_rho > 0:
                print(f"  - L_bw_rho (backward warp density): ENABLED (V7.5, λ={lambda_bw_rho})")
            if lambda_bw_sigma > 0 or lambda_bw_rho > 0 or use_v7_5_1:

                bw_sigma_eff = lambda_bw_sigma if lambda_bw_sigma > 0 else 1e-5
                bw_rho_eff = lambda_bw_rho if lambda_bw_rho > 0 else 1e-5
                print(f"  - L_bw_Sigma/rho (backward): ENABLED (V7.5.1, λ_σ={bw_sigma_eff}, λ_ρ={bw_rho_eff})")
            if lambda_rt_sigma > 0 or lambda_rt_rho > 0:
                print(f"  - L_rt_Sigma/rho (round-trip): ENABLED (λ_σ={lambda_rt_sigma}, λ_ρ={lambda_rt_rho})")
            print(f"  - Forward timewarp decoders: ENABLED (V7.5)")
            print(f"  - Timewarp Δ fraction: {delta_frac_v7_5}")

        if use_v7_5_1:
            print(f"  - V7.5.1: Full-state bidirectional enabled for centers + Σ/ρ")
            print(f"  - Center: L_fw + L_bw (both active)")
            print(f"  - Σ/ρ: L_fw + L_bw (both active)")
    else:
        print("  - L_inv (inverse consistency): ENABLED")
    print("  - L_cycle (motion periodicity): ENABLED")
    if use_low_rank:
        num_modes = getattr(hyper, 'num_motion_modes', 3)
        print(f"  - Low-rank motion modes U[K, M, 3]: ENABLED (v9, M={num_modes})")
        print(f"  - Coefficient networks F_a, F_b: ENABLED (v9)")
    if use_adaptive_gating:
        print(f"  - Adaptive gating networks G_f, G_b: ENABLED (v10)")
        print(f"  - Gate regularization (lambda_gate={opt.lambda_gate}): {'ENABLED' if opt.lambda_gate > 0 else 'DISABLED'}")
    if use_traj_smoothing:
        print(f"  - Trajectory smoothing (lambda_traj={opt.lambda_traj}): ENABLED (v10)")
    if use_phase:
        print("  - Phase embedding [sin(2π*t/T_hat), cos(2π*t/T_hat)]: ENABLED (v8)")
    print("Disabling ablation-only features:")
    print("  - L_sym (symmetry regularization): DISABLED")
    print("  - L_jac (Jacobian regularization): DISABLED")
    print("  - Velocity field integration: DISABLED")
    print("  - Shared velocity inverse: DISABLED")
    print("=" * 60)


    if use_v7_2:

        opt.use_inverse_consistency = False
        opt.lambda_inv = 0.0
        print(f"  -> V7.2: lambda_inv = 0 (L_inv disabled, using L_b instead)")
    else:
        opt.use_inverse_consistency = True
        if opt.lambda_inv <= 0:
            opt.lambda_inv = 0.1
            print(f"  -> Setting lambda_inv to {opt.lambda_inv} (default)")
        else:
            print(f"  -> Using user-specified lambda_inv = {opt.lambda_inv}")

    opt.use_cycle_motion = True
    if opt.lambda_cycle <= 0:
        opt.lambda_cycle = 0.01
        print(f"  -> Setting lambda_cycle to {opt.lambda_cycle} (default)")
    else:
        print(f"  -> Using user-specified lambda_cycle = {opt.lambda_cycle}")


    if opt.use_symmetry_reg:
        print("  -> Warning: use_symmetry_reg was True but v7/v8/v9 forces it OFF")
    opt.use_symmetry_reg = False
    opt.lambda_sym = 0.0


    if opt.use_jacobian_reg:
        print("  -> Warning: use_jacobian_reg was True but v7/v8/v9 forces it OFF")
    opt.use_jacobian_reg = False
    opt.lambda_jac = 0.0


    if hyper.use_velocity_field:
        print("  -> Warning: use_velocity_field was True but v7/v8/v9 forces it OFF")
    hyper.use_velocity_field = False


    if hyper.use_shared_velocity_inverse:
        print("  -> Warning: use_shared_velocity_inverse was True but v7/v8/v9 forces it OFF")
    hyper.use_shared_velocity_inverse = False

    print("=" * 60)
    phase_str = ", phase_conditioned=True" if use_phase else ""
    low_rank_str = f", low_rank_modes={num_modes}" if use_low_rank else ""
    gating_str = f", adaptive_gating=True, lambda_gate={opt.lambda_gate}" if use_adaptive_gating else ""
    traj_str = f", traj_smoothing=True, lambda_traj={opt.lambda_traj}" if use_traj_smoothing else ""
    v7_2_str = f", v7_2_alpha={getattr(opt, 'v7_2_alpha_init', 0.3)}, L_b_reg={getattr(opt, 'v7_2_lambda_b_reg', 1e-3)}" if use_v7_2 else ""
    v7_2_1_str = f", L_cycle_canon_reg={getattr(opt, 'v7_2_1_lambda_cycle_canon', 1e-3)}" if use_v7_2_1 else ""
    v7_3_str = f", L_fw={getattr(opt, 'v7_3_lambda_fw', 1e-3)}, L_bw={getattr(opt, 'v7_3_lambda_bw', 1e-3)}, Δ_frac={getattr(opt, 'v7_3_timewarp_delta_fraction', 0.1)}" if use_v7_3 else ""
    v7_3_1_str = f", L_tv_σ={getattr(opt, 'v7_3_1_lambda_tv_sigma', 1e-4)}, L_cycle_σ={getattr(opt, 'v7_3_1_lambda_cycle_sigma', 1e-4)}" if use_v7_3_1 else ""
    v7_4_str = f", L_cycle_canon_σ={getattr(opt, 'v7_4_lambda_cycle_canon_sigma', 1e-4)}, L_prior_σ={getattr(opt, 'v7_4_lambda_prior_sigma', 1e-4)}" if use_v7_4 else ""
    v7_5_str = f", L_fw_σ={getattr(opt, 'v7_5_lambda_fw_sigma', 1e-5)}, L_fw_ρ={getattr(opt, 'v7_5_lambda_fw_rho', 1e-5)}" if use_v7_5 else ""
    print(f"{version_str} Final Config: lambda_inv={opt.lambda_inv}, lambda_cycle={opt.lambda_cycle}{phase_str}{low_rank_str}{gating_str}{traj_str}{v7_2_str}{v7_2_1_str}{v7_3_str}{v7_3_1_str}{v7_4_str}{v7_5_str}")
    print("=" * 60)


def training(
    dataset: ModelParams,
    opt: OptimizationParams,
    pipe: PipelineParams,
    hyper: ModelHiddenParams,
    tb_writer,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    coarse_iter,
    load_model_path=None,
    start_iteration=None,
):
    apply_v7_preset(opt, hyper)
    apply_leo_preset(opt, hyper)


    scene = Scene(dataset, shuffle=False)

    operator_prior = None
    if opt.use_operator_learning_prior:
        print("=" * 60)
        print("D: OPERATOR-LEARNING PRIOR BASELINE")
        print("=" * 60)
        print("  Building lightweight point-operator prior from scene.vol_gt")
        operator_prior = PointOperatorPrior(
            vol_sequence=scene.vol_gt.detach(),
            bbox=scene.bbox,
            hidden_dim=opt.operator_prior_hidden_dim,
            num_layers=opt.operator_prior_num_layers,
            num_frequencies=opt.operator_prior_num_frequencies,
            device="cuda",
        )


        cross_pickles = [p.strip() for p in opt.operator_prior_train_pickles.split(",") if p.strip()]\
            if opt.operator_prior_train_pickles else []
        if cross_pickles:
            print(f"  Cross-case pretrain from {len(cross_pickles)} external cases")
            external_cases = []
            for cp in cross_pickles:
                print(f"    Loading: {cp}")
                with open(cp, "rb") as f:
                    d_ext = pickle.load(f)
                vol_ext = torch.from_numpy(d_ext["image"]).float()
                if vol_ext.dim() == 4:
                    vol_ext = vol_ext.unsqueeze(1)


                nVoxel_ext = np.array(d_ext["nVoxel"], dtype=np.float64)
                dVoxel_ext = np.array(d_ext["dVoxel"], dtype=np.float64)
                sVoxel_ext = nVoxel_ext * dVoxel_ext
                scene_scale_ext = 2.0 / float(max(sVoxel_ext))
                off_ext = torch.tensor(np.array(d_ext["offOrigin"], dtype=np.float64) * scene_scale_ext, dtype=torch.float32)
                svox_ext = torch.tensor(sVoxel_ext * scene_scale_ext, dtype=torch.float32)
                bbox_ext = torch.stack([off_ext - svox_ext / 2, off_ext + svox_ext / 2], dim=0)
                external_cases.append((vol_ext, bbox_ext))
                print(f"      vol={tuple(vol_ext.shape)}, bbox={bbox_ext.tolist()}")
                del d_ext
            operator_prior.pretrain_cross_case(
                external_cases=external_cases,
                steps=opt.operator_prior_pretrain_steps,
                batch_size=opt.operator_prior_batch_size,
                lr=opt.operator_prior_lr,
                verbose_every=max(1, opt.operator_prior_pretrain_steps // 6),
            )
            del external_cases
        else:
            operator_prior.pretrain(
                steps=opt.operator_prior_pretrain_steps,
                batch_size=opt.operator_prior_batch_size,
                lr=opt.operator_prior_lr,
                verbose_every=max(1, opt.operator_prior_pretrain_steps // 6),
            )
        print("  Operator prior is ready and will be used in fine stage.")
        print("=" * 60)


    scanner_cfg = scene.scanner_cfg
    volume_to_world = max(scanner_cfg["sVoxel"])

    scale_bound = None
    if dataset.scale_min > 0 and dataset.scale_max > 0:
        scale_bound = np.array([dataset.scale_min, dataset.scale_max]) * volume_to_world


    gaussians = GaussianModel(scale_bound, hyper)


    init_method_used = "standard"




    if opt.use_s5_4d_init:
        s5_init_path = opt.s5_init_path
        if s5_init_path and os.path.exists(s5_init_path):
            print("=" * 60)
            print("S5: 4D DYNAMIC-AWARE INITIALIZATION")
            print("=" * 60)
            print(f"  Using s5 init file: {s5_init_path}")

            dataset.ply_path = s5_init_path
            initialize_gaussian(gaussians, dataset, None)
            init_method_used = "s5"
            print("=" * 60)
        else:
            print(f"[WARNING] s5 enabled but init file not found: {s5_init_path}")
            print(f"  Please generate it first with:")
            print(f"    python tools/build_init_s5_4d.py --input <pickle> --output <s5_init.npy>")
            print(f"  Falling back to standard initialization.")


    if init_method_used == "standard" and opt.use_s4_avg_ct_init and opt.s4_avg_ct_path and os.path.exists(opt.s4_avg_ct_path):
        print(f"[s4_2] Using average CT for Gaussians initialization")
        positions, densities = initialize_gaussians_from_avg_ct(
            avg_ct_path=opt.s4_avg_ct_path,
            scanner_cfg=scanner_cfg,
            bbox=scene.bbox,
            num_gaussians=opt.s4_avg_ct_init_num_gaussians,
            density_thresh=opt.s4_avg_ct_init_thresh,
            density_rescale=opt.s4_avg_ct_init_density_rescale,
            method=opt.s4_avg_ct_init_method,
            save_path=None
        )

        initialize_gaussian(gaussians, dataset, None,
                           custom_positions=positions,
                           custom_densities=densities)
        init_method_used = "s4_2"


    if load_model_path is not None and os.path.exists(load_model_path):
        print("=" * 60)
        print("CONTINUE TRAINING FROM SAVED MODEL")
        print("=" * 60)
        print(f"  Loading from: {load_model_path}")
        if start_iteration is None:
            raise ValueError("--start_iteration is required when using --load_model_path")
        print(f"  Starting from iteration: {start_iteration}")


        gaussians.load_from_model_path(load_model_path, opt)
        init_method_used = "continue"



        use_v7_4 = getattr(opt, 'use_v7_4_canonical_decode', False)
        if use_v7_4:

            gaussians.save_base_canonical_params()

        print("=" * 60)
    elif init_method_used == "standard":

        initialize_gaussian(gaussians, dataset, None)

    scene.gaussians = gaussians


    skip_coarse = (load_model_path is not None and start_iteration is not None and start_iteration >= coarse_iter)

    if not skip_coarse:
        scene_reconstruction(
            dataset,
            opt,
            pipe,
            hyper,
            tb_writer,
            testing_iterations,
            saving_iterations,
            checkpoint_iterations,
            checkpoint,
            coarse_iter,
            gaussians,
            scene,
            'coarse',
            operator_prior,
        )



        use_v7_4 = getattr(opt, 'use_v7_4_canonical_decode', False)
        if use_v7_4:
            gaussians.save_base_canonical_params()
    else:
        print(f"[Continue Training] Skipping coarse stage (start_iteration={start_iteration} >= coarse_iter={coarse_iter})")


    scene_reconstruction(
        dataset,
        opt,
        pipe,
        hyper,
        tb_writer,
        testing_iterations,
        saving_iterations,
        checkpoint_iterations,
        checkpoint,
        coarse_iter,
        gaussians,
        scene,
        'fine',
        operator_prior,
        start_iteration if skip_coarse else None,
    )


def scene_reconstruction(
    dataset: ModelParams,
    opt: OptimizationParams,
    pipe: PipelineParams,
    hyper: ModelHiddenParams,
    tb_writer,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    coarse_iter,
    gaussians,
    scene,
    stage,
    operator_prior=None,
    continue_from_iteration=None,
):

    scanner_cfg = scene.scanner_cfg
    bbox = scene.bbox
    volume_to_world = max(scanner_cfg["sVoxel"])
    max_scale = opt.max_scale * volume_to_world if opt.max_scale else None
    densify_scale_threshold = (
        opt.densify_scale_threshold * volume_to_world
        if opt.densify_scale_threshold
        else None
    )
    queryfunc = lambda x, y, z: query(
        x,
        scanner_cfg["offOrigin"],
        scanner_cfg["nVoxel"],
        scanner_cfg["sVoxel"],
        pipe,
        y,
        z,
    )


    static_reweight_manager = None
    learnable_static_weights = None

    if stage == 'coarse' and opt.use_static_reweighting:
        num_train_projections = len(scene.getTrainCameras())
        apply_s1_preset(opt)

        if opt.static_reweight_method == "residual":

            static_reweight_manager = StaticReweightingManager(
                num_projections=num_train_projections,
                burnin_steps=opt.static_reweight_burnin_steps,
                ema_beta=opt.static_reweight_ema_beta,
                tau=opt.static_reweight_tau,
                weight_type=opt.static_reweight_weight_type,
                device="cuda"
            )
            print(f"  -> Initialized StaticReweightingManager (residual) for {num_train_projections} projections")

        elif opt.static_reweight_method == "learnable":

            learnable_static_weights = LearnableStaticReweighting(
                num_projections=num_train_projections,
                target_mean=opt.static_reweight_target_mean,
                burnin_steps=opt.static_reweight_burnin_steps,
                device="cuda"
            )
            print(f"  -> Initialized LearnableStaticReweighting (learnable) for {num_train_projections} projections")
            print(f"     - α_j initialized to {learnable_static_weights.alpha[0].item():.4f} (w_j ≈ {opt.static_reweight_target_mean})")


    phase_gated_static = None

    if stage == 'coarse' and opt.use_phase_gated_static:
        apply_s2_preset(opt)

        phase_gated_static = PhaseGatedStatic(
            sigma_target=opt.static_phase_sigma_target,
            burnin_steps=opt.static_phase_burnin_steps,
            init_period=1.0,
            device="cuda"
        )
        print(f"  -> Initialized PhaseGatedStatic")
        print(f"     - σ_target = {opt.static_phase_sigma_target:.3f} rad")
        print(f"     - burn-in steps = {opt.static_phase_burnin_steps}")


    dual_static_volume = None

    if stage == 'coarse' and opt.use_s3_dual_static_volume:
        apply_s3_preset(opt)

        dual_static_volume = DualStaticVolume(
            resolution=opt.s3_voxel_resolution,
            bbox=bbox,
            num_ray_samples=opt.s3_num_ray_samples,
            init_value=0.0,
            device="cuda"
        )
        print(f"  -> Initialized DualStaticVolume")
        print(f"     - resolution = {opt.s3_voxel_resolution}³")
        print(f"     - bbox = [{bbox[0].tolist()}, {bbox[1].tolist()}]")
        print(f"     - ray samples = {opt.s3_num_ray_samples}")


    temporal_ensemble_static = None

    if stage == 'coarse' and opt.use_s4_temporal_ensemble_static:
        apply_s4_preset(opt)

        temporal_ensemble_static = TemporalEnsembleStatic(
            avg_ct_path=opt.s4_avg_ct_path,
            avg_proj_path=opt.s4_avg_proj_path,
            bbox=bbox,
            device="cuda"
        )
        print(f"  -> Initialized TemporalEnsembleStatic")
        print(f"     - avg_ct_loaded = {temporal_ensemble_static.avg_ct_loaded}")
        print(f"     - avg_proj_loaded = {temporal_ensemble_static.avg_proj_loaded}")
        print(f"     - bbox = [{bbox[0].tolist()}, {bbox[1].tolist()}]")

    gaussians.training_setup(opt)




    learnable_weights_optimizer = None
    if learnable_static_weights is not None:
        learnable_weights_optimizer = torch.optim.Adam(
            learnable_static_weights.parameters(),
            lr=opt.static_reweight_lr
        )
        print(f"  -> Created separate optimizer for learnable weights (α_j) with lr={opt.static_reweight_lr}")



    phase_gated_optimizer = None
    if phase_gated_static is not None:
        phase_gated_optimizer = torch.optim.Adam(
            phase_gated_static.parameters(),
            lr=opt.static_phase_lr
        )
        print(f"  -> Created separate optimizer for phase-gated params (τ, ψ, φ_c, ξ) with lr={opt.static_phase_lr}")



    dual_volume_optimizer = None
    if dual_static_volume is not None:
        dual_volume_optimizer = torch.optim.Adam(
            dual_static_volume.parameters(),
            lr=opt.s3_voxel_lr
        )
        print(f"  -> Created separate optimizer for voxel volume V with lr={opt.s3_voxel_lr}")


    checkpoint_first_iter = None
    if checkpoint is not None:
        (model_params, checkpoint_first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        print(f"Load checkpoint {osp.basename(checkpoint)} at iteration {checkpoint_first_iter}.")



    if stage == 'fine' and getattr(hyper, 'use_anchor_deformation', False) and gaussians.use_anchor_deformation:
        if gaussians._deformation_anchor is not None and getattr(gaussians._deformation_anchor, 'phys_mask_mode', 'random') == 'ray_coverage':
            if getattr(gaussians._deformation_anchor, '_phys_ray_mask_order', None) is None:
                gaussians._deformation_anchor.build_phys_ray_coverage_mask(scene.getTrainCameras())
                print("[a3] Built ray-coverage mask ordering for L_phys")



    if stage == 'coarse' and checkpoint_first_iter is not None and checkpoint_first_iter >= coarse_iter:
        print(f"[Continue Training] Skipping coarse stage due to checkpoint_first_iter={checkpoint_first_iter} >= coarse_iter={coarse_iter}")
        return


    use_tv = opt.lambda_tv > 0
    if use_tv:
        print("Use total variation loss")
        tv_vol_size = opt.tv_vol_size
        tv_vol_nVoxel = torch.tensor([tv_vol_size, tv_vol_size, tv_vol_size])
        tv_vol_sVoxel = torch.tensor(scanner_cfg["dVoxel"]) * tv_vol_nVoxel

    if stage == 'coarse':
        train_iterations = coarse_iter

        if checkpoint_first_iter is not None:
            first_iter = checkpoint_first_iter
            print(f"Resuming coarse stage from iteration {first_iter}")
        else:
            first_iter = 0
    else:
        train_iterations = opt.iterations

        if continue_from_iteration is not None:
            first_iter = continue_from_iteration
            print(f"[Continue Training] Resuming fine stage from iteration {first_iter}")
        elif checkpoint_first_iter is not None:
            first_iter = checkpoint_first_iter
            print(f"Resuming fine stage from iteration {first_iter}")
        else:
            first_iter = coarse_iter


    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    ckpt_save_path = osp.join(scene.model_path, "ckpt")
    os.makedirs(ckpt_save_path, exist_ok=True)
    viewpoint_stack = None
    progress_bar = tqdm(range(0, train_iterations), desc="Train", leave=False)
    progress_bar.update(first_iter)
    first_iter += 1

    for iteration in range(first_iter, train_iterations + 1):
        iter_start.record()




        use_pretrain_finetune = getattr(hyper, 'use_pretrain_finetune', False)
        pretrain_steps = getattr(hyper, 'pretrain_steps', 3000)
        finetune_anchor_lr_scale = getattr(hyper, 'finetune_anchor_lr_scale', 0.1)

        in_pretrain_stage = False
        if use_pretrain_finetune and stage == 'fine':
            fine_start = coarse_iter + 1 if 'coarse_iter' in dir() else 1
            steps_in_fine = iteration - fine_start
            in_pretrain_stage = steps_in_fine < pretrain_steps


            if gaussians.use_anchor_deformation and gaussians._deformation_anchor is not None:
                gaussians._deformation_anchor._in_pretrain_stage = in_pretrain_stage


                if steps_in_fine == pretrain_steps:
                    print(f"\n[V11] Pretrain complete. Switching to finetune stage.")
                    print(f"[V11] Scaling anchor LR by {finetune_anchor_lr_scale}")


        gaussians.update_learning_rate(iteration)


        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))



        use_train_correction = opt.use_trainable_alpha and stage == 'fine'



        if stage == 'fine':

            fine_start = coarse_iter + 1
            fine_total = train_iterations - coarse_iter
            iteration_ratio = (iteration - fine_start) / max(fine_total - 1, 1)
            iteration_ratio = max(0.0, min(1.0, iteration_ratio))
        else:
            iteration_ratio = 0.0




        _v16_lagbert_cached = None
        if stage == 'fine' and gaussians.is_st_coupled_render():
            time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device)
            _, _v16_lagbert_cached = gaussians.compute_lagbert_loss(time_tensor, is_training=True)

        if use_train_correction:

            current_time = viewpoint_cam.time

            train_alpha = gaussians.get_alpha(current_time)
            if train_alpha is None:
                train_alpha = 0.0
            render_pkg = render(
                viewpoint_cam, gaussians, pipe, stage,
                use_v7_1_correction=True,
                correction_alpha=train_alpha if isinstance(train_alpha, float) else train_alpha.item() if not train_alpha.requires_grad else train_alpha,
                iteration_ratio=iteration_ratio
            )
        else:
            render_pkg = render(viewpoint_cam, gaussians, pipe, stage, iteration_ratio=iteration_ratio)


        if gaussians._deformation_anchor is not None:
            gaussians._deformation_anchor.set_current_step(iteration)

        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"],
            render_pkg["viewspace_points"],
            render_pkg["visibility_filter"],
            render_pkg["radii"],
        )


        gt_image = viewpoint_cam.original_image.cuda()
        loss = {"total": 0.0}
        render_loss = l1_loss(image, gt_image)
        loss["render"] = render_loss


        combined_render_loss = render_loss.clone()
        if opt.lambda_dssim > 0:
            loss_dssim = 1.0 - ssim(image, gt_image)
            loss["dssim"] = loss_dssim
            combined_render_loss = combined_render_loss + opt.lambda_dssim * loss_dssim


        s1_weight = 1.0
        s1_L_mean = 0.0

        if stage == 'coarse' and opt.use_static_reweighting:
            proj_idx = viewpoint_cam.uid

            if opt.static_reweight_method == "residual" and static_reweight_manager is not None:

                s1_weight = static_reweight_manager.get_weight_and_update(
                    proj_idx=proj_idx,
                    loss_value=combined_render_loss.detach().item(),
                    iteration=iteration
                )
                loss["s1_weight"] = s1_weight


                loss["total"] += s1_weight * loss["render"]
                if opt.lambda_dssim > 0:
                    loss["total"] = loss["total"] + s1_weight * opt.lambda_dssim * loss_dssim

            elif opt.static_reweight_method == "learnable" and learnable_static_weights is not None:


                w_j = learnable_static_weights.get_weight(proj_idx, iteration)
                s1_weight = w_j.item() if isinstance(w_j, torch.Tensor) else w_j
                loss["s1_weight"] = s1_weight



                weighted_render_loss = w_j * loss["render"]
                loss["total"] += weighted_render_loss

                if opt.lambda_dssim > 0:
                    weighted_dssim_loss = w_j * opt.lambda_dssim * loss_dssim
                    loss["total"] = loss["total"] + weighted_dssim_loss


                if iteration >= opt.static_reweight_burnin_steps:
                    L_mean = learnable_static_weights.compute_mean_regularization_loss()
                    s1_L_mean = L_mean.item()
                    loss["s1_L_mean"] = s1_L_mean
                    loss["total"] = loss["total"] + opt.lambda_static_reweight_mean * L_mean
            else:

                loss["total"] += loss["render"]
                if opt.lambda_dssim > 0:
                    loss["total"] = loss["total"] + opt.lambda_dssim * loss_dssim
        else:


            if not in_pretrain_stage:
                loss["total"] += loss["render"]
                if opt.lambda_dssim > 0:
                    loss["total"] = loss["total"] + opt.lambda_dssim * loss_dssim
            else:

                loss["v11_pretrain"] = True



        s2_weight = 1.0
        s2_L_win = 0.0

        if stage == 'coarse' and opt.use_phase_gated_static and phase_gated_static is not None:

            t_j = viewpoint_cam.time


            w_j_s2 = phase_gated_static.compute_weight(t_j, iteration)
            s2_weight = w_j_s2.item() if isinstance(w_j_s2, torch.Tensor) else w_j_s2
            loss["s2_weight"] = s2_weight




            if iteration >= opt.static_phase_burnin_steps:






                render_related_loss = loss["render"].clone()
                if opt.lambda_dssim > 0:
                    render_related_loss = render_related_loss + opt.lambda_dssim * loss["dssim"]


                if opt.use_static_reweighting:






                    adjustment = (w_j_s2 - 1.0) * s1_weight * render_related_loss
                    loss["total"] = loss["total"] + adjustment
                else:




                    adjustment = (w_j_s2 - 1.0) * render_related_loss
                    loss["total"] = loss["total"] + adjustment


                L_win = phase_gated_static.compute_window_regularization_loss()
                s2_L_win = L_win.item()
                loss["s2_L_win"] = s2_L_win
                loss["total"] = loss["total"] + opt.lambda_static_phase_window * L_win



        s3_L_V = 0.0
        s3_L_distill = 0.0
        s3_L_VTV = 0.0

        if stage == 'coarse' and opt.use_s3_dual_static_volume and dual_static_volume is not None:




            if opt.lambda_s3_G != 1.0:



                render_related = loss["render"].clone()
                if opt.lambda_dssim > 0:
                    render_related = render_related + opt.lambda_dssim * loss["dssim"]






                effective_weight = 1.0
                if opt.use_static_reweighting:
                    effective_weight *= s1_weight
                if opt.use_phase_gated_static:
                    effective_weight *= s2_weight

                adjustment = (opt.lambda_s3_G - 1.0) * effective_weight * render_related
                loss["total"] = loss["total"] + adjustment


            image_V = dual_static_volume.render_projection(
                camera=viewpoint_cam,
                image_height=viewpoint_cam.image_height,
                image_width=viewpoint_cam.image_width,
                downsample_factor=opt.s3_downsample_factor
            )


            if opt.s3_downsample_factor > 1:
                gt_image_ds = F.interpolate(
                    gt_image.unsqueeze(0),
                    scale_factor=1.0 / opt.s3_downsample_factor,
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)
            else:
                gt_image_ds = gt_image


            L_V_render = l1_loss(image_V, gt_image_ds)
            loss["s3_L_V_render"] = L_V_render
            s3_L_V = L_V_render.item()

            if opt.lambda_dssim > 0:
                L_V_dssim = 1.0 - ssim(image_V, gt_image_ds)
                loss["s3_L_V_dssim"] = L_V_dssim
                L_V_total = L_V_render + opt.lambda_dssim * L_V_dssim
            else:
                L_V_total = L_V_render

            loss["s3_L_V"] = L_V_total
            loss["total"] = loss["total"] + opt.lambda_s3_V * L_V_total


            L_distill = dual_static_volume.compute_distillation_loss(
                gaussians=gaussians,
                num_samples=opt.s3_num_distill_samples,
                bbox=bbox
            )
            s3_L_distill = L_distill.item()
            loss["s3_L_distill"] = L_distill
            loss["total"] = loss["total"] + opt.lambda_s3_distill * L_distill


            L_VTV = dual_static_volume.compute_tv_loss()
            s3_L_VTV = L_VTV.item()
            loss["s3_L_VTV"] = L_VTV
            loss["total"] = loss["total"] + opt.lambda_s3_VTV * L_VTV


            dual_static_volume._last_L_V = s3_L_V
            dual_static_volume._last_L_distill = s3_L_distill
            dual_static_volume._last_L_VTV = s3_L_VTV



        s4_L_vol = 0.0
        s4_L_proj_avg = 0.0

        if stage == 'coarse' and opt.use_s4_temporal_ensemble_static and temporal_ensemble_static is not None:

            if opt.lambda_s4_G != 1.0:
                render_related = loss["render"].clone()
                if opt.lambda_dssim > 0:
                    render_related = render_related + opt.lambda_dssim * loss["dssim"]


                effective_weight = 1.0
                if opt.use_static_reweighting:
                    effective_weight *= s1_weight
                if opt.use_phase_gated_static:
                    effective_weight *= s2_weight

                adjustment = (opt.lambda_s4_G - 1.0) * effective_weight * render_related
                loss["total"] = loss["total"] + adjustment


            if temporal_ensemble_static.avg_ct_loaded and opt.lambda_s4_vol > 0:
                L_vol = temporal_ensemble_static.compute_volume_distillation_loss(
                    gaussians=gaussians,
                    num_samples=opt.s4_num_vol_samples,
                    bbox=bbox
                )
                s4_L_vol = L_vol.item()
                loss["s4_L_vol"] = L_vol
                loss["total"] = loss["total"] + opt.lambda_s4_vol * L_vol



            if temporal_ensemble_static.avg_proj_loaded and opt.lambda_s4_proj_avg > 0:
                avg_proj = temporal_ensemble_static.get_avg_projection(viewpoint_cam.uid)
                if avg_proj is not None:

                    if avg_proj.shape[-2:] != image.shape[-2:]:
                        avg_proj = F.interpolate(
                            avg_proj.unsqueeze(0),
                            size=image.shape[-2:],
                            mode='bilinear',
                            align_corners=False
                        ).squeeze(0)

                    L_proj_avg = l1_loss(image, avg_proj)
                    s4_L_proj_avg = L_proj_avg.item()
                    loss["s4_L_proj_avg"] = L_proj_avg
                    loss["total"] = loss["total"] + opt.lambda_s4_proj_avg * L_proj_avg


            temporal_ensemble_static._last_L_vol = s4_L_vol
            temporal_ensemble_static._last_L_proj_avg = s4_L_proj_avg


        if (
            stage == 'fine'
            and operator_prior is not None
            and opt.lambda_operator_prior > 0
            and iteration >= opt.operator_prior_start_iter
        ):
            loss_operator_prior = operator_prior.compute_prior_loss(
                gaussians=gaussians,
                query_time=float(viewpoint_cam.time),
                num_samples=opt.operator_prior_num_samples,
                max_gaussians=opt.operator_prior_max_gaussians,
            )
            loss["operator_prior"] = loss_operator_prior
            loss["total"] = loss["total"] + opt.lambda_operator_prior * loss_operator_prior





        use_anchor_deform_prior = getattr(hyper, 'use_anchor_deformation', False) and gaussians.use_anchor_deformation
        use_boosted_prior = getattr(hyper, 'use_boosted', False)

        prior_anchor_skip = use_anchor_deform_prior and not use_boosted_prior

        if stage=='fine' and iteration > 7000 and not prior_anchor_skip and opt.lambda_prior > 0:
            render_pkg_prior = render_prior_oneT(viewpoint_cam, gaussians, pipe, stage)
            image_prior = render_pkg_prior["render"]
            render_loss_prior = l1_loss(image_prior, gt_image)
            loss["render_prior"] = render_loss_prior
            loss["total"] += opt.lambda_prior * loss["render_prior"]
            if opt.lambda_dssim > 0:
                loss_dssim_prior = 1.0 - ssim(image_prior, gt_image)
                loss["dssim_prior"] = loss_dssim_prior
                loss["total"] = loss["total"] + opt.lambda_prior * opt.lambda_dssim * loss_dssim_prior




        use_anchor_mode_tv = getattr(hyper, 'use_anchor_deformation', False) and gaussians.use_anchor_deformation
        use_boosted_tv = getattr(hyper, 'use_boosted', False)

        skip_tv = use_anchor_mode_tv and not use_boosted_tv
        if use_tv and not skip_tv:

            tv_vol_center = (bbox[0] + tv_vol_sVoxel / 2) + (
                bbox[1] - tv_vol_sVoxel - bbox[0]
            ) * torch.rand(3)
            vol_pred = query(
                gaussians,
                tv_vol_center,
                tv_vol_nVoxel,
                tv_vol_sVoxel,
                pipe,
                viewpoint_cam.time,
                stage,
            )["vol"]
            loss_tv = tv_3d_loss(vol_pred, reduction="mean")
            loss["tv"] = loss_tv
            loss["total"] = loss["total"] + opt.lambda_tv * loss_tv





        use_anchor_deform = getattr(hyper, 'use_anchor_deformation', False) and gaussians.use_anchor_deformation
        use_boosted = getattr(hyper, 'use_boosted', False)
        disable_4d_tv = getattr(hyper, 'disable_4d_tv', False)

        skip_4d_tv = (use_anchor_deform and not use_boosted) or disable_4d_tv
        if hyper.time_smoothness_weight != 0 and stage=='fine' and not skip_4d_tv:
            tv_loss_4d = gaussians.compute_regulation(hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight)
            loss["4d_tv"] = tv_loss_4d
            loss["total"] = loss["total"] + tv_loss_4d






        use_v7_2 = getattr(opt, 'use_v7_2_consistency', False) and gaussians.use_v7_2_consistency
        use_anchor = getattr(hyper, 'use_anchor_deformation', False) and gaussians.use_anchor_deformation

        skip_hexplane_losses = use_v7_2 or (use_anchor and not use_boosted)
        if stage == 'fine' and opt.use_inverse_consistency and opt.lambda_inv > 0 and not skip_hexplane_losses:
            time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device).repeat(gaussians.get_xyz.shape[0], 1)




            use_shared_velocity_inverse = getattr(hyper, 'use_shared_velocity_inverse', False)
            compute_sym = opt.use_symmetry_reg and opt.lambda_sym > 0 and not use_shared_velocity_inverse

            result = gaussians.compute_inverse_consistency_loss(
                time_tensor,
                sample_ratio=opt.inv_sample_ratio,
                compute_symmetry=compute_sym
            )

            if compute_sym:
                loss_inv, loss_sym = result
                loss["inv_consistency"] = loss_inv
                loss["symmetry"] = loss_sym
                loss["total"] = loss["total"] + opt.lambda_inv * loss_inv + opt.lambda_sym * loss_sym
            else:
                loss_inv = result
                loss["inv_consistency"] = loss_inv
                loss["total"] = loss["total"] + opt.lambda_inv * loss_inv




        if stage == 'fine' and opt.use_cycle_motion and opt.lambda_cycle > 0 and not skip_hexplane_losses:
            time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device).repeat(gaussians.get_xyz.shape[0], 1)

            loss_cycle = gaussians.compute_cycle_motion_loss(
                time_tensor,
                sample_ratio=opt.inv_sample_ratio
            )

            loss["cycle_motion"] = loss_cycle
            loss["total"] = loss["total"] + opt.lambda_cycle * loss_cycle




        if stage == 'fine' and opt.use_jacobian_reg and opt.lambda_jac > 0 and not skip_hexplane_losses:
            time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device).repeat(gaussians.get_xyz.shape[0], 1)

            loss_jac = gaussians.compute_jacobian_loss(
                time_tensor,
                num_samples=opt.jacobian_num_samples,
                step_size=opt.jacobian_step_size
            )

            loss["jacobian"] = loss_jac
            loss["total"] = loss["total"] + opt.lambda_jac * loss_jac




        if stage == 'fine' and opt.use_mode_regularization and opt.lambda_mode > 0:
            if gaussians.use_low_rank_motion_modes:
                loss_mode = gaussians.compute_mode_regularization_loss()
                loss["mode_reg"] = loss_mode
                loss["total"] = loss["total"] + opt.lambda_mode * loss_mode




        if stage == 'fine' and opt.use_adaptive_gating and opt.lambda_gate > 0:
            if gaussians.use_low_rank_motion_modes and gaussians.use_adaptive_gating:
                loss_gate = gaussians.compute_gate_regularization_loss()
                loss["gate_reg"] = loss_gate
                loss["total"] = loss["total"] + opt.lambda_gate * loss_gate





        if stage == 'fine' and opt.use_trajectory_smoothing and opt.lambda_traj > 0 and not skip_hexplane_losses:
            time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device)
            loss_traj = gaussians.compute_trajectory_smoothing_loss(
                time_tensor,
                num_time_samples=opt.traj_num_time_samples,
                sample_ratio=0.1
            )
            loss["traj_smooth"] = loss_traj
            loss["total"] = loss["total"] + opt.lambda_traj * loss_traj



        if stage == 'fine' and opt.use_trainable_alpha and not use_v7_2:
            loss_alpha_reg = gaussians.compute_alpha_regularization_loss()
            if loss_alpha_reg > 0:
                loss["alpha_reg"] = loss_alpha_reg
                loss["total"] = loss["total"] + loss_alpha_reg

                current_alpha = gaussians.get_alpha(viewpoint_cam.time)
                if current_alpha is not None:
                    if isinstance(current_alpha, torch.Tensor):
                        loss["alpha"] = current_alpha.item() if current_alpha.numel() == 1 else current_alpha.mean().item()
                    else:
                        loss["alpha"] = current_alpha






        if stage == 'fine' and use_v7_2:
            time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device).repeat(gaussians.get_xyz.shape[0], 1)


            v7_2_lambda_b = getattr(opt, 'v7_2_lambda_b_reg', 1e-3)
            if v7_2_lambda_b > 0:
                loss_b = gaussians.compute_backward_magnitude_loss(time_tensor, sample_ratio=0.1)
                loss["v7_2_L_b"] = loss_b
                loss["total"] = loss["total"] + v7_2_lambda_b * loss_b


            v7_2_lambda_alpha = getattr(opt, 'v7_2_lambda_alpha_reg', 1e-3)
            if v7_2_lambda_alpha > 0 and gaussians.v7_2_alpha_learnable:
                loss_alpha_v7_2 = gaussians.compute_v7_2_alpha_regularization_loss()
                loss["v7_2_L_alpha"] = loss_alpha_v7_2
                loss["total"] = loss["total"] + v7_2_lambda_alpha * loss_alpha_v7_2


            v7_2_alpha = gaussians.get_v7_2_alpha()
            if v7_2_alpha is not None:
                loss["v7_2_alpha"] = v7_2_alpha.item() if isinstance(v7_2_alpha, torch.Tensor) else v7_2_alpha



            use_v7_2_1_cycle_canon = getattr(opt, 'use_v7_2_1_cycle_canon', False)
            if use_v7_2_1_cycle_canon:
                v7_2_1_lambda_cycle_canon = getattr(opt, 'v7_2_1_lambda_cycle_canon', 1e-3)
                if v7_2_1_lambda_cycle_canon > 0:
                    loss_cycle_canon = gaussians.compute_cycle_canon_loss(time, sample_ratio=1.0)
                    loss["v7_2_1_L_cycle_canon"] = loss_cycle_canon
                    loss["total"] = loss["total"] + v7_2_1_lambda_cycle_canon * loss_cycle_canon



            use_v7_3_timewarp = getattr(opt, 'use_v7_3_timewarp', False)
            if use_v7_3_timewarp:
                v7_3_lambda_fw = getattr(opt, 'v7_3_lambda_fw', 1e-3)
                v7_3_lambda_bw = getattr(opt, 'v7_3_lambda_bw', 1e-3)
                v7_3_lambda_fw_bw = getattr(opt, 'v7_3_lambda_fw_bw', 0.0)
                v7_3_delta_fraction = getattr(opt, 'v7_3_timewarp_delta_fraction', 0.1)

                timewarp_losses = gaussians.compute_timewarp_loss(
                    time,
                    delta_fraction=v7_3_delta_fraction,
                    compute_fw_bw=(v7_3_lambda_fw_bw > 0),
                    sample_ratio=1.0
                )


                if v7_3_lambda_fw > 0:
                    loss["v7_3_L_fw"] = timewarp_losses["L_fw"]
                    loss["total"] = loss["total"] + v7_3_lambda_fw * timewarp_losses["L_fw"]


                if v7_3_lambda_bw > 0:
                    loss["v7_3_L_bw"] = timewarp_losses["L_bw"]
                    loss["total"] = loss["total"] + v7_3_lambda_bw * timewarp_losses["L_bw"]


                if v7_3_lambda_fw_bw > 0 and "L_fw_bw" in timewarp_losses:
                    loss["v7_3_L_fw_bw"] = timewarp_losses["L_fw_bw"]
                    loss["total"] = loss["total"] + v7_3_lambda_fw_bw * timewarp_losses["L_fw_bw"]



            use_v7_3_1_sigma_rho = getattr(opt, 'use_v7_3_1_sigma_rho', False)
            if use_v7_3_1_sigma_rho:
                sigma_rho_losses = gaussians.compute_sigma_rho_temporal_losses(
                    time, opt, sample_ratio=1.0
                )

                v7_3_1_lambda_tv_rho = getattr(opt, 'v7_3_1_lambda_tv_rho', 1e-4)
                v7_3_1_lambda_tv_sigma = getattr(opt, 'v7_3_1_lambda_tv_sigma', 1e-4)
                v7_3_1_lambda_cycle_rho = getattr(opt, 'v7_3_1_lambda_cycle_rho', 1e-4)
                v7_3_1_lambda_cycle_sigma = getattr(opt, 'v7_3_1_lambda_cycle_sigma', 1e-4)


                if v7_3_1_lambda_tv_sigma > 0:
                    loss["v7_3_1_L_tv_sigma"] = sigma_rho_losses["L_tv_sigma"]
                    loss["total"] = loss["total"] + v7_3_1_lambda_tv_sigma * sigma_rho_losses["L_tv_sigma"]


                if v7_3_1_lambda_cycle_sigma > 0:
                    loss["v7_3_1_L_cycle_sigma"] = sigma_rho_losses["L_cycle_sigma"]
                    loss["total"] = loss["total"] + v7_3_1_lambda_cycle_sigma * sigma_rho_losses["L_cycle_sigma"]


                if v7_3_1_lambda_tv_rho > 0:
                    loss["v7_3_1_L_tv_rho"] = sigma_rho_losses["L_tv_rho"]
                    loss["total"] = loss["total"] + v7_3_1_lambda_tv_rho * sigma_rho_losses["L_tv_rho"]


                if v7_3_1_lambda_cycle_rho > 0:
                    loss["v7_3_1_L_cycle_rho"] = sigma_rho_losses["L_cycle_rho"]
                    loss["total"] = loss["total"] + v7_3_1_lambda_cycle_rho * sigma_rho_losses["L_cycle_rho"]



            use_v7_4_canonical_decode = getattr(opt, 'use_v7_4_canonical_decode', False)
            if use_v7_4_canonical_decode:
                canon_losses = gaussians.compute_canonical_sigma_rho_losses(
                    time, opt, sample_ratio=1.0
                )

                v7_4_lambda_cycle_sigma = getattr(opt, 'v7_4_lambda_cycle_canon_sigma', 1e-4)
                v7_4_lambda_cycle_rho = getattr(opt, 'v7_4_lambda_cycle_canon_rho', 1e-4)
                v7_4_lambda_prior_sigma = getattr(opt, 'v7_4_lambda_prior_sigma', 1e-4)
                v7_4_lambda_prior_rho = getattr(opt, 'v7_4_lambda_prior_rho', 1e-4)


                if v7_4_lambda_cycle_sigma > 0:
                    loss["v7_4_L_cycle_canon_Sigma"] = canon_losses["L_cycle_canon_Sigma"]
                    loss["total"] = loss["total"] + v7_4_lambda_cycle_sigma * canon_losses["L_cycle_canon_Sigma"]


                if v7_4_lambda_cycle_rho > 0:
                    loss["v7_4_L_cycle_canon_rho"] = canon_losses["L_cycle_canon_rho"]
                    loss["total"] = loss["total"] + v7_4_lambda_cycle_rho * canon_losses["L_cycle_canon_rho"]


                if v7_4_lambda_prior_sigma > 0:
                    loss["v7_4_L_prior_Sigma"] = canon_losses["L_prior_Sigma"]
                    loss["total"] = loss["total"] + v7_4_lambda_prior_sigma * canon_losses["L_prior_Sigma"]


                if v7_4_lambda_prior_rho > 0:
                    loss["v7_4_L_prior_rho"] = canon_losses["L_prior_rho"]
                    loss["total"] = loss["total"] + v7_4_lambda_prior_rho * canon_losses["L_prior_rho"]



            use_v7_5_full_timewarp = getattr(opt, 'use_v7_5_full_timewarp', False)
            if use_v7_5_full_timewarp:
                timewarp_losses = gaussians.compute_full_timewarp_sigma_rho_losses(
                    means3D, time, opt, sample_ratio=0.1
                )

                v7_5_lambda_fw_sigma = getattr(opt, 'v7_5_lambda_fw_sigma', 1e-5)
                v7_5_lambda_fw_rho = getattr(opt, 'v7_5_lambda_fw_rho', 1e-5)
                v7_5_lambda_bw_sigma = getattr(opt, 'v7_5_lambda_bw_sigma', 0.0)
                v7_5_lambda_bw_rho = getattr(opt, 'v7_5_lambda_bw_rho', 0.0)
                v7_5_lambda_rt_sigma = getattr(opt, 'v7_5_lambda_rt_sigma', 0.0)
                v7_5_lambda_rt_rho = getattr(opt, 'v7_5_lambda_rt_rho', 0.0)


                if v7_5_lambda_fw_sigma > 0:
                    loss["v7_5_L_fw_Sigma"] = timewarp_losses["L_fw_Sigma"]
                    loss["total"] = loss["total"] + v7_5_lambda_fw_sigma * timewarp_losses["L_fw_Sigma"]


                if v7_5_lambda_fw_rho > 0:
                    loss["v7_5_L_fw_rho"] = timewarp_losses["L_fw_rho"]
                    loss["total"] = loss["total"] + v7_5_lambda_fw_rho * timewarp_losses["L_fw_rho"]



                use_v7_5_1_bidirectional = getattr(opt, 'use_v7_5_1_roundtrip_full_state', False)
                v7_5_lambda_bw_sigma_eff = v7_5_lambda_bw_sigma
                v7_5_lambda_bw_rho_eff = v7_5_lambda_bw_rho
                if use_v7_5_1_bidirectional:
                    if v7_5_lambda_bw_sigma == 0:
                        v7_5_lambda_bw_sigma_eff = 1e-5
                    if v7_5_lambda_bw_rho == 0:
                        v7_5_lambda_bw_rho_eff = 1e-5

                if v7_5_lambda_bw_sigma_eff > 0:
                    loss["v7_5_L_bw_Sigma"] = timewarp_losses["L_bw_Sigma"]
                    loss["total"] = loss["total"] + v7_5_lambda_bw_sigma_eff * timewarp_losses["L_bw_Sigma"]


                if v7_5_lambda_bw_rho_eff > 0:
                    loss["v7_5_L_bw_rho"] = timewarp_losses["L_bw_rho"]
                    loss["total"] = loss["total"] + v7_5_lambda_bw_rho_eff * timewarp_losses["L_bw_rho"]


                if v7_5_lambda_rt_sigma > 0:
                    loss["v7_5_L_rt_Sigma"] = timewarp_losses["L_rt_Sigma"]
                    loss["total"] = loss["total"] + v7_5_lambda_rt_sigma * timewarp_losses["L_rt_Sigma"]


                if v7_5_lambda_rt_rho > 0:
                    loss["v7_5_L_rt_rho"] = timewarp_losses["L_rt_rho"]
                    loss["total"] = loss["total"] + v7_5_lambda_rt_rho * timewarp_losses["L_rt_rho"]






        use_anchor = getattr(hyper, 'use_anchor_deformation', False)
        use_hybrid = getattr(hyper, 'use_hybrid', False)
        use_taylor = getattr(hyper, 'use_taylor', False)

        if stage == 'fine' and use_anchor and gaussians.use_anchor_deformation:
            lambda_phys = getattr(hyper, 'lambda_phys', 0.1)
            lambda_anchor_smooth = getattr(hyper, 'lambda_anchor_smooth', 0.01)
            lambda_anchor_distortion = getattr(hyper, 'lambda_anchor_distortion', 0.0)
            lambda_anchor_time = getattr(hyper, 'lambda_anchor_time', 0.0)
            phys_warmup_steps = getattr(hyper, 'phys_warmup_steps', 2000)



            if use_hybrid:
                lambda_residual = getattr(hyper, 'lambda_residual', 0.05)
                residual_warmup_steps = getattr(hyper, 'residual_warmup_steps', 3000)
                fine_start = coarse_iter + 1
                steps_in_fine = iteration - fine_start



                if steps_in_fine < residual_warmup_steps:
                    gaussians.set_residual_learning_rate(0.0)
                else:

                    gaussians.set_residual_learning_rate(
                        opt.grid_lr_init * gaussians.spatial_lr_scale
                    )



                    if lambda_residual > 0:
                        L_residual = gaussians.get_residual_magnitude()
                        loss["residual_reg"] = L_residual
                        loss["total"] = loss["total"] + lambda_residual * L_residual




            if use_taylor:
                lambda_taylor = getattr(hyper, 'lambda_taylor', 0.01)
                if lambda_taylor > 0:
                    L_taylor = gaussians.get_affine_magnitude()
                    loss["taylor_reg"] = L_taylor
                    loss["total"] = loss["total"] + lambda_taylor * L_taylor





            should_compute_phys = (iteration >= phys_warmup_steps and lambda_phys > 0) or in_pretrain_stage
            if should_compute_phys:
                time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device)
                iteration_ratio = iteration / opt.iterations if opt.iterations > 0 else 0.0
                L_phys = gaussians.compute_physics_completion_loss(time_tensor, iteration_ratio)
                loss["phys_completion"] = L_phys


                phys_weight = 1.0 if in_pretrain_stage else lambda_phys
                loss["total"] = loss["total"] + phys_weight * L_phys



            if lambda_anchor_smooth > 0:
                L_anchor_smooth = gaussians.compute_anchor_smoothness_loss()
                loss["anchor_smooth"] = L_anchor_smooth
                loss["total"] = loss["total"] + lambda_anchor_smooth * L_anchor_smooth

            if lambda_anchor_time > 0 and gaussians._deformation_anchor is not None:
                time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device)
                L_anchor_time = gaussians._deformation_anchor.compute_anchor_time_smooth_loss(time_tensor)
                loss["anchor_time"] = L_anchor_time
                loss["total"] = loss["total"] + lambda_anchor_time * L_anchor_time

            if lambda_anchor_distortion > 0 and gaussians._deformation_anchor is not None:
                L_anchor_dist = gaussians._deformation_anchor.compute_anchor_distortion_loss()
                loss["anchor_distortion"] = L_anchor_dist
                loss["total"] = loss["total"] + lambda_anchor_distortion * L_anchor_dist

            a1_reg_enable = getattr(hyper, 'a1_reg_enable', False)
            a1_reg_lambda = getattr(hyper, 'a1_reg_lambda', 0.0)
            if a1_reg_enable and a1_reg_lambda > 0 and gaussians._deformation_anchor is not None:
                L_a1 = gaussians._deformation_anchor.compute_a1_regularization_loss()
                if L_a1 is not None:
                    loss["a1_reg"] = L_a1
                    loss["total"] = loss["total"] + a1_reg_lambda * L_a1


            use_consistency_mask = getattr(hyper, 'use_consistency_mask', False)
            lambda_consist = getattr(hyper, 'lambda_consist', 0.1)
            if use_consistency_mask and lambda_consist > 0:
                time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device)
                L_consist = gaussians.compute_consistency_loss(time_tensor)
                loss["consistency"] = L_consist
                loss["total"] = loss["total"] + lambda_consist * L_consist


            use_temporal_interp = getattr(hyper, 'use_temporal_interp', False)
            lambda_interp = getattr(hyper, 'lambda_interp', 0.1)
            if use_temporal_interp and lambda_interp > 0:
                time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device)
                L_temporal = gaussians.compute_temporal_smoothness_loss(time_tensor)
                loss["temporal_smooth"] = L_temporal
                loss["total"] = loss["total"] + lambda_interp * L_temporal



            use_spatiotemporal_mask = getattr(hyper, 'use_spatiotemporal_mask', False)
            lambda_lagbert = getattr(hyper, 'lambda_lagbert', 0.5)
            if use_spatiotemporal_mask and lambda_lagbert > 0:


                if _v16_lagbert_cached is not None:
                    L_lagbert = _v16_lagbert_cached
                else:
                    time_tensor = torch.tensor(viewpoint_cam.time).to(gaussians.get_xyz.device)
                    _, L_lagbert = gaussians.compute_lagbert_loss(time_tensor, is_training=True)
                loss["lagbert"] = L_lagbert
                loss["total"] = loss["total"] + lambda_lagbert * L_lagbert


            use_learnable_balance = getattr(hyper, 'use_learnable_balance', False)
            lambda_balance = getattr(hyper, 'lambda_balance', 0.0)
            if use_learnable_balance and gaussians._deformation_anchor is not None:

                current_alpha = gaussians._deformation_anchor.get_balance_alpha()
                loss["balance_alpha"] = current_alpha


                if lambda_balance > 0:
                    L_balance = gaussians._deformation_anchor.compute_balance_regularization_loss(alpha_target=0.5)
                    loss["balance_reg"] = L_balance.item()
                    loss["total"] = loss["total"] + lambda_balance * L_balance


            use_uncertainty_fusion = getattr(hyper, 'use_uncertainty_fusion', False)
            if use_uncertainty_fusion and gaussians._deformation_anchor is not None:


                loss["total"] = gaussians._deformation_anchor.compute_kendall_loss(loss["total"])


                unc_stats = gaussians._deformation_anchor.get_uncertainty_stats()
                if unc_stats:
                    loss["unc_weight_hex"] = unc_stats.get('weight_hex', 0.5)
                    loss["unc_weight_anchor"] = unc_stats.get('weight_anchor', 0.5)
                    loss["unc_sigma_hex"] = unc_stats.get('sigma_hex', 1.0)
                    loss["unc_sigma_anchor"] = unc_stats.get('sigma_anchor', 1.0)






            fusion_mode = getattr(hyper, 'fusion_mode', 'fixed_alpha')
            m1_lambda_gate = getattr(hyper, 'm1_lambda_gate', 0.0)
            m1_lambda_uncertainty = getattr(hyper, 'm1_lambda_uncertainty', 0.0)
            if fusion_mode == 'uncertainty_gated' and gaussians._deformation_anchor is not None:

                if m1_lambda_gate > 0:
                    L_gate = gaussians._deformation_anchor.compute_gate_sparsity_loss()
                    loss["gate_sparsity"] = L_gate
                    loss["total"] = loss["total"] + m1_lambda_gate * L_gate


                if m1_lambda_uncertainty > 0:
                    L_unc = gaussians._deformation_anchor.compute_uncertainty_supervision_loss()
                    loss["uncertainty_supervision"] = L_unc
                    loss["total"] = loss["total"] + m1_lambda_uncertainty * L_unc


                m1_stats = gaussians._deformation_anchor.get_m1_statistics()
                if m1_stats.get('beta_mean') is not None:
                    loss["m1_beta_mean"] = m1_stats['beta_mean']
                    loss["m1_beta_min"] = m1_stats['beta_min']
                    loss["m1_beta_max"] = m1_stats['beta_max']
                if m1_stats.get('s_E_mean') is not None:
                    loss["m1_s_E_mean"] = m1_stats['s_E_mean']


                if iteration % 1000 == 0:
                    hex_w = m1_stats.get('beta_mean', 0.01)
                    gamma = hex_w - 0.01 if hex_w else 0
                    print(f"[M1.2] iter={iteration}: hex_weight={hex_w:.4f} (γ={gamma:+.4f}), "
                          f"s_E_mean={m1_stats.get('s_E_mean', 0):.4f}")




            if fusion_mode == 'bounded_perturb' and gaussians._deformation_anchor is not None:
                m2_stats = gaussians._deformation_anchor.get_m2_statistics()
                if m2_stats.get('eps_raw') is not None:
                    loss["m2_eps_raw"] = m2_stats['eps_raw']
                    loss["m2_eps_eff"] = m2_stats['eps_eff']
                    loss["m2_rho"] = m2_stats['rho']
                    loss["m2_warmup_ratio"] = m2_stats['warmup_ratio']

                    if m2_stats.get('mean_norm_E') is not None:
                        loss["m2_norm_E"] = m2_stats['mean_norm_E']
                        loss["m2_norm_H"] = m2_stats['mean_norm_H']


                if iteration % 1000 == 0:
                    eps_raw = m2_stats.get('eps_raw', 0)
                    eps_eff = m2_stats.get('eps_eff', 0)
                    rho = m2_stats.get('rho', 0)
                    is_frozen = m2_stats.get('is_frozen', False)
                    warmup_ratio = m2_stats.get('warmup_ratio', 1.0)
                    schedule_mode = m2_stats.get('schedule_mode', 'none')
                    residual_mode = m2_stats.get('residual_mode', 'none')
                    mean_norm_E = m2_stats.get('mean_norm_E', 0)
                    mean_norm_H = m2_stats.get('mean_norm_H', 0)
                    frozen_str = " [FROZEN]" if is_frozen else ""
                    if residual_mode == 'none':

                        print(f"[M2.1] iter={iteration}: ε_raw={eps_raw:.6f}, ε_eff={eps_eff:.6f}, "
                              f"ρ={rho:.4f}, warmup={warmup_ratio:.2f}, mode={schedule_mode}{frozen_str}")
                    else:

                        print(f"[M2.2] iter={iteration}: ε_raw={eps_raw:.6f}, ε_eff={eps_eff:.6f}, "
                              f"ρ={rho:.4f}, H={residual_mode}, ||Δ||={mean_norm_E:.4f}, ||H||={mean_norm_H:.4f}{frozen_str}")







            if (fusion_mode == 'bounded_perturb' and
                gaussians._deformation_anchor is not None and
                gaussians._deformation_anchor.lp_enable):

                L_LP = gaussians._deformation_anchor.compute_lp_loss()
                lambda_lp = gaussians._deformation_anchor.lambda_lp
                loss["L_LP"] = L_LP
                loss["total"] = loss["total"] + lambda_lp * L_LP


                lp_stats = gaussians._deformation_anchor.get_lp_statistics()
                if lp_stats.get('lp_loss') is not None:
                    loss["m3_lp_loss"] = lp_stats['lp_loss']
                    loss["m3_lp_mean"] = lp_stats['lp_mean']
                    loss["m3_lp_ratio"] = lp_stats['lp_ratio']


                if iteration % 1000 == 0:
                    lp_loss = lp_stats.get('lp_loss', 0)
                    lp_mean = lp_stats.get('lp_mean', 0)
                    lp_ratio = lp_stats.get('lp_ratio', 0)
                    lp_mode = lp_stats.get('lp_mode', 'knn_mean')
                    print(f"[M3] iter={iteration}: L_LP={lp_loss:.6f}, ||LP(Δ)||={lp_mean:.4f}, "
                          f"ratio={lp_ratio:.4f}, mode={lp_mode}")







            if (fusion_mode == 'bounded_perturb' and
                gaussians._deformation_anchor is not None and
                gaussians._deformation_anchor.decouple_enable):


                means3D = gaussians.get_xyz
                time_input = viewpoint_cam.time
                if isinstance(time_input, (int, float)):
                    time_input = torch.tensor([[time_input]], device='cuda')

                L_decouple = gaussians._deformation_anchor.compute_decouple_loss(means3D, time_input)
                lambda_decouple = gaussians._deformation_anchor.lambda_decouple
                loss["L_decouple"] = L_decouple
                loss["total"] = loss["total"] + lambda_decouple * L_decouple


                decouple_stats = gaussians._deformation_anchor.get_decouple_statistics()
                if decouple_stats.get('decouple_loss') is not None:
                    loss["m4_decouple_loss"] = decouple_stats['decouple_loss']
                    loss["m4_corr_mean"] = decouple_stats['corr_mean']
                    if decouple_stats.get('grad_L_norm') is not None:
                        loss["m4_grad_L_norm"] = decouple_stats['grad_L_norm']
                        loss["m4_grad_E_norm"] = decouple_stats['grad_E_norm']


                if iteration % 1000 == 0:
                    dec_loss = decouple_stats.get('decouple_loss', 0)
                    corr_mean = decouple_stats.get('corr_mean', 0)
                    dec_mode = decouple_stats.get('decouple_mode', 'velocity_corr')
                    stopgrad = decouple_stats.get('stopgrad_L', True)
                    grad_L = decouple_stats.get('grad_L_norm')
                    grad_E = decouple_stats.get('grad_E_norm')
                    if grad_L is not None:
                        print(f"[M4] iter={iteration}: L_dec={dec_loss:.6f}, |cos|={corr_mean:.4f}, "
                              f"||g_L||={grad_L:.4f}, ||g_E||={grad_E:.4f}, mode={dec_mode}, sg_L={stopgrad}")
                    else:
                        print(f"[M4] iter={iteration}: L_dec={dec_loss:.6f}, |cos|={corr_mean:.4f}, "
                              f"mode={dec_mode}, stopgrad_L={stopgrad}")










            if (fusion_mode == 'bounded_perturb' and
                gaussians._deformation_anchor is not None and
                gaussians._deformation_anchor.phase_eps_enable):

                phase_eps_smooth_lambda = getattr(hyper, 'phase_eps_smooth_lambda', 1e-4)
                if phase_eps_smooth_lambda > 0:
                    L_smooth = gaussians._deformation_anchor.compute_phase_eps_smooth_loss()
                    loss["m5_L_smooth"] = L_smooth
                    loss["total"] = loss["total"] + phase_eps_smooth_lambda * L_smooth


                m5_stats = gaussians._deformation_anchor.get_phase_eps_stats()
                if m5_stats:
                    loss["m5_mean_eps"] = m5_stats.get('mean_eps', 0)
                    loss["m5_min_eps"] = m5_stats.get('min_eps', 0)
                    loss["m5_max_eps"] = m5_stats.get('max_eps', 0)
                    loss["m5_std_eps"] = m5_stats.get('std_eps', 0)


                if iteration % 1000 == 0:
                    mean_eps = m5_stats.get('mean_eps', 0)
                    min_eps = m5_stats.get('min_eps', 0)
                    max_eps = m5_stats.get('max_eps', 0)
                    std_eps = m5_stats.get('std_eps', 0)
                    mode = m5_stats.get('mode', 'per_frame')
                    is_frozen = m5_stats.get('is_frozen', False)
                    frozen_str = " [FROZEN]" if is_frozen else ""
                    print(f"[M5] iter={iteration}: ε(t) mean={mean_eps:.4f}, "
                          f"min={min_eps:.4f}, max={max_eps:.4f}, std={std_eps:.4f}, "
                          f"mode={mode}{frozen_str}")








            if (fusion_mode == 'bounded_perturb' and
                gaussians._deformation_anchor is not None and
                gaussians._deformation_anchor.hpass_enable):


                m6_stats = gaussians._deformation_anchor.get_m6_statistics()
                if m6_stats:
                    loss["m6_eps_high"] = m6_stats.get('eps_high', 0)
                    loss["m6_eps_low"] = m6_stats.get('eps_low', 0)
                    loss["m6_E_low"] = m6_stats.get('E_low', 0)
                    loss["m6_E_high"] = m6_stats.get('E_high', 0)
                    loss["m6_E_ratio"] = m6_stats.get('E_ratio', 0)


                if iteration % 1000 == 0:
                    eps_high = m6_stats.get('eps_high', 0)
                    eps_low = m6_stats.get('eps_low', 0)
                    E_low = m6_stats.get('E_low', 0)
                    E_high = m6_stats.get('E_high', 0)
                    E_ratio = m6_stats.get('E_ratio', 0)
                    eps_low_mode = m6_stats.get('eps_low_mode', 'zero')
                    is_frozen = m6_stats.get('is_frozen', False)
                    frozen_str = " [FROZEN]" if is_frozen else ""
                    print(f"[M6] iter={iteration}: ε_high={eps_high:.4f}, ε_low={eps_low:.4f}, "
                          f"E_low={E_low:.4f}, E_high={E_high:.4f}, ratio={E_ratio:.4f}, "
                          f"mode={eps_low_mode}{frozen_str}")




            if (gaussians._deformation_anchor is not None and
                gaussians._deformation_anchor.transport_correct_enable):


                m8_stats = gaussians._deformation_anchor.get_m8_statistics()
                if m8_stats:
                    loss["m8_eps"] = m8_stats.get('eps', 0) or 0
                    loss["m8_delta_norm"] = m8_stats.get('delta_norm', 0) or 0
                    loss["m8_transport_norm"] = m8_stats.get('transport_norm', 0) or 0
                    if m8_stats.get('budget_loss') is not None:
                        loss["m8_budget_loss"] = m8_stats.get('budget_loss', 0)

                        loss["total"] = loss["total"] + m8_stats.get('budget_loss', 0)


                    if iteration % 1000 == 0:
                        eps = m8_stats.get('eps', 0) or 0
                        delta_norm = m8_stats.get('delta_norm', 0) or 0
                        transport_norm = m8_stats.get('transport_norm', 0) or 0
                        comoving = m8_stats.get('comoving', True)
                        learnable = m8_stats.get('learnable_beta', False)
                        budget_loss = m8_stats.get('budget_loss')
                        frame_str = "comoving" if comoving else "original"
                        beta_str = f", β_budget_loss={budget_loss:.6f}" if budget_loss is not None else ""
                        print(f"[M8] iter={iteration}: ε={eps:.4f}, ||Δ||={delta_norm:.4f}, "
                              f"||Φ_L||={transport_norm:.4f}, frame={frame_str}{beta_str}")




            if (gaussians._deformation_anchor is not None and
                gaussians._deformation_anchor.per_anchor_gamma):


                s1_loss = gaussians._deformation_anchor.get_s1_loss()
                if s1_loss is not None:
                    loss["total"] = loss["total"] + s1_loss


                s1_stats = gaussians._deformation_anchor.get_s1_statistics()
                if s1_stats:
                    loss["s1_gamma_mean"] = s1_stats.get('gamma_mean', 0)
                    loss["s1_gamma_std"] = s1_stats.get('gamma_std', 0)
                    if s1_stats.get('graph_loss') is not None:
                        loss["s1_graph_loss"] = s1_stats.get('graph_loss', 0)
                    if s1_stats.get('temp_loss') is not None:
                        loss["s1_temp_loss"] = s1_stats.get('temp_loss', 0)


                    if iteration % 1000 == 0:
                        gamma_mean = s1_stats.get('gamma_mean', 0)
                        gamma_std = s1_stats.get('gamma_std', 0)
                        graph_loss = s1_stats.get('graph_loss')
                        temp_loss = s1_stats.get('temp_loss')
                        loss_str = ""
                        if graph_loss is not None:
                            loss_str += f", L_graph={graph_loss:.6f}"
                        if temp_loss is not None:
                            loss_str += f", L_temp={temp_loss:.6f}"
                        print(f"[s1] iter={iteration}: γ_mean={gamma_mean:.5f}, γ_std={gamma_std:.5f}{loss_str}")




            if (gaussians._deformation_anchor is not None and
                getattr(gaussians._deformation_anchor, 's7_per_anchor_wA', False)):

                s7_loss = gaussians._deformation_anchor.get_s7_loss()
                if s7_loss is not None:
                    loss["total"] = loss["total"] + s7_loss

                s7_stats = gaussians._deformation_anchor.get_s7_statistics()
                if s7_stats:
                    loss["s7_wA_mean"] = s7_stats.get('wA_mean', 0)
                    loss["s7_wA_std"] = s7_stats.get('wA_std', 0)
                    if s7_stats.get('graph_loss') is not None:
                        loss["s7_graph_loss"] = s7_stats.get('graph_loss', 0)
                    if s7_stats.get('temp_loss') is not None:
                        loss["s7_temp_loss"] = s7_stats.get('temp_loss', 0)

                    if iteration % 1000 == 0:
                        wA_mean = s7_stats.get('wA_mean', 0)
                        wA_std = s7_stats.get('wA_std', 0)
                        wA_min = s7_stats.get('wA_min', 0)
                        wA_max = s7_stats.get('wA_max', 0)
                        graph_loss = s7_stats.get('graph_loss')
                        temp_loss = s7_stats.get('temp_loss')
                        loss_str = ""
                        if graph_loss is not None:
                            loss_str += f", L_graph={graph_loss:.6f}"
                        if temp_loss is not None:
                            loss_str += f", L_temp={temp_loss:.6f}"
                        print(f"[s7] iter={iteration}: wA_mean={wA_mean:.5f}, wA_std={wA_std:.5f}, wA_min={wA_min:.5f}, wA_max={wA_max:.5f}{loss_str}")

        if pipe.debug:
            _assert_finite("loss/total(pre-backward)", loss["total"], iteration)
            _assert_finite("gaussians/_xyz", gaussians._xyz, iteration)
            _assert_finite("gaussians/_scaling", gaussians._scaling, iteration)
            _assert_finite("gaussians/_rotation", gaussians._rotation, iteration)
            _assert_finite("gaussians/_density", gaussians._density, iteration)

        if not torch.isfinite(loss["total"]):
            tqdm.write(f"[ITER {iteration}] Non-finite total loss detected, skipping backward/step.")
            gaussians.optimizer.zero_grad(set_to_none=True)
            if learnable_weights_optimizer is not None:
                learnable_weights_optimizer.zero_grad(set_to_none=True)
            if phase_gated_optimizer is not None:
                phase_gated_optimizer.zero_grad(set_to_none=True)
            if dual_volume_optimizer is not None:
                dual_volume_optimizer.zero_grad(set_to_none=True)
            continue

        loss["total"].backward()


        if (gaussians._deformation_anchor is not None and
            gaussians._deformation_anchor.should_freeze_rho()):
            if hasattr(gaussians._deformation_anchor, 'rho') and gaussians._deformation_anchor.rho.grad is not None:
                gaussians._deformation_anchor.rho.grad.zero_()



            if (gaussians._deformation_anchor.phase_eps_enable and
                gaussians._deformation_anchor.phase_epsilon is not None):
                for param in gaussians._deformation_anchor.phase_epsilon.parameters():
                    if param.grad is not None:
                        param.grad.zero_()


            if gaussians._deformation_anchor.hpass_enable:
                if hasattr(gaussians._deformation_anchor, 'rho_high') and gaussians._deformation_anchor.rho_high is not None:
                    if gaussians._deformation_anchor.rho_high.grad is not None:
                        gaussians._deformation_anchor.rho_high.grad.zero_()
                if hasattr(gaussians._deformation_anchor, 'rho_low') and gaussians._deformation_anchor.rho_low is not None:
                    if gaussians._deformation_anchor.rho_low.grad is not None:
                        gaussians._deformation_anchor.rho_low.grad.zero_()

        iter_end.record()
        torch.cuda.synchronize()


        with torch.no_grad():


            if not in_pretrain_stage:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
            if iteration < opt.densify_until_iter and not in_pretrain_stage:
                if (
                    iteration > opt.densify_from_iter
                    and iteration % opt.densification_interval == 0
                ):
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        opt.density_min_threshold,
                        opt.max_screen_size,
                        max_scale,
                        opt.max_num_gaussians,
                        densify_scale_threshold,
                        bbox,
                    )
            if gaussians.get_density.shape[0] == 0:
                raise ValueError(
                    "No Gaussian left. Change adaptive control hyperparameters!"
                )


            if iteration < train_iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)


                if learnable_weights_optimizer is not None:
                    learnable_weights_optimizer.step()
                    learnable_weights_optimizer.zero_grad(set_to_none=True)


                if phase_gated_optimizer is not None:
                    phase_gated_optimizer.step()
                    phase_gated_optimizer.zero_grad(set_to_none=True)


                if dual_volume_optimizer is not None:
                    dual_volume_optimizer.step()
                    dual_volume_optimizer.zero_grad(set_to_none=True)


            if iteration in saving_iterations or iteration == train_iterations:
                tqdm.write(f"[ITER {iteration}] Saving Gaussians")
                scene.save(iteration, queryfunc, stage)


            if iteration in checkpoint_iterations:
                tqdm.write(f"[ITER {iteration}] Saving Checkpoint")
                torch.save(
                    (gaussians.capture(), iteration),
                    ckpt_save_path + "/chkpnt" + str(iteration) + ".pth",
                )


            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "loss": f"{loss['total'].item():.1e}",
                        "pts": f"{gaussians.get_density.shape[0]:2.1e}",
                    }
                )
                progress_bar.update(10)
            if iteration == train_iterations:
                progress_bar.close()


            metrics = {}
            for l in loss:

                if isinstance(loss[l], (int, float)):
                    metrics["loss_" + l] = loss[l]
                else:
                    metrics["loss_" + l] = loss[l].item()
            for param_group in gaussians.optimizer.param_groups:
                metrics[f"lr_{param_group['name']}"] = param_group["lr"]

            period_log = math.exp(max(min(gaussians.period.item(), 20.0), -20.0))
            if not math.isfinite(period_log):
                period_log = 1.0
            metrics['period'] = period_log


            if stage == 'coarse' and opt.use_static_reweighting:
                metrics['s1_weight'] = s1_weight

                if opt.static_reweight_method == "residual" and static_reweight_manager is not None:

                    if iteration % 500 == 0:
                        s1_stats = static_reweight_manager.get_statistics()
                        for key, value in s1_stats.items():
                            metrics[f's1_{key}'] = value

                elif opt.static_reweight_method == "learnable" and learnable_static_weights is not None:
                    metrics['s1_L_mean'] = s1_L_mean

                    if iteration % 500 == 0:
                        s1_stats = learnable_static_weights.get_statistics()
                        for key, value in s1_stats.items():
                            metrics[f's1_{key}'] = value


            if stage == 'coarse' and opt.use_phase_gated_static and phase_gated_static is not None:
                metrics['s2_weight'] = s2_weight
                metrics['s2_L_win'] = s2_L_win


                if iteration % 500 == 0:
                    s2_stats = phase_gated_static.get_statistics()
                    for key, value in s2_stats.items():
                        metrics[f's2_{key}'] = value


            if stage == 'coarse' and opt.use_s3_dual_static_volume and dual_static_volume is not None:
                metrics['s3_L_V'] = s3_L_V
                metrics['s3_L_distill'] = s3_L_distill
                metrics['s3_L_VTV'] = s3_L_VTV


                if iteration % 500 == 0:
                    s3_stats = dual_static_volume.get_statistics()
                    for key, value in s3_stats.items():
                        metrics[f's3_{key}'] = value


            if stage == 'coarse' and opt.use_s4_temporal_ensemble_static and temporal_ensemble_static is not None:
                metrics['s4_L_vol'] = s4_L_vol
                metrics['s4_L_proj_avg'] = s4_L_proj_avg


                if iteration % 500 == 0:
                    s4_stats = temporal_ensemble_static.get_statistics()
                    for key, value in s4_stats.items():
                        if not isinstance(value, list):
                            metrics[f's4_{key}'] = value


            if stage == 'fine' and getattr(hyper, 'use_anchor_deformation', False) and gaussians.use_anchor_deformation:
                if "phys_completion" in loss:
                    metrics['leo_L_phys'] = loss["phys_completion"].item() if isinstance(loss["phys_completion"], torch.Tensor) else loss["phys_completion"]
                if "anchor_smooth" in loss:
                    metrics['leo_L_anchor_smooth'] = loss["anchor_smooth"].item() if isinstance(loss["anchor_smooth"], torch.Tensor) else loss["anchor_smooth"]
                if "anchor_distortion" in loss:
                    metrics['leo_L_anchor_distortion'] = loss["anchor_distortion"].item() if isinstance(loss["anchor_distortion"], torch.Tensor) else loss["anchor_distortion"]
                if "a1_reg" in loss:
                    metrics['leo_L_anchor_reg'] = loss["a1_reg"].item() if isinstance(loss["a1_reg"], torch.Tensor) else loss["a1_reg"]
                if gaussians._deformation_anchor is not None:
                    a1_stats = gaussians._deformation_anchor.get_a1_stats()
                    for k, v in a1_stats.items():
                        if v is not None:
                            metrics[k] = v

            training_report(
                tb_writer,
                iteration,
                metrics,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                lambda x, y, z: render(x, y, pipe, z),
                queryfunc,
                stage,
                eval_temporal_metrics=args.eval_temporal_metrics,
            )

def training_report(
    tb_writer,
    iteration,
    metrics_train,
    elapsed,
    testing_iterations,
    scene: Scene,
    renderFunc,
    queryFunc,
    stage,
    eval_temporal_metrics: bool = False,
):

    if tb_writer:
        for key in list(metrics_train.keys()):
            tb_writer.add_scalar(f"train/{key}", metrics_train[key], iteration)
        tb_writer.add_scalar("train/iter_time", elapsed, iteration)
        tb_writer.add_scalar(
            "train/total_points", scene.gaussians.get_xyz.shape[0], iteration
        )

    if iteration in testing_iterations:

        eval_save_path = osp.join(scene.model_path, "eval", f"iter_{iteration:06d}")
        os.makedirs(eval_save_path, exist_ok=True)
        torch.cuda.empty_cache()

        validation_configs = [
            {"name": "render_train", "cameras": scene.getTrainCameras()},
            {"name": "render_test", "cameras": scene.getTestCameras()},
        ]
        psnr_2d, ssim_2d = None, None
        for config in validation_configs:
            if config["cameras"] and len(config["cameras"]) > 0:
                images = []
                gt_images = []
                image_show_2d = []

                show_idx = np.linspace(0, len(config["cameras"]), 7).astype(int)[1:-1]
                for idx, viewpoint in enumerate(config["cameras"]):
                    image = renderFunc(
                        viewpoint,
                        scene.gaussians,
                        stage,
                    )["render"]
                    gt_image = viewpoint.original_image.to("cuda")
                    images.append(image)
                    gt_images.append(gt_image)
                    if tb_writer and idx in show_idx:
                        image_show_2d.append(
                            torch.from_numpy(
                                show_two_slice(
                                    gt_image[0],
                                    image[0],
                                    f"{viewpoint.image_name} gt",
                                    f"{viewpoint.image_name} render",
                                    vmin=gt_image[0].min() if iteration != 1 else None,
                                    vmax=gt_image[0].max() if iteration != 1 else None,
                                    save=True,
                                )
                            )
                        )
                images = torch.concat(images, 0).permute(1, 2, 0)
                gt_images = torch.concat(gt_images, 0).permute(1, 2, 0)
                psnr_2d, psnr_2d_projs = metric_proj(gt_images, images, "psnr")
                ssim_2d, ssim_2d_projs = metric_proj(gt_images, images, "ssim")
                eval_dict_2d = {
                    "psnr_2d": psnr_2d,
                    "ssim_2d": ssim_2d,
                    "psnr_2d_projs": psnr_2d_projs,
                    "ssim_2d_projs": ssim_2d_projs,
                }
                with open(
                    osp.join(eval_save_path, f"eval2d_{config['name']}.yml"),
                    "w",
                ) as f:
                    yaml.dump(
                        eval_dict_2d, f, default_flow_style=False, sort_keys=False
                    )

                if tb_writer:
                    image_show_2d = torch.from_numpy(
                        np.concatenate(image_show_2d, axis=0)
                    )[None].permute([0, 3, 1, 2])
                    tb_writer.add_images(
                        config["name"] + f"/{viewpoint.image_name}",
                        image_show_2d,
                        global_step=iteration,
                    )
                    tb_writer.add_scalar(
                        config["name"] + "/psnr_2d", psnr_2d, iteration
                    )
                    tb_writer.add_scalar(
                        config["name"] + "/ssim_2d", ssim_2d, iteration
                    )


        breath_cycle = 3.0
        num_phases = 10
        phase_time = breath_cycle / num_phases
        mid_phase_time = phase_time / 2
        scanTime = 60.0
        psnr_3d_list = []
        ssim_3d_list = []
        ssim_3d_axis_x_list = []
        ssim_3d_axis_y_list = []
        ssim_3d_axis_z_list = []
        temporal_l1_3d_list = []
        temporal_ssim_3d_list = []
        prev_vol_pred = None
        with torch.no_grad():
            for t in range(10):
                time = (mid_phase_time + phase_time * t) / scanTime
                vol_pred = queryFunc(scene.gaussians, time, stage)["vol"]
                vol_gt = scene.vol_gt[t]
                psnr_3d, _ = metric_vol(vol_gt, vol_pred, "psnr")
                ssim_3d, ssim_3d_axis = metric_vol(vol_gt, vol_pred, "ssim")
                psnr_3d_list.append(psnr_3d)
                ssim_3d_list.append(ssim_3d)
                ssim_3d_axis_x_list.append(ssim_3d_axis[0])
                ssim_3d_axis_y_list.append(ssim_3d_axis[1])
                ssim_3d_axis_z_list.append(ssim_3d_axis[2])

                if eval_temporal_metrics:
                    if prev_vol_pred is not None:
                        temporal_l1_3d_list.append(
                            float(torch.mean(torch.abs(vol_pred - prev_vol_pred)).item())
                        )
                        temporal_ssim_3d, _ = metric_vol(
                            prev_vol_pred, vol_pred, "ssim"
                        )
                        temporal_ssim_3d_list.append(float(temporal_ssim_3d))
                    prev_vol_pred = vol_pred
                if tb_writer:
                    image_show_3d = np.concatenate(
                        [
                            show_two_slice(
                                vol_gt[..., i],
                                vol_pred[..., i],
                                f"slice {i} gt",
                                f"slice {i} pred",
                                vmin=vol_gt[..., i].min(),
                                vmax=vol_gt[..., i].max(),
                                save=True,
                            )
                            for i in np.linspace(0, vol_gt.shape[2], 7).astype(int)[1:-1]
                        ],
                        axis=0,
                    )
                    image_show_3d = torch.from_numpy(image_show_3d)[None].permute([0, 3, 1, 2])
                    tb_writer.add_images(
                        f"reconstruction/slice-gt_pred_diff-T{t}",
                        image_show_3d,
                        global_step=iteration,
                    )
                    tb_writer.add_scalar(f"reconstruction/psnr_3d_T{t}", psnr_3d, iteration)
                    tb_writer.add_scalar(f"reconstruction/ssim_3d_T{t}", ssim_3d, iteration)
        psnr_3d_mean = float(np.array(psnr_3d_list).mean())
        ssim_3d_mean = float(np.array(ssim_3d_list).mean())

        temporal_l1_3d_mean = None
        temporal_ssim_3d_mean = None
        if eval_temporal_metrics:
            if len(temporal_l1_3d_list) > 0:
                temporal_l1_3d_mean = float(np.array(temporal_l1_3d_list).mean())
            if len(temporal_ssim_3d_list) > 0:
                temporal_ssim_3d_mean = float(
                    np.array(temporal_ssim_3d_list).mean()
                )
        eval_dict = {
                "psnr_3d": psnr_3d_list,
                "ssim_3d": ssim_3d_list,
                "ssim_3d_x": ssim_3d_axis_x_list,
                "ssim_3d_y": ssim_3d_axis_y_list,
                "ssim_3d_z": ssim_3d_axis_z_list,
                "psnr_3d_mean": psnr_3d_mean,
                "ssim_3d_mean": ssim_3d_mean,
            }
        if eval_temporal_metrics:
            eval_dict["temporal_l1_3d"] = temporal_l1_3d_list
            eval_dict["temporal_ssim_3d"] = temporal_ssim_3d_list
            eval_dict["temporal_l1_3d_mean"] = temporal_l1_3d_mean
            eval_dict["temporal_ssim_3d_mean"] = temporal_ssim_3d_mean
        with open(osp.join(eval_save_path, "eval3d.yml"), "w") as f:
            yaml.dump(eval_dict, f, default_flow_style=False, sort_keys=False)
        if tb_writer:
            tb_writer.add_scalar(f"reconstruction/psnr_3d_mean", psnr_3d_mean, iteration)
            tb_writer.add_scalar(f"reconstruction/ssim_3d_mean", ssim_3d_mean, iteration)
            if eval_temporal_metrics:
                if temporal_l1_3d_mean is not None:
                    tb_writer.add_scalar(
                        f"reconstruction/temporal_l1_3d_mean",
                        temporal_l1_3d_mean,
                        iteration,
                    )
                if temporal_ssim_3d_mean is not None:
                    tb_writer.add_scalar(
                        f"reconstruction/temporal_ssim_3d_mean",
                        temporal_ssim_3d_mean,
                        iteration,
                    )

        msg = (
            f"[ITER {iteration}] Evaluating: psnr3d {psnr_3d_mean:.3f}, ssim3d {ssim_3d_mean:.3f}, "
            f"psnr2d {psnr_2d:.3f}, ssim2d {ssim_2d:.3f}"
        )
        if eval_temporal_metrics:
            if temporal_l1_3d_mean is not None:
                msg += f", temporal_l1_3d {temporal_l1_3d_mean:.6f}"
            if temporal_ssim_3d_mean is not None:
                msg += f", temporal_ssim_3d {temporal_ssim_3d_mean:.6f}"
        tqdm.write(msg)


        if tb_writer:
            density_hist = scene.gaussians.get_density.detach().reshape(-1)
            density_hist = density_hist[torch.isfinite(density_hist)]
            if density_hist.numel() > 0:
                tb_writer.add_histogram(
                    "scene/density_histogram", density_hist, iteration
                )

    torch.cuda.empty_cache()

if __name__ == "__main__":


    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[5_000, 7_000, 10_000, 20_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--save_checkpoint", action="store_true",
                        help="Automatically save checkpoint at same iterations as save_iterations (syncs checkpoint_iterations with save_iterations)")
    parser.add_argument("--start_checkpoint", type=str, default=None,
                        help="Path to checkpoint file (.pth) to resume training. Contains model weights + optimizer state + iteration.")
    parser.add_argument("--load_model_path", type=str, default=None,
                        help="Path to saved model directory (e.g., output/xxx/point_cloud/iteration_30000). Only loads model weights, not optimizer state.")
    parser.add_argument("--start_iteration", type=int, default=None,
                        help="Iteration to start from when using --load_model_path (required if --load_model_path is used)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--coarse_iter", type=int, default=5000)
    parser.add_argument("--dirname", type=str, default="DEBUG")
    parser.add_argument(
        "--eval_temporal_metrics",
        action="store_true",
        default=False,
        help="If set, compute temporal coherence metrics during evaluation: mean L1 and mean SSIM between consecutive predicted 3D volumes across phases.",
    )
    args = parser.parse_args(sys.argv[1:])





    if args.config is not None:
        print(f"Loading configuration file from {args.config}")
        cfg = load_config(args.config)

        argv = sys.argv[1:]

        def _cli_provided(*names: str) -> bool:
            for n in names:
                prefix = n + "="
                for tok in argv:
                    if tok == n or tok.startswith(prefix):
                        return True
            return False

        cli_args = vars(args)
        for key, cfg_val in cfg.items():
            if key not in cli_args:
                continue



            keep_cli = _cli_provided(f"--{key}")
            if key == "source_path":
                keep_cli = keep_cli or _cli_provided("-s")

            if not keep_cli:
                cli_args[key] = cfg_val




        if (not _cli_provided("--model_path")) and _cli_provided("--dirname"):
            cli_args["model_path"] = osp.join("./output", str(cli_args["dirname"]))


    args.save_iterations.append(args.iterations)
    args.test_iterations.append(args.iterations)
    args.test_iterations.append(1)


    if args.save_checkpoint:
        args.checkpoint_iterations = list(set(args.checkpoint_iterations + args.save_iterations))
        print(f"[save_checkpoint] Will save checkpoints at iterations: {sorted(args.checkpoint_iterations)}")


    dirname = args.dirname


    safe_state(args.quiet, args.seed)


    tb_writer = prepare_output_and_logger(args, dirname)

    print("Optimizing " + args.model_path)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        hp.extract(args),
        tb_writer,
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.coarse_iter,
        args.load_model_path,
        args.start_iteration,
    )


    print("Training complete.")
