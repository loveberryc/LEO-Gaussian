










import os
import sys
import os.path as osp
from argparse import ArgumentParser, Namespace

sys.path.append("./")
from x2_gaussian.utils.argument_utils import ParamGroup


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self._source_path = ""
        self._model_path = ""
        self.data_device = "cuda"
        self.ply_path = ""
        self.scale_min =  0.0
        self.scale_max =  0.5
        self.eval = True
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = osp.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.0002
        self.position_lr_final = 0.00002
        self.position_lr_max_steps = 30_000
        self.density_lr_init = 0.01
        self.density_lr_final = 0.001
        self.density_lr_max_steps = 30_000
        self.scaling_lr_init = 0.005
        self.scaling_lr_final = 0.0005
        self.scaling_lr_max_steps = 30_000
        self.rotation_lr_init = 0.001
        self.rotation_lr_final = 0.0001
        self.rotation_lr_max_steps = 30_000

        self.deformation_lr_init = 0.0002
        self.deformation_lr_final = 0.00002
        self.deformation_lr_delay_mult = 0.01
        self.grid_lr_init = 0.002
        self.grid_lr_final = 0.0002

        self.period_lr_init = 0.0002
        self.period_lr_final = 0.00002
        self.period_lr_max_steps = 30_000

        self.deformation_low_lr_init = 0.0002
        self.deformation_low_lr_final = 0.00002
        self.deformation_low_lr_delay_mult = 0.01
        self.grid_low_lr_init = 0.002
        self.grid_low_lr_final = 0.0002

        self.deformation_high_lr_init = 0.0002
        self.deformation_high_lr_final = 0.00002
        self.deformation_high_lr_delay_mult = 0.01
        self.grid_high_lr_init = 0.002
        self.grid_high_lr_final = 0.0002

        self.hf_weights_lr_init = 0.0002
        self.hf_weights_lr_final = 0.00002
        self.hf_weights_lr_max_steps = 30_000

        self.lambda_dssim = 0.25
        self.lambda_tv = 0.05
        self.lambda_prior = 1.0
        self.lambda_prior_3d = 0.01
        self.tv_vol_size = 32
        self.density_min_threshold = 0.00001
        self.densification_interval = 100
        self.densify_from_iter = 500
        self.densify_until_iter = 15000
        self.densify_grad_threshold = 5.0e-5
        self.densify_scale_threshold = 0.1
        self.max_screen_size = None
        self.max_scale = None
        self.max_num_gaussians = 500_000


        self.use_inverse_consistency = False
        self.lambda_inv = 0.01
        self.inv_sample_ratio = 1.0


        self.use_symmetry_reg = False
        self.lambda_sym = 0.01


        self.use_cycle_motion = False
        self.lambda_cycle = 0.1


        self.use_jacobian_reg = False
        self.lambda_jac = 0.01
        self.jacobian_num_samples = 64
        self.jacobian_step_size = 1e-3






        self.use_v7_bidirectional_displacement = False





        self.use_mode_regularization = False
        self.lambda_mode = 1e-4






        self.use_adaptive_gating = False
        self.lambda_gate = 0.0




        self.use_trajectory_smoothing = False
        self.lambda_traj = 1e-3
        self.traj_num_time_samples = 5
















        self.use_static_reweighting = False
        self.static_reweight_method = "residual"
        self.static_reweight_burnin_steps = 1500
        self.static_reweight_ema_beta = 0.1
        self.static_reweight_tau = 0.3
        self.static_reweight_weight_type = "exp"








        self.static_reweight_target_mean = 0.85
        self.lambda_static_reweight_mean = 0.05
        self.static_reweight_lr = 0.01















        self.use_phase_gated_static = False
        self.static_phase_burnin_steps = 1500
        self.static_phase_sigma_target = 0.6
        self.lambda_static_phase_window = 0.01
        self.static_phase_lr = 0.005














        self.use_s3_dual_static_volume = False
        self.s3_voxel_resolution = 64
        self.lambda_s3_G = 1.0
        self.lambda_s3_V = 0.2
        self.lambda_s3_distill = 1.0
        self.lambda_s3_VTV = 1e-4
        self.s3_num_distill_samples = 5000
        self.s3_num_ray_samples = 64
        self.s3_voxel_lr = 0.01
        self.s3_downsample_factor = 2













        self.use_s4_temporal_ensemble_static = False
        self.s4_avg_ct_path = ""
        self.s4_avg_proj_path = ""
        self.lambda_s4_G = 1.0
        self.lambda_s4_vol = 0.3
        self.lambda_s4_proj_avg = 0.0
        self.s4_num_vol_samples = 10000






        self.use_s4_avg_ct_init = False
        self.s4_avg_ct_init_thresh = 0.1
        self.s4_avg_ct_init_num_gaussians = 50000
        self.s4_avg_ct_init_method = "random"
        self.s4_avg_ct_init_density_rescale = 0.15















        self.use_v7_1_correction = False
        self.correction_alpha = 0.3

















        self.use_tto_alpha = False
        self.tto_alpha_init = 0.3
        self.tto_alpha_lr = 1e-2
        self.tto_alpha_steps = 100
        self.tto_alpha_reg = 1e-3
        self.tto_num_views_per_step = 8







        self.use_trainable_alpha = False
        self.trainable_alpha_init = 0.0
        self.trainable_alpha_reg = 1e-3








        self.use_time_dependent_alpha = False
        self.alpha_network_type = 'fourier'
        self.alpha_fourier_freqs = 4
        self.alpha_mlp_hidden = 32



















        self.use_v7_2_consistency = False
        self.v7_2_alpha_init = 0.3
        self.v7_2_alpha_learnable = True
        self.v7_2_lambda_b_reg = 1e-3
        self.v7_2_lambda_alpha_reg = 1e-3


        self.v7_2_use_time_dependent_alpha = False
        self.v7_2_alpha_network_type = 'fourier'
        self.v7_2_alpha_fourier_freqs = 4
        self.v7_2_alpha_mlp_hidden = 32











        self.use_v7_2_1_cycle_canon = False
        self.v7_2_1_lambda_cycle_canon = 1e-3














        self.use_v7_3_timewarp = False
        self.v7_3_lambda_fw = 1e-3
        self.v7_3_lambda_bw = 1e-3
        self.v7_3_lambda_fw_bw = 0.0
        self.v7_3_timewarp_delta_fraction = 0.1













        self.use_v7_3_1_sigma_rho = False
        self.v7_3_1_lambda_tv_rho = 1e-4
        self.v7_3_1_lambda_tv_sigma = 1e-4
        self.v7_3_1_lambda_cycle_rho = 1e-4
        self.v7_3_1_lambda_cycle_sigma = 1e-4
        self.v7_3_1_sigma_rho_delta_fraction = 0.1
















        self.use_v7_4_canonical_decode = False
        self.v7_4_lambda_cycle_canon_sigma = 1e-4
        self.v7_4_lambda_cycle_canon_rho = 1e-4
        self.v7_4_lambda_prior_sigma = 1e-4
        self.v7_4_lambda_prior_rho = 1e-4

















        self.use_v7_5_full_timewarp = False
        self.v7_5_lambda_fw_sigma = 1e-5
        self.v7_5_lambda_fw_rho = 1e-5
        self.v7_5_lambda_bw_sigma = 0.0
        self.v7_5_lambda_bw_rho = 0.0
        self.v7_5_lambda_rt_sigma = 0.0
        self.v7_5_lambda_rt_rho = 0.0
        self.v7_5_timewarp_delta_fraction = 0.25

















        self.use_v7_5_1_roundtrip_full_state = False

















        self.use_s5_4d_init = False
        self.s5_init_path = ""

        self.s5_num_phases = 3
        self.s5_ref_phase_index = -1
        self.s5_num_points = 50000
        self.s5_static_weight = 0.7
        self.s5_dynamic_weight = 0.3
        self.s5_density_exponent = 1.5
        self.s5_var_exponent = 1.0






        self.use_operator_learning_prior = False
        self.lambda_operator_prior = 0.05
        self.operator_prior_start_iter = 7000
        self.operator_prior_num_samples = 2048
        self.operator_prior_max_gaussians = 12000
        self.operator_prior_pretrain_steps = 1200
        self.operator_prior_batch_size = 8192
        self.operator_prior_lr = 5e-4
        self.operator_prior_hidden_dim = 64
        self.operator_prior_num_layers = 4
        self.operator_prior_num_frequencies = 6
        self.operator_prior_train_pickles = ""

        super().__init__(parser, "Optimization Parameters")

class ModelHiddenParams(ParamGroup):
    def __init__(self, parser):
        self.net_width = 64
        self.timebase_pe = 4
        self.defor_depth = 1
        self.posebase_pe = 10
        self.scale_rotation_pe = 2
        self.density_pe = 2
        self.timenet_width = 64
        self.timenet_output = 32
        self.bounds = 1.6
        self.plane_tv_weight = 0.0001
        self.time_smoothness_weight = 0.001
        self.l1_time_planes = 0.0001
        self.period_regulation_weight = 1.0
        self.period_construction_weight = 1e-5
        self.kplanes_config = {
                             'grid_dimensions': 2,
                             'input_coordinate_dim': 4,
                             'output_coordinate_dim': 32,
                             'resolution': [64, 64, 64, 150]
                            }
        self.multires = [1, 2, 4, 8]
        self.no_dx=False
        self.no_grid=False
        self.no_ds=False
        self.no_dr=False
        self.no_do=True

        self.empty_voxel=False
        self.grid_pe=0
        self.static_mlp=False
        self.apply_rotation=False


        self.use_velocity_field = False
        self.velocity_num_steps = 4




        self.use_shared_velocity_inverse = False







        self.use_phase_conditioned_deformation = False







        self.use_low_rank_motion_modes = False
        self.num_motion_modes = 3



        self.gating_hidden_size = 32
        self.gating_num_layers = 2



















        self.use_anchor_deformation = False
        self.num_anchors = 1024
        self.anchor_k = 10
        self.mask_ratio = 0.25
        self.transformer_dim = 64
        self.transformer_heads = 4
        self.transformer_layers = 2
        self.anchor_time_embed_dim = 16
        self.anchor_pos_embed_dim = 32


        self.lambda_phys = 0.1
        self.lambda_anchor_smooth = 0.01
        self.lambda_anchor_distortion = 0.0
        self.lambda_anchor_time = 0.0
        self.anchor_time_delta = 0.05
        self.anchor_time_eps = 1e-8
        self.anchor_time_stopgrad_neighbors = True
        self.anchor_distortion_k = 8
        self.anchor_distortion_r_min = 0.6
        self.anchor_distortion_r_max = 1.6
        self.anchor_distortion_eps = 1e-6
        self.anchor_distortion_sigma = 0.0
        self.phys_warmup_steps = 2000

        self.phys_mask_mode = "random"
        self.phys_ray_mask_ratio = -1.0
        self.phys_ray_max_cams = 128
        self.phys_ray_ndc_z_thresh = 1.0

        self.a1_reg_enable = False
        self.a1_reg_lambda = 0.0
        self.a1_reg_beta = 0.0
        self.a1_reg_g1_weight = 1.0
        self.a1_reg_g2_weight = 0.0
        self.a1_reg_k = 8
        self.a1_reg_weight_mode = "power"
        self.a1_reg_weight_power = 1.0
        self.a1_reg_c_thresh = 0.5
        self.a1_reg_mask_ratio = -1.0
        self.a1_reg_use_mask_decay = False
        self.a1_reg_mask_decay_start = 0.5
        self.a1_reg_ema_decay = 0.99




        self.use_mask_decay = False
        self.mask_decay_start = 0.5












        self.use_hybrid = False
        self.lambda_residual = 0.05
        self.residual_warmup_steps = 3000
        self.residual_dim = 8
        self.residual_resolution = [64, 64, 64, 50]















        self.use_taylor = False
        self.lambda_taylor = 0.01













        self.use_boosted = False


        self.disable_4d_tv = False






        self.use_learnable_balance = False
        self.balance_alpha_init = 0.5
        self.balance_lr = 0.001
        self.lambda_balance = 0.0









        self.use_orthogonal_projection = False
        self.ortho_projection_strength = 1.0





        self.use_reverse_orthogonal_projection = False














        self.use_uncertainty_fusion = False
        self.uncertainty_eps = 1e-6
        self.lambda_uncertainty = 0.5
        self.uncertainty_init = 0.0















        self.use_decoupled_mask = False












        self.use_pretrain_finetune = False
        self.pretrain_steps = 3000
        self.pretrain_mask_ratio = 0.5
        self.pretrain_only_anchor = True
        self.finetune_anchor_lr_scale = 0.1













        self.use_temporal_mask = False
        self.temporal_mask_ratio = 0.25















        self.use_consistency_mask = False
        self.lambda_consist = 0.1













        self.use_temporal_interp = False
        self.lambda_interp = 0.1
        self.interp_context_range = 0.2


















        self.use_spatiotemporal_mask = False
        self.lambda_lagbert = 0.5
        self.st_window_size = 3
        self.st_time_delta = 0.1
        self.st_mask_ratio = 0.3





        self.st_mask_embed_scale = 1.0






        self.st_coupled_render = False





























        self.fusion_mode = "fixed_alpha"


        self.gate_mode = "bayes"









        self.sigma_L2 = 0.01



        self.gate_tau = -4.6
        self.gate_lambda = 1.0


        self.beta_min = 0.0
        self.beta_max = 1.0



        self.m1_lambda_gate = 0.0














        self.gamma_max = 0.005

























        self.s0_gate_type = 'tanh'
        self.s0_normalize_se = False
        self.s0_se_ema_decay = 0.99
        self.s0_residual_mode = False
        self.s0_beta_min = 0.005
        self.s0_beta_max = 0.015





















        self.per_anchor_gamma = False
        self.lambda_gamma_graph = 0.0
        self.lambda_gamma_temp = 0.0
        self.gamma_temp_dt = 0.1

        self.s1_4 = False



















        self.s2_anchor_to_scale = False
        self.s2_anchor_to_rotation = False



















        self.s3_release_scale = False
        self.s3_release_rotation = False
        self.s3_zero_rotation = False

















        self.s4_1_anchor_only_position = False

        self.s4_dx_anchor_weight = -1.0
        self.s4_ds_hex_weight = -1.0
        self.s4_dr_hex_weight = -1.0

        # Optional scalar gains for plain Eulerian baseline controls (Appendix C.6).
        # They leave the default method unchanged and are used only for matched
        # channel-gain experiments such as X2-GS with damped translation/rotation.
        self.dx_gain = 1.0
        self.ds_gain = 1.0
        self.dr_gain = 1.0

        self.s6_trust_region = False
        self.s6_tau_pos = 0.0
        self.s6_tau_scale = 0.0
        self.s6_tau_rot = 0.0
        self.s6_trust_region_start_ratio = 0.0
        self.s6_tau_pos_start = 0.0
        self.s6_tau_pos_end = 0.0
        self.s6_tau_scale_start = 0.0
        self.s6_tau_scale_end = 0.0
        self.s6_tau_rot_start = 0.0
        self.s6_tau_rot_end = 0.0
        self.s6_trust_region_log = False
        self.s6_trust_region_log_interval = 1000
        self.s6_eps = 1e-8

        self.s7_per_anchor_wA = False
        self.s7_wA_base = -1.0
        self.s7_wA_delta_max = 0.02
        self.s7_wA_only_up = False
        self.s7_lambda_wA_graph = 0.0
        self.s7_lambda_wA_temp = 0.0
        self.s7_wA_temp_dt = 0.1
        self.s7_wA_graph_k = 8














        self.s5_rot_nlerp = False
        self.s5_scale_log_fusion = False
        self.s5_jacobian_sr = False
        self.s5_jacobian_k = 8
        self.s5_eps = 1e-8




















        self.eps_max = 0.03
        self.eps_init = 0.015
        self.use_tanh = False












        self.schedule_mode = "freeze_rho"
        self.freeze_steps = 2000
        self.warmup_steps = 5000















        self.residual_mode = "none"
        self.norm_eps = 1e-6

















        self.lp_enable = False
        self.lambda_lp = 0.01
        self.lp_mode = "knn_mean"
        self.lp_k = 8
        self.lp_subsample = 2048















        self.decouple_enable = False
        self.lambda_decouple = 0.01
        self.decouple_mode = "velocity_corr"
        self.decouple_subsample = 2048
        self.decouple_stopgrad_L = True


        self.decouple_dt = 0.02
        self.decouple_use_squared_cos = True


        self.decouple_num_dirs = 1


        self.eulerian_uncertainty_hidden_dim = 32
        self.eulerian_s_E_init = 0.0






















        self.phase_eps_enable = False
        self.phase_eps_mode = "per_frame"
        self.phase_eps_num_frames = 10
        self.phase_eps_mlp_hidden = 32
        self.phase_eps_mlp_layers = 2
        self.phase_eps_init_eps = None
        self.phase_eps_eps_max = None




        self.phase_eps_smooth_lambda = 1e-4

















        self.hpass_enable = False
        self.hpass_lp_mode = "knn_cached"
        self.hpass_k = 8


        self.hpass_eps_high_max = None
        self.hpass_eps_high_init = None


        self.hpass_eps_low_mode = "zero"
        self.hpass_eps_low_max = 0.005
        self.hpass_eps_low_init = 0.001























        self.transport_correct_enable = False
        self.transport_correct_eps = 0.01


        self.transport_correct_comoving = False


        self.transport_correct_learnable_beta = False
        self.transport_correct_beta_max = 0.03
        self.transport_correct_beta_init = 0.01
        self.transport_correct_beta_budget = 0.01
        self.transport_correct_lambda_budget = 0.1

        super().__init__(parser, "ModelHiddenParams")


def get_combined_args(parser: ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = osp.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
