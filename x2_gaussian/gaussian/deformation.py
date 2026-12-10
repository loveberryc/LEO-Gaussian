import functools
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from x2_gaussian.gaussian.graphics_utils import apply_rotation, batch_quaternion_multiply
from x2_gaussian.gaussian.hexplane import HexPlaneField
from x2_gaussian.gaussian.grid import DenseGrid

class Deformation(nn.Module):
    def __init__(self, D=8, W=256, input_ch=27, input_ch_time=9, grid_pe=0, skips=[], args=None):
        super(Deformation, self).__init__()
        self.D = D
        self.W = W
        self.input_ch = input_ch
        self.input_ch_time = input_ch_time
        self.skips = skips
        self.grid_pe = grid_pe
        self.no_grid = args.no_grid
        self.grid = HexPlaneField(args.bounds, args.kplanes_config, args.multires)

        self.args = args

        if self.args.empty_voxel:
            self.empty_voxel = DenseGrid(channels=1, world_size=[64,64,64])
        if self.args.static_mlp:
            self.static_mlp = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 1))


        self.use_velocity_field = getattr(args, 'use_velocity_field', False)
        self.velocity_num_steps = getattr(args, 'velocity_num_steps', 4)



        self.use_shared_velocity_inverse = getattr(args, 'use_shared_velocity_inverse', False)

        if self.use_shared_velocity_inverse and not self.use_velocity_field:
            print("Warning: use_shared_velocity_inverse requires use_velocity_field=True. Forcing use_velocity_field=True.")
            self.use_velocity_field = True




        self.use_phase_conditioned_deformation = getattr(args, 'use_phase_conditioned_deformation', False)




        self.use_low_rank_motion_modes = getattr(args, 'use_low_rank_motion_modes', False)
        self.num_motion_modes = getattr(args, 'num_motion_modes', 3)



        self.use_adaptive_gating = getattr(args, 'use_adaptive_gating', False)
        self.gating_hidden_size = getattr(args, 'gating_hidden_size', 32)
        self.gating_num_layers = getattr(args, 'gating_num_layers', 2)




        self._external_refs = {
            'period': None,
            'motion_modes': None,
            'last_gate_forward': None,
            'last_gate_backward': None,
        }

        self.ratio=0
        self.create_net()
    @property
    def get_aabb(self):
        return self.grid.get_aabb
    def set_aabb(self, xyz_max, xyz_min):
        print("Deformation Net Set aabb",xyz_max, xyz_min)
        self.grid.set_aabb(xyz_max, xyz_min)
        if self.args.empty_voxel:
            self.empty_voxel.set_aabb(xyz_max, xyz_min)
    def create_net(self):
        mlp_out_dim = 0
        if self.grid_pe !=0:

            grid_out_dim = self.grid.feat_dim+(self.grid.feat_dim)*2
        else:
            grid_out_dim = self.grid.feat_dim
        if self.no_grid:
            self.feature_out = [nn.Linear(4,self.W)]
        else:
            self.feature_out = [nn.Linear(mlp_out_dim + grid_out_dim ,self.W)]

        for i in range(self.D-1):
            self.feature_out.append(nn.ReLU())
            self.feature_out.append(nn.Linear(self.W,self.W))
        self.feature_out = nn.Sequential(*self.feature_out)

















        self.pos_deform = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 3))

        self.pos_deform_backward = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 3))



        self.use_v7_4_canonical_decode = getattr(self.args, 'use_v7_4_canonical_decode', False)

        self.backward_shape_head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(self.W, self.W // 2),
            nn.ReLU(),
            nn.Linear(self.W // 2, 3)
        )

        self.backward_dens_head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(self.W, self.W // 2),
            nn.ReLU(),
            nn.Linear(self.W // 2, 1)
        )


        if self.use_phase_conditioned_deformation:
            phase_input_dim = self.W + 2

            self.pos_deform_phase = nn.Sequential(
                nn.ReLU(),
                nn.Linear(phase_input_dim, self.W),
                nn.ReLU(),
                nn.Linear(self.W, 3)
            )

            self.pos_deform_backward_phase = nn.Sequential(
                nn.ReLU(),
                nn.Linear(phase_input_dim, self.W),
                nn.ReLU(),
                nn.Linear(self.W, 3)
            )









        if self.use_low_rank_motion_modes:
            M = self.num_motion_modes

            self.coeff_forward = nn.Sequential(
                nn.Linear(2, 32),
                nn.ReLU(),
                nn.Linear(32, 32),
                nn.ReLU(),
                nn.Linear(32, M)
            )

            self.coeff_backward = nn.Sequential(
                nn.Linear(2, 32),
                nn.ReLU(),
                nn.Linear(32, 32),
                nn.ReLU(),
                nn.Linear(32, M)
            )
            print(f"[v9] Created coefficient networks F_a, F_b: R^2 -> R^{M}")









        if self.use_adaptive_gating:

            gate_input_dim = 3 + 2
            hidden_size = self.gating_hidden_size


            gate_layers_f = [nn.Linear(gate_input_dim, hidden_size), nn.ReLU()]
            gate_layers_b = [nn.Linear(gate_input_dim, hidden_size), nn.ReLU()]
            for _ in range(self.gating_num_layers - 1):
                gate_layers_f.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
                gate_layers_b.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
            gate_layers_f.append(nn.Linear(hidden_size, 1))
            gate_layers_b.append(nn.Linear(hidden_size, 1))

            self.gate_forward = nn.Sequential(*gate_layers_f)
            self.gate_backward = nn.Sequential(*gate_layers_b)
            print(f"[v10] Created gating networks G_f, G_b: input_dim={gate_input_dim}, hidden={hidden_size}, layers={self.gating_num_layers}")

        self.scales_deform = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 3))
        self.rotations_deform = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 4))















        self.fusion_mode = getattr(self.args, 'fusion_mode', 'fixed_alpha')
        eulerian_uncertainty_hidden = getattr(self.args, 'eulerian_uncertainty_hidden_dim', 32)
        s_E_init = getattr(self.args, 'eulerian_s_E_init', 0.0)


        self.uncertainty_head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(self.W, eulerian_uncertainty_hidden),
            nn.ReLU(),
            nn.Linear(eulerian_uncertainty_hidden, 1)
        )

        nn.init.zeros_(self.uncertainty_head[-1].weight)
        nn.init.constant_(self.uncertainty_head[-1].bias, s_E_init)


        self._last_s_E = None



    def set_period_ref(self, period_param):
        """
        Set reference to the SSRML period parameter (tau_hat stored as log(T_hat)).
        This is called by GaussianModel after initialization.

        Args:
            period_param: nn.Parameter storing log(T_hat), so T_hat = exp(period_param)
        """
        self._external_refs['period'] = period_param

    def set_motion_modes_ref(self, motion_modes_param):
        """
        Set reference to the per-Gaussian motion modes U: [K, M, 3].
        This is called by GaussianModel after initialization or densification.

        Args:
            motion_modes_param: nn.Parameter storing U [K, M, 3]
        """
        self._external_refs['motion_modes'] = motion_modes_param

    def compute_phase_embedding(self, time_emb):
        """
        Compute phase embedding for v8 phase-conditioned deformation.

        Phase embedding encodes the breathing phase using SSRML's learned period T_hat:
            phi(t) = 2π * t / T_hat
            phase_embed = [sin(phi), cos(phi)]

        This makes the deformation network explicitly aware of where in the
        breathing cycle the current time t is located.

        Args:
            time_emb: Time tensor (shape: [N, 1])

        Returns:
            phase_embed: Phase embedding tensor (shape: [N, 2]) = [sin(phi), cos(phi)]
        """
        period_ref = self._external_refs.get('period')
        if period_ref is None:
            raise RuntimeError("Period reference not set. Call set_period_ref() first.")


        T_hat = torch.exp(period_ref)



        phi = 2.0 * math.pi * time_emb / T_hat


        sin_phi = torch.sin(phi)
        cos_phi = torch.cos(phi)
        phase_embed = torch.cat([sin_phi, cos_phi], dim=-1)

        return phase_embed

    def compute_low_rank_forward_displacement(self, gaussian_indices, time_emb):
        """
        Compute forward displacement D_f using low-rank motion modes (v9).

        D_f(μ_i, t) = Σ_m a_m(t) * u_{i,m}

        where:
            - u_{i,m} are per-Gaussian motion modes from motion_modes reference
            - a(t) = F_a(phase_embed) are time-dependent coefficients

        Args:
            gaussian_indices: Indices of Gaussians (for selecting motion modes), or None for all
            time_emb: Time tensor (shape: [N, 1])

        Returns:
            D_f: Forward displacement [N, 3]
        """
        motion_modes_ref = self._external_refs.get('motion_modes')
        if motion_modes_ref is None:
            raise RuntimeError("Motion modes reference not set. Call set_motion_modes_ref() first.")


        phase_embed = self.compute_phase_embedding(time_emb)





        a_t = self.coeff_forward(phase_embed)


        U = motion_modes_ref




        if gaussian_indices is not None:
            U_i = U[gaussian_indices]
        else:
            U_i = U




        D_f = torch.einsum('nm,nmd->nd', a_t, U_i)

        return D_f

    def compute_low_rank_backward_displacement(self, gaussian_indices, time_emb):
        """
        Compute backward displacement D_b using low-rank motion modes (v9).

        D_b(μ_i, t) = Σ_m b_m(t) * u_{i,m}

        where:
            - u_{i,m} are per-Gaussian motion modes from motion_modes reference
            - b(t) = F_b(phase_embed) are time-dependent coefficients

        Args:
            gaussian_indices: Indices of Gaussians (for selecting motion modes), or None for all
            time_emb: Time tensor (shape: [N, 1])

        Returns:
            D_b: Backward displacement [N, 3]
        """
        motion_modes_ref = self._external_refs.get('motion_modes')
        if motion_modes_ref is None:
            raise RuntimeError("Motion modes reference not set. Call set_motion_modes_ref() first.")


        phase_embed = self.compute_phase_embedding(time_emb)


        b_t = self.coeff_backward(phase_embed)


        U = motion_modes_ref


        if gaussian_indices is not None:
            U_i = U[gaussian_indices]
        else:
            U_i = U


        D_b = torch.einsum('nm,nmd->nd', b_t, U_i)

        return D_b


    def compute_gating_values(self, canonical_pts, time_emb):
        """
        Compute gating values g_f and g_b for adaptive fusion of base and low-rank displacements (v10).

        The gating networks take (mu_i, phase_embed) as input and output scalar gates in (0, 1).

        Args:
            canonical_pts: Canonical positions mu_i [N, 3]
            time_emb: Time tensor [N, 1]

        Returns:
            g_f: Forward gating values [N, 1] in (0, 1)
            g_b: Backward gating values [N, 1] in (0, 1)
        """

        phase_embed = self.compute_phase_embedding(time_emb)


        gate_input = torch.cat([canonical_pts[:, :3], phase_embed], dim=-1)


        g_f = torch.sigmoid(self.gate_forward(gate_input))
        g_b = torch.sigmoid(self.gate_backward(gate_input))

        return g_f, g_b


    def get_last_gating_values(self):
        """
        Get the last computed gating values for regularization (v10).

        Returns:
            g_f: Last forward gating values [N, 1] or None
            g_b: Last backward gating values [N, 1] or None
        """
        g_f = self._external_refs.get('last_gate_forward')
        g_b = self._external_refs.get('last_gate_backward')
        return g_f, g_b

    def query_time(self, rays_pts_emb, scales_emb, rotations_emb, time_feature, time_emb):

        if self.no_grid:
            h = torch.cat([rays_pts_emb[:,:3],time_emb[:,:1]],-1)
        else:

            grid_feature = self.grid(rays_pts_emb[:,:3], time_emb[:,:1])

            if self.grid_pe > 1:
                grid_feature = poc_fre(grid_feature,self.grid_pe)
            hidden = torch.cat([grid_feature],-1)


        hidden = self.feature_out(hidden)


        return hidden

    def query_velocity(self, pts, time_emb):
        """
        Query the velocity field v(x, t) at given positions and time.
        This uses the same network as D_f but interprets the output as velocity.

        Args:
            pts: Position tensor [N, 3]
            time_emb: Time tensor [N, 1]

        Returns:
            velocity: Velocity vector v(x, t) [N, 3]
        """
        if self.no_grid:
            h = torch.cat([pts[:,:3], time_emb[:,:1]], -1)
        else:
            grid_feature = self.grid(pts[:,:3], time_emb[:,:1])
            if self.grid_pe > 1:
                grid_feature = poc_fre(grid_feature, self.grid_pe)
            h = torch.cat([grid_feature], -1)

        hidden = self.feature_out(h)
        velocity = self.pos_deform(hidden)
        return velocity

    def forward_velocity_integration(self, canonical_pts, time_emb, density_emb):
        """
        Compute phi_f(x, t) using velocity field integration with K-step Euler method.

        For given (x, t), compute:
            pos_0 = x
            For k = 0 ... K-1:
                tau_k = (k + 0.5) / K
                t_k = tau_k * t
                v_k = v(pos_k, t_k)
                pos_{k+1} = pos_k + (t / K) * v_k
            phi_f(x, t) = pos_K

        Args:
            canonical_pts: Canonical positions x [N, 3]
            time_emb: Target time t [N, 1]
            density_emb: Density for mask computation [N, 1]

        Returns:
            phi_f: Deformed positions phi_f(x, t) [N, 3]
        """
        K = self.velocity_num_steps
        pos = canonical_pts.clone()
        t = time_emb


        if self.args.static_mlp:

            if self.no_grid:
                h = torch.cat([canonical_pts[:,:3], time_emb[:,:1]], -1)
            else:
                grid_feature = self.grid(canonical_pts[:,:3], time_emb[:,:1])
                if self.grid_pe > 1:
                    grid_feature = poc_fre(grid_feature, self.grid_pe)
                h = torch.cat([grid_feature], -1)
            hidden = self.feature_out(h)
            mask = self.static_mlp(hidden)
        elif self.args.empty_voxel:
            mask = self.empty_voxel(canonical_pts[:,:3])
        else:
            mask = torch.ones_like(density_emb[:,0]).unsqueeze(-1)


        dt = t / K

        for k in range(K):

            tau_k = (k + 0.5) / K

            t_k = tau_k * t


            v_k = self.query_velocity(pos, t_k)


            pos = pos + dt * v_k



        displacement = pos - canonical_pts
        pts = canonical_pts * mask + displacement

        return pts

    def backward_velocity_integration(self, deformed_pts, time_emb):
        """
        Compute phi_b(y, t) using shared velocity field with BACKWARD integration.
        This is the v6 implementation that uses the same velocity field v(x, τ) to
        construct the backward mapping by integrating in the reverse direction.

        For given (y, t), compute:
            x^{(0)} = y
            For k = 0 ... K-1:
                tau_k = t - (k + 0.5) / K * t    # From t walking back towards 0
                v_k = v(x^{(k)}, tau_k)
                x^{(k+1)} = x^{(k)} - (t / K) * v_k
            phi_b(y, t) = x^{(K)}

        Args:
            deformed_pts: Deformed positions y (at time t) [N, 3]
            time_emb: Target time t [N, 1]

        Returns:
            phi_b: Reconstructed canonical positions phi_b(y, t) [N, 3]
            D_b_eff: Effective backward displacement D_b^eff = phi_b - y [N, 3]
        """
        K = self.velocity_num_steps
        pos = deformed_pts.clone()
        t = time_emb


        dt = t / K

        for k in range(K):


            tau_k = t - (k + 0.5) / K * t


            v_k = self.query_velocity(pos, tau_k)


            pos = pos - dt * v_k


        phi_b = pos


        D_b_eff = phi_b - deformed_pts

        return phi_b, D_b_eff

    @property
    def get_empty_ratio(self):
        return self.ratio
    def forward(self, rays_pts_emb, scales_emb=None, rotations_emb=None, density = None, time_feature=None, time_emb=None):
        if time_emb is None:
            return self.forward_static(rays_pts_emb[:,:3])
        else:
            return self.forward_dynamic(rays_pts_emb, scales_emb, rotations_emb, density, time_feature, time_emb)

    def forward_static(self, rays_pts_emb):
        grid_feature = self.grid(rays_pts_emb[:,:3])
        dx = self.static_mlp(grid_feature)
        return rays_pts_emb[:, :3] + dx
    def forward_dynamic(self,rays_pts_emb, scales_emb, rotations_emb, density_emb, time_feature, time_emb):
        hidden = self.query_time(rays_pts_emb, scales_emb, rotations_emb, time_feature, time_emb)





        if self.fusion_mode == 'uncertainty_gated':
            self._last_s_E = self.uncertainty_head(hidden)
        else:
            self._last_s_E = None

        if self.args.static_mlp:
            mask = self.static_mlp(hidden)
        elif self.args.empty_voxel:
            mask = self.empty_voxel(rays_pts_emb[:,:3])
        else:
            mask = torch.ones_like(density_emb[:,0]).unsqueeze(-1)

        if self.args.no_dx:
            pts = rays_pts_emb[:,:3]
        else:

            if self.use_velocity_field:

                pts = self.forward_velocity_integration(rays_pts_emb[:,:3], time_emb, density_emb)

            elif self.use_low_rank_motion_modes:

                D_f_lr = self.compute_low_rank_forward_displacement(None, time_emb)


                if self.use_adaptive_gating:

                    if self.use_phase_conditioned_deformation:
                        phase_embed = self.compute_phase_embedding(time_emb)
                        hidden_aug = torch.cat([hidden, phase_embed], dim=-1)
                        D_f_base = self.pos_deform_phase(hidden_aug)
                    else:
                        D_f_base = self.pos_deform(hidden)


                    g_f, _ = self.compute_gating_values(rays_pts_emb[:, :3], time_emb)


                    dx = g_f * D_f_lr + (1 - g_f) * D_f_base


                    self._external_refs['last_gate_forward'] = g_f
                else:

                    dx = D_f_lr

                pts = torch.zeros_like(rays_pts_emb[:,:3])
                pts = rays_pts_emb[:,:3]*mask + dx
            else:

                if self.use_phase_conditioned_deformation:

                    phase_embed = self.compute_phase_embedding(time_emb)

                    hidden_aug = torch.cat([hidden, phase_embed], dim=-1)

                    dx = self.pos_deform_phase(hidden_aug)
                else:

                    dx = self.pos_deform(hidden)

                # Appendix C.6 matched-control scaling for the plain Eulerian branch.
                dx_gain = getattr(self.args, 'dx_gain', 1.0)
                if dx_gain != 1.0:
                    dx = dx * dx_gain

                pts = torch.zeros_like(rays_pts_emb[:,:3])
                pts = rays_pts_emb[:,:3]*mask + dx
        if self.args.no_ds :

            scales = scales_emb[:,:3]
        else:
            ds = self.scales_deform(hidden)
            ds_gain = getattr(self.args, 'ds_gain', 1.0)
            if ds_gain != 1.0:
                ds = ds * ds_gain

            scales = torch.zeros_like(scales_emb[:,:3])
            scales = scales_emb[:,:3]*mask + ds

        if self.args.no_dr :
            rotations = rotations_emb[:,:4]
        else:
            dr = self.rotations_deform(hidden)
            dr_gain = getattr(self.args, 'dr_gain', 1.0)
            if dr_gain != 1.0:
                dr = dr * dr_gain

            rotations = torch.zeros_like(rotations_emb[:,:4])
            if self.args.apply_rotation:
                rotations = batch_quaternion_multiply(rotations_emb, dr)
            else:
                rotations = rotations_emb[:,:4] + dr








        return pts, scales, rotations

    def forward_backward_position(self, deformed_pts, time_emb):
        """
        Compute backward deformation D_b for inverse consistency.
        Given deformed position y = x + D_f(x, t), compute x_hat = y + D_b(y, t).

        In v6 mode (use_shared_velocity_inverse=True):
            Uses the shared velocity field v(x, t) with backward integration to compute phi_b.
            phi_b(y, t) is computed by integrating backwards from t to 0 using the same v.

        In v9 mode (use_low_rank_motion_modes=True):
            D_b(μ_i, t) = Σ_m b_m(t) * u_{i,m}
            Uses the same per-Gaussian motion modes but with backward coefficients b(t).

        In v8 mode (use_phase_conditioned_deformation=True):
            Uses phase embedding [sin(2π*t/T_hat), cos(2π*t/T_hat)] concatenated to trunk output.

        In v7 mode (default):
            Uses the separate D_b network (pos_deform_backward head) as before.

        Args:
            deformed_pts: Deformed positions y (shape: [N, 3])
            time_emb: Time embedding (shape: [N, 1])

        Returns:
            reconstructed_pts: Reconstructed canonical positions x_hat (shape: [N, 3])
            backward_deform: The backward deformation D_b(y, t) or D_b^eff(y, t) (shape: [N, 3])
        """

        if self.use_shared_velocity_inverse:
            reconstructed_pts, backward_deform = self.backward_velocity_integration(
                deformed_pts, time_emb
            )
            return reconstructed_pts, backward_deform


        if self.use_low_rank_motion_modes:

            D_b_lr = self.compute_low_rank_backward_displacement(None, time_emb)


            if self.use_adaptive_gating:

                if self.no_grid:
                    h = torch.cat([deformed_pts[:,:3], time_emb[:,:1]], -1)
                else:
                    grid_feature = self.grid(deformed_pts[:,:3], time_emb[:,:1])
                    if self.grid_pe > 1:
                        grid_feature = poc_fre(grid_feature, self.grid_pe)
                    h = torch.cat([grid_feature], -1)

                hidden = self.feature_out(h)

                if self.use_phase_conditioned_deformation:
                    phase_embed = self.compute_phase_embedding(time_emb)
                    hidden_aug = torch.cat([hidden, phase_embed], dim=-1)
                    D_b_base = self.pos_deform_backward_phase(hidden_aug)
                else:
                    D_b_base = self.pos_deform_backward(hidden)




                _, g_b = self.compute_gating_values(deformed_pts[:, :3], time_emb)


                db = g_b * D_b_lr + (1 - g_b) * D_b_base


                self._external_refs['last_gate_backward'] = g_b
            else:

                db = D_b_lr

            reconstructed_pts = deformed_pts[:,:3] + db
            return reconstructed_pts, db


        if self.no_grid:
            h = torch.cat([deformed_pts[:,:3], time_emb[:,:1]], -1)
        else:
            grid_feature = self.grid(deformed_pts[:,:3], time_emb[:,:1])
            if self.grid_pe > 1:
                grid_feature = poc_fre(grid_feature, self.grid_pe)
            h = torch.cat([grid_feature], -1)

        hidden = self.feature_out(h)


        if self.use_phase_conditioned_deformation:

            phase_embed = self.compute_phase_embedding(time_emb)

            hidden_aug = torch.cat([hidden, phase_embed], dim=-1)

            db = self.pos_deform_backward_phase(hidden_aug)
        else:

            db = self.pos_deform_backward(hidden)

        reconstructed_pts = deformed_pts[:,:3] + db

        return reconstructed_pts, db

    def backward_deform_full(self, deformed_pts, time_emb):
        """
        V7.4: Full backward decode including position, shape, and density residuals.

        Uses the shared backward trunk to compute features, then applies separate
        heads for position (existing), shape (new), and density (new) decode.

        Args:
            deformed_pts: Dynamic positions at time t (shape: [N, 3])
            time_emb: Time embedding (shape: [N, 1])

        Returns:
            D_b_pos: Position residual for canonical center decode (N, 3)
            D_b_shape: Log-scale residual for canonical shape decode (N, 3)
            D_b_dens: Density residual for canonical density decode (N, 1)
        """

        if self.no_grid:
            h = torch.cat([deformed_pts[:,:3], time_emb[:,:1]], -1)
        else:
            grid_feature = self.grid(deformed_pts[:,:3], time_emb[:,:1])
            if self.grid_pe > 1:
                grid_feature = poc_fre(grid_feature, self.grid_pe)
            h = torch.cat([grid_feature], -1)

        hidden = self.feature_out(h)


        if self.use_phase_conditioned_deformation:
            phase_embed = self.compute_phase_embedding(time_emb)
            hidden_aug = torch.cat([hidden, phase_embed], dim=-1)
            D_b_pos = self.pos_deform_backward_phase(hidden_aug)
        else:
            D_b_pos = self.pos_deform_backward(hidden)



        D_b_shape = self.backward_shape_head(hidden)
        D_b_dens = self.backward_dens_head(hidden)

        return D_b_pos, D_b_shape, D_b_dens

    def get_mlp_parameters(self):
        parameter_list = []
        for name, param in self.named_parameters():
            if  "grid" not in name:
                parameter_list.append(param)
        return parameter_list

    def get_grid_parameters(self):
        parameter_list = []
        for name, param in self.named_parameters():
            if  "grid" in name:
                parameter_list.append(param)
        return parameter_list




    def get_last_s_E(self):
        """
        Get the last computed Eulerian log-variance s_E(x,t).

        Returns:
            s_E: Tensor [N, 1] of log-variance values, or None if not computed
        """
        return self._last_s_E

    def get_uncertainty_parameters(self):
        """
        Get parameters of the uncertainty head for optimizer.

        Returns:
            List of parameters from uncertainty_head
        """
        return list(self.uncertainty_head.parameters())

class deform_network(nn.Module):
    def __init__(self, args) :
        super(deform_network, self).__init__()
        net_width = args.net_width
        timebase_pe = args.timebase_pe
        defor_depth= args.defor_depth
        posbase_pe= args.posebase_pe
        scale_rotation_pe = args.scale_rotation_pe
        density_pe = args.density_pe
        timenet_width = args.timenet_width
        timenet_output = args.timenet_output
        grid_pe = args.grid_pe
        times_ch = 2*timebase_pe+1
        self.timenet = nn.Sequential(
        nn.Linear(times_ch, timenet_width), nn.ReLU(),
        nn.Linear(timenet_width, timenet_output))
        self.deformation_net = Deformation(W=net_width, D=defor_depth, input_ch=(3)+(3*(posbase_pe))*2, grid_pe=grid_pe, input_ch_time=timenet_output, args=args)
        self.register_buffer('time_poc', torch.FloatTensor([(2**i) for i in range(timebase_pe)]))
        self.register_buffer('pos_poc', torch.FloatTensor([(2**i) for i in range(posbase_pe)]))
        self.register_buffer('rotation_scaling_poc', torch.FloatTensor([(2**i) for i in range(scale_rotation_pe)]))

        self.apply(initialize_weights)


    def set_period_ref(self, period_param):
        """
        Set reference to the SSRML period parameter for phase-conditioned deformation (v8).
        This is called by GaussianModel after initialization.

        Args:
            period_param: nn.Parameter storing log(T_hat), so T_hat = exp(period_param)
        """
        self.deformation_net.set_period_ref(period_param)

    def set_motion_modes_ref(self, motion_modes_param):
        """
        Set reference to per-Gaussian motion modes for low-rank deformation (v9).
        This is called by GaussianModel after initialization or densification.

        Args:
            motion_modes_param: nn.Parameter storing U [K, M, 3]
        """
        self.deformation_net.set_motion_modes_ref(motion_modes_param)

    def forward(self, point, scales=None, rotations=None, density=None, times_sel=None):
        return self.forward_dynamic(point, scales, rotations, density, times_sel)

    @property
    def get_aabb(self):

        return self.deformation_net.get_aabb
    @property
    def get_empty_ratio(self):
        return self.deformation_net.get_empty_ratio

    def forward_static(self, points):
        points = self.deformation_net(points)
        return points

    def forward_dynamic(self, point, scales=None, rotations=None, density=None, times_sel=None):

        point_emb = poc_fre(point,self.pos_poc)

        scales_emb = poc_fre(scales,self.rotation_scaling_poc)
        rotations_emb = poc_fre(rotations,self.rotation_scaling_poc)


        means3D, scales, rotations = self.deformation_net( point_emb,
                                                  scales_emb,
                                                rotations_emb,
                                                density,
                                                None,
                                                times_sel)


        return means3D, scales, rotations

    def forward_backward_position(self, deformed_pts, times_sel):
        """
        Compute backward deformation for inverse consistency loss.

        Args:
            deformed_pts: Deformed positions y = x + D_f(x, t) (shape: [N, 3])
            times_sel: Time values (shape: [N, 1])

        Returns:
            reconstructed_pts: Reconstructed canonical positions x_hat = y + D_b(y, t)
            backward_deform: The backward deformation D_b(y, t)
        """
        return self.deformation_net.forward_backward_position(deformed_pts, times_sel)

    def backward_deform_full(self, deformed_pts, times_sel):
        """
        V7.4: Full backward decode including position, shape, and density residuals.

        Args:
            deformed_pts: Dynamic positions at time t (shape: [N, 3])
            times_sel: Time values (shape: [N, 1])

        Returns:
            D_b_pos: Position residual for canonical center decode (N, 3)
            D_b_shape: Log-scale residual for canonical shape decode (N, 3)
            D_b_dens: Density residual for canonical density decode (N, 1)
        """
        return self.deformation_net.backward_deform_full(deformed_pts, times_sel)

    def get_mlp_parameters(self):
        return self.deformation_net.get_mlp_parameters() + list(self.timenet.parameters())

    def get_grid_parameters(self):
        return self.deformation_net.get_grid_parameters()




    def get_last_s_E(self):
        """
        Get the last computed Eulerian log-variance s_E(x,t) from the underlying network.

        Returns:
            s_E: Tensor [N, 1] of log-variance values, or None if not computed
        """
        return self.deformation_net.get_last_s_E()

    def get_uncertainty_parameters(self):
        """
        Get parameters of the uncertainty head for optimizer.

        Returns:
            List of parameters from uncertainty_head
        """
        return self.deformation_net.get_uncertainty_parameters()

def initialize_weights(m):
    if isinstance(m, nn.Linear):

        init.xavier_uniform_(m.weight,gain=1)
        if m.bias is not None:
            init.xavier_uniform_(m.weight,gain=1)

def poc_fre(input_data,poc_buf):

    input_data_emb = (input_data.unsqueeze(-1) * poc_buf).flatten(-2)
    input_data_sin = input_data_emb.sin()
    input_data_cos = input_data_emb.cos()
    input_data_emb = torch.cat([input_data, input_data_sin,input_data_cos], -1)
    return input_data_emb
