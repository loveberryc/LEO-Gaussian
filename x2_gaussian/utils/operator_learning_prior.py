import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointOperatorPrior(nn.Module):
    """
    Lightweight operator-learning prior (GNO-style point operator).

    Learns a mapping f_theta(x, y, z, t) -> sigma from a dynamic CT volume sequence,
    then provides a teacher signal for Gaussian density at sampled 3D points.
    """

    def __init__(
        self,
        vol_sequence: torch.Tensor,
        bbox: torch.Tensor,
        hidden_dim: int = 64,
        num_layers: int = 4,
        num_frequencies: int = 6,
        device: str = "cuda",
    ):
        super().__init__()
        self.device = device
        self.num_frequencies = int(num_frequencies)

        if vol_sequence.dim() == 4:
            vol_sequence = vol_sequence.unsqueeze(1)  # [T, D, H, W] -> [T, 1, D, H, W]
        elif vol_sequence.dim() != 5:
            raise ValueError(f"Unexpected vol_sequence shape: {tuple(vol_sequence.shape)}")

        self.register_buffer("vol_sequence", vol_sequence.float().to(device))
        self.register_buffer("bbox", bbox.float().to(device))
        self.register_buffer(
            "phase_times",
            torch.linspace(0.0, 1.0, steps=self.vol_sequence.shape[0], device=device),
        )

        in_dim = 4 * (1 + 2 * self.num_frequencies)
        layers = []
        cur = in_dim
        for _ in range(max(1, num_layers - 1)):
            layers.append(nn.Linear(cur, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            cur = hidden_dim
        layers.append(nn.Linear(cur, 1))
        self.net = nn.Sequential(*layers)
        self.to(device)

    def _fourier_encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_frequencies <= 0:
            return x
        feat = [x]
        for k in range(self.num_frequencies):
            freq = (2.0 ** k) * math.pi
            feat.append(torch.sin(freq * x))
            feat.append(torch.cos(freq * x))
        return torch.cat(feat, dim=-1)

    def _world_to_normalized(self, points: torch.Tensor) -> torch.Tensor:
        min_corner = self.bbox[0].to(points.device)
        max_corner = self.bbox[1].to(points.device)
        normalized = (points - min_corner) / (max_corner - min_corner + 1e-8)
        return normalized * 2.0 - 1.0

    def _sample_single_phase(self, phase_idx: int, points_world: torch.Tensor) -> torch.Tensor:
        phase_vol = self.vol_sequence[phase_idx : phase_idx + 1]  # [1, 1, D, H, W]
        points_norm = self._world_to_normalized(points_world)
        # PyTorch grid_sample maps grid (x,y,z) -> volume (W,H,D).
        # World (x,y,z) corresponds to volume axes (D,H,W), so we flip to (z,y,x).
        grid = points_norm[:, [2, 1, 0]].view(1, 1, 1, -1, 3)
        sampled = F.grid_sample(
            phase_vol,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled.view(-1)

    def sample_teacher(self, points_world: torch.Tensor, t: float) -> torch.Tensor:
        t = float(max(0.0, min(1.0, t)))
        num_phases = self.vol_sequence.shape[0]
        if num_phases == 1:
            return self._sample_single_phase(0, points_world)

        phase_pos = t * (num_phases - 1)
        idx0 = int(math.floor(phase_pos))
        idx1 = min(idx0 + 1, num_phases - 1)
        w = float(phase_pos - idx0)

        v0 = self._sample_single_phase(idx0, points_world)
        if idx0 == idx1:
            return v0
        v1 = self._sample_single_phase(idx1, points_world)
        return (1.0 - w) * v0 + w * v1

    def forward(self, points_world: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        points_norm = self._world_to_normalized(points_world)
        if not torch.is_tensor(t):
            t = torch.tensor(float(t), device=points_world.device, dtype=points_world.dtype)
        if t.dim() == 0:
            t = t.expand(points_world.shape[0], 1)
        elif t.dim() == 1:
            t = t.unsqueeze(-1)
        elif t.dim() == 2 and t.shape[-1] == 1:
            pass
        else:
            raise ValueError(f"Unexpected time shape: {tuple(t.shape)}")

        t_norm = t * 2.0 - 1.0
        feat = torch.cat([points_norm, t_norm], dim=-1)
        feat = self._fourier_encode(feat)
        return self.net(feat).squeeze(-1)

    def pretrain(
        self,
        steps: int = 1200,
        batch_size: int = 8192,
        lr: float = 5e-4,
        verbose_every: int = 200,
    ):
        if steps <= 0:
            self.eval()
            return

        self.train()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        bbox_min = self.bbox[0]
        bbox_max = self.bbox[1]
        for step in range(1, steps + 1):
            points = bbox_min + torch.rand(batch_size, 3, device=self.device) * (bbox_max - bbox_min)
            t_scalar = torch.rand(1, device=self.device).item()

            with torch.no_grad():
                target = self.sample_teacher(points, t_scalar)
            pred = self.forward(points, torch.full((batch_size, 1), t_scalar, device=self.device))
            loss = F.l1_loss(pred, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if verbose_every > 0 and (step % verbose_every == 0 or step == steps):
                print(f"  [operator_prior pretrain] step={step}/{steps}, l1={loss.item():.6f}")

        self.eval()

    def pretrain_cross_case(
        self,
        external_cases: list,
        steps: int = 1200,
        batch_size: int = 8192,
        lr: float = 5e-4,
        verbose_every: int = 200,
    ):
        """Pretrain on external cases' GT volumes (cross-case supervision).

        Args:
            external_cases: list of (vol_sequence [T,1,D,H,W], bbox [2,3]) tuples,
                            each from a different DIR case.
        """
        if steps <= 0 or len(external_cases) == 0:
            self.eval()
            return

        self.train()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        n_cases = len(external_cases)

        for step in range(1, steps + 1):
            # Round-robin through external cases
            vol_ext, bbox_ext = external_cases[step % n_cases]
            bbox_min_e = bbox_ext[0].to(self.device)
            bbox_max_e = bbox_ext[1].to(self.device)

            # Sample random points in this case's bbox
            points_world = bbox_min_e + torch.rand(batch_size, 3, device=self.device) * (bbox_max_e - bbox_min_e)
            t_scalar = torch.rand(1, device=self.device).item()

            # Normalize to [-1,1] using external bbox
            points_norm = (points_world - bbox_min_e) / (bbox_max_e - bbox_min_e + 1e-8) * 2.0 - 1.0

            # Get teacher signal from external volume via grid_sample
            with torch.no_grad():
                num_phases = vol_ext.shape[0]
                phase_pos = t_scalar * (num_phases - 1)
                idx0 = int(math.floor(phase_pos))
                idx1 = min(idx0 + 1, num_phases - 1)
                w = phase_pos - idx0
                # grid_sample: (x,y,z) in grid -> (W,H,D) in volume, so flip
                grid = points_norm[:, [2, 1, 0]].view(1, 1, 1, -1, 3)
                v0 = F.grid_sample(
                    vol_ext[idx0:idx0+1].to(self.device), grid,
                    mode="bilinear", padding_mode="border", align_corners=True,
                ).view(-1)
                if idx0 != idx1:
                    v1 = F.grid_sample(
                        vol_ext[idx1:idx1+1].to(self.device), grid,
                        mode="bilinear", padding_mode="border", align_corners=True,
                    ).view(-1)
                    target = (1.0 - w) * v0 + w * v1
                else:
                    target = v0

            # MLP forward: use normalized coords directly
            t_norm = torch.full((batch_size, 1), t_scalar * 2.0 - 1.0, device=self.device)
            feat = torch.cat([points_norm, t_norm], dim=-1)
            feat = self._fourier_encode(feat)
            pred = self.net(feat).squeeze(-1)

            loss = F.l1_loss(pred, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if verbose_every > 0 and (step % verbose_every == 0 or step == steps):
                print(f"  [cross-case pretrain] step={step}/{steps}, l1={loss.item():.6f}, case={step % n_cases}")

        self.eval()

    def _query_gaussian_density(
        self,
        gaussians,
        query_points: torch.Tensor,
        query_time: float = None,
        max_gaussians: int = 12000,
        point_batch_size: int = 512,
    ) -> torch.Tensor:
        densities = gaussians.get_density.squeeze(-1)

        # Use time-deformed positions if deformation is available (fine stage)
        if query_time is not None and hasattr(gaussians, 'get_deformed_centers'):
            n = gaussians.get_xyz.shape[0]
            time_t = torch.full((n, 1), float(query_time), device=gaussians.get_xyz.device)
            with torch.no_grad():
                means_d, scales_d, _ = gaussians.get_deformed_centers(
                    time_t, is_training=False
                )
            means = means_d.detach()
            scales = gaussians.scaling_activation(scales_d).detach()
        else:
            means = gaussians.get_xyz.detach()
            scales = gaussians.get_scaling.detach()

        num_gaussians = means.shape[0]
        if max_gaussians > 0 and num_gaussians > max_gaussians:
            idx = torch.randperm(num_gaussians, device=means.device)[:max_gaussians]
            means = means[idx]
            densities = densities[idx]
            scales = scales[idx]

        var = scales.mean(dim=-1).pow(2) + 1e-8
        num_points = query_points.shape[0]
        result = torch.zeros(num_points, device=query_points.device)

        for i in range(0, num_points, point_batch_size):
            j = min(i + point_batch_size, num_points)
            pts = query_points[i:j]
            diff = pts.unsqueeze(1) - means.unsqueeze(0)
            sq_dist = (diff * diff).sum(dim=-1)
            weights = torch.exp(-0.5 * sq_dist / var.unsqueeze(0))
            result[i:j] = (weights * densities.unsqueeze(0)).sum(dim=-1)

        return result

    def compute_prior_loss(
        self,
        gaussians,
        query_time: float,
        num_samples: int = 4096,
        max_gaussians: int = 12000,
    ) -> torch.Tensor:
        bbox_min = self.bbox[0]
        bbox_max = self.bbox[1]
        points = bbox_min + torch.rand(num_samples, 3, device=self.device) * (bbox_max - bbox_min)

        with torch.no_grad():
            teacher = self.forward(points, torch.full((num_samples, 1), float(query_time), device=self.device))
            teacher = torch.nan_to_num(teacher, nan=0.0, posinf=0.0, neginf=0.0)

        student = self._query_gaussian_density(
            gaussians,
            query_points=points,
            query_time=query_time,
            max_gaussians=max_gaussians,
        )
        student = torch.nan_to_num(student, nan=0.0, posinf=0.0, neginf=0.0)

        # Normalize student to match teacher scale (detach stats to preserve gradients)
        with torch.no_grad():
            s_min = student.min()
            s_max = student.max()
            t_min = teacher.min()
            t_max = teacher.max()
            s_range = s_max - s_min + 1e-8
            t_range = t_max - t_min + 1e-8
        student_normalized = (student - s_min) / s_range * t_range + t_min

        loss = F.l1_loss(student_normalized, teacher)
        if not torch.isfinite(loss):
            return torch.zeros((), device=self.device, dtype=student.dtype)
        return loss
