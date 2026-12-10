#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import sys
import os

_current_dir = os.path.dirname(os.path.abspath(__file__))
_submodules_path = os.path.abspath(os.path.join(_current_dir, "..", "submodules", "xray-gaussian-rasterization-voxelization"))
sys.path.insert(0, _submodules_path)

import torch
import math
from xray_gaussian_rasterization_voxelization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    GaussianVoxelizationSettings,
    GaussianVoxelizer,
)
import time as timeku

sys.path.append("./")
from x2_gaussian.gaussian.gaussian_model import GaussianModel
from x2_gaussian.dataset.cameras import Camera
from x2_gaussian.arguments import PipelineParams


def _assert_finite(name: str, x: torch.Tensor):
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
        raise FloatingPointError(f"Non-finite tensor: {name}, finite_ratio={finite_ratio:.6f}, min={x_min:.6f}, max={x_max:.6f}, shape={tuple(x.shape)}")


def query(
    pc: GaussianModel,
    center,
    nVoxel,
    sVoxel,
    pipe: PipelineParams,
    time=0.1,
    stage='fine',
    scaling_modifier=1.0,
    use_v7_1_correction=False,
    correction_alpha=0.0,
):
    """
    Query a volume with voxelization.
    """
    voxel_settings = GaussianVoxelizationSettings(
        scale_modifier=scaling_modifier,
        nVoxel_x=int(nVoxel[0]),
        nVoxel_y=int(nVoxel[1]),
        nVoxel_z=int(nVoxel[2]),
        sVoxel_x=float(sVoxel[0]),
        sVoxel_y=float(sVoxel[1]),
        sVoxel_z=float(sVoxel[2]),
        center_x=float(center[0]),
        center_y=float(center[1]),
        center_z=float(center[2]),
        prefiltered=False,
        debug=pipe.debug,
    )
    voxelizer = GaussianVoxelizer(voxel_settings=voxel_settings)

    # Clone tensors to avoid in-place modification issues from optimizer updates
    means3D = pc.get_xyz.clone()
    density = pc.get_density.clone()

    time = torch.tensor(time).to(means3D.device).repeat(means3D.shape[0],1)

    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        # scales = pc.get_scaling
        # rotations = pc.get_rotation
        scales = pc._scaling.clone()
        rotations = pc._rotation.clone()

    if stage=='coarse':
        means3D_final, scales_final, rotations_final = means3D, scales, rotations
    else:
        # Use get_deformed_centers for all deformation (including LEO-Gaussian anchor deformation)
        # For LEO-Gaussian hybrid: use no_grad to avoid graph conflict with main render pass
        # L_tv regularization doesn't need gradients through deformation network
        use_boosted = getattr(pc, 'use_boosted', False) if hasattr(pc, 'use_boosted') else False
        if use_boosted and pc.use_anchor_deformation:
            with torch.no_grad():
                means3D_final, scales_final, rotations_final = pc.get_deformed_centers(
                    time, 
                    use_v7_1_correction=use_v7_1_correction, 
                    correction_alpha=correction_alpha,
                    is_training=False
                )
        else:
            means3D_final, scales_final, rotations_final = pc.get_deformed_centers(
                time, 
                use_v7_1_correction=use_v7_1_correction, 
                correction_alpha=correction_alpha,
                is_training=False  # Query is typically for evaluation
            )

    if pipe.debug:
        _assert_finite("query/means3D_final(pre-act)", means3D_final)
        _assert_finite("query/scales_final(pre-act)", scales_final)
        _assert_finite("query/rotations_final(pre-act)", rotations_final)
        _assert_finite("query/density", density)
    scales_final = pc.scaling_activation(scales_final)
    rotations_final = pc.rotation_activation(rotations_final)

    if pipe.debug:
        _assert_finite("query/scales_final(post-act)", scales_final)
        _assert_finite("query/rotations_final(post-act)", rotations_final)

    vol_pred, radii = voxelizer(
        means3D=means3D_final,
        opacities=density,
        scales=scales_final,
        rotations=rotations_final,
        cov3D_precomp=cov3D_precomp,
    )

    return {
        "vol": vol_pred,
        "radii": radii,
    }


def render(
    viewpoint_camera: Camera,
    pc: GaussianModel,
    pipe: PipelineParams,
    stage='fine',
    scaling_modifier=1.0,
    use_v7_1_correction=False,
    correction_alpha=0.0,
    iteration_ratio=0.0,
):
    """
    Render an X-ray projection with rasterization.
    
    Args:
        iteration_ratio: Current iteration / total iterations (0.0 to 1.0)
                        Used for LEO-Gaussian mask decay scheduler
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = (
        torch.zeros_like(
            pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda"
        )
        + 0
    )
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    mode = viewpoint_camera.mode
    if mode == 0:
        tanfovx = 1.0
        tanfovy = 1.0
    elif mode == 1:
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    else:
        raise ValueError("Unsupported mode!")

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        mode=viewpoint_camera.mode,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # Clone tensors to avoid in-place modification issues from optimizer updates
    means3D = pc.get_xyz.clone()
    means2D = screenspace_points
    density = pc.get_density.clone()

    time = torch.tensor(viewpoint_camera.time).to(means3D.device).repeat(means3D.shape[0],1)

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        # scales = pc.get_scaling
        # rotations = pc.get_rotation
        scales = pc._scaling.clone()
        rotations = pc._rotation.clone()

    # neg_inf_mask = torch.isinf(scales)
    # if neg_inf_mask.sum() > 0:
    #     print('scales inf !!!')

    if stage=='coarse':
        means3D_final, scales_final, rotations_final = means3D, scales, rotations
    else:
        # Use get_deformed_centers for all deformation (including LEO-Gaussian anchor deformation)
        # is_training=True during training enables masking for physics completion loss
        # iteration_ratio is used for LEO-Gaussian mask decay scheduler
        means3D_final, scales_final, rotations_final = pc.get_deformed_centers(
            time, 
            use_v7_1_correction=use_v7_1_correction, 
            correction_alpha=correction_alpha,
            is_training=True,  # Render is called during training
            iteration_ratio=iteration_ratio
        )

    if pipe.debug:
        _assert_finite("render/means3D_final(pre-act)", means3D_final)
        _assert_finite("render/scales_final(pre-act)", scales_final)
        _assert_finite("render/rotations_final(pre-act)", rotations_final)
        _assert_finite("render/density", density)
    scales_final = pc.scaling_activation(scales_final)
    rotations_final = pc.rotation_activation(rotations_final)

    if pipe.debug:
        _assert_finite("render/scales_final(post-act)", scales_final)
        _assert_finite("render/rotations_final(post-act)", rotations_final)

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    rendered_image, radii = rasterizer(
        means3D=means3D_final,
        means2D=means2D,
        opacities=density,
        scales=scales_final,
        rotations=rotations_final,
        cov3D_precomp=cov3D_precomp,
    )
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria. 
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
    }

def render_prior_oneT(
    viewpoint_camera: Camera,
    pc: GaussianModel,
    pipe: PipelineParams,
    stage='fine',
    scaling_modifier=1.0,
):
    """
    Render an X-ray projection with rasterization.
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = (
        torch.zeros_like(
            pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda"
        )
        + 0
    )
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    mode = viewpoint_camera.mode
    if mode == 0:
        tanfovx = 1.0
        tanfovy = 1.0
    elif mode == 1:
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    else:
        raise ValueError("Unsupported mode!")

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        mode=viewpoint_camera.mode,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # Clone tensors to avoid in-place modification issues from optimizer updates
    means3D = pc.get_xyz.clone()
    means2D = screenspace_points
    density = pc.get_density.clone()

    time = torch.tensor(viewpoint_camera.time).to(means3D.device).repeat(means3D.shape[0],1)

    period = torch.exp(torch.clamp(pc.period, min=-10.0, max=10.0))
    if not torch.isfinite(period).all():
        period = torch.ones_like(period)
    period = torch.clamp(period, min=1e-4)

    range_max=torch.tensor((60.0)).cuda()
    time = time * range_max
    with torch.no_grad():
        period_scalar = float(period.detach().reshape(-1)[0].item())
        if not math.isfinite(period_scalar) or period_scalar <= 0.0:
            period_scalar = 1.0

        num_periods = max(2, int(float(range_max.item()) / period_scalar))
        cur_period_num = int(float(time[0].item()) / period_scalar)
        period_list = list(range(num_periods))
        relative_indices = [i - cur_period_num for i in period_list if i != cur_period_num]
        if 1 in relative_indices:
            sampled_offset = 1
        elif -1 in relative_indices:
            sampled_offset = -1
        else:
            sampled_offset = 1

    new_time = time + torch.tensor(sampled_offset).to(means3D.device) * period
    time = new_time / range_max


    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        # scales = pc.get_scaling
        # rotations = pc.get_rotation
        scales = pc._scaling.clone()
        rotations = pc._rotation.clone()

    # neg_inf_mask = torch.isinf(scales)
    # if neg_inf_mask.sum() > 0:
    #     print('scales inf !!!')

    if stage=='coarse':
        means3D_final, scales_final, rotations_final = means3D, scales, rotations
    else:
        # Use get_deformed_centers for all deformation (including LEO-Gaussian anchor deformation)
        # For LEO-Gaussian hybrid: use no_grad to avoid graph conflict with main render pass
        # The period gradient flows through new_time calculation above, not through deformation network
        use_boosted = getattr(pc, 'use_boosted', False) if hasattr(pc, 'use_boosted') else False
        if use_boosted and pc.use_anchor_deformation:
            with torch.no_grad():
                means3D_final, scales_final, rotations_final = pc.get_deformed_centers(
                    time.detach(), is_training=False  # Detach time to break gradient to deformation
                )
            # Re-enable gradient for the rendered image to allow L_pc gradient flow
            means3D_final = means3D_final.detach().requires_grad_(True)
        else:
            means3D_final, scales_final, rotations_final = pc.get_deformed_centers(
                time, is_training=False  # Prior rendering doesn't need masking
            )

    if pipe.debug:
        _assert_finite("prior/means3D_final(pre-act)", means3D_final)
        _assert_finite("prior/scales_final(pre-act)", scales_final)
        _assert_finite("prior/rotations_final(pre-act)", rotations_final)
        _assert_finite("prior/density", density)
    scales_final = pc.scaling_activation(scales_final)
    rotations_final = pc.rotation_activation(rotations_final)

    if pipe.debug:
        _assert_finite("prior/scales_final(post-act)", scales_final)
        _assert_finite("prior/rotations_final(post-act)", rotations_final)

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    rendered_image, radii = rasterizer(
        means3D=means3D_final,
        means2D=means2D,
        opacities=density,
        scales=scales_final,
        rotations=rotations_final,
        cov3D_precomp=cov3D_precomp,
    )
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria. 
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
    }