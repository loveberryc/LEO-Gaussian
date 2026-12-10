# LEO-Gaussian: Structure-First Lagrangian–Eulerian Radiative Gaussian Splatting

Official implementation for the AAAI-27 paper

**LEO-Gaussian: Structure-First Lagrangian–Eulerian Radiative Gaussian Splatting for Continuous-Time Tomographic Reconstruction**  
Kaiyu Guo, Liang Zhao, Biao Wang, Kang Li (corresponding author)

LEO-Gaussian reconstructs continuous-time 4D cone-beam CT volumes from sparse projection sequences. The method combines:

1. a low-dimensional **Lagrangian anchor scaffold** for coherent center corrections, and
2. an **Eulerian factorized 4D field** for local residual deformation and covariance updates.

The camera-ready interpretation is important: the reported accuracy is driven primarily by the channel-wise allocation in Eq. (8) — translation is anchor-weighted, scale remains freely corrected, and rotation is damped — while the anchor scaffold primarily provides compact structure, coherent optimization, and computational efficiency. The code does **not** treat anchor displacements as registration-quality physical particle trajectories.

## Method overview

<p align="center">
  <img src="docs/figures/figure1_method_overview.png" width="96%" alt="LEO-Gaussian method overview">
</p>

<p align="center">
  <em>Figure 1. LEO-Gaussian uses a low-dimensional Lagrangian anchor scaffold for coherent center corrections and an Eulerian factorized 4D field for localized covariance residuals. Channel-wise splitting applies anisotropic gains before projection-domain supervision.</em>
</p>

## 1. Repository structure

- `train.py`: training, regularization, checkpointing, and in-training evaluation.
- `eval_4d_x2_gaussian.py`: standalone 4D reconstruction evaluation.
- `eval_saved_model.py`: evaluation of a saved model or checkpoint.
- `eval_from_saved_vols.py`: metric computation from reconstructed volumes.
- `initialize_pcd.py`: FDK-based Gaussian point-cloud initialization/preprocessing.
- `configs/leo_case{1..5}.yml`: released configurations for the five DIR sparse-view cases.
- `scripts/run_main_experiments.sh`: launcher for one or more DIR cases.
- `scripts/run_multi_seed.sh`: three-seed diagnostic launcher.
- `scripts/run_gain_sweeps.sh`: channel-gain and anchor-count sweep launcher.
- `scripts/run_x2_gain_control.sh`: matched channel-gain control launcher for the plain Eulerian baseline.
- `x2_gaussian/`: data loading, Gaussian representation, deformation model, rendering, losses, and utilities.
- `x2_gaussian/submodules/`: CUDA rasterization, voxelization, and KNN extensions.
- `tools/`: preprocessing, robustness-split, evaluation, baseline, and deformation-diagnostic utilities.
- `docs/figures/`: paper figures used in this README.

## 2. Environment

The release configuration is intended for Linux with Python 3.9, PyTorch 2.1.2+cu118, CUDA 11.8, and an NVIDIA GPU. The camera-ready experiments used an NVIDIA RTX 4080 SUPER-class GPU with 32 GB memory. A CUDA compiler compatible with the installed PyTorch build is required.

Create and activate the environment from the repository root:

```bash
conda env create -f environment.yml
conda activate leo
pip install -r requirements.txt
pip install -e x2_gaussian/submodules/simple-knn
pip install -e x2_gaussian/submodules/xray-gaussian-rasterization-voxelization
```

Equivalent manual setup:

```bash
conda create -n leo python=3.9 -y
conda activate leo
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 \
  --extra-index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e x2_gaussian/submodules/simple-knn
pip install -e x2_gaussian/submodules/xray-gaussian-rasterization-voxelization
```

Verify the installation:

```bash
python -c "import torch; import simple_knn._C; import xray_gaussian_rasterization_voxelization; print(torch.__version__, torch.cuda.is_available())"
python train.py --help
```

If extension compilation fails, check that `nvcc --version` matches the PyTorch CUDA build, `CUDA_HOME` points to the CUDA toolkit, and a C++ compiler and Ninja are installed.

## 3. Data preparation

Download the public DIR inputs linked from the X²-GS project page (<https://x2-gaussian.github.io/>). The downloaded DIR files are the original full-view inputs and use names without the `_sparse50` suffix:

```text
data/dir_4d_case1.pickle
data/dir_4d_case2.pickle
data/dir_4d_case3.pickle
data/dir_4d_case4.pickle
data/dir_4d_case5.pickle
```

The `_sparse50` files used by the released configurations are **not distributed directly**. They are derived locally by uniformly retaining 50% of the training projections. The original DIR files contain 300 training projections and 100 validation projections per case; the sparse training split therefore contains 150 training projections, while the 100 validation projections are unchanged. Generate both the sparse projection files and their matching FDK initialization files as follows. The first command only manipulates the pickle file; the second command requires the TIGRE installation described below.

```bash
for case_id in 1 2 3 4 5; do
  python tools/create_robustness_datasets.py \
    --input "data/dir_4d_case${case_id}.pickle" \
    --output_dir data/ \
    --view_ratio 0.5 \
    --view_strategy uniform

  python initialize_pcd.py \
    --data "data/dir_4d_case${case_id}_sparse50.pickle" \
    --output "data/init_dir_4d_case${case_id}_sparse50.npy"
done
```

This produces the files expected by `configs/leo_case{1..5}.yml` and the reproduction scripts:

```text
data/dir_4d_case1_sparse50.pickle
...
data/dir_4d_case5_sparse50.pickle

data/init_dir_4d_case1_sparse50.npy
...
data/init_dir_4d_case5_sparse50.npy
```

Do **not** simply rename the downloaded `init_dir_4d_case*.npy` files. Those initialization files correspond to the original full-view inputs. The sparse-view initialization should be recomputed from the sparse projections so that initialization and training follow the same acquisition protocol. Each initialization filename must match its dataset filename with the `init_` prefix. The datasets themselves are not redistributed here.

### Custom data and preprocessing

Projection data should follow the NAF/SAX-NeRF pickle schema used by X²-GS (<https://github.com/Ruyi-Zha/naf_cbct>, <https://github.com/caiyuanhao1998/SAX-NeRF>). Generate an FDK initialization for a new dataset with:

```bash
python initialize_pcd.py --data data/<dataset>.pickle
```

This preprocessing step requires TIGRE:

```bash
wget -O tigre.zip https://github.com/CERN/TIGRE/archive/refs/tags/v2.3.zip
unzip tigre.zip
pip install TIGRE-2.3/Python --no-build-isolation
```

TIGRE is not needed during training when a matching initialization file is already available.

## 4. Training the released configuration

The supplied configurations use:

- 150 training projections per case (a uniform 50% subset of the original 300 training projections),
- 40,000 optimization iterations,
- `seed: 0`,
- 1,024 anchors,
- 10 nearest anchors for KNN skinning,
- transformer dimension 64, 4 heads, 2 layers,
- the paper's channel allocation `(w_T, eta_s, eta_r) = (0.99, 1.0, 0.01)`,
- 3D total variation weight `lambda_prior_3d = 0.01`.

Run Case 1 on GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 python train.py \
  --config configs/leo_case1.yml \
  --source_path data/dir_4d_case1_sparse50.pickle \
  --dirname case1_leo \
  --test_iterations 40000 \
  --save_iterations 40000 \
  --checkpoint_iterations 40000 \
  --eval_temporal_metrics
```

Run all five cases sequentially:

```bash
GPU=0 bash scripts/run_main_experiments.sh
```

Run selected cases:

```bash
GPU=0 CASES="1 3" bash scripts/run_main_experiments.sh
```

Reproduce the three-seed diagnostic protocol:

```bash
GPU=0 CASES="1 2" SEEDS="0 1 2" bash scripts/run_multi_seed.sh
```

Run a channel-gain or anchor-count sweep (the sweep values default to those reported in the appendix):

```bash
GPU=0 CASE_ID=2 SWEEP=wt bash scripts/run_gain_sweeps.sh
GPU=0 CASE_ID=2 SWEEP=anchors bash scripts/run_gain_sweeps.sh
```

Run the matched channel-gain control for the plain Eulerian baseline (no anchor module):

```bash
GPU=0 CASE_ID=1 ITERATIONS=30000 bash scripts/run_x2_gain_control.sh
```

The control defaults to `dx_gain=0.01`, `ds_gain=1.0`, and `dr_gain=0.01`, matching the gain-transfer setting discussed in the appendix.

A short functional smoke test:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/leo_case1.yml \
  --source_path data/dir_4d_case1_sparse50.pickle \
  --dirname smoke_test \
  --iterations 10 \
  --test_iterations 1 10 \
  --save_iterations 10 \
  --checkpoint_iterations 10
```

## 5. Evaluation

A Case 1 run writes results under `output/case1_leo/`. Principal files include:

```text
output/case1_leo/eval/iter_040000/eval3d.yml
output/case1_leo/eval/iter_040000/eval2d_render_test.yml
output/case1_leo/eval/iter_040000/eval2d_render_train.yml
```

The primary reconstruction metrics are 3D PSNR and SSIM. Temporal-L1 and Temporal-SSIM are computed when `--eval_temporal_metrics` is enabled. Standalone evaluation entry points:

```bash
python eval_saved_model.py --help
python eval_4d_x2_gaussian.py --help
python eval_from_saved_vols.py --help
```

## 6. Implementation map to the paper

- `x2_gaussian/gaussian/anchor_module.py`
  - farthest-point anchor initialization;
  - fixed KNN binding and distance-softmax skinning weights (paper Eq. (5));
  - time-conditioned transformer correction network;
  - channel-wise fusion of anchor and Eulerian corrections (paper Eq. (8));
  - the released path is the fixed-gain `s4` configuration.
- `x2_gaussian/gaussian/deformation.py`
  - HexPlane-based Eulerian residual deformation field (Appendix A.3);
  - translation, log-scale, rotation, and density heads.
- `x2_gaussian/gaussian/gaussian_model.py`
  - canonical Gaussian parameters and nonlinear activation functions;
  - temporal querying/deformation interface;
  - densification, optimization parameter groups, checkpointing, and anchor state serialization.
- `x2_gaussian/gaussian/render_query.py`
  - projection-domain rendering and volume querying used in the training objective.
- `train.py`
  - projection reconstruction loss;
  - regularization terms and optimization loop;
  - validation and temporal-metric evaluation.
- `x2_gaussian/arguments/__init__.py`
  - model, optimization, hidden-network, and experimental configuration parameters.

The repository also retains research switches from the development branch. They are not part of the paper's default algorithm unless explicitly enabled in `configs/leo_case*.yml`.

## 7. Results and paper figures

<p align="center">
  <img src="docs/figures/figure2_gain_sensitivity.png" width="96%" alt="Sensitivity to channel-wise gains">
</p>

<p align="center">
  <em>Figure 2. Sensitivity to the channel-wise gains <strong>(w<sub>T</sub>, η<sub>s</sub>, η<sub>r</sub>)</strong> on DIR. The released default is <strong>(0.99, 1.0, 0.01)</strong>.</em>
</p>

<p align="center">
  <img src="docs/figures/dir_case2_temporal_qualitative.png" width="92%" alt="Qualitative DIR case2 reconstructions across respiratory phases">
</p>

<p align="center">
  <em>Representative DIR case2 reconstructions across respiratory phases. Columns compare GT, FDK, R²-GS, X²-GS, and LEO-Gaussian.</em>
</p>

## 8. Reproducibility statement

### Seeds and number of runs

`train.py` calls `safe_state(args.quiet, args.seed)`, which seeds Python `random`, NumPy, PyTorch CPU, and PyTorch CUDA. The released DIR configurations use `seed: 0`. Unless explicitly stated otherwise in the paper, a reported table entry corresponds to one optimization run. Multi-seed diagnostic rows reported in the appendix use seeds 0, 1, and 2; reproduce them by editing `seed` in the YAML file or passing the corresponding command-line override for each run.

CUDA kernels are not guaranteed to be bitwise deterministic across GPU models, driver versions, or CUDA toolchains. Small numerical differences are therefore expected even when all software seeds are fixed.

### Hyperparameters and development sweeps

The final shared allocation is `(w_T, eta_s, eta_r) = (0.99, 1.0, 0.01)`. During development, the paper's sensitivity analysis evaluated:

- `w_T in {0, 0.5, 0.8, 0.9, 0.95, 0.97, 0.99, 1.0}`,
- `eta_s in {0, 1e-3, 1e-2, 1e-1, 1}`,
- `eta_r in {0, 1e-3, 1e-2, 5e-2, 1e-1, 1}`,
- anchor counts `{256, 512, 1024, 2048}`.

The final setting was selected as a stable anchor-dominant interior operating point shared across datasets, rather than as a per-case maximum. The exact endpoint behavior depends on the rotation/scale damping configuration; `w_T = 1` with free covariance channels is not the recommended default.

### Computing infrastructure

The camera-ready experimental environment used an Ubuntu 20.04 workstation with an Intel Xeon Platinum 8352V CPU, 503 GB RAM, and one NVIDIA GeForce RTX 4080 SUPER GPU with approximately 32 GB memory. The released reference software stack is Python 3.9, PyTorch 2.1.2, and CUDA 11.8. Runtime varies with hardware, data loading, and extension compilation flags.

## 9. License and citation

The LEO-Gaussian implementation in this repository is released under the MIT License; see `LICENSE`. CUDA rasterization/voxelization and KNN extensions retain their original license files and notices. The rasterizer/voxelizer is derived from the R2-Gaussian implementation, and GLM headers are included under the corresponding `third_party` directory. Please comply with both this repository's license and the third-party licenses.

If you use this code, please cite the paper. A proceedings BibTeX entry will be added when the final AAAI-27 publication metadata is available:

```bibtex
@inproceedings{guo2027leogaussian,
  title     = {LEO-Gaussian: Structure-First Lagrangian--Eulerian Radiative Gaussian Splatting for Continuous-Time Tomographic Reconstruction},
  author    = {Guo, Kaiyu and Zhao, Liang and Wang, Biao and Li, Kang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
## 10. Acknowledgements

This implementation builds upon the public X²-Gaussian, R²-Gaussian, 4D Gaussians, X-Gaussian, NAF/SAX-NeRF, and TIGRE code bases and dataset conventions. The bundled CUDA rasterization/voxelization and KNN extensions retain their original copyright notices and licenses. We thank the authors of those projects for making their implementations available.
