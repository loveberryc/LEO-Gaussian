# Evaluation, robustness, and baseline utilities

This directory contains the curated utilities needed to reproduce the preprocessing, diagnostic metrics, robustness protocols, and non-Gaussian baseline comparisons reported in the paper. Internal bookkeeping scripts and one-off experiment queues are intentionally not part of the release package.

Core protocols and metrics:

- `create_robustness_datasets.py`: sparse-view and breathing-phase perturbation inputs. For the released DIR protocol, use `--view_ratio 0.5 --view_strategy uniform` to derive the 150-view `*_sparse50.pickle` training inputs from the original 300-view DIR files.
- `create_heldout_views_split.py`: strict held-out projection-angle splits.
- `create_phase_holdout_split.py`: held-out respiratory-phase protocol.
- `add_projection_noise.py`: Poisson/Gaussian projection-noise corruption inputs.
- `eval_hfen_tre_roi.py`: HFEN, landmark/proxy TRE, and ROI evaluation from saved volumes.
- `analyze_branch_contrib.py` with `anchor_ckpt.py`: anchor/Eulerian channel-contribution diagnostics.

Baseline implementations:

- `run_non_gs_baselines.py`: classical iterative and low-rank/temporal-prior baselines.
- `run_inr_baseline.py`: physics-informed neural-field baseline.
- `run_pnp_baseline.py`: plug-and-play learned-prior baseline.
- `run_diffusion_baseline.py`: diffusion-prior baseline.

Some baseline utilities require optional external packages such as TIGRE or additional deep-learning dependencies. Inspect each script's `--help` output before running it; the core LEO-Gaussian training path does not depend on these baseline-only packages.
