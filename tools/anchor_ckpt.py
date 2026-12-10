"""Restore trained anchor-network weights (only stored in ckpt/chkpnt*.pth, not in deformation.pth)."""
import os
import torch


def restore_anchor(pc, iter_dir):
    if getattr(pc, "_deformation_anchor", None) is None:
        return False
    run_dir = os.path.dirname(os.path.dirname(iter_dir.rstrip("/")))
    it = iter_dir.rstrip("/").split("_")[-1]
    path = os.path.join(run_dir, "ckpt", f"chkpnt{it}.pth")
    if not os.path.exists(path):
        raise FileNotFoundError(f"anchor weights unavailable: {path}")
    model_args, _ = torch.load(path, map_location="cuda")
    cur = pc._deformation_anchor.state_dict()
    state = next(x for x in model_args if isinstance(x, dict) and any("transformer" in k or "anchor" in k for k in x))
    state = {k: v for k, v in state.items() if not (k in ("knn_indices", "knn_weights") and k in cur and v.shape != cur[k].shape)}
    missing, unexpected = pc._deformation_anchor.load_state_dict(state, strict=False)
    print(f"[anchor_ckpt] restored {len(state)} tensors from {path}; missing={len(missing)}")
    return True
