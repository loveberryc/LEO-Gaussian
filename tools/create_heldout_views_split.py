#!/usr/bin/env python3
"""
Create strict held-out-view split from an existing pickle dataset.

Given input with train/val projections, this script re-splits TRAIN views into:
- new train: kept views
- new val: held-out unseen-angle views

This supports strict evaluation on projection angles not used during optimization.
"""

import argparse
import os
import pickle
from copy import deepcopy
from typing import Tuple

import numpy as np


def split_indices(n: int, holdout_ratio: float, strategy: str, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    n_hold = max(1, int(round(n * holdout_ratio)))
    n_hold = min(n_hold, n - 1)

    if strategy == "uniform":
        hold_idx = np.linspace(0, n - 1, n_hold, dtype=int)
    elif strategy == "random":
        rng = np.random.default_rng(seed)
        hold_idx = np.sort(rng.choice(n, size=n_hold, replace=False))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    keep_mask = np.ones(n, dtype=bool)
    keep_mask[hold_idx] = False
    keep_idx = np.nonzero(keep_mask)[0]
    return keep_idx, hold_idx


def select_subset(split: dict, idx: np.ndarray) -> dict:
    out = {}
    for k in ["angles", "projections", "time", "phase"]:
        out[k] = split[k][idx]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Create strict held-out view split from train views")
    parser.add_argument("--input", type=str, required=True, help="Input pickle path")
    parser.add_argument("--output", type=str, required=True, help="Output pickle path")
    parser.add_argument("--holdout_ratio", type=float, default=0.2, help="Fraction of original train views held out")
    parser.add_argument("--strategy", type=str, default="uniform", choices=["uniform", "random"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--replace_val",
        action="store_true",
        help="If set, replace existing val split with held-out train views. If not set, append held-out views to existing val.",
    )
    args = parser.parse_args()

    with open(args.input, "rb") as f:
        data = pickle.load(f)

    data_new = deepcopy(data)
    train = data_new["train"]
    old_val = data_new["val"]

    n_train = len(train["angles"])
    keep_idx, hold_idx = split_indices(n_train, args.holdout_ratio, args.strategy, args.seed)

    train_new = select_subset(train, keep_idx)
    heldout = select_subset(train, hold_idx)

    if args.replace_val:
        val_new = heldout
    else:
        val_new = {}
        for k in ["angles", "projections", "time", "phase"]:
            val_new[k] = np.concatenate([old_val[k], heldout[k]], axis=0)

    data_new["train"] = train_new
    data_new["val"] = val_new
    data_new["numTrain"] = len(train_new["angles"])
    data_new["numVal"] = len(val_new["angles"])

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(data_new, f)

    print("[Heldout Split]")
    print(f"  input: {args.input}")
    print(f"  output: {args.output}")
    print(f"  strategy: {args.strategy}, seed={args.seed}")
    print(f"  holdout_ratio: {args.holdout_ratio}")
    print(f"  train: {n_train} -> {len(train_new['angles'])}")
    print(f"  val: {len(old_val['angles'])} -> {len(val_new['angles'])}")


if __name__ == "__main__":
    main()
