import argparse
import pickle
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--keep_phases", type=str, default="0,2,4,6,8")
    args = parser.parse_args()

    keep = set(int(p) for p in args.keep_phases.split(","))

    with open(args.input, "rb") as f:
        data = pickle.load(f)

    train = data["train"]
    phase = np.asarray(train["phase"])
    mask = np.array([p in keep for p in phase])

    new_train = {}
    for k, v in train.items():
        v = np.asarray(v)
        if v.shape[0] == len(phase):
            new_train[k] = v[mask]
        else:
            new_train[k] = v
    data["train"] = new_train
    data["numTrain"] = int(mask.sum())

    kept_phases = np.asarray(new_train["phase"])
    print(f"Kept {int(mask.sum())} / {len(phase)} train projections")
    print("Phase distribution:", np.bincount(kept_phases, minlength=10))

    with open(args.output, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
