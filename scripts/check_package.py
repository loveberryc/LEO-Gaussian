#!/usr/bin/env python3
from pathlib import Path
import ast
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DIRS = {"log", "logs", "output", "outputs", "checkpoints", ".ipynb_checkpoints", "wandb", "__pycache__", "build"}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".so", ".o", ".a", ".pt", ".pth", ".ckpt", ".npy", ".npz", ".pickle", ".pkl", ".nii", ".gz", ".zip", ".rar", ".7z"}
ALLOW_EMPTY = {ROOT / "data" / ".gitkeep", ROOT / "output" / ".gitkeep"}
TEXT_SUFFIXES = {".py", ".yml", ".yaml", ".txt", ".md", ".sh", ".cpp", ".cu", ".h", ".hpp", ".inl", ".cmake", ""}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".svg"}
PROJECT_IDENTITY_PATTERNS = {
    "private/absolute path": re.compile(r"/root/|/home/|/Users/|autodl", re.IGNORECASE),
    "author account": re.compile(r"yuyouxixi|vortex778", re.IGNORECASE),
}
THIRD_PARTY_ROOT = ROOT / "x2_gaussian" / "submodules"
errors = []

for path in ROOT.rglob("*"):
    if path.is_symlink():
        errors.append(f"symlink is not allowed in the release package: {path.relative_to(ROOT)}")
        continue
    if not path.is_file():
        continue
    rel = path.relative_to(ROOT)
    if any(part in FORBIDDEN_DIRS for part in rel.parts) and path not in ALLOW_EMPTY:
        errors.append(f"forbidden generated directory: {rel}")
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        errors.append(f"forbidden binary/data artifact: {rel}")
    if path.stat().st_size > 5 * 1024 * 1024:
        errors.append(f"file exceeds 5 MiB: {rel}")
    is_docs_image = rel.parts[:2] == ("docs", "figures") and path.suffix.lower() in IMAGE_SUFFIXES
    if path.suffix.lower() not in TEXT_SUFFIXES and not is_docs_image:
        errors.append(f"unexpected file type: {rel}")
    if path.suffix == ".py":
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        except Exception as exc:
            errors.append(f"Python syntax error in {rel}: {exc}")
    try:
        path.relative_to(THIRD_PARTY_ROOT)
        is_third_party = True
    except ValueError:
        is_third_party = False
    if not is_third_party and path != Path(__file__).resolve():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in PROJECT_IDENTITY_PATTERNS.items():
            if pattern.search(text):
                errors.append(f"{label} found in project-owned file: {rel}")

required = [
    "README.md", "environment.yml", "requirements.txt", "LICENSE", "train.py",
    "eval_4d_x2_gaussian.py", "eval_saved_model.py", "eval_from_saved_vols.py",
    "initialize_pcd.py", "scripts/run_main_experiments.sh",
    "x2_gaussian/gaussian/anchor_module.py", "x2_gaussian/gaussian/deformation.py",
    "x2_gaussian/submodules/simple-knn/LICENSE.md",
    "x2_gaussian/submodules/simple-knn/setup.py",
    "x2_gaussian/submodules/xray-gaussian-rasterization-voxelization/LICENSE.md",
    "x2_gaussian/submodules/xray-gaussian-rasterization-voxelization/setup.py",
    "x2_gaussian/submodules/xray-gaussian-rasterization-voxelization/third_party/glm/copying.txt",
]
for rel in required:
    if not (ROOT / rel).is_file():
        errors.append(f"missing required file: {rel}")

for case_id in range(1, 6):
    path = ROOT / f"configs/leo_case{case_id}.yml"
    if not path.is_file():
        errors.append(f"missing case configuration: configs/leo_case{case_id}.yml")
        continue
    config = path.read_text(encoding="utf-8")
    expected = f"dir_4d_case{case_id}_sparse50.pickle"
    if expected not in config or "use_anchor_deformation: true" not in config or "use_boosted: true" not in config:
        errors.append(f"invalid final LEO configuration: {path.relative_to(ROOT)}")

if errors:
    print("Package validation failed:", file=sys.stderr)
    print("\n".join(f"- {item}" for item in errors), file=sys.stderr)
    raise SystemExit(1)

files = [p for p in ROOT.rglob("*") if p.is_file()]
size = sum(p.stat().st_size for p in files)
print(f"Package validation passed: {len(files)} files, {size / 1024 / 1024:.2f} MiB")
