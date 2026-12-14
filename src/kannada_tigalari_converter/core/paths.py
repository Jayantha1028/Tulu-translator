"""
Canonical Project Path Registry
===============================
Single source of truth for workspace root, datasets, models, downloads, and web directories.
Pure stdlib (os) so core imports incur zero latency or external dependency overhead.
"""

import os

CORE_DIR: str = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR: str = os.path.dirname(CORE_DIR)
SRC_DIR: str = os.path.dirname(PACKAGE_DIR)
ROOT_DIR: str = os.path.dirname(SRC_DIR)

DATASETS_DIR: str = os.path.join(ROOT_DIR, "datasets")
SUBSETS_DIR: str = os.path.join(DATASETS_DIR, "subsets")
MODELS_DIR: str = os.path.join(ROOT_DIR, "models")
DOWNLOADS_DIR: str = os.path.join(ROOT_DIR, "downloads")
WEB_DIR: str = os.path.join(SRC_DIR, "web")


def resolve_dataset_path(filename: str, prefer_subsets: bool = False) -> str:
    """
    Resolves a dataset filename across `datasets/` and `datasets/subsets/`.
    If the file already exists in one location, returns the existing path.
    Otherwise returns the default target location based on `prefer_subsets`.
    """
    if os.path.isabs(filename) or os.path.exists(filename):
        return os.path.abspath(filename) if os.path.exists(filename) else filename

    base_name = os.path.basename(filename)
    in_root = os.path.join(DATASETS_DIR, base_name)
    in_subsets = os.path.join(SUBSETS_DIR, base_name)

    if prefer_subsets:
        if os.path.exists(in_subsets):
            return in_subsets
        if os.path.exists(in_root):
            return in_root
        return in_subsets

    if os.path.exists(in_root):
        return in_root
    if os.path.exists(in_subsets):
        return in_subsets
    return in_root
