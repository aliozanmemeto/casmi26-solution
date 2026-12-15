"""Print the versions of one Python environment as JSON.

Run with the interpreter of the environment being measured, for example
    CUDA_VISIBLE_DEVICES= .venv_msp/bin/python -I repro/env/version_probe.py
torch and lightgbm are imported, so these values come from the libraries rather
than from package metadata. CUDA_VISIBLE_DEVICES must be empty: no GPU is touched.
"""
import importlib.metadata as md
import json
import platform
import sys

KEY = [
    'numpy', 'pandas', 'pyarrow', 'polars', 'scipy', 'scikit-learn', 'numba', 'llvmlite',
    'threadpoolctl', 'rdkit', 'pytorch-lightning', 'torch-scatter', 'pygmtools', 'xgboost',
    'catboost', 'kaggle',
]


def main():
    out = {
        'python': platform.python_version(),
        'implementation': platform.python_implementation(),
        'compiler': platform.python_compiler(),
    }
    import torch
    out['torch'] = torch.__version__
    out['torch_cuda_compiled'] = torch.version.cuda
    out['torch_git'] = torch.version.git_version
    out['torch_debug_build'] = bool(torch.version.debug)
    import lightgbm
    out['lightgbm'] = lightgbm.__version__
    pkgs = {}
    for name in KEY:
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            pkgs[name] = None
    out['packages'] = pkgs
    json.dump(out, sys.stdout, sort_keys=True)


if __name__ == '__main__':
    main()
