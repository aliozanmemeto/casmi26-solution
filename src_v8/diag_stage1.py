"""Where does the truth rank among ALL window candidates under different stage-1 scores? (C2 condition)"""
import sys, os, json
sys.path.insert(0, 'src')
os.environ.setdefault('TORCH_DISABLE_NATIVE_JIT', '1')
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import featurize as FZ
from featurize import R
from encoder_model import load_encoder
import run_features as RF  # reuses query_spectra / work1 (argparse needs args)
