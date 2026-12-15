#!/usr/bin/env python
"""Make dreams_embedding_slim.pt from the released DreaMS embedding_model.ckpt and check it.

Source: embedding_model.ckpt, Zenodo record 10997887 (CC BY 4.0), a PyTorch Lightning checkpoint. The slim file keeps the
weights our inference port needs (src_v13t/dreams_lite.py) and drops the training-only heads and the optimizer state.

Run with the .venv_msp environment:
    .venv_msp/bin/python -I repro/slim_dreams.py [--root DIR] [--src FILE] [--out_dir DIR] [--ref FILE]
The root is --root, else env CASMI_ROOT, else the current directory. The script never overwrites a file.

This is the inline step of 2026-10-23 (session transcript line 7426), with its check. Three things changed:
- Reading. The original read through src/dreams_ckpt.py, which is torch.load(weights_only=False). Here every read uses
  weights_only=True, no ext/DreaMS code runs, and the source pickle is audited statically first.
- Device. The original check ran on cuda. Here it runs on CPU, with the GPU hidden.
- Code path. dreams_lite.py comes from src_v13t, the release tree. Its bytes equal the src copy that ran.

torch.save writes the file stem into the archive, so byte equality with the deployed file needs the output to be named
dreams_embedding_slim.pt. That is why the script takes an output directory and not an output file.
"""
import argparse, hashlib, os, pickletools, resource, sys, types, zipfile
from pathlib import Path

os.environ.setdefault('TORCH_DISABLE_NATIVE_JIT', '1')  # as in the original command
os.environ['CUDA_VISIBLE_DEVICES'] = ''                 # CPU only
import numpy as np, torch

SRC_SHA256 = '630ba2e5fd0d2ac288fe32772ed73f9bc7d0f4c45759490cc856a96087dd12f4'   # the released file audited below
SLIM_SHA256 = 'cef6fdcabdf45797d391b298a3cd1ce8d8e0d00c419ba6139e02da89392b688e'  # the deployed file
SOURCE_NOTE = 'DreaMS embedding_model.ckpt, Zenodo 10997887 (CC BY 4.0); heads not used for embeddings removed'
KEEP_PREFIXES = ('backbone.ff_fourier.', 'backbone.ff_peak.', 'backbone.transformer_encoder.', 'head.')
THREADS = 4

# Every global the source pickle names. The two in INERT_NAMES sit only in hyper_parameters, never in state_dict:
# backbone_cls is a class reference that is never called, and backbone and backbone_pth are paths built from plain strings.
TENSOR_NAMES = {'collections.OrderedDict', 'torch.FloatStorage', 'torch._utils._rebuild_tensor_v2'}
INERT_NAMES = {'msml.models.dreams.dreams.DreaMS', 'pathlib.PosixPath'}
# Opcodes that could reach a callable other than through a GLOBAL listed above.
CODE_OPCODES = {'STACK_GLOBAL', 'INST', 'OBJ', 'NEWOBJ', 'NEWOBJ_EX', 'EXT1', 'EXT2', 'EXT4'}


class _Inert:
    """Stands in for INERT_NAMES, so that msml is never imported. It only stores its arguments."""

    def __init__(self, *args):
        self.args = args


def audit_pickle(path):
    """Refuse a checkpoint whose pickle can reach anything else. pickletools only decodes opcodes and runs nothing."""
    with zipfile.ZipFile(path) as z:
        pkl = [n for n in z.namelist() if n.endswith('/data.pkl')]
        if len(pkl) != 1:
            sys.exit(f'refusing {path}: expected one data.pkl, found {len(pkl)}')
        ops = list(pickletools.genops(z.read(pkl[0])))
    names = {arg.replace(' ', '.', 1) for op, arg, _ in ops if op.name == 'GLOBAL'}
    extra = names - TENSOR_NAMES - INERT_NAMES
    code = {op.name for op, _, _ in ops} & CODE_OPCODES
    if extra or code:
        sys.exit(f'refusing {path}: globals {sorted(extra)}, opcodes {sorted(code)}')
    return sorted(names)


def safe_load(path):
    """torch.load(weights_only=True). Used alone it rejects the source over INERT_NAMES, so those two names, and only
    those, map to _Inert. The restricted unpickler stays in charge of every opcode."""
    with torch.serialization.safe_globals([(_Inert, n) for n in sorted(INERT_NAMES)]):
        return torch.load(path, map_location='cpu', weights_only=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def same_tensors(path_a, path_b):
    """Tensor equality of two slim files, read with plain weights_only=True and no allowlist."""
    a, b = (torch.load(p, map_location='cpu', weights_only=True) for p in (path_a, path_b))
    sa, sb = a['state_dict'], b['state_dict']
    if list(a) != list(b) or a['source'] != b['source'] or list(sa) != list(sb):
        print('tensor equality: FAILED on top-level keys, source note, or state_dict keys and order')
        return False
    bad = [k for k in sa if sa[k].dtype != sb[k].dtype or not torch.equal(sa[k], sb[k])]
    n_values = sum(v.numel() for v in sa.values())
    print(f'tensor equality: {len(sa) - len(bad)} of {len(sa)} tensors equal, {n_values} values, keys and order equal')
    for k in bad:
        print('  differs:', k)
    return not bad


def main():
    ap = argparse.ArgumentParser(description='Make and check dreams_embedding_slim.pt.')
    ap.add_argument('--root', default=os.environ.get('CASMI_ROOT') or os.getcwd(), help='project root')
    ap.add_argument('--src', help='released checkpoint, default ROOT/ext/weights/dreams/embedding_model.ckpt')
    ap.add_argument('--out_dir', help='output directory, default ROOT/repro/_proof/dreams_slim')
    ap.add_argument('--ref', help='deployed file to compare with, default ROOT/work/dreams_embedding_slim.pt')
    args = ap.parse_args()
    root = Path(args.root).resolve()
    src = Path(args.src or root / 'ext/weights/dreams/embedding_model.ckpt')
    out = Path(args.out_dir or root / 'repro/_proof/dreams_slim') / 'dreams_embedding_slim.pt'
    ref = Path(args.ref or root / 'work/dreams_embedding_slim.pt')
    if out.exists():
        sys.exit(f'refusing to overwrite {out}')

    torch.set_num_threads(THREADS)
    sys.dont_write_bytecode = True                      # importing dreams_lite must not write into the src tree
    sys.path.insert(0, str(root / 'src_v13t'))          # after numpy and torch, so that nothing there can shadow them
    shim = types.ModuleType('dreams_ckpt')              # load_dreams imports load_ckpt from here at call time
    shim.load_ckpt = safe_load                          # so the deployed load_dreams runs with the safe reader
    sys.modules['dreams_ckpt'] = shim
    from dreams_lite import load_dreams, preprocess
    print('torch', torch.__version__, '| dreams_lite sha256', sha256(root / 'src_v13t/dreams_lite.py'))

    got = sha256(src)
    print('source sha256', got)
    if got != SRC_SHA256:
        sys.exit(f'refusing {src}: sha256 differs from the audited release {SRC_SHA256}')
    print('source pickle globals', audit_pickle(src))

    sd = safe_load(src)['state_dict']
    keep = {k: v for k, v in sd.items() if k == 'backbone.fourier_enc.b' or k.startswith(KEEP_PREFIXES)}
    print(f'kept {len(keep)} of {len(sd)} state_dict entries')
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': keep, 'source': SOURCE_NOTE}, out)
    print(os.path.getsize(out) / 1e6, 'MB')

    # The output-equality check of the original: the same random spectra through both checkpoints.
    a, b = load_dreams(src, 'cpu'), load_dreams(out, 'cpu')
    rng = np.random.default_rng(1); X = []
    for n in (8, 60, 140):
        mz = np.sort(rng.uniform(40, 700, n)); X.append(preprocess(mz, rng.uniform(0.01, 1, n), 712.4))
    x = torch.tensor(np.stack(X))
    with torch.no_grad():
        diff = (a(x) - b(x)).abs().max().item()
    print('max diff', diff)
    ok = diff == 0.0

    got = sha256(out)
    same_bytes = got == SLIM_SHA256
    print('output sha256', got)
    print('byte-identical to the deployed sha256:', same_bytes)
    if ref.exists() and not ref.samefile(out):
        print('reference sha256', sha256(ref), ref)
        ok = same_tensors(out, ref) and ok
    else:
        print('no separate reference file, so no tensor comparison: the result rests on the sha256 alone')
        ok = same_bytes and ok
    print('peak RSS MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
    print('RESULT', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
