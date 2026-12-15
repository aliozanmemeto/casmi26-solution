"""Slim a GLACIER Lightning checkpoint for inference and for the GLACIER scoring steps.

Keeps the model weights and the hyper-parameters and drops the optimizer state, so the 181 MB best.ckpt becomes a 60 MB file.

Usage, from the project root (or pass --root, or set CASMI_ROOT):
    .venv_msp/bin/python -I repro/glacier_slim.py work/glacier_ft3/version_0/best.ckpt work/glacier_ft3_slim.ckpt

Origin: inline `python -I -c` in work/orch_ft3_eval.sh:8-12 (2026-10-24), run under .venv_msp. The key list and the save call are
unchanged. New: the arguments, the root variable, the overwrite guard, CPU only, and weights_only=True. The original loaded with
weights_only=False; every object in these checkpoints loads with the safe reader, so that reader is used. A file produced by another
Lightning version may need --unsafe, which is the original call.

torch.save writes the file stem into the archive, so byte equality with the deployed file needs the output to carry its stem.
Expected for work/glacier_ft3/version_0/best.ckpt: md5 3b636326d984e9a9cdfd3f6ca1e04968 when the output is named glacier_ft3_slim.ckpt.
Proof: repro/_proof/driver/glacier_slim.log
"""
import argparse, hashlib, os, sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('TORCH_DISABLE_NATIVE_JIT', '1')
import torch

KEYS = ['state_dict', 'hyper_parameters', 'pytorch-lightning_version', 'epoch', 'global_step', 'hparams_name']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('ckpt', help='Lightning checkpoint; a relative path is taken from the root')
    p.add_argument('out', help='slim checkpoint; a relative path is taken from the root; refused if it exists')
    p.add_argument('--root', default=os.environ.get('CASMI_ROOT') or os.getcwd(), help='project root (default: env CASMI_ROOT, else the current directory)')
    p.add_argument('--unsafe', action='store_true', help='load with weights_only=False, as the original did')
    a = p.parse_args()
    src, out = os.path.join(a.root, a.ckpt), os.path.join(a.root, a.out)
    if os.path.exists(out):
        sys.exit(f'refusing to overwrite {out}')
    torch.set_num_threads(4)
    ck = torch.load(src, map_location='cpu', weights_only=not a.unsafe)
    slim = {k: ck[k] for k in KEYS if k in ck}
    torch.save(slim, out)
    print('slim saved, epoch', ck.get('epoch'), 'keys', list(slim), 'md5', hashlib.md5(open(out, 'rb').read()).hexdigest())


if __name__ == '__main__':
    main()
