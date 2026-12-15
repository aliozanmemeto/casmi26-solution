"""Write work/coc_ik14_hash.npy: sorted unique int64 hashes of the InChIKey first block of every COCONUT structure in structdb2
(rows with in_coc > 0). The file is the third --hn_exclude list of the deployed encoder (work/run_enc_v6c.sh), so that no COCONUT
structure is ever trained as a hard negative.

Origin: inline `python -I -c` at session transcript line 31821 (2026-10-25 20:16:28 CET), run under .venv_kg from the project root.
Its output is at line 31822. The computation is unchanged; only the paths, the command line and the overwrite guard are new.
h64 agrees with prep_hn_ik14.h64 on every non-empty string. The hash is the one the encoder's --hn_exclude compares against.

Usage, from the project root (or pass --root, or set CASMI_ROOT):
  .venv_kg/bin/python -I repro/prep_coc_hash.py --out repro/_proof/coc_hash/coc_ik14_hash.npy [--diag]

Input:  work/structdb2 (build_structdb2.py; published as the casmi26-structdb dataset)
Output: --out, default work/coc_ik14_hash.npy. An existing output is never replaced without --force.
Expected: 464156 values, md5 43d28423f44c46e9627025cd1b6fe742.
--diag also prints the two lines of transcript line 31822, which need work/hn2_smiles.parquet, work/hn2_ik14_hash.npy and
work/rep_ik14_hash.npy, work/rep_mik14_hash.npy. The output file does not depend on them."""
import argparse, hashlib, os, sys
import numpy as np


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'little', signed=True) if s else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=os.environ.get('CASMI_ROOT') or os.getcwd(),
                   help='project root (default: env CASMI_ROOT, else the current directory)')
    p.add_argument('--src', default='src_v10', help='code tree holding structdb.py, under the root (src_v10 ran the original)')
    p.add_argument('--out', default='work/coc_ik14_hash.npy', help='output file; a relative path is taken from the root')
    p.add_argument('--diag', action='store_true', help='also print the counts of transcript line 31822')
    p.add_argument('--force', action='store_true', help='replace an existing output')
    a = p.parse_args()
    root = os.path.abspath(a.root)
    out = os.path.join(root, a.out)
    if os.path.exists(out) and not a.force:
        sys.exit(f'refusing to overwrite {out} (pass --out elsewhere, or --force)')
    sys.dont_write_bytecode = True   # the import must not leave a .pyc in the code tree
    sys.path.insert(0, os.path.join(root, a.src))
    from structdb import StructDB

    W = os.path.join(root, 'work')
    DB = StructDB(f'{W}/structdb2')
    coc = np.flatnonzero(np.asarray(DB.f['in_coc']) > 0)
    print('COCONUT structures in structdb2:', len(coc))
    ik = np.asarray(DB.ik14[coc])
    coch = np.array([h64(x.decode() if isinstance(x, bytes) else str(x)) for x in ik], dtype=np.int64)
    tmp = out + '.tmp.npy'
    np.save(tmp, np.unique(coch))
    os.replace(tmp, out)
    print('saved', out, 'md5', hashlib.md5(open(out, 'rb').read()).hexdigest())

    if a.diag:
        import pandas as pd
        hn = pd.read_parquet(f'{W}/hn2_smiles.parquet', columns=['formula', 'is_eval'])
        hh = np.load(f'{W}/hn2_ik14_hash.npy')
        tr = ~hn.is_eval.values
        rep = np.union1d(np.load(f'{W}/rep_ik14_hash.npy'), np.load(f'{W}/rep_mik14_hash.npy'))
        inrep = np.isin(hh, rep); incoc = np.isin(hh, coch)
        print(f'hn2 rows {len(hh)} | training half {tr.sum()} | training rows that are library structures {int((inrep & tr).sum())} ({(inrep & tr).sum()/tr.sum():.3f}) | COCONUT {int((incoc & tr).sum())} ({(incoc & tr).sum()/tr.sum():.3f}) | either {int(((inrep | incoc) & tr).sum())}')


if __name__ == '__main__':
    main()
