"""Write work/hn2_cids.txt: the PubChem CIDs of the encoder's hard-negative pool, one per line, in work/hn2_smiles.parquet row order
with duplicates dropped. First of three steps behind work/hn2_ik14_hash.npy:
  1. this script                  hn2_smiles.parquet -> hn2_cids.txt
  2. repro/prep_hn2_cid_ik14.sh   hn2_cids.txt + PubChem CID-InChI-Key.gz -> hn2_cid_ik14.tsv
  3. repro/prep_hn_ik14.py        hn2_cid_ik14.tsv -> hn2_ik14_hash.npy

Origin: inline `python -I -c` at session transcript line 15981 (2026-10-24 17:34:22 CEST), run under .venv. The computation is
unchanged; only the paths, the command line and the overwrite guard are new.

Usage, from the project root (or pass --root, or set CASMI_ROOT):
  .venv/bin/python -I repro/prep_hn2_cids.py --out repro/_proof/coc_hash/hn2_cids.txt

Input:  work/hn2_smiles.parquet (prep_hardneg2.py)
Output: --out, default work/hn2_cids.txt. An existing output is never replaced without --force.
Expected: 7119099 lines, md5 dda100e6993523257fe2ab06a447773d."""
import argparse, hashlib, os, sys
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=os.environ.get('CASMI_ROOT') or os.getcwd(),
                   help='project root (default: env CASMI_ROOT, else the current directory)')
    p.add_argument('--out', default='work/hn2_cids.txt', help='output file; a relative path is taken from the root')
    p.add_argument('--force', action='store_true', help='replace an existing output')
    a = p.parse_args()
    root = os.path.abspath(a.root)
    out = os.path.join(root, a.out)
    if os.path.exists(out) and not a.force:
        sys.exit(f'refusing to overwrite {out} (pass --out elsewhere, or --force)')

    h = pd.read_parquet(os.path.join(root, 'work/hn2_smiles.parquet'), columns=['cid'])
    tmp = out + '.tmp'
    h.cid.drop_duplicates().to_csv(tmp, index=False, header=False)
    os.replace(tmp, out)
    print(len(h), h.cid.nunique())
    print('saved', out, 'md5', hashlib.md5(open(out, 'rb').read()).hexdigest())


if __name__ == '__main__':
    main()
