"""Build the query subsets read by the stage 1, stage A, parent ranker and stage B runs.

Writes four tables:
    qH0.parquet     draw 0 of queries_H
    qR_c1.parquet   draw 0 of queries_R, shuffled with seed 0, first half
    qR_c2.parquet   second half of the same shuffle
    qC1s.parquet    1,500 R_nl rows of draw 1 (seed 1), 800 R_e180 rows of any draw
                    (seed 2), and the H_np and H_e180 rows of qH0

Inputs: work/queries_R.parquet and work/queries_H.parquet, written by make_queries.py.

Run it the way the originals ran, under .venv with -I:
    .venv/bin/python -I repro/prep_query_subsets.py [--root DIR] [--out DIR]

The root is --root, else $CASMI_ROOT, else the current directory. Output goes to
<root>/work unless --out says otherwise. If any output already exists the run stops
before writing anything, so nothing is ever overwritten. To rebuild next to existing
tables, pass an empty --out directory.

command_1679 and command_4008 are the two inline commands run by hand on 2026-10-23 at
02:23:57Z and 06:31:47Z (lines 1679 and 4008 of the session transcript). Only their
paths changed. command_4008 reads the qH0 that command_1679 wrote, as the original did.
Line 4008 also patched src/run_features.py and src/patch_libflags.py to accept the C1s
condition. That edit is already in the source trees and is not repeated here.

Under .venv (Python 3.12.3, pandas 3.1.0, numpy 2.5.4, pyarrow 26.0.0) the four files
are byte-identical to the originals. Under pandas 2.3.3, numpy 2.1.3, pyarrow 23.0.1
every row and data page is the same and only the parquet footer differs, 39 bytes
longer (writer versions and string type). Proof: repro/_proof/query_subsets/proof.log
"""
import argparse
import os
import sys

import pandas as pd, numpy as np

OUTPUTS = ('qH0.parquet', 'qR_c1.parquet', 'qR_c2.parquet', 'qC1s.parquet')


def command_1679(work, out):
    qr=pd.read_parquet(f'{work}/queries_R.parquet'); qh=pd.read_parquet(f'{work}/queries_H.parquet')
    qr0=qr[qr.draw==0].sample(frac=1, random_state=0)
    half=len(qr0)//2
    qr0.iloc[:half].to_parquet(f'{out}/qR_c1.parquet'); qr0.iloc[half:].to_parquet(f'{out}/qR_c2.parquet')
    qh0=qh[qh.draw==0]; qh0.to_parquet(f'{out}/qH0.parquet')
    print(len(qr0), half, qh0.split.value_counts().to_dict())


def command_4008(work, out):
    qr=pd.read_parquet(f'{work}/queries_R.parquet'); qh=pd.read_parquet(f'{out}/qH0.parquet')
    # C1s subset: queries from R (draw 1 for R_nl to diversify) + H_np and H_e180 (same-instrument replicate cases)
    a=qr[(qr.split=='R_nl')&(qr.draw==1)].sample(1500, random_state=1)
    b=qr[(qr.split=='R_e180')].sample(800, random_state=2)
    c=qh[qh.split.isin(['H_np','H_e180'])]
    q=pd.concat([a,b,c]); q.to_parquet(f'{out}/qC1s.parquet'); print(len(q), q.split.value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.environ.get('CASMI_ROOT') or os.getcwd(),
                    help='project root that holds work/ (default: $CASMI_ROOT, else the current directory)')
    ap.add_argument('--out', help='output directory (default: <root>/work)')
    args = ap.parse_args()

    work = os.path.join(os.path.abspath(args.root), 'work')
    out = os.path.abspath(args.out) if args.out else work
    taken = [n for n in OUTPUTS if os.path.lexists(os.path.join(out, n))]
    if taken:
        sys.exit(f'refusing to overwrite {", ".join(taken)} in {out}: pass an empty --out directory')
    os.makedirs(out, exist_ok=True)

    command_1679(work, out)
    command_4008(work, out)


if __name__ == '__main__':
    main()
