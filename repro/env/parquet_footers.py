#!/usr/bin/env python3
"""Record which library wrote each key table, by reading parquet footers only.

Usage: python parquet_footers.py [ROOT] [--out FILE]
    ROOT  first argument, else env CASMI_ROOT, else the current working directory
    --out default ROOT/repro/env/parquet_footers.tsv

Run under .venv (needs pyarrow). Row groups are never decoded.

Why it helps: many data steps have no driver script. The writer stamp in the footer
separates the environments: pandas 3.1.0 with pyarrow 26.0.0, or Polars 2.0.0, exist
only in .venv. pandas 2.3.3 with pyarrow 23.0.1 means .venv_kg or .venv_msp, and a
footer cannot tell those two apart.
"""
import argparse
import json
import os

import pyarrow.parquet as pq

TABLES = '''
work/train_meta2.parquet work/train_ds.parquet work/train_struct_rep.parquet work/splits.parquet
work/queries_H.parquet work/queries_R.parquet work/qH0.parquet work/qR_c1.parquet work/qR_c2.parquet
work/qC1s.parquet work/pubchem_filtered.parquet work/hn2_smiles.parquet work/in_msg.parquet
work/win_v10_H_C1.parquet work/feat8_v10_H_C2_orig.parquet work/feat8_v10_H_C2.parquet
work/oofA_v10.parquet work/sb_v13.parquet work/glsb_v13_new.parquet
work/cvB2_v13_noc3l_scores.parquet
'''.split()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('root', nargs='?', default=os.environ.get('CASMI_ROOT', os.getcwd()))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    out = a.out or os.path.join(root, 'repro', 'env', 'parquet_footers.tsv')
    with open(out, 'w', encoding='utf8') as f:
        f.write('table\tcreated_by\tpandas_version\trows\n')
        for t in TABLES:
            md = pq.read_metadata(os.path.join(root, t))
            pandas = ''
            kv = md.metadata or {}
            if b'pandas' in kv:
                pandas = json.loads(kv[b'pandas']).get('pandas_version', '')
            f.write(f'{t}\t{md.created_by}\t{pandas}\t{md.num_rows}\n')


if __name__ == '__main__':
    main()
