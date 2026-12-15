#!/usr/bin/env python3
"""Prove that the ms-pred patch turns the public commit into our exact source files.

Usage: python verify_ms_pred_patch.py [ROOT] --work DIR [--offline]
    ROOT    first argument, else env CASMI_ROOT, else the current working directory
    --work  scratch directory for this proof, created if missing
    --offline  skip the GitHub download (check 2 and the checks that build on it)

Checks, each one byte for byte:
  1  reverse-applying the patch to our files gives the blobs of the pinned commit
  2  files downloaded from raw.githubusercontent.com at that commit have those blob ids
  3  git apply on the downloaded files gives our files in ext/ms-pred
  4  the same result equals the copies shipped in kaggle/ds_models13_v13t/code/ms_pred

Blob ids are computed here in Python, so no git command touches ext/ms-pred. git apply
runs only inside --work, on plain files.
"""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request

COMMIT = '708148c2a8eb0c32120644436fefd2fe90cd2214'
RAW = f'https://raw.githubusercontent.com/coleygroup/ms-pred/{COMMIT}/'
SHIPPED = 'kaggle/ds_models13_v13t/code/ms_pred'


def blob_id(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def read(path):
    with open(path, 'rb') as f:
        return f.read()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def apply_patch(tree, patch, reverse=False):
    cmd = ['git', 'apply', '--whitespace=nowarn'] + (['-R'] if reverse else []) + [patch]
    r = subprocess.run(cmd, cwd=tree, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f'git apply failed in {tree}:\n{r.stderr}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('root', nargs='?', default=os.environ.get('CASMI_ROOT', os.getcwd()))
    ap.add_argument('--work', required=True)
    ap.add_argument('--offline', action='store_true')
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    work = os.path.abspath(a.work)
    patch = os.path.join(root, 'repro', 'ms-pred-casmi.patch')
    with open(os.path.join(root, 'repro', 'env', 'ms_pred_patch_blobs.tsv'), encoding='utf8') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))

    rev, up = os.path.join(work, 'reversed'), os.path.join(work, 'upstream_patched')
    for d in (rev, up):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)

    for r in rows:
        write(os.path.join(rev, r['path']), read(os.path.join(root, 'ext', 'ms-pred', r['path'])))
    apply_patch(rev, patch, reverse=True)

    if not a.offline:
        for r in rows:
            with urllib.request.urlopen(RAW + r['path'], timeout=60) as resp:
                write(os.path.join(up, r['path']), resp.read())

    result = []
    failed = 0
    for r in rows:
        path = r['path']
        ours = read(os.path.join(root, 'ext', 'ms-pred', path))
        c0 = blob_id(ours) == r['blob_patched']
        c1 = blob_id(read(os.path.join(rev, path))) == r['blob_at_commit']
        c2 = None
        if not a.offline:
            c2 = blob_id(read(os.path.join(up, path))) == r['blob_at_commit']
        row = {'path': path, 'ours_is_blob_patched': c0, 'reverse_is_commit_blob': c1,
               'github_is_commit_blob': c2}
        result.append(row)

    if not a.offline:
        apply_patch(up, patch)
    for row in result:
        path = row['path']
        shipped = os.path.join(root, SHIPPED, path.split('src/ms_pred/', 1)[1])
        row['applied_equals_ext'] = None
        row['applied_equals_shipped'] = None
        if not a.offline:
            applied = read(os.path.join(up, path))
            row['applied_equals_ext'] = applied == read(os.path.join(root, 'ext', 'ms-pred', path))
            if os.path.exists(shipped):
                row['applied_equals_shipped'] = applied == read(shipped)
            else:
                row['applied_equals_shipped'] = 'not shipped'
        failed += sum(v is False for k, v in row.items() if k != 'path')

    cols = list(result[0])
    with open(os.path.join(work, 'patch_checks.tsv'), 'w', encoding='utf8') as f:
        f.write('\t'.join(cols) + '\n')
        for row in result:
            f.write('\t'.join(str(row[c]) for c in cols) + '\n')
    print(f'{len(result)} files, {failed} failed checks')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
