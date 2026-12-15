#!/usr/bin/env python3
"""List the sha256 of every installed package file in a virtual environment.

Usage: python tree_manifest.py VENV OUT.tsv

A freeze records versions only. It cannot show a file edited in place inside
site-packages, nor a wheel that differs under the same version number. This manifest
hashes the bytes on disk for every file named in every RECORD, and states whether they
match the hash in RECORD. Two environments are the same when their manifests are
byte-identical.

Left out because they legitimately vary by install location or installer: console
scripts under bin/ (the shebang holds the venv path), the dist-info files written at
install time, and __pycache__.
"""
import base64
import csv
import glob
import hashlib
import os
import sys

SKIP_NAMES = {'INSTALLER', 'REQUESTED', 'RECORD', 'direct_url.json', 'uv_build.json', 'uv_cache.json'}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h


def main():
    venv, out = sys.argv[1], sys.argv[2]
    sp = glob.glob(os.path.join(venv, 'lib', 'python3.*', 'site-packages'))[0]
    rows, bad = [], 0
    for record in sorted(glob.glob(os.path.join(sp, '*.dist-info', 'RECORD'))):
        dist = os.path.basename(os.path.dirname(record))[:-len('.dist-info')]
        with open(record, newline='', encoding='utf8') as f:
            for line in csv.reader(f):
                if not line:
                    continue
                rel = line[0]
                recorded = line[1] if len(line) > 1 else ''
                if rel.startswith('../') or '__pycache__' in rel:
                    continue
                if os.path.basename(rel) in SKIP_NAMES and '.dist-info/' in rel:
                    continue
                full = os.path.join(sp, rel)
                if not os.path.isfile(full):
                    rows.append((dist, rel, '-', 'missing'))
                    bad += 1
                    continue
                h = digest(full)
                if not recorded:
                    state = 'no_hash_in_record'
                else:
                    algo, _, want = recorded.partition('=')
                    if algo != 'sha256':
                        state = 'other_algo'
                    else:
                        got = base64.urlsafe_b64encode(h.digest()).rstrip(b'=').decode()
                        state = 'ok' if got == want else 'differs_from_record'
                        bad += state != 'ok'
                rows.append((dist, rel, h.hexdigest(), state))
    rows.sort()
    with open(out, 'w', encoding='utf8') as f:
        f.write('dist\tpath\tsha256\tstate\n')
        for row in rows:
            f.write('\t'.join(row) + '\n')
    print(f'{venv}: {len(rows)} files, {bad} differ from RECORD or are missing')


if __name__ == '__main__':
    main()
