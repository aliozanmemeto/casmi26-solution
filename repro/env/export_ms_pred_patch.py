#!/usr/bin/env python3
"""Export the local ms-pred changes as a patch against the pinned upstream commit.

Usage: python export_ms_pred_patch.py [ROOT] [--out FILE] [--blobs FILE]
    ROOT    first argument, else env CASMI_ROOT, else the current working directory
    --out   default ROOT/repro/ms-pred-casmi.patch
    --blobs default ROOT/repro/env/ms_pred_patch_blobs.tsv

Only git diff and git rev-parse run in ext/ms-pred, with GIT_OPTIONAL_LOCKS=0, so the
index is not refreshed and the checkout is left exactly as found.

The patch is the plain output of `git -C ext/ms-pred diff`. The script stops unless
HEAD is the pinned commit, nothing is staged, and that output equals `git diff <commit>`.
The blobs file adds the full git blob ids, which the abbreviated index lines of a plain
diff cannot give. verify_ms_pred_patch.py checks the bytes against them.
"""
import argparse
import os
import re
import subprocess
import sys

PINNED = '708148c2a8eb0c32120644436fefd2fe90cd2214'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('root', nargs='?', default=os.environ.get('CASMI_ROOT', os.getcwd()))
    ap.add_argument('--out', default=None)
    ap.add_argument('--blobs', default=None)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    repo = os.path.join(root, 'ext', 'ms-pred')
    out = a.out or os.path.join(root, 'repro', 'ms-pred-casmi.patch')
    blobs = a.blobs or os.path.join(root, 'repro', 'env', 'ms_pred_patch_blobs.tsv')
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')

    def git(*args):
        return subprocess.run(['git', '-C', repo, *args], env=env, check=True,
                              capture_output=True).stdout

    head = git('rev-parse', 'HEAD').decode().strip()
    resolved = git('rev-parse', '--verify', PINNED[:8] + '^{commit}').decode().strip()
    if head != PINNED or resolved != PINNED:
        sys.exit(f'commit mismatch: HEAD {head}, {PINNED[:8]} resolves to {resolved}')

    flags = ('--no-ext-diff', '--no-color')
    plain = git('diff', *flags)
    against = git('diff', *flags, PINNED[:8])
    staged = git('diff', '--cached', *flags, PINNED[:8])
    full = git('diff', *flags, '--full-index', PINNED[:8]).decode('utf8')
    if staged:
        sys.exit('staged changes present: plain git diff would not be the whole change')
    if plain != against:
        sys.exit('git diff and git diff <commit> differ')
    if not plain:
        sys.exit('empty diff')
    with open(out, 'wb') as f:
        f.write(plain)

    rows = re.findall(r'^diff --git a/(\S+) b/\S+\nindex ([0-9a-f]{40})\.\.([0-9a-f]{40}) (\d+)$',
                      full, re.M)
    if len(rows) != full.count('diff --git '):
        sys.exit('could not parse every file header of the full-index diff')
    with open(blobs, 'w', encoding='utf8') as f:
        f.write('path\tblob_at_commit\tblob_patched\tmode\n')
        for path, old, new, mode in rows:
            f.write(f'{path}\t{old}\t{new}\t{mode}\n')
    print(f'HEAD {head}: {len(rows)} files, {len(plain)} bytes -> {out}')


if __name__ == '__main__':
    main()
