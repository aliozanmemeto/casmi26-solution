#!/usr/bin/env python3
"""Re-check every row of step_env.tsv against the evidence it cites.

Usage: python check_step_env.py [ROOT] [--transcript FILE]
    ROOT  first argument, else env CASMI_ROOT, else the current working directory
    --transcript  gzipped session transcript, default ROOT/work/keep_out/transcript_1101.jsonl.gz

For each row: the cited line or transcript command must hold the stated interpreter,
the stated -I use and the row's token. A row naming a parquet table must agree with the
writer stamp in parquet_footers.tsv. The transcript stays private, so a stranger can run
only the on-disk half; rows citing it are then reported as skipped. Nothing from the
transcript is printed or written beyond line numbers.
"""
import argparse
import csv
import gzip
import json
import os
import re
import sys

INTERP = re.compile(r'(\.venv(?:_kg|_msp|_frigid)?)/bin/(?:python3?|kaggle)')
ARROW = {'.venv': ('26.0.0', '3.1.0')}
OTHER = ('23.0.1', '2.3.3')


def bash_commands(o):
    if isinstance(o, dict):
        if o.get('type') == 'tool_use' and o.get('name') == 'Bash':
            c = (o.get('input') or {}).get('command')
            if isinstance(c, str):
                yield c
        for v in o.values():
            yield from bash_commands(v)
    elif isinstance(o, list):
        for v in o:
            yield from bash_commands(v)


def load_transcript(path, want):
    found = {}
    with gzip.open(path, 'rt', encoding='utf8', errors='replace') as f:
        for n, line in enumerate(f, 1):
            if n in want:
                found[n] = '\n'.join(bash_commands(json.loads(line)))
    return found


def flag_ok(text, env, flag):
    if flag in ('n/a', '-m pip'):
        return True
    has = re.search(re.escape(env) + r'/bin/python3? +-I\b', text) is not None
    return has if flag == '-I' else not has


def footer_ok(footers, table, env):
    created, pandas = footers[table]
    if env == '.venv':
        return 'Polars (python) version 2.0.0' in created or \
            (created.endswith('26.0.0') and pandas == '3.1.0')
    return created.endswith('23.0.1') and pandas == '2.3.3'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('root', nargs='?', default=os.environ.get('CASMI_ROOT', os.getcwd()))
    ap.add_argument('--transcript', default=None)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'step_env.tsv'), encoding='utf8') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    with open(os.path.join(here, 'parquet_footers.tsv'), encoding='utf8') as f:
        footers = {r['table']: (r['created_by'], r['pandas_version'])
                   for r in csv.DictReader(f, delimiter='\t')}

    tpath = a.transcript or os.path.join(root, 'work', 'keep_out', 'transcript_1101.jsonl.gz')
    want = {int(r['evidence'].split(':L')[1]) for r in rows if r['evidence'].startswith('transcript:')}
    commands = load_transcript(tpath, want) if os.path.exists(tpath) else None

    good = bad = skipped = 0
    for r in rows:
        ev, env, token, flag = r['evidence'], r['env'], r['token'], r['python_flag']
        problems = []
        if ev.startswith('transcript:'):
            if commands is None:
                skipped += 1
                continue
            text = commands.get(int(ev.split(':L')[1]), '')
            if not text:
                problems.append('no bash command on that line')
            scope = text
            nearby = text
        else:
            path, line = ev.rsplit(':', 1)
            line = int(line)
            with open(os.path.join(root, path), errors='replace') as f:
                body = f.read()
            lines = body.splitlines()
            scope = lines[line - 1]
            m = re.search(r'^P=(\S+)$', body, re.M)
            if m:
                scope = scope.replace('$P ', m.group(1) + ' ')
            nearby = '\n'.join(lines[line - 1:line + 5])
        if env not in ('shell', 'kaggle') and env not in INTERP.findall(scope):
            problems.append(f'interpreter {env} not at evidence')
        if token not in nearby:
            problems.append(f'token {token!r} not at evidence')
        if env not in ('shell', 'kaggle') and not flag_ok(scope, env, flag):
            problems.append(f'flag {flag} does not hold')
        table = r['footer_table']
        if table != '-':
            if table not in footers:
                problems.append(f'{table} not in parquet_footers.tsv')
            elif not footer_ok(footers, table, env):
                problems.append(f'footer of {table} disagrees with {env}')
        if problems:
            bad += 1
            print(f"FAIL {r['step']} [{ev}]: {'; '.join(problems)}")
        else:
            good += 1
    print(f'{good} rows confirmed, {bad} failed, {skipped} skipped because the transcript is missing')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
