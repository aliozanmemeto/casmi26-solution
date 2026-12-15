#!/usr/bin/env python3
"""Freeze .venv, .venv_kg and .venv_msp, and record their versions.

Usage: python freeze_envs.py [ROOT] [--out DIR]
    ROOT  first argument, else env CASMI_ROOT, else the current working directory
    --out where to write, default ROOT/repro/env

Writes, for each environment, freeze_<env>.txt, plus versions.json and
install_history.tsv. Output holds no time stamp and no absolute path, so two runs on
an unchanged machine are byte-identical. The script only reads the environments.

uv pip freeze is the source when uv is on the machine. Otherwise each freeze is read
from dist-info. When uv is present the dist-info reading still runs, as a row-for-row
cross-check of the uv output, and any difference stops the script.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

ENVS = ['.venv', '.venv_kg', '.venv_msp']
HERE = os.path.dirname(os.path.abspath(__file__))


def norm(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def site_packages(root, env):
    hits = glob.glob(os.path.join(root, env, 'lib', 'python3.*', 'site-packages'))
    if len(hits) != 1:
        sys.exit(f'{env}: expected one site-packages, found {len(hits)}')
    return hits[0]


def freeze_from_dist_info(root, env):
    """Same rows as uv pip freeze, read from *.dist-info."""
    rows = {}
    for d in glob.glob(os.path.join(site_packages(root, env), '*.dist-info')):
        name = version = None
        with open(os.path.join(d, 'METADATA'), encoding='utf8', errors='replace') as f:
            for line in f:
                if line.startswith('Name: '):
                    name = line[6:].strip()
                elif line.startswith('Version: '):
                    version = line[9:].strip()
                elif not line.strip():
                    break
        row = f'{norm(name)}=={version}'
        url = os.path.join(d, 'direct_url.json')
        if os.path.exists(url):
            with open(url, encoding='utf8') as f:
                j = json.load(f)
            vcs = j.get('vcs_info')
            ref = f"git+{j['url']}@{vcs['commit_id']}" if vcs else j['url']
            row = f'{norm(name)} @ {ref}'
        rows[norm(name)] = row
    return [rows[k] for k in sorted(rows)]


def parse_rows(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if line:
            name = re.split(r'==| @ ', line)[0]
            out[norm(name)] = re.sub(r'^[^=@ ]+', norm(name), line)
    return out


def uv_path():
    return shutil.which('uv') or shutil.which(os.path.expanduser('~/.local/bin/uv'))


def uv_run(uv, root, *args):
    return subprocess.run([uv, *args], cwd=root, capture_output=True, text=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def probe(root, env):
    child = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2')
    r = subprocess.run(
        [os.path.join(root, env, 'bin', 'python'), '-I', os.path.join(HERE, 'version_probe.py')],
        cwd=root, env=child, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f'{env}: version probe failed\n{r.stderr[-800:]}')
    return json.loads(r.stdout)


def read(path):
    try:
        with open(path, errors='replace') as f:
            return f.read()
    except OSError:
        return ''


def machine():
    m = {}
    drv = re.search(r'Kernel Module for \S+\s+([\d.]+)', read('/proc/driver/nvidia/version'))
    m['nvidia_driver'] = drv.group(1) if drv else None
    gpus = []
    for p in sorted(glob.glob('/proc/driver/nvidia/gpus/*/information')):
        g = re.search(r'Model:\s*(.+)', read(p))
        if g:
            gpus.append(g.group(1).strip())
    m['gpu'] = gpus
    os_rel = dict(re.findall(r'^(\w+)="?([^"\n]*)"?$', read('/etc/os-release'), re.M))
    m['os'] = os_rel.get('PRETTY_NAME')
    m['kernel'] = os.uname().release
    cpu = re.search(r'model name\s*:\s*(.+)', read('/proc/cpuinfo'))
    m['cpu'] = cpu.group(1).strip() if cpu else None
    m['logical_cpus'] = os.cpu_count()
    mem = re.search(r'MemTotal:\s*(\d+) kB', read('/proc/meminfo'))
    m['ram_gib'] = round(int(mem.group(1)) / 1048576, 1) if mem else None
    return m


def base_python(root, env):
    target = os.path.realpath(os.path.join(root, env, 'bin', 'python'))
    return 'uv-managed' if '/uv/python/' in target else 'system'


def install_history(root, env):
    groups = {}
    for d in glob.glob(os.path.join(site_packages(root, env), '*.dist-info')):
        minute = time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime(os.lstat(d).st_mtime))
        groups.setdefault(minute, []).append(os.path.basename(d)[:-len('.dist-info')])
    return [(env, m, len(groups[m]), ' '.join(sorted(groups[m]))) for m in sorted(groups)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('root', nargs='?', default=os.environ.get('CASMI_ROOT', os.getcwd()))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    out = os.path.abspath(a.out or os.path.join(root, 'repro', 'env'))
    os.makedirs(out, exist_ok=True)

    uv = uv_path()
    versions = {'machine': machine(), 'environments': {}}
    if uv:
        versions['uv'] = uv_run(uv, root, '--version').stdout.split()[1]
    history = []

    for env in ENVS:
        python = os.path.join(root, env, 'bin', 'python')
        di_rows = freeze_from_dist_info(root, env)
        if uv:
            r = uv_run(uv, root, 'pip', 'freeze', '--python', python)
            if r.returncode:
                sys.exit(f'{env}: uv pip freeze failed\n{r.stderr}')
            text = r.stdout
            a_rows, b_rows = parse_rows(text), parse_rows('\n'.join(di_rows))
            if a_rows != b_rows:
                diff = sorted(set(a_rows.items()) ^ set(b_rows.items()))
                sys.exit(f'{env}: uv and dist-info disagree: {diff}')
            source = 'uv pip freeze'
            chk = uv_run(uv, root, 'pip', 'check', '--python', python)
            # Dropped so a rerun is byte-identical: uv's environment path and its timing.
            check_lines = [re.sub(r' in [\d.]+m?s$', '', l.strip())
                           for l in (chk.stdout + chk.stderr).splitlines()
                           if l.strip() and not l.startswith('Using Python')]
            check = {'exit_code': chk.returncode, 'lines': check_lines}
        else:
            text = '\n'.join(di_rows) + '\n'
            source = 'dist-info'
            check = None
        path = os.path.join(out, f'freeze_{env}.txt')
        with open(path, 'w', encoding='utf8') as f:
            f.write(text)

        v = probe(root, env)
        v['base_python'] = base_python(root, env)
        v['freeze_source'] = source
        v['freeze_rows'] = len(text.splitlines())
        v['freeze_sha256'] = sha256(path)
        v['pip_check'] = check
        v['lib_lightgbm_sha256'] = sha256(os.path.join(
            site_packages(root, env), 'lightgbm', 'lib', 'lib_lightgbm.so'))
        versions['environments'][env] = v
        history += install_history(root, env)
        print(f"{env}: {v['freeze_rows']} rows from {source}, python {v['python']}, "
              f"torch {v['torch']}, CUDA {v['torch_cuda_compiled']}, lightgbm {v['lightgbm']}")

    with open(os.path.join(out, 'versions.json'), 'w', encoding='utf8') as f:
        json.dump(versions, f, indent=1, sort_keys=True)
        f.write('\n')
    with open(os.path.join(out, 'install_history.tsv'), 'w', encoding='utf8') as f:
        f.write('env\tdist_info_mtime_utc\tn_dists\tdists\n')
        for row in history:
            f.write('\t'.join(str(x) for x in row) + '\n')


if __name__ == '__main__':
    main()
