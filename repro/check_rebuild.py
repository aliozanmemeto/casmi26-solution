#!/usr/bin/env python3
"""Check repro/rebuild_all.sh without running it, and write repro/STEPS.md.

Usage: python3 repro/check_rebuild.py [--root DIR] [--set NAME=VALUE ...] [--no-table]
The root is --root, else env CASMI_ROOT, else the current directory. Needs only the standard library.

This script reads the driver as text. It never executes it and never starts a step. It does the following:
  1. bash -n on the driver and on every shell script a step calls.
  2. Parses every `step` call: id, name, keys, inputs, outputs, command. All $VARIABLES resolve from the driver's own assignments, so
     an undefined variable is an error here instead of at hour 30 of a rebuild.
  3. Every step: script and interpreter exist. Every input is a raw input named in repro/fetch_inputs.md, a source file, or the output of an
     EARLIER step. An input only a later step writes is an ordering error. No two steps may write one file.
  4. Against the records of the deployed run, where they exist on this machine: the three GLACIER runs against work/glacier_ft*/args.yaml,
     every GEN_ value against the .gencfg.json of its table, the feature settings against the table .fcfg.json, the LightGBM settings against
     the features.json of each model.
  5. Every file in repro/ against hard-coded project paths and credential strings. Hits print as file and line number only.
  6. (2026-11-06) The submitted kernels: each sub.py's literal settings (overlay, CASMI_GEN_PENALTY_SRC, deadlines, CASMI_FPS) and
     kernel-metadata.json pins (docker image, T4, no internet) against the recipe table KERNELS below; each kernel differs from its parent
     kernel only in the lines the table names; kernel files against their md5 in repro/manifests (the dataset files are checked by
     repro/recipe_manifest.sh check, which reads 19 GB). The FPS kernel sub_v13tabrf, pending on 2026-11-06, is in DEPLOYED since its
     submission on 2026-11-07; FPS_SHIPPED no longer selects kernels here.
     (2026-11-07) A kernel in PENDING counts only when its driver flag is 1: --set S1B_SHIPPED=1, or S1B_SHIPPED=1 in the environment as
     for the driver. Without it, that kernel and its driver section (the `if [ "$S1B_SHIPPED" = 1 ]` block, steps P03 and P04) are left
     out of every check and of the step count, so the output is that of the submitted recipe alone; with it, both are checked like a
     submitted kernel, errors included. The kernel's lineage then also allows 'sampler': the mem.log sampler line of sub.py and the
     comment lines right above it (log only). KERNELS pins the md5 of exactly those lines (sampler_md5), so any other sampler command
     or comment fails here, not only against the byte manifest.
     A driver guard of the form `if [ "$A" = 1 ] && [ "$B" != 1 ]; then die "..."; fi` (S1B_SHIPPED=1 needs FPS_SHIPPED=1) is checked as
     the driver applies it: with A and B read as the driver reads them (--set, else the environment, else the driver default), A = 1 and
     B != 1 is an error, because the driver would stop there.
     (2026-11-08) The L5p kernel sub_v13tabrfg (section 17, steps P05 and P06; flag L5P_SHIPPED, whose guard needs S1B_SHIPPED=1) entered
     this tree after its submission, so it went straight to DEPLOYED without a PENDING stage. Its lineage from sub_v13tabrfs allows the overlay
     and CASMI_PARENT_ONTOP; KERNELS pins its sampler block as well (the same text as sub_v13tabrfs's).

On this machine the deployed FT2 is version_1, so run with --set FT2_VERSION=1 to check the existing files.
Exit status 0 only with no errors. Proof: repro/_proof/driver/check.log
"""
import argparse, json, os, re, shlex, subprocess, sys

VAR = re.compile(r'\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))')   # 2026-11-01: '$C}' no longer eats the brace
def var_names(s):
    return [a or b for a, b in VAR.findall(s)]
SPLIT_VARS = {'ENV_BASE', 'ENV_FT', 'ENV_GL', 'GEN_V10', 'GEN_V11', 'GEN_V13', 'GEN_DUMP', 'GL_ARGS', 'B_ARGS', 'WIN_FILES'}
LABEL = {'.venv/bin/python': '.venv', '.venv_kg/bin/python': '.venv_kg', '.venv_msp/bin/python': '.venv_msp'}


def err(errors, msg):
    errors.append(msg)


def read_assignments(text, overrides):
    """Column-0 assignments in file order. ${A:-b} takes the override or b; assignments inside if blocks are not column 0 and stay out."""
    env = {'ROOT': '.', 'LOGS': 'work/rebuild_logs'}
    undefined = set()

    def expand(s):
        def sub(m):
            n = m.group(1) or m.group(2)
            if n not in env:
                undefined.add(n)
                return m.group(0)
            return env[n]
        return VAR.sub(sub, s)

    for line in text.split('\n'):
        m = re.match(r'^([A-Za-z_][A-Za-z0-9_]*)=(.*)$', line)
        if not m:
            continue
        name, raw = m.group(1), m.group(2).strip()
        if raw.startswith('"'):
            end = 1
            while end < len(raw) and not (raw[end] == '"' and raw[end - 1] != '\\'):
                end += 1
            value = raw[1:end].replace('\\"', '"')
        else:
            value = re.split(r'\s+#', raw)[0].strip()
        d = re.fullmatch(r'\$\{' + name + r':-(.*)\}', value)
        if d:
            value = d.group(1)
        if value.startswith('$(') or value.startswith('${'):
            continue
        env[name] = overrides.get(name, expand(value))
    return env, undefined


def parse_steps(text, env, errors, gates=()):
    """Every section and step of the driver, in order. A column-0 block `if [ "$FLAG" = 1 ]; then` ... `fi` whose FLAG is in gates (the
    flags of the pending kernels) counts only when FLAG resolves to 1 in env; its steps carry gate=FLAG."""
    steps, section, lines, i = [], '', text.split('\n'), 0
    gate, skip = None, False
    while i < len(lines):
        line = lines[i]
        g = re.match(r'^if \[ "\$([A-Za-z_][A-Za-z0-9_]*)" = 1 \]; then\s*$', line)
        if g and g.group(1) in gates:
            gate, skip = g.group(1), env.get(g.group(1)) != '1'
        elif gate and re.match(r'^fi\s*$', line):
            gate, skip = None, False
        if skip:
            i += 1
            continue
        m = re.match(r'^\s*section "(.*)"', line)
        if m:
            section = m.group(1)
        if re.match(r'^\s*step\s', line):
            block = line
            while block.rstrip().endswith('\\'):
                i += 1
                block = block.rstrip()[:-1] + ' ' + lines[i].strip()
            steps.append(parse_block(block, env, section, errors))
            if gate:
                steps[-1]['gate'] = gate
        i += 1
    return steps


def expand_token(tok, env, errors, sid):
    def sub(m):
        n = m.group(1) or m.group(2)
        if n not in env:
            err(errors, f'{sid}: undefined variable ${n}')
            return ''
        return env[n]
    return VAR.sub(sub, tok)


def parse_block(block, env, section, errors):
    toks = shlex.split(block, posix=True)
    assert toks[0] == 'step', block[:80]
    sid, name = toks[1], toks[2]
    keys, i = {}, 3
    while toks[i] != '--':
        k, v = toks[i].split('=', 1)
        keys[k] = v
        i += 1
    raw_cmd = toks[i + 1:]
    cmd = []
    for t in raw_cmd:
        m = re.fullmatch(r'\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?', t)
        value = expand_token(t, env, errors, sid)
        if m and m.group(1) in SPLIT_VARS:
            cmd += value.split()
        else:
            cmd.append(value)
    step = dict(id=sid, name=name, section=section, cwd=keys.get('CWD', '.'), minutes=int(keys.get('MIN', '1')), gb=int(keys.get('GB', '1')),
                gpu=keys.get('GPU', '0') == '1', resume=keys.get('RESUME', '0') == '1', retry=int(keys.get('RETRY', '1')),
                inputs=expand_token(keys.get('IN', ''), env, errors, sid).split(), outputs=expand_token(keys.get('OUT', ''), env, errors, sid).split(),
                raw_in=keys.get('IN', ''), raw_out=keys.get('OUT', ''), cmd=cmd)
    rest = list(cmd)
    envs = []
    if rest and rest[0] == 'env':
        rest.pop(0)
        while rest and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*=.*', rest[0]):
            envs.append(rest.pop(0))
    step['env'] = envs
    interp = rest.pop(0) if rest else ''
    flags = []
    while rest and rest[0].startswith('-'):
        flags.append(rest.pop(0))
    script = rest.pop(0) if rest else ''
    step.update(interp=interp, flags=flags, script=script, args=rest)
    return step


def from_root(path, cwd):
    return os.path.normpath(os.path.join(cwd, path))


def check_steps(steps, root, fetch_md, errors, notes):
    ids = set()
    writer = {}
    for s in steps:
        if s['id'] in ids:
            err(errors, f"{s['id']}: duplicate id")
        ids.add(s['id'])
        for f in s['outputs']:
            if f in writer:
                err(errors, f"{s['id']}: {f} is also written by {writer[f]}")
            writer.setdefault(f, s['id'])
    order = {s['id']: i for i, s in enumerate(steps)}
    raw, source = set(), set()
    n_in = 0
    for s in steps:
        iname = from_root(s['interp'], s['cwd'])
        if s['interp'] != 'bash' and not os.path.exists(os.path.join(root, iname)):
            err(errors, f"{s['id']}: interpreter {iname} missing")
        spath = from_root(s['script'], s['cwd'])
        s['script_root'] = spath
        if not os.path.exists(os.path.join(root, spath)):
            err(errors, f"{s['id']}: script {spath} missing")
        for f in s['inputs']:
            n_in += 1
            if f in writer:
                if order[writer[f]] >= order[s['id']]:
                    err(errors, f"{s['id']}: input {f} is written only by the later step {writer[f]}")
            elif f.startswith(('data/', 'ext/weights/')):
                raw.add(f)
                if os.path.basename(f) not in fetch_md and f not in fetch_md:
                    err(errors, f"{s['id']}: raw input {f} is not in repro/fetch_inputs.md")
            else:
                source.add(f)
            # an earlier local gate's output under work/rebuild_localsub (exempt below) may be a later gate's reference (P04 reads P02's)
            if not os.path.exists(os.path.join(root, f)) and not (f.startswith('work/rebuild_localsub/') and f in writer):
                err(errors, f"{s['id']}: input {f} does not exist on this machine")
    # work/rebuild_localsub holds new test outputs of this driver, which the deployed run wrote to other names
    missing_out = [(s['id'], f) for s in steps for f in s['outputs'] if not os.path.exists(os.path.join(root, f)) and not f.startswith('work/rebuild_localsub/')]
    for sid, f in missing_out:
        err(errors, f'{sid}: output {f} does not exist on this machine')
    notes.append(f'steps {len(steps)}; input references {n_in}; distinct raw inputs {len(raw)}; other non-generated inputs {len(source)}; '
                 f'outputs {len(writer)}, on this machine {sum(os.path.exists(os.path.join(root, f)) for f in writer)}')
    notes.append('non-generated inputs that are not raw data: ' + ' '.join(sorted(source)))
    return raw, source


def yaml_flat(path):
    out = {}
    for line in open(path):
        if ':' in line:
            k, v = line.split(':', 1)
            out[k.strip()] = v.strip().strip("'")
    return out


def check_glacier(steps, root, env, errors, notes):
    train_joint = os.path.join(root, 'ext/ms-pred/src/ms_pred/glacier/train_joint.py')
    src = open(train_joint).read() if os.path.exists(train_joint) else ''
    for name in ('glacier_ft', 'glacier_ft2', 'glacier_ft3'):
        y = os.path.join(root, 'work', name, 'args.yaml')
        s = next(x for x in steps if x['name'] == name)
        if not os.path.exists(y):
            notes.append(f'{name}: no args.yaml on this machine, skipped')
            continue
        want = yaml_flat(y)
        got, a, i = {}, s['args'], 0
        while i < len(a):
            k = a[i][2:].replace('-', '_')
            if i + 1 < len(a) and not a[i + 1].startswith('--'):
                got[k] = a[i + 1]
                i += 2
            else:
                got[k] = 'true'
                i += 1
        bad, default_ok = [], 0
        for k, v in want.items():
            if k in got:
                try:
                    same = float(got[k]) == float(v)
                except ValueError:
                    same = got[k] == v
                if not same:
                    bad.append(f'{k}: driver {got[k]} args.yaml {v}')
            else:
                flag = '--' + k.replace('_', '-')
                m = re.search(r'add_argument\("' + re.escape(flag) + r'",\s*default=([^,]*),', src)
                d = m.group(1).strip().strip('"') if m else None
                same = d is not None and (d.lower() == v.lower() or (d == '' and v == '') or _num_eq(d, v))
                if same:
                    default_ok += 1
                else:
                    bad.append(f'{k}: not in the driver, args.yaml {v}, parser default {d}')
        extra = [k for k in got if k not in want]
        if extra:
            bad.append('in the driver, not in args.yaml: ' + ','.join(extra))
        if bad:
            err(errors, f'{name}: ' + '; '.join(bad))
        else:
            notes.append(f'{name}: {len(want)} args.yaml values agree ({len(want) - default_ok} passed by the driver, {default_ok} parser defaults)')


def _num_eq(a, b):
    try:
        return float(a) == float(b)
    except ValueError:
        return False


def pairs(s):
    return dict(x.split('=', 1) for x in s.split())


def check_records(steps, root, env, errors, notes):
    ignore = {'GEN_CODE', 'DREAMS', 'NPL', 'GEN_DBPAR_PRE', 'GEN_DBPAR_MODEL_MD5'}
    for var, table in (('GEN_V10', 'work/sb_v10.gencfg.json'), ('GEN_V11', 'work/sb_v11.gencfg.json'), ('GEN_V13', 'work/sb_v13.gencfg.json')):
        p = os.path.join(root, table)
        if not os.path.exists(p):
            notes.append(f'{table}: not on this machine, skipped')
            continue
        rec = {k: v for k, v in json.load(open(p)).items() if k not in ignore}
        drv = {k: v for k, v in pairs(env[var]).items() if k != 'GEN_DBPAR_MODEL'}
        diff = {k: (drv.get(k), rec.get(k)) for k in set(rec) | set(drv) if drv.get(k) != rec.get(k)}
        if diff:
            err(errors, f'{var} against {table}: {diff}')
        else:
            notes.append(f'{var}: {len(drv)} settings equal {table}')
    p = os.path.join(root, 'work/parent_ranker_v13/dump_v11.json')
    if os.path.exists(p):
        rec = {k: v for k, v in json.load(open(p))['gen'].items() if k not in ignore}
        drv = pairs(env['GEN_DUMP'])
        diff = {k: (drv.get(k), rec.get(k)) for k in set(rec) | set(drv) if drv.get(k) != rec.get(k)}
        if diff:
            err(errors, f'GEN_DUMP against dump_v11.json: {diff}')
        else:
            notes.append(f'GEN_DUMP: {len(drv)} settings equal work/parent_ranker_v13/dump_v11.json')
    p = os.path.join(root, 'work/feat8_v10_H_C2.fcfg.json')
    if os.path.exists(p):
        c = json.load(open(p))
        e = pairs(env['ENV_BASE'])
        checks = [(e['CASMI_INSTR_POLICY'], c['instr_policy']), (e['CASMI_FRAG_CFG'], c['frag']), (e['CASMI_CV_PREC_NOISE'], c['cv']['prec_noise']),
                  (float(e['CASMI_C1_MIRROR_THR']), c['cv']['mirror_thr']), (e['CASMI_COPY_EXCL'] == '1', c['cv']['copy_excl']),
                  ('full' if e['CASMI_REFCOUNT_FULL'] == '1' else 'x', c['cv']['refcounts'])]
        if all(a == b for a, b in checks):
            notes.append('ENV_BASE: 6 feature settings equal work/feat8_v10_H_C2.fcfg.json')
        else:
            err(errors, f'ENV_BASE against fcfg: {checks}')
    want = {'stage_a': ('work/rankerA_v10/features.json', {'n_estimators': 1600, 'num_leaves': 127, 'min_child_samples': 800}),
            'blend_c63m': ('work/sb_final/c63m/features.json', {'num_leaves': 63, 'min_child_samples': 150, 'deterministic': True, 'force_row_wise': True}),
            'blend_r800l': ('work/sb_final/r800l/features.json', {'learning_rate': 0.025, 'n_estimators': 800, 'deterministic': True, 'force_row_wise': True}),
            'blend_sig2': ('work/sb_final/sig2/features.json', {'sigmoid': 2.0, 'deterministic': True, 'force_row_wise': True}),
            'stage_b': ('work/rankerB2_v13_noc3l/features.json', {'n_estimators': 400, 'num_leaves': 31, 'min_child_samples': 40})}
    for name, (path, values) in want.items():
        p = os.path.join(root, path)
        s = next(x for x in steps if x['name'] == name)
        if not os.path.exists(p):
            notes.append(f'{path}: not on this machine, skipped')
            continue
        lgb = json.load(open(p))['lgb']
        lp = {}
        if '--lgb_params' in s['args']:
            lp = json.loads(s['args'][s['args'].index('--lgb_params') + 1])
        if '--rounds' in s['args']:
            lp['n_estimators'] = int(s['args'][s['args'].index('--rounds') + 1])
        wrong = {k: (lgb.get(k), v) for k, v in values.items() if lgb.get(k) != v}
        wrong.update({k: (lgb.get(k), v) for k, v in lp.items() if lgb.get(k) != v})
        if wrong:
            err(errors, f'{name} against {path}: {wrong}')
        else:
            notes.append(f'{name}: LightGBM settings equal {path}')


# Submitted kernels, oldest first. sub_v13tabra was the best recipe from 2026-11-05 (public .473; RESULTS 'AN .75 kill test read: PASS');
# sub_v13tabrfg is the best recipe since 2026-11-08 (public .469; RESULTS 'L5p real attempt v13tabrfg').
DEPLOYED = ('sub_v13tan', 'sub_v13tap', 'sub_v13tab', 'sub_v13tabr', 'sub_v13tabra', 'sub_v13tabrf', 'sub_v13tabrfs', 'sub_v13tabrfg')
# PENDING: built and gate-passed, not submitted; each kernel with the driver flag that adds its section. A pending kernel counts only when its
# flag is 1 (--set S1B_SHIPPED=1, or the environment): then it is checked like a submitted kernel and its driver section is parsed; without
# the flag both are left out, so nothing in this check changes. On submission: set the flag's default to 1 in the driver and move the
# kernel to DEPLOYED (docs/REPRO_1101.md, "S1b (kernel sub_v13tabrfs): PENDING").
PENDING = {}
# A guard line of the driver: flag A = 1 needs flag B = 1, else the driver dies (S1B_SHIPPED needs FPS_SHIPPED: P03 builds on P01's ds_v13td).
GUARD = re.compile(r'^if \[ "\$([A-Za-z_][A-Za-z0-9_]*)" = 1 \] && \[ "\$([A-Za-z_][A-Za-z0-9_]*)" != 1 \]; then die "([^"]*)"; fi\s*$', re.M)
DOCKER = 'gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435'   # cu128 image, pinned since v13tabr
PSRC_125 = '{"0":0.5,"1":1.25,"2":0.5,"3":0.5}'
PSRC_075 = '{"0":0.5,"1":0.75,"2":0.5,"3":0.5}'
RIDER_B = {'CASMI_PARENT_RERANK_DEADLINE_H': '4.0', 'CASMI_GEN_DEADLINE_H': '5.5', 'CASMI_GEN2_DEADLINE_H': '6.25'}
# Recipe table: overlay dataset, literal CASMI_* values of sub.py, pins, the parent kernel and the only settings allowed to differ from it
# (header comment line and kernel id/title always differ). Values from docs/RESULTS.md: rider (b) 2026-11-02 00:24:14 and 'HOLD/FAIL
# fallback staged' 23:56:40; AN .75 stamp 2026-11-05 01:47:35 and read 01:49:25; FPS gate 2026-11-06 22:02:22.
KERNELS = {
    'sub_v13tabr': dict(overlay='casmi26-v13tb', env=dict(RIDER_B, CASMI_WORKERS='4', CASMI_GEN_PENALTY_SRC=PSRC_125), pinned=True,
                        parent='sub_v13tab', changed={'CASMI_PARENT_RERANK_DEADLINE_H', 'CASMI_GEN_DEADLINE_H', 'CASMI_GEN2_DEADLINE_H'}, meta_changed={'docker_image', 'machine_shape'}),
    'sub_v13tabra': dict(overlay='casmi26-v13tb', env=dict(RIDER_B, CASMI_WORKERS='4', CASMI_GEN_PENALTY_SRC=PSRC_075), pinned=True,
                         parent='sub_v13tabr', changed={'CASMI_GEN_PENALTY_SRC'}, meta_changed=set()),
    'sub_v13tabrf': dict(overlay='casmi26-v13td', env=dict(RIDER_B, CASMI_WORKERS='4', CASMI_GEN_PENALTY_SRC=PSRC_075, CASMI_FPS='1'), pinned=True,
                         parent='sub_v13tabra', changed={'CASMI_FPS', 'overlay'}, meta_changed={'dataset_sources'}),
    # pending S1b (2026-11-07): S1 fold F2 line CASMI_PR_GL_DEADLINE_H (RESULTS 'S1 robustness fold' 09:29:46), the prefetch flag and the M-G
    # sampler columns (S1 build 01:00:12); S1b stamp 12:28:54, KT-S1b' PASS 12:50:31, KT-S1a' PASS 13:30:06. CASMI_SMOKE '0' belongs to the
    # current sub.py 724f419a (KT-S1c' full visible commit; the hidden rerun processes every molecule either way). If the smoke variant
    # f9a81744 (no CASMI_SMOKE line) is the one submitted, drop CASMI_SMOKE from env and changed (docs/REPRO_1101.md, S1b activation).
    # sampler: sampler_md5 of the 'sampler' lines, i.e. the 3 comment lines and the sampler line (lines 31-34 of sub.py 724f419a, 30-33 of
    # f9a81744: the same text), so 'sampler' in changed allows exactly that text (2026-11-07 review fix).
    'sub_v13tabrfs': dict(overlay='casmi26-v13te', env=dict(RIDER_B, CASMI_PR_GL_DEADLINE_H='4.5', CASMI_WORKERS='4', CASMI_GEN_PENALTY_SRC=PSRC_075,
                                                             CASMI_FPS='1', CASMI_STRUCTDB_PREFETCH='1', CASMI_SMOKE='0'), pinned=True,
                          parent='sub_v13tabrf', changed={'overlay', 'CASMI_STRUCTDB_PREFETCH', 'CASMI_PR_GL_DEADLINE_H', 'CASMI_SMOKE', 'sampler'},
                          meta_changed={'dataset_sources'}, sampler='1fc9319279b51a874519546b4a7b59a9'),
    # L5p (2026-11-08; RESULTS 'L5p STAMPED' 11-07 12:51:55, 'L5p read: L5P_PASS' 11-08 04:31:42, 'L5p R-COMMIT' 08:07:42, 'L5p real attempt
    # v13tabrfg' 12:30:57): sub_v13tabrfs with the overlay casmi26-v13tg (ds_v13te with parent_rerank.py 1b2e1b2b, the ONTOP branch) and the
    # added line CASMI_PARENT_ONTOP '1'. Submitted as version 2 (sub.py 05e1e06b; v1, the Kaggle smoke 63b8d0ee, lacks CASMI_SMOKE '0'). Its
    # sampler block is sub_v13tabrfs's text (md5 1fc93192), pinned here too, so it is checked directly and not only through the parent.
    'sub_v13tabrfg': dict(overlay='casmi26-v13tg', env=dict(RIDER_B, CASMI_PR_GL_DEADLINE_H='4.5', CASMI_PARENT_ONTOP='1', CASMI_WORKERS='4',
                                                             CASMI_GEN_PENALTY_SRC=PSRC_075, CASMI_FPS='1', CASMI_STRUCTDB_PREFETCH='1', CASMI_SMOKE='0'),
                          pinned=True, parent='sub_v13tabrfs', changed={'overlay', 'CASMI_PARENT_ONTOP'}, meta_changed={'dataset_sources'},
                          sampler='1fc9319279b51a874519546b4a7b59a9'),
}


def kernels_in_force(env):
    return DEPLOYED + tuple(k for k, flag in PENDING.items() if env.get(flag) == '1')


def sub_settings(path):
    """Literal os.environ['CASMI_*'] = '...' values of a sub.py (computed lines such as CASMI_STAGEB_BLEND stay out), and the overlay slug."""
    lit, overlay, lines = {}, None, open(path).read().split('\n')
    for line in lines:
        m = re.match(r"^os\.environ\['(CASMI_[A-Z0-9_]*)'\] = '([^']*)'\s*(#.*)?$", line)
        if m:
            lit[m.group(1)] = m.group(2)
        m = re.match(r"^pr = find_dir\('(casmi26-[a-z0-9]+)', 'parent_rerank.py'\)$", line)
        if m:
            overlay = m.group(1)
    return lit, overlay, lines


SAMPLER = "subprocess.Popen(['bash', '-c', 'while true; do m=$(cat /sys/fs/cgroup/memory.current"   # sub.py's mem.log sampler (log only)


def setting_of(line):
    m = re.match(r"^os\.environ\['(CASMI_[A-Z0-9_]*)'\] =", line)
    if m:
        return m.group(1)
    if re.match(r"^pr = find_dir\(", line):
        return 'overlay'
    if line.startswith(SAMPLER):
        return 'sampler'
    return None


def line_settings(lines):
    """setting_of of every line; the comment lines right above the sampler line (its column list) count as 'sampler' too."""
    lab = [setting_of(x) for x in lines]
    for i in range(len(lines) - 2, -1, -1):
        if lab[i] is None and lab[i + 1] == 'sampler' and lines[i].startswith('# ') and not lines[i].startswith('# CASMI26 submission notebook ('):
            lab[i] = 'sampler'
    return lab


def sampler_md5(lines):
    """md5 of the lines line_settings labels 'sampler' (the sampler line and the comment lines right above it), joined by newlines."""
    import hashlib
    return hashlib.md5('\n'.join(x for x, lb in zip(lines, line_settings(lines)) if lb == 'sampler').encode()).hexdigest()


def check_kernels(root, env, errors, notes):
    import hashlib
    for k in kernels_in_force(env):
        tag = 'submitted' if k in DEPLOYED else f'pending, checked as submitted with {PENDING[k]}=1'
        report = lambda m: err(errors, m)
        sp, mp = os.path.join(root, 'kaggle', k, 'sub.py'), os.path.join(root, 'kaggle', k, 'kernel-metadata.json')
        if not (os.path.exists(sp) and os.path.exists(mp)):
            report(f'{k}: kernel files missing')
            continue
        if k not in KERNELS:
            continue
        want = KERNELS[k]
        lit, overlay, lines = sub_settings(sp)
        meta = json.load(open(mp))
        bad = []
        if overlay != want['overlay']:
            bad.append(f"overlay {overlay}, recipe {want['overlay']}")
        if lit != want['env']:
            bad.append(f"settings {lit}, recipe {want['env']}")
        if 'sampler' in want and sampler_md5(lines) != want['sampler']:
            bad.append(f"sampler block md5 {sampler_md5(lines)}, recipe {want['sampler']}")
        if "('c63m', 'r800l', 'sig2')" not in '\n'.join(lines):
            bad.append('not the 3-family blend')
        if want['pinned'] and (meta.get('docker_image') != DOCKER or meta.get('machine_shape') != 'NvidiaTeslaT4'):
            bad.append(f"pins docker {meta.get('docker_image')} shape {meta.get('machine_shape')}")
        if meta.get('enable_internet') is not False or meta.get('enable_gpu') is not True or meta.get('is_private') is not True:
            bad.append('internet / gpu / private flags')
        if 'aliozanmemetoglu/' + want['overlay'] not in meta.get('dataset_sources', []):
            bad.append('overlay dataset not attached')
        if meta.get('competition_sources') != ['enveda-CASMI26-molecule-id-mass-spectra']:
            bad.append('competition source')
        # difference to the parent kernel: header comment line, kernel id/title, and only the named settings
        pp = os.path.join(root, 'kaggle', want['parent'], 'sub.py')
        if os.path.exists(pp):
            import difflib
            plines = open(pp).read().split('\n')
            plab, lab = line_settings(plines), line_settings(lines)
            changed = set()
            for op in difflib.SequenceMatcher(None, plines, lines, autojunk=False).get_opcodes():
                if op[0] == 'equal':
                    continue
                for ln, lb in list(zip(plines[op[1]:op[2]], plab[op[1]:op[2]])) + list(zip(lines[op[3]:op[4]], lab[op[3]:op[4]])):
                    if ln.startswith('# CASMI26 submission notebook ('):
                        continue
                    changed.add(lb or 'other: ' + ln[:60])
            if changed != want['changed']:
                bad.append(f"differs from {want['parent']} in {sorted(changed)}, recipe allows {sorted(want['changed'])}")
            pm = json.load(open(os.path.join(root, 'kaggle', want['parent'], 'kernel-metadata.json')))
            mch = {x for x in set(pm) | set(meta) if pm.get(x) != meta.get(x)} - {'id', 'title'}
            if mch != want['meta_changed']:
                bad.append(f"metadata differs from {want['parent']} in {sorted(mch)}, recipe allows {sorted(want['meta_changed'])}")
        man = os.path.join(root, 'repro', 'manifests', k + '.tsv')
        if os.path.exists(man):
            for line in open(man):
                if line.startswith('#') or not line.strip():
                    continue
                md5, size, path = line.rstrip('\n').split('\t')
                fp = os.path.join(root, path)
                if not os.path.exists(fp) or hashlib.md5(open(fp, 'rb').read()).hexdigest() != md5:
                    bad.append(f'{path} differs from repro/manifests/{k}.tsv')
        else:
            bad.append(f'no repro/manifests/{k}.tsv')
        if bad:
            report(f'{k} ({tag}): ' + '; '.join(bad))
        else:
            pin = f", sampler block md5 {want['sampler'][:8]} as pinned" if 'sampler' in want else ''
            notes.append(f"{k} ({tag}): overlay {overlay}, settings {lit}{pin}, pins ok, differs from {want['parent']} only in {sorted(want['changed'])}, files equal repro/manifests/{k}.tsv")


def check_deployed(steps, root, env, errors, notes):
    """Every dataset attached to the final kernels has a step that builds its folder, and every deployed file is an output or sits in a folder a package step fills."""
    folder = {'casmi26-structdb': 'kaggle/ds_structdb2', 'casmi26-lib10': 'kaggle/ds_lib10', 'casmi26-models13t': 'kaggle/ds_models13_v13t', 'casmi26-wheels': 'kaggle/ds_wheels',
              'casmi26-dreams': 'kaggle/ds_dreams', 'casmi26-parentrr': 'kaggle/ds_parentrr', 'casmi26-v13tb': 'kaggle/ds_v13tb', 'casmi26-v13td': 'kaggle/ds_v13td',
              'casmi26-v13te': 'kaggle/ds_v13te', 'casmi26-v13tg': 'kaggle/ds_v13tg'}
    seen = {}
    for kernel in kernels_in_force(env):
        p = os.path.join(root, 'kaggle', kernel, 'kernel-metadata.json')
        if not os.path.exists(p):
            notes.append(f'{kernel}: no kernel metadata on this machine, skipped')
            continue
        for src in json.load(open(p))['dataset_sources']:
            seen.setdefault(src, []).append(kernel)
    for src, kernels in sorted(seen.items()):
        slug = src.split('/')[1]
        if slug not in folder:
            notes.append(f'{src}: third-party dataset, no step builds it ({",".join(kernels)})')
            continue
        d = folder[slug]
        writers = sorted({s['id'] for s in steps for f in s['outputs'] if f.startswith(d + '/')})
        if not writers:
            err(errors, f'{d}: no step writes this folder')
            continue
        files = sum(len([f for f in fs if not f.endswith('.pyc')]) for _, _, fs in os.walk(os.path.join(root, d)))
        notes.append(f'{d}: {files} deployed files, built by {" ".join(writers)}')


def scan_repro(root, errors, notes):
    """Hard-coded project paths and credential strings in repro/. Hits print as file and line only; the line text is never printed."""
    pat_path = re.compile(r'/home/chi-pc/casmi')
    pat_key = re.compile(r'KGAT|KAGGLE_KEY|kaggle\.json|access_token|[Aa][Pp][Ii][ _-]?[Kk][Ee][Yy]|"key"\s*:|\bsecret\b|\bpassword\b', re.I)
    me = os.path.abspath(__file__)
    n, path_hits, key_hits = 0, [], []
    for d, sub, files in os.walk(os.path.join(root, 'repro')):
        rel_d = os.path.relpath(d, root)
        # proof folders of other jobs can hold whole environments; this check covers the release files and its own proof folder
        sub[:] = [x for x in sub if x not in ('__pycache__', '_verify', 'pg_model') and (rel_d != 'repro/_proof' or x == 'driver')]
        for f in files:
            p = os.path.join(d, f)
            if os.path.getsize(p) > 4_000_000 or not f.endswith(('.py', '.sh', '.md', '.tsv', '.txt', '.log', '.json', '.patch')):
                continue
            n += 1
            rel = os.path.relpath(p, root)
            for i, line in enumerate(open(p, errors='replace'), 1):
                if os.path.abspath(p) != me and not rel.startswith('repro/_proof') and pat_path.search(line):
                    path_hits.append(f'{rel}:{i}')
                if pat_key.search(line) and os.path.abspath(p) != me:
                    key_hits.append(f'{rel}:{i}')
    notes.append(f'scanned {n} text files in repro/: project-path hits {len(path_hits)}, credential-pattern hits {len(key_hits)}')
    if path_hits:
        notes.append('project-path hits: ' + ' '.join(path_hits[:60]))
    if key_hits:
        notes.append('credential-pattern hits, read each one by hand: ' + ' '.join(key_hits[:60]))
    return path_hits, key_hits


def short(path_list, limit=8):
    return ' '.join(path_list) if len(path_list) <= limit else ' '.join(path_list[:limit]) + f' ... ({len(path_list)} files)'


def write_table(steps, root, env, notes):
    total = sum(s['minutes'] for s in steps if not s['id'].startswith(('E', 'P')))
    heavy = [s for s in steps if s['minutes'] > 10 or s['gb'] > 6]
    gpu = [s for s in steps if s['gpu']]
    groups, _raw_groups = [], {}
    o = ['# Rebuild steps', '',
         f'Written by repro/check_rebuild.py from repro/rebuild_all.sh; do not edit. {len(steps)} steps, {len(heavy)} heavy (lock and memory check), {len(gpu)} need the GPU. '
         f'Required steps run for about {total} minutes ({total / 60:.0f} hours) one after the other, using the times of the deployed run. E steps run only with RUN_EVAL=1. '
         'P steps build the overlays of the submitted kernels sub_v13tabrf (FPS, section 15, FPS_SHIPPED=1), sub_v13tabrfs (S1b, section 16, S1B_SHIPPED=1) and '
         'sub_v13tabrfg (L5p, section 17, L5P_SHIPPED=1), all on by default. '
         'GB is the MemAvailable a step asks for before it starts: measured peaks where the logs have them, otherwise estimates.', '',
         '| ID | Step | Script | Interpreter | Min | GB | GPU |', '|---|---|---|---|---:|---:|---|']
    for s in steps:
        ip = 'bash' if s['interp'] == 'bash' else LABEL.get(os.path.normpath(os.path.join(s['cwd'], s['interp'])), s['interp'])
        o.append(f"| {s['id']} | {s['name']} | {s['script_root']} | {ip} | {s['minutes']} | {s['gb']} | {'yes' if s['gpu'] else ''} |")
    o += ['', '## Step details', '']
    section = None
    for s in steps:
        if s['section'] != section:
            section = s['section']
            o += [f'### {section}', '']
        ip = 'bash' if s['interp'] == 'bash' else LABEL.get(os.path.normpath(os.path.join(s['cwd'], s['interp'])), s['interp'])
        o.append(f"**{s['id']} {s['name']}**")
        o.append(f"- script: `{s['script_root']}`, run from `{s['cwd']}`")
        o.append(f"- interpreter: {ip} {' '.join(s['flags'])}".rstrip())
        if s['env']:
            o.append('- environment: `' + ' '.join(s['env']) + '`')
        o.append('- arguments: `' + (' '.join(s['args']) or 'none') + '`')
        rin, rout = s['raw_in'], s['raw_out']
        o.append('- inputs: ' + (f'`{rin}`' if rin else 'none'))
        o.append('- outputs: ' + (f'`{rout}`' if rout else 'none (check step)'))
        extra = ''
        if s['resume']:
            extra += ', continues from partial work'
        if s['retry'] > 1:
            extra += f", up to {s['retry']} tries after a memory stop"
        o.append(f"- expected: {s['minutes']} min, {s['gb']} GB{', GPU' if s['gpu'] else ''}{extra}")
        o.append('')
    o += ['## Variables used above', '']
    used = set()
    for s in steps:
        used |= set(var_names(s['raw_in'] + ' ' + s['raw_out']))
    for g in groups:
        for n in var_names(_raw_groups.get(g, '')):
            used.add(n)
    for g in sorted(used):
        o.append(f'- `{g}`: {env[g]}')
    open(os.path.join(root, 'repro/STEPS.md'), 'w').write('\n'.join(o) + '\n')
    notes.append(f'repro/STEPS.md written: {len(steps)} steps, required total {total} minutes')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.environ.get('CASMI_ROOT') or os.getcwd())
    ap.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                    help='override a driver variable for this check (the flag of a pending kernel, S1B_SHIPPED, is also read from the environment)')
    ap.add_argument('--no-table', action='store_true')
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    drv = os.path.join(root, 'repro/rebuild_all.sh')
    text = open(drv).read()
    gates = sorted(set(PENDING.values()))
    overrides = {g: os.environ[g] for g in gates if g in os.environ}   # as the driver reads it; --set wins
    overrides.update(dict(x.split('=', 1) for x in a.set))
    errors, notes = [], []
    if overrides:
        notes.append(f'overrides for this check: {overrides}')
    env, undefined = read_assignments(text, overrides)
    for n in sorted(undefined):
        err(errors, f'undefined variable ${n} in an assignment')
    steps = parse_steps(text, env, errors, gates)
    for g in gates:
        if env.get(g) == '1':
            notes.append(f'{g}=1: pending section parsed, steps ' + ', '.join(f"{s['id']} {s['name']}" for s in steps if s.get('gate') == g)
                         + '; kernel ' + ', '.join(k for k, f in PENDING.items() if f == g) + ' checked like a submitted one')
    # the driver's guards, each flag read as the driver reads it (${X:-default}): --set, else a non-empty environment value, else the default
    as_driver = lambda n: overrides[n] if n in overrides else (os.environ.get(n) or env.get(n))
    for g, need, msg in GUARD.findall(text):
        if as_driver(g) == '1':
            if as_driver(need) != '1':
                err(errors, f'{g}=1 with {need}={as_driver(need)}: the driver stops at its guard ("{msg}")')
            else:
                notes.append(f'driver guard holds: {g}=1 needs {need}=1')
    shells = {drv, os.path.join(root, 'repro/lib_step.sh')}
    shells |= {os.path.join(root, s['script']) for s in steps if s['interp'] == 'bash'}
    for sh in sorted(shells):
        r = subprocess.run(['bash', '-n', sh], capture_output=True, text=True)
        rel = os.path.relpath(sh, root)
        if r.returncode:
            err(errors, f'bash -n {rel}: {r.stderr.strip()}')
        else:
            notes.append(f'bash -n ok: {rel}')
    fp = os.path.join(root, 'repro/fetch_inputs.md')
    fetch_md = open(fp).read() if os.path.exists(fp) else ''
    if not fetch_md:
        err(errors, 'repro/fetch_inputs.md missing')
    check_steps(steps, root, fetch_md, errors, notes)
    check_glacier(steps, root, env, errors, notes)
    check_records(steps, root, env, errors, notes)
    check_deployed(steps, root, env, errors, notes)
    check_kernels(root, env, errors, notes)
    path_hits, key_hits = scan_repro(root, errors, notes)
    if not a.no_table:
        env0, _ = read_assignments(text, {})   # the table shows the driver's defaults, whatever this check overrode
        steps0 = parse_steps(text, env0, [], gates)
        for s in steps0:
            s['script_root'] = from_root(s['script'], s['cwd'])
        write_table(steps0, root, env0, notes)
    for n in notes:
        print('ok  ', n)
    for e in errors:
        print('FAIL', e)
    print(f'RESULT: {len(errors)} errors, {len(steps)} steps')
    sys.exit(1 if errors else 0)


if __name__ == '__main__':
    main()
