"""Read the 2026-10-27 leaderboard results (kaggle CLI submission list) and derive the calibration quantities, next to the predictions
written beforehand (work/predict_1027.log): real class-3 gen-only MRR (v10hgen / class-3 share), real/CV ratio for class3R (CV gen-only
class3R of v10 from src_v10/genonly_c3.py) and the implied e3R, the A/B effects v10h - v10hnodb (database-edit generator), v10hea - v10h
(all-data encoder), v10h - v10ng (hedged generation) and v10ng - v8ng / v10h - v9h (progress).
Usage: python read_lb_1027.py [--share3 0.47] [--cv_c3r_genonly X]"""
import csv, subprocess, argparse, re
p = argparse.ArgumentParser()
p.add_argument('--share3', type=float, default=0.47, help='class-3 share of the test (probe-implied 0.47-0.50)')
p.add_argument('--cv_c3r_genonly', type=float, default=0.0, help='CV gen-only class3R (reweighted) of v10; read from predict_1027.log if 0')
a = p.parse_args()
out = subprocess.run(['/home/chi-pc/casmi/.venv/bin/kaggle', 'competitions', 'submissions', '-c', 'enveda-CASMI26-molecule-id-mass-spectra', '-v'],
                     capture_output=True, text=True, timeout=180).stdout
rows = list(csv.DictReader(out.splitlines()))
sc = {}
for r in rows:
    d = r.get('description', ''); tag = d.split(':')[0].split()[0] if d else ''
    if tag and tag not in sc and 'COMPLETE' in r.get('status', ''):
        try:
            sc[tag] = float(r.get('publicScore') or 'nan')
        except ValueError:
            pass
for t in ['v10h', 'v10hgen', 'v10hea', 'v10hnodb', 'v10ng', 'v9h', 'v8ng']:
    print(f'{t:9s} public {sc.get(t, float("nan")):.4f}')
c3r = a.cv_c3r_genonly
if not c3r:
    try:
        for line in open('/home/chi-pc/casmi/work/predict_1027.log'):
            if line.startswith('v10 |'):
                m = re.search(r'class3R n=\d+ gen-only MRR [0-9.]+ reweighted ([0-9.]+)', line)
                c3r = float(m.group(1)) if m else 0.0
    except FileNotFoundError:
        pass
g = sc.get('v10hgen')
if g is not None:
    real = g / a.share3
    print(f'real class-3 gen-only MRR ~ {real:.4f} (v5gen: {0.024 / a.share3:.4f})')
    if c3r:
        print(f'CV gen-only class3R (v10) {c3r:.4f} -> real/CV ratio {real / c3r:.3f} (v5: 0.38) -> e3R = {a.share3 * real / c3r:.3f} (in use: 0.19)')
for nm, x, y in [('hedged generation (v10h - v10ng)', 'v10h', 'v10ng'), ('database-edit generator (v10h - v10hnodb)', 'v10h', 'v10hnodb'),
                 ('all-data encoder (v10hea - v10h)', 'v10hea', 'v10h'), ('progress (v10h - v9h)', 'v10h', 'v9h'), ('progress (v10ng - v8ng)', 'v10ng', 'v8ng')]:
    if x in sc and y in sc:
        print(f'{nm:45s} {sc[x] - sc[y]:+.4f}')
