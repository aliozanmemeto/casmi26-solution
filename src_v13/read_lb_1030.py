"""Apply the pre-registered 10-30 read-out rules (work/predict_1030.log: the 05:02 v13rnd amendment, P1 v13qvend with the 05:04 wording
correction, P2 v11hnolobs, joint reading) to the leaderboard scores. Written 2026-10-28 ~10:30 CET, before any of these scores exists.
All thresholds compared in INTEGER milli-units (audit R18). Needs the 10-29 scores of v13q, v13qgen and v11hnolib as well. Scores come
from `kaggle competitions submissions` (descriptions start with the tag) or explicitly: python read_lb_1030.py [v13rnd=0.43 ...]."""
import sys, subprocess, re
TAGS = {'2026-10-29': ['v13q', 'v13qgen', 'v11hnolib'], '2026-10-30': ['v13rnd', 'v13qvend', 'v11hnolobs']}
S = {}
for a in sys.argv[1:]:
    k, v = a.split('='); S[k] = float(v)
if not S:
    out = subprocess.run(['/home/chi-pc/casmi/.venv/bin/kaggle', 'competitions', 'submissions', '-c', 'enveda-CASMI26-molecule-id-mass-spectra'],
                         capture_output=True, text=True, timeout=120).stdout
    for line in out.splitlines():
        for day, tags in TAGS.items():
            if day not in line:
                continue
            m = re.search(day + r'\S*\s+\S+\s+(\w+)[: ]', line)
            sc = re.findall(r'COMPLETE\s+([0-9.]+)', line)
            if m and sc and m.group(1) in tags:
                S[m.group(1)] = float(sc[0])
print('scores:', S)
mil = lambda x: int(round(x * 1000))
read = {}
# 1. v13rnd (D2, documentation-free stage B) vs v13q: a world measurement, never an adoption
if 'v13rnd' in S and 'v13q' in S:
    void = 'v13qgen' not in S or mil(S['v13qgen']) <= 10
    D = mil(S['v13rnd']) - mil(S['v13q'])
    if void:
        print(f"1. v13rnd - v13q = {D / 1000:+.3f}: VOID (v13qgen {S.get('v13qgen')} <= 0.010 or missing: generation-confounded)")
    else:
        w = 'VENDOR-WORLD evidence (LR V:O 13.6) -> run the vendor-boost confirmation arm B1' if D <= -25 else 'ISOLATION-WORLD evidence (LR O:V 11.0) -> keep J_obs / C2mix'
        extra = ' | also >= +0.010: documentation misleads (recorded, no action without a CV-backed candidate)' if D >= 10 else ''
        print(f"1. v13rnd - v13q = {D / 1000:+.3f} (vendor world mu -0.048 sd 0.017; isolation mu -0.004 sd 0.014) -> {w}{extra}")
        read['rnd'] = 'V' if D <= -25 else 'O'
# 2. P1 v13qvend: S = 0.0007 + 0.946 x s2 x f
if 'v13qvend' in S:
    s = mil(S['v13qvend'])
    if 'v11hnolib' in S and s > mil(S['v11hnolib']) + 50:
        print(f"2. v13qvend {S['v13qvend']:.3f}: VOID (S > LB(v11hnolib) {S['v11hnolib']:.3f} + 0.05)")
    else:
        z = 'KILL the vendor-prior line' if s < 70 else ('PARK' if s < 130 else ('BUILD at half strength (v_np 0.5, v_bio 0.25 SD)' if s < 200 else 'BUILD at full strength (v_np 1, v_bio 0.5 SD)'))
        M = (S['v13qvend'] - 0.0007) / 0.946
        print(f"2. v13qvend S {S['v13qvend']:.3f} -> {z}; implied s2 x f = {M:.3f} (f at s2 0.33 / 0.36 / 0.45: {M / 0.33:.2f} / {M / 0.36:.2f} / {M / 0.45:.2f}); "
              f"every BUILD passes CV / pp gates before packaging. Commit validity checked 10-28 (flag md5 f0c072f6, kept rows 4 > 0).")
        read['vend'] = 'V' if s >= 130 else ('O' if s < 70 else '?')
# 3. P2 v11hnolobs: R = LB(v11hnolobs) / LB(v11hnolib), w_hat by linear interpolation of the calibration R(w)
if 'v11hnolobs' in S and 'v11hnolib' in S:
    nl, no = mil(S['v11hnolib']), mil(S['v11hnolobs'])
    if not (230 <= nl <= 320) or no <= 0:
        print(f"3. v11hnolobs {S['v11hnolobs']:.3f}: INVALID (v11hnolib {S['v11hnolib']:.3f} outside [0.23, 0.32] or S_obs = 0)")
    else:
        Rm = int(round(1000 * no / nl))
        W = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]; RC = [33, 219, 413, 616, 828, 1049]
        if Rm <= RC[0]:
            w = 0.0
        elif Rm >= RC[-1]:
            w = 1.0 + (Rm - RC[-1]) / (RC[-1] - RC[-2]) * 0.2
        else:
            i = max(j for j in range(5) if RC[j] <= Rm)
            w = W[i] + (Rm - RC[i]) / (RC[i + 1] - RC[i]) * 0.2
        wm = int(round(w * 1000))
        if wm >= 880 or Rm > 1150:
            z = 'K2 documentation-demotion test (k0c_voi_v13q.py; adopt only on its cross-fitted gate)'
        elif 300 <= wm <= 800:
            z = 'documentation-prior line CLOSED for good'
        elif wm <= 250:
            z = 'obscurity demotion CLOSED'
        else:
            z = 'between rule bands (no action)'
        print(f"3. v11hnolobs {S['v11hnolobs']:.3f} / v11hnolib {S['v11hnolib']:.3f} = R {Rm / 1000:.3f} -> w_hat {w:.2f} (SD 0.04-0.09) -> {z}; "
              f"TM class-2 term from now: {min(max(w, 0.0), 1.0):.2f} x dC2obs + {1 - min(max(w, 0.0), 1.0):.2f} x dC2doc (w clipped to [0, 1])")
        read['obs'] = w
# joint reading on the vendor axis (v13rnd and v13qvend): conflicts -> no action, re-test
if 'rnd' in read and 'vend' in read:
    a, b = read['rnd'], read['vend']
    j = 'CONSISTENT' if a == b else ('one read inconclusive (PARK band): follow the decisive read only if its rule says so' if '?' in (a, b) else 'CONFLICT -> no action on the vendor axis, re-test')
    print(f"joint vendor axis: v13rnd {a} | v13qvend {b} -> {j}")
print('Validity: every reading is void for a kernel whose commit failed work/submit_guarded.sh (see work/submit_guarded_<tag>.log).')
