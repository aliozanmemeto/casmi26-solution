"""Apply the pre-registered 10-28 read-out rules (work/predict_1028.log; RESULTS 'Pre-registered reading of the 10-28 library-trust
probes' + 2026-10-27 amendments) to the leaderboard scores. Scores are read from `kaggle competitions submissions` (descriptions start
with the tag) or passed explicitly: python read_lb_1028.py [v11h=0.455 v10nglp=... ...]"""
import sys, subprocess, re
os_tags = ['v11h', 'v10nglp', 'v10nglm', 'v11h0', 'v11gen']
S = {}
for a in sys.argv[1:]:
    k, v = a.split('='); S[k] = float(v)
if not S:
    out = subprocess.run(['/home/chi-pc/casmi/.venv/bin/kaggle', 'competitions', 'submissions', '-c', 'enveda-CASMI26-molecule-id-mass-spectra'],
                         capture_output=True, text=True, timeout=120).stdout
    for line in out.splitlines():
        if '2026-10-28' not in line:
            continue
        m = re.search(r'2026-10-28\S*\s+\S+\s+(\w+)[: ]', line)
        sc = re.findall(r'COMPLETE\s+([0-9.]+)', line)
        if m and sc:
            S[m.group(1)] = float(sc[0])
print('scores:', S)
V10NG, V10H = 0.442, 0.447
if 'v11h' in S:
    x = S['v11h']; print(f"1. v11h {x:.3f}: predicted 0.455, band [0.435, 0.475] -> {'inside' if 0.435 <= x <= 0.475 else 'OUTSIDE'}; vs v10h {x - V10H:+.3f} (expected +0.0079 [+0.0041, +0.0121])")
if 'v11h' in S and 'v11h0' in S:
    d = S['v11h'] - S['v11h0']
    print(f"2. v11h - v11h0 = {d:+.3f} (expected +0.0049 [+0.0025, +0.0074]; paired SE ~0.006-0.007) -> "
          f"{'REVERT the source prior (rule: < -0.010)' if d < -0.010 else 'keep the packaged per-source hedge + source prior'}")
if 'v11gen' in S:
    g = S['v11gen']
    print(f"3. v11gen {g:.3f}: predictions R 0.0270 / N 0.0289 (SE ~0.015) -> {'GENERATION FAILURE FLAG (< 0.010)' if g < 0.010 else 'generation OK'}; "
          f"second real class-3 point with v10hgen 0.026 -> update the e3 posterior (work/tools/abc, caches need rebuilding)")
if 'v10nglp' in S and 'v10nglm' in S:
    dp, dm = S['v10nglp'] - V10NG, S['v10nglm'] - V10NG
    import numpy as np
    k1, k2 = np.linalg.solve(np.array([[0.00292, -0.00719], [-0.00613, 0.00413]]), np.array([dp, dm]))
    if dp > 0.005 and dm < -0.005:
        br = 'class-1 truths displaced on the real test -> positive library offset (cap +0.25 SD, transfer factor 1.0-1.1)'
    elif dm > 0.005 and dp < -0.005:
        br = 'library look-alikes displace class-2 truths -> negative library offset (cap -0.25 SD)'
    elif dp <= 0 and dm <= 0:
        br = 'arbitration calibrated -> keep offset 0'
    elif dp > 0 and dm > 0:
        br = 'both > 0 -> treat as noise, re-test once before acting'
    else:
        br = 'no branch applies -> keep offset 0 (amendment 2026-10-27)'
    print(f"4. library trust: d+ = {dp:+.3f}, d- = {dm:+.3f} (CV expected -0.0043 / -0.0020; paired noise ~0.006 each) | k1 {k1:+.2f}, k2 {k2:+.2f} -> {br}")
