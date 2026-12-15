"""Apply the pre-registered 10-29 read-out rules (work/predict_1029.log, including the 10-27 23:44 correction and the 10-28 amendments:
three-zone cross-class rule, generation-less null, v13q / v13qgen / v13qng predictions) to the leaderboard scores. All thresholds are
compared in INTEGER milli-units (audit R18: the 10-28 script compared floats against strict thresholds). Scores are read from
`kaggle competitions submissions` (descriptions start with the tag) or passed explicitly: python read_lb_1029.py [v13q=0.457 ...]."""
import sys, subprocess, re
TAGS = ['v11hlib', 'v11hnolib', 'v13q', 'v13qgen', 'v13qng']
S = {}
for a in sys.argv[1:]:
    k, v = a.split('='); S[k] = float(v)
if not S:
    out = subprocess.run(['/home/chi-pc/casmi/.venv/bin/kaggle', 'competitions', 'submissions', '-c', 'enveda-CASMI26-molecule-id-mass-spectra'],
                         capture_output=True, text=True, timeout=120).stdout
    for line in out.splitlines():
        if '2026-10-29' not in line:
            continue
        m = re.search(r'2026-10-29\S*\s+\S+\s+(\w+)[: ]', line)
        sc = re.findall(r'COMPLETE\s+([0-9.]+)', line)
        if m and sc and m.group(1) in TAGS:
            S[m.group(1)] = float(sc[0])
print('scores:', S)
mil = lambda x: int(round(x * 1000))   # all comparisons below in integer milli-units
V11H = 0.437                            # 10-28, most likely generation-less (v11gen 0.000)
if 'v11hlib' in S:
    x = mil(S['v11hlib']); print(f"1. v11hlib {S['v11hlib']:.3f}: predicted 0.162, band [0.140, 0.190] -> {'inside' if 140 <= x <= 190 else 'OUTSIDE'}")
if 'v11hnolib' in S:
    x = mil(S['v11hnolib']); print(f"2. v11hnolib {S['v11hnolib']:.3f}: predicted 0.258 (share2 0.33) / 0.281 (0.36), band [0.230, 0.320] -> "
                                   f"{'inside' if 230 <= x <= 320 else 'OUTSIDE'}")
if 'v11hlib' in S and 'v11hnolib' in S:
    L = mil(S['v11hlib']) + mil(S['v11hnolib']) - mil(V11H)
    zone = 'CV-LIKE' if L <= 36 else ('EXCESS' if L > 46 else 'INCONCLUSIVE')
    print(f"3. cross-class L = lib + nolib - v11h(0.437, generation-less) = {L / 1000:+.3f} -> {zone} (generation-less null mean 0.019-0.021, SD 0.009; "
          f"amendment 2 of 10-28: no lever re-prioritised from an inconclusive L)")
G = S.get('v13qgen')
if G is not None:
    g = mil(G)
    band = 'SYSTEMATIC HIDDEN-GENERATION FAILURE -> no v13q-based final until fixed' if g <= 2 else ('inconclusive (possibly partial)' if g < 10 else 'hidden generation completed')
    print(f"4. v13qgen {G:.3f}: expected 0.026-0.030 (SE ~0.012) -> {band}")
if 'v13q' in S:
    q = mil(S['v13q'])
    note = 'first suspect lost / partial hidden generation (read with v13qgen), then parity / runtime' if q <= 440 else 'consistent with completed generation'
    print(f"5. v13q {S['v13q']:.3f}: expected 0.457-0.460, band [0.430, 0.490] -> {'inside' if 430 <= q <= 490 else 'OUTSIDE'}; vs v11h {S['v13q'] - V11H:+.3f} "
          f"(expected +0.020: generation +0.018, models +0.003) -> {note}")
if 'v13q' in S and 'v13qng' in S:
    D = mil(S['v13q']) - mil(S['v13qng'])
    rd = 'generation net positive as CV says (keep the hedge)' if D >= 8 else ('generated candidates do not pay net of displacement -> re-calibrate the hedge upward' if D <= 0 else 'inconclusive')
    e3 = (D / 1000 + 0.005) / 0.226
    print(f"6. D = v13q - v13qng = {D / 1000:+.3f} (CV-implied +0.006 / +0.019 / +0.037 at e3 0.05 / 0.105 / 0.187) -> {rd}; implied e3 ~ {e3:.3f}")
    if G is not None and mil(G) > 2:
        print(f"   displacement ~ 0.67 x v13qgen - D = {0.67 * G - D / 1000:+.4f} (CV 0.005)")
print('Validity: every reading is void for a kernel whose commit failed work/submit_guarded.sh (see work/submit_guarded_<tag>.log).')
