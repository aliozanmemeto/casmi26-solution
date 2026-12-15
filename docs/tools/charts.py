# Generates docs/img/*.svg (light and dark) and prints the colour checks.
# Usage: python3 docs/tools/charts.py docs/img
import math, os, sys

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# Reference palette (dataviz skill, references/palette.md): slot 1 blue + chrome inks. Surfaces are GitHub's.
THEMES = {
    'light': dict(surface='#ffffff', ink='#191919', ink2='#666666', grid='#e7e7e7', axis='#c2c2c2', accent='#257de0', muted='#666666'),
    'dark':  dict(surface='#0d1117', ink='#efefef', ink2='#9c9c9c', grid='#30363d', axis='#484f58', accent='#338ced', muted='#9c9c9c'),
}

# ---------- colour checks (contrast, OKLab distance, CVD simulation) ----------
def srgb_to_lin(c):
    c /= 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
def hex_rgb(h):
    h = h.lstrip('#'); return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
def lum(h):
    r, g, b = (srgb_to_lin(c) for c in hex_rgb(h)); return 0.2126 * r + 0.7152 * g + 0.0722 * b
def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True); return (la + 0.05) / (lb + 0.05)
def lin_to_oklab(r, g, b):
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = (math.copysign(abs(x) ** (1 / 3), x) for x in (l, m, s))
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)
# Machado, Oliveira & Fernandes (2009), severity 1.0, applied to linear RGB
CVD = {
    'protan': [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    'deutan': [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    'tritan': [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}
def oklab(h, sim=None):
    rgb = [srgb_to_lin(c) for c in hex_rgb(h)]
    if sim:
        M = CVD[sim]; rgb = [max(0.0, min(1.0, sum(M[i][j] * rgb[j] for j in range(3)))) for i in range(3)]
    return lin_to_oklab(*rgb)
def de(a, b, sim=None):
    A, B = oklab(a, sim), oklab(b, sim); return 100 * math.dist(A, B)

print('colour checks (text >= 4.5:1, marks >= 3:1; pair dE >= 15 normal, >= 8 CVD):')
for name, t in THEMES.items():
    row = [f"{name}: accent {contrast(t['accent'], t['surface']):.2f}:1", f"muted {contrast(t['muted'], t['surface']):.2f}:1",
           f"ink {contrast(t['ink'], t['surface']):.2f}:1", f"ink2 {contrast(t['ink2'], t['surface']):.2f}:1",
           f"pair dE normal {de(t['accent'], t['muted']):.1f}"]
    row += [f"{s} {de(t['accent'], t['muted'], s):.1f}" for s in CVD]
    print('  ' + ', '.join(row))

# ---------- helpers ----------
def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
def text(x, y, s, size=13, fill='#000', anchor='start', weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>'
def fmt(v, signed=False, nd=3):
    s = f'{abs(v):.{nd}f}'
    if v < 0: return '−' + s
    return ('+' + s) if signed and v > 0 else s

def svg_wrap(w, h, body, t, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="{esc(title)}" font-family="{FONT}">\n<title>{esc(title)}</title>\n'
            f'<rect width="{w}" height="{h}" rx="8" fill="{t["surface"]}"/>\n' + '\n'.join(body) + '\n</svg>\n')

# ---------- chart 1: public vs private score per kernel ----------
KERNELS = [  # (label, public, private, note)
    ('v13t', .461, .387, ''), ('v13tan', .470, .390, ''), ('v13tap', .475, .400, 'final'), ('v13tab', .474, .405, ''),
    ('v13tabr', .474, .405, ''), ('v13tabra', .473, .402, ''), ('v13tabrf', .473, .404, ''), ('v13tabrfs', .473, .404, ''),
    ('v13tabrfg', .469, .398, 'final'), ('Rebuild of v13tabrfg', .455, .428, 'new seeds'),
]
def chart_scores(t, title):
    W, L, R = 820, 280, 40          # width, left edge of plot, right margin
    top, rowh = 108, 34
    H = top + rowh * len(KERNELS) + 64
    x0, x1 = 0.38, 0.48
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    b = [text(24, 34, title, 17, t['ink'], weight=600),
         text(24, 56, 'Ten kernels of our final lineage. The public board kept them within 0.020 of each other;', 13, t['ink2']),
         text(24, 74, 'the private board scored the rebuild highest and our two finals near the bottom.', 13, t['ink2'])]
    # legend
    lx = L
    b.append(f'<circle cx="{lx + 6}" cy="92" r="5" fill="{t["surface"]}" stroke="{t["muted"]}" stroke-width="2"/>')
    b.append(text(lx + 18, 96.5, 'Public leaderboard', 13, t['ink2']))
    b.append(f'<circle cx="{lx + 166}" cy="92" r="5.5" fill="{t["accent"]}"/>')
    b.append(text(lx + 178, 96.5, 'Private leaderboard (final standings)', 13, t['ink2']))
    plot_top, plot_bot = top, top + rowh * len(KERNELS)
    for k in range(6):  # gridlines and ticks .38 .. .48
        v = x0 + k * 0.02; x = X(v)
        b.append(f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{plot_bot}" stroke="{t["grid"]}" stroke-width="1"/>')
        b.append(text(x, plot_bot + 20, f'{v:.2f}', 12, t['ink2'], 'middle'))
    b.append(text((L + W - R) / 2, plot_bot + 44, 'Score (mean reciprocal rank at 25)', 12, t['ink2'], 'middle'))
    for i, (lab, pub, prv, note) in enumerate(KERNELS):
        y = top + rowh * i + rowh / 2
        if i == len(KERNELS) - 1:
            b.append(f'<line x1="24" y1="{y - rowh / 2:.1f}" x2="{W - R}" y2="{y - rowh / 2:.1f}" stroke="{t["axis"]}" stroke-width="1"/>')
        b.append(text(24, y + 4.5, lab, 13, t['ink'], weight=600 if note else 400))
        if note:
            b.append(text(L - 12, y + 4.5, note, 12, t['ink2'], 'end'))
        b.append(f'<line x1="{X(prv):.1f}" y1="{y:.1f}" x2="{X(pub):.1f}" y2="{y:.1f}" stroke="{t["axis"]}" stroke-width="1.5"/>')
        b.append(f'<circle cx="{X(pub):.1f}" cy="{y:.1f}" r="5" fill="{t["surface"]}" stroke="{t["muted"]}" stroke-width="2"/>')
        b.append(f'<circle cx="{X(prv):.1f}" cy="{y:.1f}" r="7.5" fill="{t["surface"]}"/>')   # 2px surface ring
        b.append(f'<circle cx="{X(prv):.1f}" cy="{y:.1f}" r="5.5" fill="{t["accent"]}"/>')
        if note:  # selective direct labels: finals and the rebuild
            b.append(text(X(prv) - 12 if prv < pub else X(prv) + 12, y + 4.5, fmt(prv), 12, t['ink'], 'end' if prv < pub else 'start', 600))
            b.append(text(X(pub) + 12, y + 4.5, fmt(pub), 12, t['ink2']))
    return svg_wrap(W, H, b, t, title)

# ---------- chart 2: rebuild minus production ----------
ROWS = [  # (label, sublabel, delta, lo, hi)
    ('CV board, view F', '95% CI from a structure bootstrap', -0.00068, -0.00389, 0.00265),
    ('CV board, view O', '95% CI from a structure bootstrap', 0.00030, -0.00275, 0.00361),
    ('Public leaderboard', 'one submission each, no interval', 0.455 - 0.469, None, None),
    ('Private leaderboard', 'one submission each, no interval', 0.428 - 0.398, None, None),
]
def chart_rebuild(t, title):
    W, L, R = 820, 270, 40
    top, rowh = 116, 46
    H = top + rowh * len(ROWS) + 66
    x0, x1 = -0.02, 0.035
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    b = [text(24, 34, title, 17, t['ink'], weight=600),
         text(24, 56, 'Same code and data, every model retrained with new seeds. Our CV board could not tell the two', 13, t['ink2']),
         text(24, 74, 'apart; a single leaderboard submission of each moved by −0.014 (public) and +0.030 (private).', 13, t['ink2'])]
    plot_top, plot_bot = top, top + rowh * len(ROWS)
    for k in range(6):
        v = -0.02 + 0.01 * k; x = X(v)
        b.append(f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{plot_bot}" stroke="{t["grid"]}" stroke-width="1"/>')
        b.append(text(x, plot_bot + 20, '0' if abs(v) < 1e-12 else fmt(round(v, 2), True), 12, t['ink2'], 'middle'))
    b.append(text((L + W - R) / 2, plot_bot + 44, 'Rebuild minus production (score)', 12, t['ink2'], 'middle'))
    xz = X(0)
    b.append(f'<line x1="{xz:.1f}" y1="{plot_top - 6}" x2="{xz:.1f}" y2="{plot_bot}" stroke="{t["ink2"]}" stroke-width="1.5" stroke-dasharray="6 4"/>')
    b.append(text(xz + 6, plot_top - 8, 'no difference', 12, t['ink2']))
    for i, (lab, sub, d, lo, hi) in enumerate(ROWS):
        y = top + rowh * i + rowh / 2 + 4
        b.append(text(24, y - 2, lab, 13, t['ink'], weight=600))
        b.append(text(24, y + 14, sub, 12, t['ink2']))
        if lo is not None:
            b.append(f'<line x1="{X(lo):.1f}" y1="{y:.1f}" x2="{X(hi):.1f}" y2="{y:.1f}" stroke="{t["accent"]}" stroke-width="2" stroke-linecap="round"/>')
            for e in (lo, hi):
                b.append(f'<line x1="{X(e):.1f}" y1="{y - 6:.1f}" x2="{X(e):.1f}" y2="{y + 6:.1f}" stroke="{t["accent"]}" stroke-width="2" stroke-linecap="round"/>')
        b.append(f'<circle cx="{X(d):.1f}" cy="{y:.1f}" r="7.5" fill="{t["surface"]}"/>')
        b.append(f'<circle cx="{X(d):.1f}" cy="{y:.1f}" r="5.5" fill="{t["accent"]}"/>')
        lab_v = f'{fmt(d, True)}' if lo is None else f'{fmt(d, True, 4)} [{fmt(lo, True, 4)}, {fmt(hi, True, 4)}]'
        if lo is None:
            ax = X(d) + 12 if d > 0 else X(d) - 12
            b.append(text(ax, y + 4.5, lab_v, 12, t['ink'], 'start' if d > 0 else 'end', 600))
        else:
            b.append(text(X(hi) + 12, y + 4.5, lab_v, 12, t['ink'], 'start', 600))
    return svg_wrap(W, H, b, t, title)

for mode, t in THEMES.items():
    open(os.path.join(OUT, f'scores-{mode}.svg'), 'w').write(chart_scores(t, 'Public and private score of each submitted kernel'))
    open(os.path.join(OUT, f'rebuild-{mode}.svg'), 'w').write(chart_rebuild(t, 'Clean-room rebuild against production'))
print('wrote', sorted(os.listdir(OUT)))
