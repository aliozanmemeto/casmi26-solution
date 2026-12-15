"""Shared chemistry constants and helpers (masses, adducts, formula parsing)."""
import re
import numpy as np

ELECTRON = 0.000548579909
PROTON = 1.007276466621
MONO = {
    'H': 1.00782503207, 'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100,
    'P': 30.97376163, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
    'Na': 22.9897692809, 'K': 38.96370668, 'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213,
    'As': 74.9215965, 'Fe': 55.9349375, 'Co': 58.933195, 'Cu': 62.9295975, 'Zn': 63.9291422,
    'Mg': 23.9850417, 'Ca': 39.96259098, 'Al': 26.98153863, 'Sn': 119.9021947, 'Hg': 201.970643,
    'Pt': 194.9647911, 'Li': 7.01600455, 'Mn': 54.9380451, 'Ni': 57.9353429, 'Cr': 51.9405075,
    'Ge': 73.9211778, 'Te': 129.9062244, 'Sb': 120.9038157, 'Bi': 208.9803987, 'Gd': 157.9241039,
    'Ti': 47.9479463, 'V': 50.9439595, 'Mo': 97.9054082, 'W': 183.9509312, 'Ru': 101.9043493,
    'Rh': 102.905504, 'Pd': 105.903486, 'Ag': 106.905097, 'Au': 196.9665687, 'Tl': 204.9744275,
    'Pb': 207.9766521, 'Cd': 113.9033585, 'Zr': 89.9047044, 'Ba': 137.9052472, 'Sr': 87.9056121,
    'Cs': 132.905451933, 'Rb': 84.911789738, 'Ga': 68.9255736, 'In': 114.903878, 'Be': 9.0121822,
    'U': 238.0507882, 'Th': 232.0380553, 'D': 2.01410177812,
}
H2O = 2 * MONO['H'] + MONO['O']
NH3 = MONO['N'] + 3 * MONO['H']
# Neutral-mass shifts: ion_mz = (M * mult + shift) / |z|
ADDUCTS = {
    '[M+H]+':        (1, MONO['H'] - ELECTRON, 1),
    '[M+NH4]+':      (1, NH3 + MONO['H'] - ELECTRON, 1),
    '[M-H2O+H]+':    (1, -H2O + MONO['H'] - ELECTRON, 1),
    '[M-2H2O+H]+':   (1, -2 * H2O + MONO['H'] - ELECTRON, 1),
    '[M+Na]+':       (1, MONO['Na'] - ELECTRON, 1),
    '[M+K]+':        (1, MONO['K'] - ELECTRON, 1),
    '[M-H]-':        (1, -MONO['H'] + ELECTRON, -1),
    '[M-H2O-H]-':    (1, -H2O - MONO['H'] + ELECTRON, -1),
    '[M+CH2O2-H]-':  (1, MONO['C'] + 2 * MONO['H'] + 2 * MONO['O'] - MONO['H'] + ELECTRON, -1),
    '[M+Cl]-':       (1, MONO['Cl'] + ELECTRON, -1),
    # extra (train only)
    '[2M+Na]+':      (2, MONO['Na'] - ELECTRON, 1),
    '[2M+H]+':       (2, MONO['H'] - ELECTRON, 1),
    '[2M-H]-':       (2, -MONO['H'] + ELECTRON, -1),
    '[M+C2H4O2-H]-': (1, 2 * MONO['C'] + 4 * MONO['H'] + 2 * MONO['O'] - MONO['H'] + ELECTRON, -1),
    '[M]+':          (1, -ELECTRON, 1),
    '[M-H2O]+':      (1, -H2O - ELECTRON, 1),
    '[M+2H]2+':      (1, 2 * (MONO['H'] - ELECTRON), 2),
}
TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
_FORM_RE = re.compile(r'([A-Z][a-z]?)(\d*)')


def parse_formula(f):
    """'C6H12O6' -> {'C':6,'H':12,'O':6}. Ignores charge signs."""
    out = {}
    if not isinstance(f, str):
        return out
    f = re.sub(r'[+-]\d*$', '', f.strip())   # trailing charge with its count: 'C2H10N2+2' -> 'C2H10N2' (was parsed as N22), '[X]2+' -> '[X]2'
    f = re.sub(r'^\[(.*)\]\d*$', r'\1', f)    # '[X]2' -> 'X'
    f = f.replace('+', '').replace('-', '')
    for el, n in _FORM_RE.findall(f):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def heavy_key(f):
    """Heavy-atom composition of a formula string ('C8H21NO6P+', '[C8H21NO6P]+' and 'C8H20NO6P' -> 'C8N1O6P1'). The metric's
    InChIKey first block ignores protonation and charge, so metric-identity labels must consider every candidate whose heavy atoms
    match the truth's (the exact formula misses e.g. a zwitterion row of a protonated-cation truth)."""
    return ''.join(f'{e}{n}' for e, n in sorted(parse_formula(f).items()) if e != 'H')


def formula_mass(f):
    """Monoisotopic mass of a formula; NaN if it contains an element without a mass entry."""
    d = parse_formula(f) if isinstance(f, str) else f
    if not d or any(e not in MONO for e in d):
        return float('nan')
    return sum(MONO[e] * n for e, n in d.items())


def ion_mz(neutral_mass, adduct):
    mult, shift, z = ADDUCTS[adduct]
    return (neutral_mass * mult + shift) / abs(z)


def neutral_mass(precursor_mz, adduct):
    mult, shift, z = ADDUCTS[adduct]
    return (precursor_mz * abs(z) - shift) / mult
