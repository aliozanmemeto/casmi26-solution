"""Formula-changing structure edits for novel-candidate generation: add or remove a common natural-product substituent
(methyl, hydroxy, acetyl, glycosyl, acyl, prenyl, sulfate, halogen, ...) or add/remove H2, applied to a parent structure
(e.g. a spectral analog) so that the product's mass matches the query."""
import os
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

# name: (substituent SMILES, attachment = atom 0, target elements, aromatic-only targets for C)
GROUPS = {
    'methyl': ('C', 'ONC', False),
    'hydroxy': ('O', 'C', False),
    'amino': ('N', 'C', True),
    'methoxy': ('OC', 'C', True),
    'ethyl': ('CC', 'ON', False),
    'acetyl': ('C(C)=O', 'ON', False),
    'malonyl': ('C(=O)CC(=O)O', 'O', False),
    'prenyl': ('CC=C(C)C', 'OC', True),
    'hexosyl': ('C1OC(CO)C(O)C(O)C1O', 'OC', True),
    'deoxyhexosyl': ('C1OC(C)C(O)C(O)C1O', 'O', False),
    'pentosyl': ('C1OCC(O)C(O)C1O', 'O', False),
    'glucuronyl': ('C1OC(C(=O)O)C(O)C(O)C1O', 'O', False),
    'coumaroyl': ('C(=O)C=Cc1ccc(O)cc1', 'O', False),
    'caffeoyl': ('C(=O)C=Cc1ccc(O)c(O)c1', 'O', False),
    'feruloyl': ('C(=O)C=Cc1ccc(O)c(OC)c1', 'O', False),
    'galloyl': ('C(=O)c1cc(O)c(O)c(O)c1', 'O', False),
    'benzoyl': ('C(=O)c1ccccc1', 'O', False),
    'sulfo': ('S(=O)(=O)O', 'O', False),
    'chloro': ('Cl', 'C', True),
    'bromo': ('Br', 'C', True),
    'fluoro': ('F', 'C', True),
}
GROUPS_V2 = {   # generator version 2 additions (appended, so version-1 edit ids are unchanged)
    'sinapoyl': ('C(=O)C=Cc1cc(OC)c(O)c(OC)c1', 'O', False),
    'cinnamoyl': ('C(=O)C=Cc1ccccc1', 'O', False),
    'vanilloyl': ('C(=O)c1ccc(O)c(OC)c1', 'O', False),
    'hydroxybenzoyl': ('C(=O)c1ccc(O)cc1', 'O', False),
    'tigloyl': ('C(=O)C(C)=CC', 'O', False),
    'isobutyryl': ('C(=O)C(C)C', 'O', False),
    'butyryl': ('C(=O)CCC', 'O', False),
    'isovaleryl': ('C(=O)CC(C)C', 'O', False),
    'methylbutyryl': ('C(=O)C(C)CC', 'O', False),
    'carboxy': ('C(=O)O', 'C', True),
    'geranyl': ('CC=C(C)CCC=C(C)C', 'OC', True),
}
GEN_VERSION = int(os.environ.get('GEN_VERSION', '1'))
GROUPS_V1 = list(GROUPS)
if GEN_VERSION >= 2:
    GROUPS.update(GROUPS_V2)
_GMOL = {k: Chem.MolFromSmiles(v[0]) for k, v in GROUPS.items()}


def _comp_of_group(m):
    """Composition of the substituent radical (attachment atom loses one H)."""
    c = {}
    for a in m.GetAtoms():
        c[a.GetSymbol()] = c.get(a.GetSymbol(), 0) + 1
        c['H'] = c.get('H', 0) + a.GetTotalNumHs()
    c['H'] -= 1
    return frozenset((k, v) for k, v in c.items() if v)


GROUP_COMP = {k: _comp_of_group(m) for k, m in _GMOL.items()}
COMP_GROUP = {}
for k, v in GROUP_COMP.items():
    COMP_GROUP.setdefault(v, k)
MONO = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100, 'P': 30.97376163,
        'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473}
H_MASS = MONO['H']
# mass change of the parent when the group is added (substituent replaces one H)
DELTA = {k: sum(MONO[e] * n for e, n in GROUP_COMP[k]) - H_MASS for k in GROUPS}
DELTA_H2 = 2 * H_MASS


def _side(mol, start, block):
    seen = {start}; stack = [start]
    while stack:
        a = stack.pop()
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            k = nb.GetIdx()
            if k != block and k not in seen:
                seen.add(k); stack.append(k)
    return seen


def _finish(m2, seen, res):
    try:
        Chem.SanitizeMol(m2)
        s = Chem.MolToSmiles(m2)
    except Exception:
        return
    if s not in seen:
        seen.add(s); res.append(s)


def add_group(mol, name, seen, res, H):
    gm = _GMOL[name]; _, elems, arom_only = GROUPS[name]
    n0 = mol.GetNumAtoms()
    for a in mol.GetAtoms():
        t = a.GetIdx()
        if H[t] < 1 or a.GetSymbol() not in elems or (arom_only and a.GetSymbol() == 'C' and not a.GetIsAromatic()):
            continue
        rw = Chem.RWMol(Chem.CombineMols(mol, gm))
        rw.AddBond(t, n0, Chem.BondType.SINGLE)
        at = rw.GetAtomWithIdx(t); at.SetNumExplicitHs(H[t] - 1); at.SetNoImplicit(True)
        _finish(rw.GetMol(), seen, res)


def remove_group(mol, name, seen, res, H):
    want = GROUP_COMP[name]
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for anchor, root in ((i, j), (j, i)):
            side = _side(mol, root, anchor)
            if len(side) > 16 or len(side) >= mol.GetNumAtoms() - 1:
                continue
            c = {}
            for k in side:
                s = mol.GetAtomWithIdx(k).GetSymbol(); c[s] = c.get(s, 0) + 1; c['H'] = c.get('H', 0) + H[k]
            if frozenset((k, v) for k, v in c.items() if v) != want:
                continue
            rw = Chem.RWMol(mol)
            at = rw.GetAtomWithIdx(anchor); at.SetNumExplicitHs(H[anchor] + 1); at.SetNoImplicit(True)
            for k in sorted(side, reverse=True):
                rw.RemoveAtom(k)
            _finish(rw.GetMol(), seen, res)


def change_h2(mol, sign, seen, res, H):
    """sign=+1: saturate one non-aromatic double bond (C=C, C=O, C=N); sign=-1: create one double bond between two H-bearing atoms."""
    for b in mol.GetBonds():
        if b.GetIsAromatic():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        si, sj = mol.GetAtomWithIdx(i).GetSymbol(), mol.GetAtomWithIdx(j).GetSymbol()
        if sign > 0 and b.GetBondType() == Chem.BondType.DOUBLE and {si, sj} <= {'C', 'O', 'N'}:
            newt, dh = Chem.BondType.SINGLE, 1
        elif sign < 0 and b.GetBondType() == Chem.BondType.SINGLE and H[i] >= 1 and H[j] >= 1 and {si, sj} <= {'C', 'O', 'N'} and 'C' in (si, sj):
            newt, dh = Chem.BondType.DOUBLE, -1
        else:
            continue
        rw = Chem.RWMol(mol)
        rw.GetBondWithIdx(b.GetIdx()).SetBondType(newt)
        for k in (i, j):
            at = rw.GetAtomWithIdx(k); at.SetNumExplicitHs(H[k] + dh); at.SetNoImplicit(True)
        _finish(rw.GetMol(), seen, res)


def epoxidize(mol, seen, res, H):
    """+O: non-aromatic C=C -> epoxide."""
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic() or b.GetBeginAtom().GetSymbol() != 'C' or b.GetEndAtom().GetSymbol() != 'C':
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        rw = Chem.RWMol(mol)
        rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
        o = rw.AddAtom(Chem.Atom(8))
        rw.AddBond(i, o, Chem.BondType.SINGLE); rw.AddBond(j, o, Chem.BondType.SINGLE)
        for k in (i, j):
            at = rw.GetAtomWithIdx(k); at.SetNumExplicitHs(H[k]); at.SetNoImplicit(True)
        _finish(rw.GetMol(), seen, res)


def hydrate(mol, sign, seen, res, H):
    """sign=+1: +H2O across a non-aromatic C=C (both orientations); sign=-1: -H2O from C(OH)-C(H) to C=C."""
    if sign > 0:
        for b in mol.GetBonds():
            if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic() or b.GetBeginAtom().GetSymbol() != 'C' or b.GetEndAtom().GetSymbol() != 'C':
                continue
            for i, j in ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), (b.GetEndAtomIdx(), b.GetBeginAtomIdx())):
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                o = rw.AddAtom(Chem.Atom(8)); rw.AddBond(i, o, Chem.BondType.SINGLE)
                ai, aj = rw.GetAtomWithIdx(i), rw.GetAtomWithIdx(j)
                ai.SetNumExplicitHs(H[i]); ai.SetNoImplicit(True)
                aj.SetNumExplicitHs(H[j] + 1); aj.SetNoImplicit(True)
                _finish(rw.GetMol(), seen, res)
        return
    for a in mol.GetAtoms():
        if a.GetSymbol() != 'O' or H[a.GetIdx()] != 1 or a.GetDegree() != 1:
            continue
        c = a.GetNeighbors()[0]
        if c.GetSymbol() != 'C' or c.GetIsAromatic():
            continue
        for nb in c.GetNeighbors():
            k = nb.GetIdx()
            if nb.GetSymbol() != 'C' or H[k] < 1 or nb.GetIsAromatic():
                continue
            bnd = mol.GetBondBetweenAtoms(c.GetIdx(), k)
            if bnd.GetBondType() != Chem.BondType.SINGLE:
                continue
            rw = Chem.RWMol(mol)
            rw.GetBondBetweenAtoms(c.GetIdx(), k).SetBondType(Chem.BondType.DOUBLE)
            ak = rw.GetAtomWithIdx(k); ak.SetNumExplicitHs(H[k] - 1); ak.SetNoImplicit(True)
            ac = rw.GetAtomWithIdx(c.GetIdx()); ac.SetNumExplicitHs(H[c.GetIdx()]); ac.SetNoImplicit(True)
            rw.RemoveAtom(a.GetIdx())
            _finish(rw.GetMol(), seen, res)


def methylenedioxy(mol, sign, seen, res, H):
    """sign=+1 (+C): two ortho aromatic OH -> O-CH2-O ring; sign=-1 (-C): O-CH2-O ring -> two OH."""
    if sign > 0:
        oh = {a.GetIdx(): a.GetNeighbors()[0].GetIdx() for a in mol.GetAtoms()
              if a.GetSymbol() == 'O' and H[a.GetIdx()] == 1 and a.GetDegree() == 1 and a.GetNeighbors()[0].GetIsAromatic()}
        items = list(oh.items())
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                (o1, c1), (o2, c2) = items[x], items[y]
                if mol.GetBondBetweenAtoms(c1, c2) is None:
                    continue
                rw = Chem.RWMol(mol)
                cm = rw.AddAtom(Chem.Atom(6))
                rw.AddBond(o1, cm, Chem.BondType.SINGLE); rw.AddBond(o2, cm, Chem.BondType.SINGLE)
                for k in (o1, o2):
                    at = rw.GetAtomWithIdx(k); at.SetNumExplicitHs(0); at.SetNoImplicit(True)
                _finish(rw.GetMol(), seen, res)
        return
    patt = Chem.MolFromSmarts('[O;R]-[CH2;R]-[O;R]')
    for o1, cm, o2 in mol.GetSubstructMatches(patt):
        if mol.GetAtomWithIdx(cm).GetDegree() != 2:
            continue
        rw = Chem.RWMol(mol)
        for k in (o1, o2):
            at = rw.GetAtomWithIdx(k); at.SetNumExplicitHs(1); at.SetNoImplicit(True)
        rw.RemoveAtom(cm)
        _finish(rw.GetMol(), seen, res)


SPECIAL = {'epoxide': (MONO['O'], lambda m, sign, se, r, H: epoxidize(m, se, r, H)),
           'water': (2 * MONO['H'] + MONO['O'], hydrate),
           'methylenedioxy': (MONO['C'], methylenedioxy)} if GEN_VERSION >= 2 else {}
# edit-type ids (generation feature): version-1 ids first, unchanged when version-2 edits are enabled
EDIT_NAMES = [sg + g for g in GROUPS_V1 + ['H2'] + [k for k in GROUPS if k not in GROUPS_V1] + list(SPECIAL) for sg in '+-']


def transform_products(smiles, target_mass, ppm=10.0, max_out=600):
    """All single edits of `smiles` whose product mass is within ppm of target_mass. Returns list of (product, edit_name)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    m0 = rdMolDescriptors.CalcExactMolWt(mol)
    tol = target_mass * ppm * 1e-6
    d = target_mass - m0
    H = [a.GetTotalNumHs() for a in mol.GetAtoms()]
    seen = {Chem.MolToSmiles(mol)}
    out = []
    for name, dm in DELTA.items():
        for sign in (1, -1):
            if abs(d - sign * dm) <= tol:
                res = []
                (add_group if sign > 0 else remove_group)(mol, name, seen, res, H)
                out += [(s, ('+' if sign > 0 else '-') + name) for s in res]
    for sign in (1, -1):
        if abs(d - sign * DELTA_H2) <= tol:
            res = []
            change_h2(mol, sign, seen, res, H)
            out += [(s, ('+' if sign > 0 else '-') + 'H2') for s in res]
    for name, (dm, fn) in SPECIAL.items():
        for sign in (1, -1):
            if name == 'epoxide' and sign < 0:
                continue
            if abs(d - sign * dm) <= tol:
                res = []
                fn(mol, sign, seen, res, H)
                out += [(s, ('+' if sign > 0 else '-') + name) for s in res]
    return out[:max_out]


def _apply_edit(mol, name, sign, H):
    seen = {Chem.MolToSmiles(mol)}; res = []
    if name == 'H2':
        change_h2(mol, sign, seen, res, H)
    else:
        (add_group if sign > 0 else remove_group)(mol, name, seen, res, H)
    return res


def transform_products2(smiles, target_mass, ppm=10.0, max_mid=60, max_out=1500):
    """Two-edit chains (edit1 then edit2) whose combined mass change lands on target_mass (single edits excluded)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    m0 = rdMolDescriptors.CalcExactMolWt(mol)
    tol = target_mass * ppm * 1e-6
    d = target_mass - m0
    edits = [(k, s, s * v) for k, v in DELTA.items() for s in (1, -1)] + [('H2', 1, DELTA_H2), ('H2', -1, -DELTA_H2)]
    dms = np.array([e[2] for e in edits])
    H = [a.GetTotalNumHs() for a in mol.GetAtoms()]
    out, seen = [], {Chem.MolToSmiles(mol)}
    for name, sign, dm in edits:
        if not (np.abs(d - dm - dms) <= tol).any():
            continue
        for mid in _apply_edit(mol, name, sign, H)[:max_mid]:
            for p, e2 in transform_products(mid, target_mass, ppm):
                if p not in seen:
                    seen.add(p); out.append((p, ('+' if sign > 0 else '-') + name + e2))
                    if len(out) >= max_out:
                        return out
    return out
