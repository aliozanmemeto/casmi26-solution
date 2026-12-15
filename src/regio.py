"""Regioisomer enumeration: move ring substituents (single-bonded groups attached to ring atoms) to other ring atoms
that carry hydrogens. Keeps the molecular formula. Used to propose novel (class-3) candidates near top-ranked known ones."""
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')


def _substituents(mol):
    """(ring_atom, sub_root) pairs: single, acyclic bond from a ring atom to a non-ring atom (the substituent root)."""
    out = []
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        a, c = b.GetBeginAtom(), b.GetEndAtom()
        for ring_atom, root in ((a, c), (c, a)):
            if ring_atom.IsInRing() and not root.IsInRing():
                out.append((ring_atom.GetIdx(), root.GetIdx(), b.GetIdx()))
    return out


def regioisomers(smiles, max_out=200):
    """All single-move regioisomers (substituent moved to another H-bearing ring atom of the same element)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    form = rdMolDescriptors.CalcMolFormula(mol)
    ring_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.IsInRing() and a.GetTotalNumHs() > 0]
    seen = {Chem.MolToSmiles(mol)}
    res = []
    for ra, root, bidx in _substituents(mol):
        sym = mol.GetAtomWithIdx(ra).GetSymbol()
        for tgt in ring_atoms:
            if tgt == ra or mol.GetAtomWithIdx(tgt).GetSymbol() != sym or mol.GetBondBetweenAtoms(tgt, root) is not None:
                continue
            h_ra = mol.GetAtomWithIdx(ra).GetTotalNumHs(); h_t = mol.GetAtomWithIdx(tgt).GetTotalNumHs()
            rw = Chem.RWMol(mol)
            try:
                rw.RemoveBond(ra, root)
                rw.AddBond(tgt, root, Chem.BondType.SINGLE)
            except Exception:
                continue
            # hydrogen bookkeeping (counts taken from the unedited molecule): ra gains an H, tgt loses one
            a_ra, a_t = rw.GetAtomWithIdx(ra), rw.GetAtomWithIdx(tgt)
            a_ra.SetNumExplicitHs(h_ra + 1); a_ra.SetNoImplicit(True)
            a_t.SetNumExplicitHs(max(h_t - 1, 0)); a_t.SetNoImplicit(True)
            try:
                m2 = rw.GetMol()
                Chem.SanitizeMol(m2)
                if rdMolDescriptors.CalcMolFormula(m2) != form:
                    continue
                s2 = Chem.MolToSmiles(m2)
            except Exception:
                continue
            if s2 not in seen:
                seen.add(s2); res.append(s2)
                if len(res) >= max_out:
                    return res
    return res


def _side(mol, start, block):
    """Atom indices reachable from `start` without passing through atom `block`."""
    seen = {start}; stack = [start]
    while stack:
        a = stack.pop()
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            k = nb.GetIdx()
            if k != block and k not in seen:
                seen.add(k); stack.append(k)
    return seen


def group_moves(smiles, max_out=400, cross_element=True, elements=('C', 'N', 'O', 'S')):
    """Generalised single move: cut any acyclic single bond (anchor-root) and re-attach the root's side to another
    H-bearing atom of the anchor's side (any element in `elements`; same element as the anchor unless cross_element).
    Covers ring-substituent shifts, O->O transfers of methyl/acyl/glycosyl groups, C- vs O-glycosides, etc. Keeps the formula."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    form = rdMolDescriptors.CalcMolFormula(mol)
    n = mol.GetNumAtoms()
    H = [a.GetTotalNumHs() for a in mol.GetAtoms()]
    sym = [a.GetSymbol() for a in mol.GetAtoms()]
    hbear = [i for i in range(n) if H[i] > 0 and sym[i] in elements]
    seen = {Chem.MolToSmiles(mol)}
    res = []
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for anchor, root in ((i, j), (j, i)):
            moving = _side(mol, root, anchor)
            for t in hbear:
                if t == anchor or t in moving or (not cross_element and sym[t] != sym[anchor]):
                    continue
                if mol.GetBondBetweenAtoms(t, root) is not None:
                    continue
                rw = Chem.RWMol(mol)
                try:
                    rw.RemoveBond(anchor, root)
                    rw.AddBond(t, root, Chem.BondType.SINGLE)
                except Exception:
                    continue
                a_a, a_t = rw.GetAtomWithIdx(anchor), rw.GetAtomWithIdx(t)
                a_a.SetNumExplicitHs(H[anchor] + 1); a_a.SetNoImplicit(True)
                a_t.SetNumExplicitHs(H[t] - 1); a_t.SetNoImplicit(True)
                try:
                    m2 = rw.GetMol()
                    Chem.SanitizeMol(m2)
                    if rdMolDescriptors.CalcMolFormula(m2) != form:
                        continue
                    s2 = Chem.MolToSmiles(m2)
                except Exception:
                    continue
                if s2 not in seen:
                    seen.add(s2); res.append(s2)
                    if len(res) >= max_out:
                        return res
    return res


def bond_shifts(smiles, max_out=200):
    """Double-bond migrations A=B-C -> A-B=C (non-aromatic; C must carry an H, A gains one). Keeps the formula.
    Covers alkene position isomers (e.g. vinyl vs ethylidene) that substituent moves cannot reach."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    Chem.Kekulize(mol, clearAromaticFlags=False)
    form = rdMolDescriptors.CalcMolFormula(mol)
    H = [a.GetTotalNumHs() for a in mol.GetAtoms()]
    seen = {Chem.MolToSmiles(mol)}
    res = []
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
            continue
        for A, B in ((b.GetBeginAtom(), b.GetEndAtom()), (b.GetEndAtom(), b.GetBeginAtom())):
            if A.GetSymbol() != 'C' or B.GetSymbol() != 'C':
                continue
            for C in B.GetNeighbors():
                c = C.GetIdx()
                if c == A.GetIdx() or C.GetSymbol() not in ('C', 'N') or H[c] < 1:
                    continue
                bc = mol.GetBondBetweenAtoms(B.GetIdx(), c)
                if bc.GetBondType() != Chem.BondType.SINGLE or bc.GetIsAromatic():
                    continue
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(A.GetIdx(), B.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                rw.GetBondBetweenAtoms(B.GetIdx(), c).SetBondType(Chem.BondType.DOUBLE)
                a_A, a_C = rw.GetAtomWithIdx(A.GetIdx()), rw.GetAtomWithIdx(c)
                a_A.SetNumExplicitHs(H[A.GetIdx()] + 1); a_A.SetNoImplicit(True)
                a_C.SetNumExplicitHs(H[c] - 1); a_C.SetNoImplicit(True)
                try:
                    m2 = rw.GetMol()
                    Chem.SanitizeMol(m2)
                    if rdMolDescriptors.CalcMolFormula(m2) != form:
                        continue
                    s2 = Chem.MolToSmiles(m2)
                except Exception:
                    continue
                if s2 not in seen:
                    seen.add(s2); res.append(s2)
                    if len(res) >= max_out:
                        return res
    return res


def isomer_moves(smiles, max_out=400):
    """group_moves + bond_shifts (deduplicated)."""
    out = group_moves(smiles, max_out=max_out)
    s = set(out)
    for v in bond_shifts(smiles):
        if v not in s:
            s.add(v); out.append(v)
    return out
