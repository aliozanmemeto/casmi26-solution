"""Exact re-implementation of the competition metric (casmi-mean-reciprocal-rank v13)."""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()


def canon_ik14(smiles):
    """Metric identity: strip stereo -> tautomer canonical -> InChIKey first block. None if unparseable."""
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        cm = _TAUT.Canonicalize(mol)
        return Chem.MolToInchiKey(cm)[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def mrr_at_k(truth_ik14, ranked_ik14_lists, k=25):
    """truth_ik14: dict id->ik14; ranked: dict id->list of ik14 (already canonical). Missing ids score 0."""
    s = []
    for mid, t in truth_ik14.items():
        r = 0.0
        for i, c in enumerate(ranked_ik14_lists.get(mid, [])[:k], 1):
            if c == t:
                r = 1.0 / i
                break
        s.append(r)
    return float(np.mean(s)) if s else 0.0


def skeleton(smi):
    """Cheap tautomer-insensitive key: canonical SMILES of the heavy-atom graph with all bonds single, no charges/H.
    Metric-identical structures (same canonical tautomer) always share it; equal keys are then checked with canon_ik14."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    rw = Chem.RWMol(m)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE); b.SetIsAromatic(False)
    for a in rw.GetAtoms():
        a.SetIsAromatic(False); a.SetFormalCharge(0); a.SetNoImplicit(True); a.SetNumExplicitHs(0)
    try:   # no stereo / isotopes: the metric ignores stereo, and equal keys are verified with canon_ik14 anyway
        return Chem.MolToSmiles(rw.GetMol(), canonical=True, isomericSmiles=False)
    except Exception:
        return None
