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
