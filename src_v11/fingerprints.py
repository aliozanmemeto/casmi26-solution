"""Molecular fingerprints used as model targets / candidate features."""
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
RDLogger.DisableLog('rdApp.*')

MORGAN_BITS = 4096
AP_BITS = 2048
_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN_BITS)
_ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=AP_BITS)
N_FP = MORGAN_BITS + AP_BITS + 167


def mol_from_smiles(s):
    m = Chem.MolFromSmiles(s)
    if m is not None:
        Chem.RemoveStereochemistry(m)
    return m


def maccs_bits(mol):
    c = np.zeros(167, dtype=np.uint8); DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), c)
    return c


def fp_bits(mol, maccs=None):
    """Concatenated binary fingerprint: Morgan r2 4096 | AtomPair 2048 | MACCS 167 -> uint8 array.
    maccs: optional precomputed 167-bit MACCS array (MACCS is ~70% of the cost)."""
    out = np.empty(N_FP, dtype=np.uint8)
    out[:MORGAN_BITS] = _morgan.GetFingerprintAsNumPy(mol)
    out[MORGAN_BITS:MORGAN_BITS + AP_BITS] = _ap.GetFingerprintAsNumPy(mol)
    out[MORGAN_BITS + AP_BITS:] = maccs_bits(mol) if maccs is None else maccs
    return out


def fp_from_smiles(s):
    m = mol_from_smiles(s)
    return None if m is None else fp_bits(m)
