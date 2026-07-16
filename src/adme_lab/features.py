import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

N_BITS = 1024
RADIUS = 2
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)


def ecfp(smiles):
    """1024-bit Morgan (ECFP4) as a float vector; identical bits in RDKit-JS."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = _GEN.GetFingerprint(mol)
    arr = np.zeros(N_BITS, dtype=np.float32)
    from rdkit.DataStructs import ConvertToNumpyArray
    ConvertToNumpyArray(fp, arr)
    return arr


def ecfp_onbits(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return list(_GEN.GetFingerprint(mol).GetOnBits())


def featurize_many(smiles):
    rows, keep = [], []
    for i, s in enumerate(smiles):
        f = ecfp(s)
        if f is not None:
            rows.append(f)
            keep.append(i)
    return np.vstack(rows), keep
