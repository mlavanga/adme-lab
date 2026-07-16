import os

import numpy as np
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.metrics import (average_precision_score, mean_absolute_error, r2_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

from . import conformal, data, export, fetch, model
from .endpoints import ENDPOINTS
from .features import N_BITS, RADIUS, ecfp_onbits, featurize_many

ALPHA = 0.1
OUT = "out"
MODELS = f"{OUT}/models"
AD_REF_SIZE = 600
SEED = 0

EXAMPLES = [
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("Paracetamol", "CC(=O)Nc1ccc(O)cc1"),
    ("Atorvastatin", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O"),
    ("Imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
    ("Diazepam", "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"),
    ("Metformin", "CN(C)C(=N)N=C(N)N"),
    ("Warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    ("Fluoxetine", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1"),
]


def _fp(onbits):
    bv = DataStructs.ExplicitBitVect(N_BITS)
    bv.SetBitsFromList(onbits)
    return bv


def build_ad(all_smiles):
    rng = np.random.default_rng(SEED)
    uniq = sorted(set(all_smiles))
    pick = rng.choice(len(uniq), size=min(AD_REF_SIZE, len(uniq)), replace=False)
    ref_onbits, ref_fps = [], []
    for i in pick:
        ob = ecfp_onbits(uniq[i])
        if ob:
            ref_onbits.append(ob)
            ref_fps.append(_fp(ob))
    # data-driven thresholds: nearest-neighbour Tanimoto within the reference
    nn = []
    for i, fp in enumerate(ref_fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps[:i] + ref_fps[i + 1:])
        nn.append(max(sims) if sims else 0.0)
    ood = round(float(np.quantile(nn, 0.05)), 3)
    borderline = round(float(np.quantile(nn, 0.20)), 3)
    return {"n_bits": N_BITS, "radius": RADIUS, "ood": ood, "borderline": borderline,
            "ref": ref_onbits}


def run_endpoint(ep):
    dev, test = data.load(ep["name"], "dev"), data.load(ep["name"], "test")
    Xdev, kdev = featurize_many(dev["smiles"].tolist())
    ydev = dev["y"].to_numpy()[kdev]
    Xte, kte = featurize_many(test["smiles"].tolist())
    yte = test["y"].to_numpy()[kte]

    Xtr, Xcal, ytr, ycal = train_test_split(Xdev, ydev, test_size=0.15, random_state=SEED)
    path = f"{MODELS}/{ep['name']}.onnx"
    entry = {k: ep.get(k) for k in ("name", "label", "cat", "task", "metric", "unit", "pos", "better")}
    entry["n_test"] = int(len(yte))

    if ep["task"] == "reg":
        m = model.train_reg(Xtr, ytr)
        export.to_onnx(m, N_BITS, path)
        pred = export.onnx_reg(path, Xte)
        entry["parity"] = float(np.max(np.abs(pred - m.predict(Xte))))
        hw = conformal.half_width(ycal - m.predict(Xcal), ALPHA)
        entry["half_width"] = round(hw, 3)
        entry["coverage"] = round(conformal.coverage(yte, pred, hw), 3)
        entry["mae"] = round(float(mean_absolute_error(yte, pred)), 3)
        entry["spearman"] = round(float(spearmanr(yte, pred).statistic), 3)
        entry["r2"] = round(float(r2_score(yte, pred)), 3)
        entry["value"] = entry[ep["metric"]]
    else:
        m = model.train_clf(Xtr, ytr)
        export.to_onnx(m, N_BITS, path, proba=True)
        p = export.onnx_proba(path, Xte)
        entry["parity"] = float(np.max(np.abs(p - m.predict_proba(Xte)[:, 1])))
        entry["auroc"] = round(float(roc_auc_score(yte, p)), 3)
        entry["auprc"] = round(float(average_precision_score(yte, p)), 3)
        fpr, tpr, thr = roc_curve(ycal, m.predict_proba(Xcal)[:, 1])
        entry["threshold"] = round(float(thr[np.argmax(tpr - fpr)]), 3)
        entry["value"] = entry[ep["metric"]]
    return entry, dev["smiles"].tolist()


def main():
    if not os.path.exists("data/tdc_csv"):
        fetch.main()
    os.makedirs(MODELS, exist_ok=True)

    entries, pool = [], []
    for ep in ENDPOINTS:
        try:
            entry, smi = run_endpoint(ep)
            entries.append(entry)
            pool += smi
            print(f"{ep['name']:28s} {entry['metric']}={entry['value']} parity={entry['parity']:.1e}")
        except Exception as e:  # keep going; report the endpoint that failed
            print(f"{ep['name']:28s} FAILED: {e}")

    export.write_json({"n_bits": N_BITS, "radius": RADIUS, "endpoints": entries}, f"{OUT}/panel.json")
    export.write_json(build_ad(pool), f"{OUT}/ad.json")
    export.write_json({"samples": [{"name": n, "smiles": s} for n, s in EXAMPLES]}, f"{OUT}/examples.json")
    print(f"wrote {len(entries)} endpoints -> {OUT}/")


if __name__ == "__main__":
    main()
