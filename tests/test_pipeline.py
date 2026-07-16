import numpy as np

from adme_lab import conformal, export, model
from adme_lab.features import N_BITS, ecfp, ecfp_onbits, featurize_many


def test_ecfp_shape_and_determinism():
    a = ecfp("CC(=O)Oc1ccccc1C(=O)O")
    b = ecfp("CC(=O)Oc1ccccc1C(=O)O")
    assert a is not None and a.shape == (N_BITS,)
    assert np.array_equal(a, b)               # deterministic (must match RDKit-JS)
    assert set(np.unique(a)).issubset({0.0, 1.0})


def test_ecfp_invalid():
    assert ecfp("not_a_molecule") is None
    assert ecfp_onbits("::::") is None


def test_featurize_many_drops_invalid():
    X, keep = featurize_many(["CCO", "xxx", "c1ccccc1"])
    assert X.shape == (2, N_BITS)
    assert keep == [0, 2]


def test_conformal_coverage():
    rng = np.random.default_rng(0)
    res = rng.normal(0, 1, 2000)
    hw = conformal.half_width(res, alpha=0.1)
    assert 0.86 <= conformal.coverage(np.zeros(2000), res, hw) <= 0.94


def test_onnx_regressor_parity(tmp_path):
    rng = np.random.default_rng(0)
    X = (rng.random((300, N_BITS)) < 0.05).astype("float32")
    y = X[:, :5].sum(1) + rng.normal(0, 0.1, 300)
    m = model.train_reg(X, y)
    p = str(tmp_path / "r.onnx")
    export.to_onnx(m, N_BITS, p)
    assert np.max(np.abs(export.onnx_reg(p, X) - m.predict(X))) < 1e-4


def test_onnx_classifier_parity(tmp_path):
    rng = np.random.default_rng(0)
    X = (rng.random((300, N_BITS)) < 0.05).astype("float32")
    y = (X[:, :5].sum(1) > 0).astype(int)
    m = model.train_clf(X, y)
    p = str(tmp_path / "c.onnx")
    export.to_onnx(m, N_BITS, p, proba=True)
    assert np.max(np.abs(export.onnx_proba(p, X) - m.predict_proba(X)[:, 1])) < 1e-4
