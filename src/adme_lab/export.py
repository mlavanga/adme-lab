import json

import numpy as np
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


def to_onnx(model, n_features, path, proba=False):
    options = {id(model): {"zipmap": False}} if proba else None
    onx = convert_sklearn(
        model,
        initial_types=[("input", FloatTensorType([None, n_features]))],
        target_opset=17,
        options=options,
    )
    with open(path, "wb") as f:
        f.write(onx.SerializeToString())


def _sess(path):
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def onnx_reg(path, X):
    s = _sess(path)
    return np.asarray(s.run(None, {"input": np.asarray(X, np.float32)})[0]).ravel()


def onnx_proba(path, X):
    s = _sess(path)
    probs = s.run(None, {"input": np.asarray(X, np.float32)})[1]  # [N,2] with zipmap off
    return np.asarray(probs)[:, 1]


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
