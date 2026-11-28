"""Read numeric CatBoost symmetric trees and evaluate them with NumPy."""

import json
import tempfile
from pathlib import Path

import numpy as np


def pack_trees(model_json):
    features = {f["feature_index"]: f["flat_feature_index"]
                for f in model_json["features_info"]["float_features"]}
    trees = model_json["oblivious_trees"]
    splits = [t.get("splits") or [] for t in trees]
    depth = max(map(len, splits), default=0)
    columns = np.zeros((len(trees), depth), dtype=np.int32)
    borders = np.full(columns.shape, np.inf, dtype=np.float32)
    starts, leaves = [], []
    for i, (tree, levels) in enumerate(zip(trees, splits)):
        if len(tree["leaf_values"]) != 1 << len(levels):
            raise ValueError("Only scalar CatBoost outputs are supported")
        starts.append(len(leaves))
        leaves.extend(tree["leaf_values"])
        for bit, split in enumerate(levels):
            if split["split_type"] != "FloatFeature":
                raise ValueError("Portable models require numeric CatBoost splits")
            columns[i, bit] = features[split["float_feature_index"]]
            borders[i, bit] = split["border"]
    scale, bias = model_json["scale_and_bias"]
    if len(bias) != 1:
        raise ValueError("Portable models require one output")
    return {"columns": columns, "borders": borders, "starts": np.asarray(starts, dtype=np.int32),
            "leaves": np.asarray(leaves, dtype=np.float64), "affine": np.array([scale, bias[0]])}


def raw_predict(forest, x):
    x = np.asarray(x, dtype=np.float32)
    rows = x.reshape(-1, x.shape[-1])
    columns, borders, starts = forest["columns"], forest["borders"], forest["starts"]
    scale, bias = forest["affine"]
    output = np.empty(len(rows))
    batch = max(1, 240_000 // max(1, len(starts)))
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        indices = np.broadcast_to(starts, (len(chunk), len(starts))).copy()
        for bit in range(columns.shape[1]):
            right = chunk[:, columns[:, bit]] > borders[:, bit]
            indices += right.astype(np.int32) << bit
        output[i:i + batch] = scale * forest["leaves"][indices].sum(axis=1) + bias
    return output.reshape(x.shape[:-1])


def export_checked(model, x):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trees.json"
        model.save_model(str(path), format="json")
        forest = pack_trees(json.loads(path.read_text()))
    rows = x.reshape(-1, x.shape[-1])
    sample = np.ascontiguousarray(rows[np.linspace(0, len(rows) - 1, min(2048, len(rows)), dtype=int)])
    native = model.predict(sample, prediction_type="RawFormulaVal", thread_count=1)
    np.testing.assert_allclose(raw_predict(forest, sample), native, atol=2e-6, rtol=2e-6)
    return forest
