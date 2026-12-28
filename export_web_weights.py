#!/usr/bin/env python3
"""Exports gomoku_net/{network.json, weights.npz, dims.json} into a compact JSON object
so the browser JavaScript runner executes the EXACT sparse Transformer weights in Float64/Float32.
"""
import json
import math
import os
import numpy as np


def export_bundle(net_dir, out_json_path):
    with open(os.path.join(net_dir, "network.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(net_dir, "dims.json"), encoding="utf-8") as f:
        dims = json.load(f)
    z = np.load(os.path.join(net_dir, "weights.npz"))

    def pack_tensor(name):
        if name in z:
            arr = np.asarray(z[name], dtype=np.float64)
        else:
            shape = tuple(int(s) for s in z[f"{name}.shape"])
            arr = np.zeros(math.prod(shape), dtype=np.float64)
            arr[z[f"{name}.idx"].astype(np.int64)] = z[f"{name}.val"]
            arr = arr.reshape(shape)
        if arr.ndim == 1:
            nz = np.flatnonzero(arr)
            return {
                "shape": [int(arr.shape[0])],
                "idx": [int(i) for i in nz],
                "val": [round(float(arr[i]), 8) for i in nz],
            }
        # For 2D matrices (rows, cols): store CSR/COO lists (rows, cols, vals) for ultra-fast JS sparse matmul!
        rs, cs = np.nonzero(arr)
        return {
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "r": [int(i) for i in rs],
            "c": [int(j) for j in cs],
            "v": [round(float(arr[i, j]), 8) for i, j in zip(rs, cs)],
        }

    bundle = {
        "cfg": cfg,
        "dims": dims,
        "emb": [pack_tensor(f"emb.{f}") for f in range(len(cfg["fields"]))],
        "layers": [],
        "W_out": pack_tensor("out.W"),
        "b_out": pack_tensor("out.b"),
    }
    for l_idx, L in enumerate(cfg["layers"]):
        lay = {
            "heads": L["heads"],
            "d_ff": L["d_ff"],
            "W1": pack_tensor(f"L{l_idx}.W1"),
            "b1": pack_tensor(f"L{l_idx}.b1"),
            "W2": pack_tensor(f"L{l_idx}.W2"),
            "b2": pack_tensor(f"L{l_idx}.b2"),
        }
        if L["heads"]:
            for k in ("Wq", "Wk", "Wv", "Wo"):
                lay[k] = pack_tensor(f"L{l_idx}.{k}")
        bundle["layers"].append(lay)

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_json_path) / 1024.0
    print(f"Exported web weights bundle -> {out_json_path} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    export_bundle(os.path.join(base, "gomoku_net"), os.path.join(base, "gomoku_net", "web_weights.json"))
