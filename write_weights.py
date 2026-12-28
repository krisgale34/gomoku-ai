#!/usr/bin/env python3
"""Analytic Weight-Space Compiler for a 15x15 Gomoku Looped Transformer (LoopedWSP).

Zero gradient training, zero data fitting: every tensor in `gomoku_net/weights.npz` is
constructed analytically by formulas implementing:
  1. Automatic side-to-move detection (#X vs #O) over a 15x15 ASCII board (`.` / `X` / `O`).
  2. Exact 2D directional ray-gather across offsets {-4..-1, +1..+4} on all 4 Gomoku axes
     using 4-dim quadratic coordinate attention with automatic off-board boundary wall sink.
  3. Exact 5-window & 6-window digital ReLU pattern algebra (5-in-a-row, Open-4, Double-4,
     Rush-4, Four-Three, Double-Three, Straight/Broken Open-3, Sleeping-3, Open-2, Open-1).
  4. Multi-loop 3-ply Negamax / Principal-Variation rollout state machine:
     - Loop 0: 1-ply full-board evaluation + Candidate #1 selection.
     - Loops 2k-1, 2k: Virtual board rollout of Candidate #k (Ply 2 Opponent's sharpest
       counter-move -> Ply 3 Root's follow-up / VCF verification -> Minimax score backup).
  5. Concave parabolic linear readout (`2*k*coord - k^2`) emitting standard coordinates `A1`..`O15`.

Run:
  python3 write_weights.py
  python3 runner/looped.py gomoku_net gomoku_net/example_input.txt --backend numpy
  python3 runner/looped.py gomoku_net gomoku_net/example_input.txt --backend numpy32
"""
import json
import math
import os
import numpy as np

BOARD_SIZE = 15
STRIDE = BOARD_SIZE + 1  # 15 chars + '\n' = 16
AXES = [
    (0, 1),   # 0: Horizontal
    (1, 0),   # 1: Vertical
    (1, 1),   # 2: Main diagonal (\)
    (1, -1),  # 3: Anti-diagonal (/)
]
OFFSETS = [-4, -3, -2, -1, 1, 2, 3, 4]


class Dims:
    """Named residual-stream register allocator."""

    def __init__(self):
        self.idx = {}
        self.names = []
        self.scratch_nonneg = []
        self.scratch_signed = []

    def alloc(self, name, scratch=None):
        assert name not in self.idx, f"duplicate register {name}"
        i = len(self.names)
        self.idx[name] = i
        self.names.append(name)
        if scratch == "nonneg":
            self.scratch_nonneg.append(i)
        elif scratch == "signed":
            self.scratch_signed.append(i)
        elif scratch is not None:
            raise ValueError(scratch)
        return i

    def __getitem__(self, name):
        return self.idx[name]

    @property
    def d_model(self):
        return len(self.names)


class MLPBuilder:
    """Builds exact ReLU MLP weights: h <- h + ReLU(h @ W1 + b1) @ W2 + b2."""

    def __init__(self, d_model, d_one):
        self.d_model = d_model
        self.d_one = d_one
        self.units = []  # list of (in_dict, bias, out_dict)

    def add_relu(self, in_dict, bias, out_dict):
        clean_in = {int(k): float(v) for k, v in in_dict.items() if v != 0.0}
        clean_out = {int(k): float(v) for k, v in out_dict.items() if v != 0.0}
        if not clean_out:
            return
        self.units.append((clean_in, float(bias), clean_out))

    def clear_nonneg(self, dim):
        self.add_relu({dim: 1.0}, 0.0, {dim: -1.0})

    def clear_signed(self, dim):
        self.add_relu({dim: 1.0}, 0.0, {dim: -1.0})
        self.add_relu({dim: -1.0}, 0.0, {dim: 1.0})

    def add_step05(self, expr_dict, threshold_k, out_dict, extra_bias=0.0):
        """Noise-restoring digital step: 1.0 if sum(expr) + extra_bias >= k (margin +-0.25), else 0.0.
        Uses dyadic thresholds k - 0.75 and k - 0.25 so integer inputs yield bit-exact 0.0 or 1.0 in float32.
        """
        b_hi = extra_bias - (threshold_k - 0.75)
        b_lo = extra_bias - (threshold_k - 0.25)
        out_pos = {d: 2.0 * w for d, w in out_dict.items()}
        out_neg = {d: -2.0 * w for d, w in out_dict.items()}
        self.add_relu(expr_dict, b_hi, out_pos)
        self.add_relu(expr_dict, b_lo, out_neg)

    def add_ge_int05(self, expr_dict, target_k, forbid_dict, out_dict):
        """1.0 iff integer expr >= target_k AND integer forbid == 0 (saves 2 ReLUs when target_k == max(expr))."""
        comb = dict(expr_dict)
        for d, w in forbid_dict.items():
            comb[d] = comb.get(d, 0.0) - 10.0 * w
        self.add_step05(comb, target_k, out_dict)

    def add_eq_int05(self, expr_dict, target_k, forbid_dict, out_dict):
        """1.0 iff integer expr == target_k AND integer forbid == 0 (noise margin +-0.25)."""
        comb = dict(expr_dict)
        for d, w in forbid_dict.items():
            comb[d] = comb.get(d, 0.0) - 10.0 * w
        self.add_step05(comb, target_k, out_dict)
        neg_out = {d: -w for d, w in out_dict.items()}
        self.add_step05(comb, target_k + 1, neg_out)

    def add_gated_nonneg(self, val_dict, gate_dict, out_dict, val_bias=0.0, gate_target=1, M=256.0):
        """Adds (val + val_bias) * I[sum(gate_dict) == gate_target] assuming 0 <= val + val_bias <= M."""
        in_d = dict(val_dict)
        for d, w in gate_dict.items():
            in_d[d] = in_d.get(d, 0.0) + M * w
        bias = val_bias - M * gate_target
        self.add_relu(in_d, bias, out_dict)

    def add_gated_signed(self, val_dict, gate_dict, out_dict, val_bias=0.0, gate_target=1, M=256.0):
        """Adds signed (val + val_bias) when sum(gate_dict) == gate_target."""
        pos_in = dict(val_dict)
        neg_in = {d: -w for d, w in val_dict.items()}
        for d, w in gate_dict.items():
            pos_in[d] = pos_in.get(d, 0.0) + M * w
            neg_in[d] = neg_in.get(d, 0.0) + M * w
        self.add_relu(pos_in, val_bias - M * gate_target, out_dict)
        neg_out = {d: -w for d, w in out_dict.items()}
        self.add_relu(neg_in, -val_bias - M * gate_target, neg_out)

    def build(self):
        if not self.units:
            return (
                np.zeros((self.d_model, 1), dtype=np.float64),
                np.zeros((1,), dtype=np.float64),
                np.zeros((1, self.d_model), dtype=np.float64),
                np.zeros((self.d_model,), dtype=np.float64),
            )
        d_ff = len(self.units)
        W1 = np.zeros((self.d_model, d_ff), dtype=np.float64)
        b1 = np.zeros((d_ff,), dtype=np.float64)
        W2 = np.zeros((d_ff, self.d_model), dtype=np.float64)
        b2 = np.zeros((self.d_model,), dtype=np.float64)
        for m, (in_d, bias, out_d) in enumerate(self.units):
            b1[m] = bias
            for r, v in in_d.items():
                W1[r, m] = v
            for c, v in out_d.items():
                W2[m, c] = v
        return W1, b1, W2, b2


def make_shift_head(D, dr, dc, value_map, sink_values, beta=36.0):
    """Builds a 2D relative-offset attention head (dk=4, dv=len(value_map))."""
    d_model = D.d_model
    dk = 4
    dv = len(value_map)
    scale_k = beta * math.sqrt(dk)

    Wq = np.zeros((d_model, dk), dtype=np.float64)
    Wk = np.zeros((d_model, dk), dtype=np.float64)
    Wv = np.zeros((d_model, dv), dtype=np.float64)
    Wo = np.zeros((dv, d_model), dtype=np.float64)

    Wq[D["ROW"], 0] = 2.0
    Wq[D["ONE"], 0] = 2.0 * dr
    Wq[D["COL"], 1] = 2.0
    Wq[D["ONE"], 1] = 2.0 * dc
    Wq[D["R2C2"], 2] = -1.0
    Wq[D["ROW"], 2] = -2.0 * dr
    Wq[D["COL"], 2] = -2.0 * dc
    Wq[D["ONE"], 2] = float(-(dr * dr + dc * dc))
    Wq[D["ONE"], 3] = 1.0

    Wk[D["ROW"], 0] = scale_k
    Wk[D["COL"], 1] = scale_k
    Wk[D["IS_CELL"], 2] = scale_k
    Wk[D["R2C2"], 3] = -scale_k
    Wk[D["ONE"], 3] = -10.0 * scale_k
    Wk[D["IS_CELL"], 3] = +10.0 * scale_k
    Wk[D["IS_SINK"], 3] = +9.5 * scale_k  # -0.5 at sink

    for idx_v, (src_dim, dst_dim) in enumerate(value_map):
        if src_dim is not None:
            Wv[src_dim, idx_v] = 1.0
        if sink_values[idx_v] != 0.0:
            Wv[D["IS_SINK"], idx_v] += float(sink_values[idx_v])
        Wo[idx_v, dst_dim] = 1.0

    return {"dk": dk, "dv": dv, "mask": "none"}, Wq, Wk, Wv, Wo


def pack_heads(d_model, head_tuples):
    heads_cfg = [h[0] for h in head_tuples]
    Wq = np.hstack([h[1] for h in head_tuples])
    Wk = np.hstack([h[2] for h in head_tuples])
    Wv = np.hstack([h[3] for h in head_tuples])
    dvs = [h[0]["dv"] for h in head_tuples]
    Wo = np.zeros((sum(dvs), d_model), dtype=np.float64)
    v0 = 0
    for h_cfg, _, _, _, h_Wo in head_tuples:
        dv = h_cfg["dv"]
        Wo[v0:v0 + dv, :] = h_Wo
        v0 += dv
    return heads_cfg, Wq, Wk, Wv, Wo


def ray_name(axis, offset, kind):
    s = f"p{offset}" if offset > 0 else f"m{-offset}"
    return f"RAY_a{axis}_{s}_{kind}"


def compile_network(out_dir):
    D = Dims()

    # 1. Static embedding registers
    for name in (
        "ONE", "IS_CELL", "IS_SINK", "IS_OUT0", "IS_OUT1",
        "ROW", "COL", "R2C2", "TIE_PRIOR", "IS_X", "IS_O",
    ):
        D.alloc(name)

    # 2. Persistent search & board state registers
    for name in (
        "INIT_DONE", "REAL_MY", "REAL_OPP", "REAL_EMPTY",
        "CUR_MY", "CUR_OPP", "PH1", "PH2", "PH_HALT",
        "S_BASE", "UNTRIED", "ACTIVE_ROOT",
        "V_OPP2", "OPP_WINS2", "OPP_UNSTOP2",
        "FINAL_SCORE", "BEST_COL", "BEST_ROW",
    ):
        D.alloc(name)

    # 3. Per-loop scratch registers (cleared in L0 MLP every loop)
    D.alloc("DIFF_XO", scratch="signed")
    for a in range(4):
        for off in OFFSETS:
            for kind in ("my", "opp", "wall"):
                D.alloc(ray_name(a, off, kind), scratch="nonneg")

    D.alloc("MY_W5_SUM", scratch="nonneg")
    D.alloc("OPP_W5_SUM", scratch="nonneg")
    for a in range(4):
        D.alloc(f"MY_F4_{a}", scratch="nonneg")
        D.alloc(f"OPP_F4_{a}", scratch="nonneg")
        D.alloc(f"MY_RAW_O3_{a}", scratch="nonneg")
        D.alloc(f"OPP_RAW_O3_{a}", scratch="nonneg")
        D.alloc(f"MY_O3_AX_{a}", scratch="nonneg")
        D.alloc(f"OPP_O3_AX_{a}", scratch="nonneg")

    for name in (
        "MY_S3_SUM", "OPP_S3_SUM", "MY_O2_SUM", "OPP_O2_SUM",
        "MY_S2_SUM", "OPP_S2_SUM", "NEAR_STONE",
        "CUR_MAKES_5", "OPP_MAKES_5", "MY_OPEN4_D4", "OPP_OPEN4_D4",
        "MY_HAS_F4", "OPP_HAS_F4", "IS_NEAR",
        "CUR_MAKES_UNSTOP", "CUR_PICK_SCORE", "CUR_ATK_VAL",
        "WIN_ROW", "WIN_COL", "WIN_IS_CELL", "WIN_ATK_VAL", "WIN_MAKES_5", "WIN_MAKES_UNSTOP",
        "NEXT_ROW", "NEXT_COL", "HAS_UNTRIED",
        "DIST_CUR", "DIST_NEXT", "PICKED_CUR", "PICKED_NEXT",
        "ACT_PH0", "ACT_PH1", "ACT_PH2", "HALT_NOW0", "HAS_NEXT_B", "M5_3_B", "MU_3_B",
        "CUR_BEST_COL", "CUR_BEST_ROW",
    ):
        D.alloc(name, scratch="nonneg")

    d_model = D.d_model

    # =========================================================================
    # Embeddings: emb.0 (ASCII 0..127), emb.1 (position 0..255)
    # =========================================================================
    emb0 = np.zeros((128, d_model), dtype=np.float64)
    emb0[ord("X"), D["IS_X"]] = 1.0
    emb0[ord("x"), D["IS_X"]] = 1.0
    emb0[ord("O"), D["IS_O"]] = 1.0
    emb0[ord("o"), D["IS_O"]] = 1.0

    emb1 = np.zeros((256, d_model), dtype=np.float64)
    emb1[:, D["ONE"]] = 1.0
    emb1[0, D["IS_OUT0"]] = 1.0
    emb1[1, D["IS_OUT1"]] = 1.0
    emb1[15, D["IS_SINK"]] = 1.0

    cells_order = sorted(
        [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)],
        key=lambda rc: ((rc[0] - 7) ** 2 + (rc[1] - 7) ** 2, rc[0], rc[1]),
    )
    rank_map = {rc: rk for rk, rc in enumerate(cells_order)}

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            p = r * STRIDE + c
            emb1[p, D["IS_CELL"]] = 1.0
            emb1[p, D["ROW"]] = float(r)
            emb1[p, D["COL"]] = float(c)
            emb1[p, D["R2C2"]] = float(r * r + c * c)
            # Range [0.0520, 0.5000], minimum pairwise gap = 0.0020 (>65x float32 ULP at 256.0)
            emb1[p, D["TIE_PRIOR"]] = 0.5000 - 0.0020 * rank_map[(r, c)]

    layers_cfg = []
    tensors = {"emb.0": emb0, "emb.1": emb1}

    def add_layer(heads_pack, mlp_builder):
        l_idx = len(layers_cfg)
        W1, b1, W2, b2 = mlp_builder.build()
        tensors[f"L{l_idx}.W1"] = W1
        tensors[f"L{l_idx}.b1"] = b1
        tensors[f"L{l_idx}.W2"] = W2
        tensors[f"L{l_idx}.b2"] = b2
        if heads_pack is None:
            layers_cfg.append({"heads": [], "d_ff": int(W1.shape[1])})
        else:
            h_cfg, Wq, Wk, Wv, Wo = heads_pack
            tensors[f"L{l_idx}.Wq"] = Wq
            tensors[f"L{l_idx}.Wk"] = Wk
            tensors[f"L{l_idx}.Wv"] = Wv
            tensors[f"L{l_idx}.Wo"] = Wo
            layers_cfg.append({"heads": h_cfg, "d_ff": int(W1.shape[1])})

    # =========================================================================
    # Layer 0: Global Stone-Count Head + Scratch Clear + Loop-0 Board Init
    # =========================================================================
    Wq0 = np.zeros((d_model, 1), dtype=np.float64)
    Wk0 = np.zeros((d_model, 1), dtype=np.float64)
    Wv0 = np.zeros((d_model, 1), dtype=np.float64)
    Wo0 = np.zeros((1, d_model), dtype=np.float64)
    Wq0[D["ONE"], 0] = 1.0
    Wk0[D["ONE"], 0] = -40.0
    Wk0[D["IS_CELL"], 0] = 80.0
    Wv0[D["IS_X"], 0] = 225.0
    Wv0[D["IS_O"], 0] = -225.0
    Wo0[0, D["DIFF_XO"]] = 1.0
    L0_heads = ([{"dk": 1, "dv": 1, "mask": "none"}], Wq0, Wk0, Wv0, Wo0)

    mlp0 = MLPBuilder(d_model, D["ONE"])
    for dim in D.scratch_nonneg:
        mlp0.clear_nonneg(dim)
    for dim in D.scratch_signed:
        mlp0.clear_signed(dim)

    base_cell_init = {D["IS_CELL"]: 500.0, D["INIT_DONE"]: -1000.0}

    def init_cond(extra_in, thresh, outs):
        d = dict(base_cell_init)
        for k, v in extra_in.items():
            d[k] = d.get(k, 0.0) + v
        mlp0.add_step05(d, 500 + thresh, outs)

    init_cond({D["IS_X"]: 500.0, D["DIFF_XO"]: -1.0}, 500, {D["REAL_MY"]: 1.0, D["CUR_MY"]: 1.0})
    init_cond({D["IS_O"]: 500.0, D["DIFF_XO"]: +1.0}, 501, {D["REAL_MY"]: 1.0, D["CUR_MY"]: 1.0})
    init_cond({D["IS_O"]: 500.0, D["DIFF_XO"]: -1.0}, 500, {D["REAL_OPP"]: 1.0, D["CUR_OPP"]: 1.0})
    init_cond({D["IS_X"]: 500.0, D["DIFF_XO"]: +1.0}, 501, {D["REAL_OPP"]: 1.0, D["CUR_OPP"]: 1.0})

    mlp0.add_step05(
        {D["IS_CELL"]: 1.0, D["INIT_DONE"]: -2.0, D["IS_X"]: -2.0, D["IS_O"]: -2.0},
        1,
        {D["REAL_EMPTY"]: 1.0},
    )
    mlp0.add_step05(
        {D["ONE"]: 1.0, D["IS_CELL"]: -2.0, D["INIT_DONE"]: -2.0},
        1,
        {D["FINAL_SCORE"]: -500.0},
    )
    mlp0.add_step05({D["ONE"]: 1.0, D["INIT_DONE"]: -2.0}, 1, {D["INIT_DONE"]: 1.0})
    add_layer(L0_heads, mlp0)

    # =========================================================================
    # Layer 1: +-1 Neighbor Shift along all 4 axes (8 heads, dk=4, dv=3)
    # =========================================================================
    l1_heads_list = []
    for a, (dr, dc) in enumerate(AXES):
        for s in (-1, 1):
            vmap = [
                (D["CUR_MY"], D[ray_name(a, s, "my")]),
                (D["CUR_OPP"], D[ray_name(a, s, "opp")]),
                (None, D[ray_name(a, s, "wall")]),
            ]
            l1_heads_list.append(make_shift_head(D, s * dr, s * dc, vmap, [0.0, 0.0, 1.0]))
    add_layer(pack_heads(d_model, l1_heads_list), MLPBuilder(d_model, D["ONE"]))

    # =========================================================================
    # Layer 2: +-2 (carrying +-2 & +-3) and +-4 Shifts + Window Pattern Counts
    # =========================================================================
    l2_heads_list = []
    for a, (dr, dc) in enumerate(AXES):
        for s in (-1, 1):
            vmap23 = [
                (D["CUR_MY"], D[ray_name(a, 2 * s, "my")]),
                (D["CUR_OPP"], D[ray_name(a, 2 * s, "opp")]),
                (None, D[ray_name(a, 2 * s, "wall")]),
                (D[ray_name(a, s, "my")], D[ray_name(a, 3 * s, "my")]),
                (D[ray_name(a, s, "opp")], D[ray_name(a, 3 * s, "opp")]),
                (D[ray_name(a, s, "wall")], D[ray_name(a, 3 * s, "wall")]),
            ]
            l2_heads_list.append(make_shift_head(D, 2 * s * dr, 2 * s * dc, vmap23, [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]))

            vmap4 = [
                (D["CUR_MY"], D[ray_name(a, 4 * s, "my")]),
                (D["CUR_OPP"], D[ray_name(a, 4 * s, "opp")]),
                (None, D[ray_name(a, 4 * s, "wall")]),
            ]
            l2_heads_list.append(make_shift_head(D, 4 * s * dr, 4 * s * dc, vmap4, [0.0, 0.0, 1.0]))

    mlp2 = MLPBuilder(d_model, D["ONE"])
    not_empty = {D["ONE"]: 1.0, D["IS_CELL"]: -1.0, D["CUR_MY"]: 1.0, D["CUR_OPP"]: 1.0}

    for a in range(4):
        for s in range(-4, 1):
            offs = [k for k in range(s, s + 5) if k != 0]
            my_sum = {D[ray_name(a, k, "my")]: 1.0 for k in offs}
            opp_sum = {D[ray_name(a, k, "opp")]: 1.0 for k in offs}

            my_blk = dict(not_empty)
            opp_blk = dict(not_empty)
            for k in offs:
                my_blk[D[ray_name(a, k, "opp")]] = my_blk.get(D[ray_name(a, k, "opp")], 0.0) + 1.0
                my_blk[D[ray_name(a, k, "wall")]] = my_blk.get(D[ray_name(a, k, "wall")], 0.0) + 1.0
                opp_blk[D[ray_name(a, k, "my")]] = opp_blk.get(D[ray_name(a, k, "my")], 0.0) + 1.0
                opp_blk[D[ray_name(a, k, "wall")]] = opp_blk.get(D[ray_name(a, k, "wall")], 0.0) + 1.0

            # Since offs has 4 binary entries, max sum is 4 -> use ge_int05 for 4!
            mlp2.add_ge_int05(my_sum, 4, my_blk, {D["MY_W5_SUM"]: 1.0})
            mlp2.add_ge_int05(opp_sum, 4, opp_blk, {D["OPP_W5_SUM"]: 1.0})
            mlp2.add_eq_int05(my_sum, 3, my_blk, {D[f"MY_F4_{a}"]: 1.0})
            mlp2.add_eq_int05(opp_sum, 3, opp_blk, {D[f"OPP_F4_{a}"]: 1.0})
            mlp2.add_eq_int05(my_sum, 2, my_blk, {D["MY_S3_SUM"]: 1.0})
            mlp2.add_eq_int05(opp_sum, 2, opp_blk, {D["OPP_S3_SUM"]: 1.0})
            mlp2.add_eq_int05(my_sum, 1, my_blk, {D["MY_S2_SUM"]: 1.0})
            mlp2.add_eq_int05(opp_sum, 1, opp_blk, {D["OPP_S2_SUM"]: 1.0})

        for t in range(-4, 0):
            inner_offs = [k for k in range(t + 1, t + 5) if k != 0]
            all_offs = [k for k in range(t, t + 6) if k != 0]
            ends = [t, t + 5]

            my_in = {D[ray_name(a, k, "my")]: 1.0 for k in inner_offs}
            opp_in = {D[ray_name(a, k, "opp")]: 1.0 for k in inner_offs}

            my_forbid = dict(not_empty)
            opp_forbid = dict(not_empty)
            for k in all_offs:
                my_forbid[D[ray_name(a, k, "opp")]] = my_forbid.get(D[ray_name(a, k, "opp")], 0.0) + 1.0
                my_forbid[D[ray_name(a, k, "wall")]] = my_forbid.get(D[ray_name(a, k, "wall")], 0.0) + 1.0
                opp_forbid[D[ray_name(a, k, "my")]] = opp_forbid.get(D[ray_name(a, k, "my")], 0.0) + 1.0
                opp_forbid[D[ray_name(a, k, "wall")]] = opp_forbid.get(D[ray_name(a, k, "wall")], 0.0) + 1.0
            for e in ends:
                my_forbid[D[ray_name(a, e, "my")]] = my_forbid.get(D[ray_name(a, e, "my")], 0.0) + 1.0
                opp_forbid[D[ray_name(a, e, "opp")]] = opp_forbid.get(D[ray_name(a, e, "opp")], 0.0) + 1.0

            mlp2.add_eq_int05(my_in, 2, my_forbid, {D[f"MY_RAW_O3_{a}"]: 1.0})
            mlp2.add_eq_int05(opp_in, 2, opp_forbid, {D[f"OPP_RAW_O3_{a}"]: 1.0})
            mlp2.add_eq_int05(my_in, 1, my_forbid, {D["MY_O2_SUM"]: 1.0})
            mlp2.add_eq_int05(opp_in, 1, opp_forbid, {D["OPP_O2_SUM"]: 1.0})

    near_expr = {}
    for a in range(4):
        for off in OFFSETS:
            near_expr[D[ray_name(a, off, "my")]] = 1.0
            near_expr[D[ray_name(a, off, "opp")]] = 1.0
    for d_ne, w_ne in not_empty.items():
        near_expr[d_ne] = near_expr.get(d_ne, 0.0) - 40.0 * w_ne
    mlp2.add_relu(near_expr, 0.0, {D["NEAR_STONE"]: 1.0})

    add_layer(pack_heads(d_model, l2_heads_list), mlp2)

    # =========================================================================
    # Layer 2b (MLP-only): Per-Axis Boolean Clamping & Primary Threat Flags
    # =========================================================================
    mlp2b = MLPBuilder(d_model, D["ONE"])
    for a in range(4):
        mlp2b.add_step05({D[f"MY_RAW_O3_{a}"]: 1.0}, 1, {D[f"MY_O3_AX_{a}"]: 1.0})
        mlp2b.add_step05({D[f"OPP_RAW_O3_{a}"]: 1.0}, 1, {D[f"OPP_O3_AX_{a}"]: 1.0})

    mlp2b.add_step05({D["MY_W5_SUM"]: 1.0}, 1, {D["CUR_MAKES_5"]: 1.0})
    mlp2b.add_step05({D["OPP_W5_SUM"]: 1.0}, 1, {D["OPP_MAKES_5"]: 1.0})

    my_f4_all = {D[f"MY_F4_{a}"]: 1.0 for a in range(4)}
    opp_f4_all = {D[f"OPP_F4_{a}"]: 1.0 for a in range(4)}
    mlp2b.add_step05(my_f4_all, 2, {D["MY_OPEN4_D4"]: 1.0})
    mlp2b.add_step05(opp_f4_all, 2, {D["OPP_OPEN4_D4"]: 1.0})
    mlp2b.add_step05(my_f4_all, 1, {D["MY_HAS_F4"]: 1.0})
    mlp2b.add_step05(opp_f4_all, 1, {D["OPP_HAS_F4"]: 1.0})
    mlp2b.add_step05({D["NEAR_STONE"]: 1.0}, 1, {D["IS_NEAR"]: 1.0})
    add_layer(None, mlp2b)

    # =========================================================================
    # Layer 2c (MLP-only): Compound Multi-Axis Threats & Move Evaluation Scores
    # =========================================================================
    mlp2c = MLPBuilder(d_model, D["ONE"])

    my_o3_all = {D[f"MY_O3_AX_{a}"]: 1.0 for a in range(4)}
    opp_o3_all = {D[f"OPP_O3_AX_{a}"]: 1.0 for a in range(4)}

    my_43_in = dict(my_o3_all)
    my_43_in[D["MY_HAS_F4"]] = 4.0
    opp_43_in = dict(opp_o3_all)
    opp_43_in[D["OPP_HAS_F4"]] = 4.0

    unstop_in = dict(my_43_in)
    unstop_in[D["CUR_MAKES_5"]] = 5.0
    unstop_in[D["MY_OPEN4_D4"]] = 5.0
    mlp2c.add_step05(unstop_in, 5, {D["CUR_MAKES_UNSTOP"]: 1.0})

    mlp2c.add_step05(my_43_in, 5, {D["CUR_PICK_SCORE"]: 16.0, D["CUR_ATK_VAL"]: 25.0})
    mlp2c.add_step05(opp_43_in, 5, {D["CUR_PICK_SCORE"]: 7.0})
    mlp2c.add_step05(my_o3_all, 2, {D["CUR_PICK_SCORE"]: 5.5, D["CUR_ATK_VAL"]: 14.0})
    mlp2c.add_step05(opp_o3_all, 2, {D["CUR_PICK_SCORE"]: 4.0})

    mlp2c.add_relu(
        {D["TIE_PRIOR"]: 1.0, D["IS_CELL"]: 1.0, D["ONE"]: -1.0, D["CUR_MY"]: -1.0, D["CUR_OPP"]: -1.0},
        0.0,
        {D["CUR_PICK_SCORE"]: 1.0},
    )

    pick_terms = {
        D["IS_NEAR"]: 0.60,
        D["CUR_MAKES_5"]: 100.0,
        D["OPP_MAKES_5"]: 55.0,
        D["MY_OPEN4_D4"]: 28.0,
        D["OPP_OPEN4_D4"]: 10.0,
        D["MY_S3_SUM"]: 0.18,
        D["OPP_S3_SUM"]: 0.10,
        D["MY_O2_SUM"]: 0.36,
        D["OPP_O2_SUM"]: 0.24,
        D["MY_S2_SUM"]: 0.05,
        D["OPP_S2_SUM"]: 0.03,
    }
    atk_terms = {
        D["CUR_MAKES_5"]: 100.0,
        D["MY_OPEN4_D4"]: 40.0,
        D["MY_S3_SUM"]: 0.25,
        D["MY_O2_SUM"]: 0.65,
        D["MY_S2_SUM"]: 0.08,
        D["OPP_O2_SUM"]: 0.15,
    }
    for a in range(4):
        pick_terms[D[f"MY_O3_AX_{a}"]] = 1.60
        pick_terms[D[f"MY_F4_{a}"]] = 1.15
        pick_terms[D[f"OPP_O3_AX_{a}"]] = 0.90
        atk_terms[D[f"MY_O3_AX_{a}"]] = 3.20
        atk_terms[D[f"MY_F4_{a}"]] = 1.00
        atk_terms[D[f"OPP_O3_AX_{a}"]] = 0.25

    mlp2c.add_relu(pick_terms, 0.0, {D["CUR_PICK_SCORE"]: 1.0})
    mlp2c.add_relu(atk_terms, 0.0, {D["CUR_ATK_VAL"]: 1.0})
    add_layer(None, mlp2c)

    # =========================================================================
    # Layer 3: Global Argmax Heads + Distance Computation MLP
    # =========================================================================
    Wq3_0 = np.zeros((d_model, 1), dtype=np.float64)
    Wk3_0 = np.zeros((d_model, 1), dtype=np.float64)
    Wv3_0 = np.zeros((d_model, 6), dtype=np.float64)
    Wo3_0 = np.zeros((6, d_model), dtype=np.float64)

    Wq3_0[D["ONE"], 0] = 1.0
    Wk3_0[D["CUR_PICK_SCORE"], 0] = 16384.0
    Wk3_0[D["ONE"], 0] = -500.0
    Wk3_0[D["IS_CELL"], 0] = 500.0
    Wk3_0[D["CUR_MY"], 0] = -500.0
    Wk3_0[D["CUR_OPP"], 0] = -500.0
    Wk3_0[D["IS_SINK"], 0] = 250.0

    for idx_v, (s_d, t_d) in enumerate([
        (D["ROW"], D["WIN_ROW"]),
        (D["COL"], D["WIN_COL"]),
        (D["IS_CELL"], D["WIN_IS_CELL"]),
        (D["CUR_ATK_VAL"], D["WIN_ATK_VAL"]),
        (D["CUR_MAKES_5"], D["WIN_MAKES_5"]),
        (D["CUR_MAKES_UNSTOP"], D["WIN_MAKES_UNSTOP"]),
    ]):
        Wv3_0[s_d, idx_v] = 1.0
        Wo3_0[idx_v, t_d] = 1.0

    Wq3_1 = np.zeros((d_model, 1), dtype=np.float64)
    Wk3_1 = np.zeros((d_model, 1), dtype=np.float64)
    Wv3_1 = np.zeros((d_model, 3), dtype=np.float64)
    Wo3_1 = np.zeros((3, d_model), dtype=np.float64)

    PENALTY_TRIED = 8388608.0  # 2^23
    Wq3_1[D["ONE"], 0] = 1.0
    Wk3_1[D["S_BASE"], 0] = 16384.0
    Wk3_1[D["ONE"], 0] = -PENALTY_TRIED
    Wk3_1[D["UNTRIED"], 0] = +PENALTY_TRIED
    Wk3_1[D["IS_SINK"], 0] = PENALTY_TRIED - 128.0

    for idx_v, (s_d, t_d) in enumerate([
        (D["ROW"], D["NEXT_ROW"]),
        (D["COL"], D["NEXT_COL"]),
        (D["IS_CELL"], D["HAS_UNTRIED"]),
    ]):
        Wv3_1[s_d, idx_v] = 1.0
        Wo3_1[idx_v, t_d] = 1.0

    L3_heads = pack_heads(d_model, [
        ({"dk": 1, "dv": 6, "mask": "none"}, Wq3_0, Wk3_0, Wv3_0, Wo3_0),
        ({"dk": 1, "dv": 3, "mask": "none"}, Wq3_1, Wk3_1, Wv3_1, Wo3_1),
    ])

    mlp3 = MLPBuilder(d_model, D["ONE"])
    mlp3.add_relu({D["ROW"]: 1.0, D["WIN_ROW"]: -1.0}, 0.0, {D["DIST_CUR"]: 1.0})
    mlp3.add_relu({D["WIN_ROW"]: 1.0, D["ROW"]: -1.0}, 0.0, {D["DIST_CUR"]: 1.0})
    mlp3.add_relu({D["COL"]: 1.0, D["WIN_COL"]: -1.0}, 0.0, {D["DIST_CUR"]: 1.0})
    mlp3.add_relu({D["WIN_COL"]: 1.0, D["COL"]: -1.0}, 0.0, {D["DIST_CUR"]: 1.0})

    mlp3.add_relu({D["ROW"]: 1.0, D["NEXT_ROW"]: -1.0}, 0.0, {D["DIST_NEXT"]: 1.0})
    mlp3.add_relu({D["NEXT_ROW"]: 1.0, D["ROW"]: -1.0}, 0.0, {D["DIST_NEXT"]: 1.0})
    mlp3.add_relu({D["COL"]: 1.0, D["NEXT_COL"]: -1.0}, 0.0, {D["DIST_NEXT"]: 1.0})
    mlp3.add_relu({D["NEXT_COL"]: 1.0, D["COL"]: -1.0}, 0.0, {D["DIST_NEXT"]: 1.0})
    add_layer(L3_heads, mlp3)

    # =========================================================================
    # Layer 3b (MLP-only): Snap Digital Control Booleans for Transitions
    # =========================================================================
    mlp3b = MLPBuilder(d_model, D["ONE"])
    mlp3b.add_step05(
        {D["IS_CELL"]: 2.0, D["WIN_IS_CELL"]: 2.0, D["ONE"]: -3.0, D["DIST_CUR"]: -1.0},
        1,
        {D["PICKED_CUR"]: 1.0},
    )
    mlp3b.add_step05(
        {D["IS_CELL"]: 2.0, D["HAS_UNTRIED"]: 2.0, D["ONE"]: -3.0, D["DIST_NEXT"]: -1.0},
        1,
        {D["PICKED_NEXT"]: 1.0},
    )
    mlp3b.add_step05({D["ONE"]: 1.0, D["PH1"]: -1.0, D["PH2"]: -1.0, D["PH_HALT"]: -1.0}, 1, {D["ACT_PH0"]: 1.0})
    mlp3b.add_step05({D["PH1"]: 1.0, D["PH_HALT"]: -1.0}, 1, {D["ACT_PH1"]: 1.0})
    mlp3b.add_step05({D["PH2"]: 1.0, D["PH_HALT"]: -1.0}, 1, {D["ACT_PH2"]: 1.0})

    mlp3b.add_step05({D["WIN_MAKES_5"]: 1.0, D["ONE"]: 1.0, D["WIN_IS_CELL"]: -1.0}, 1, {D["HALT_NOW0"]: 1.0})
    mlp3b.add_step05({D["HAS_UNTRIED"]: 1.0}, 1, {D["HAS_NEXT_B"]: 1.0})
    mlp3b.add_step05({D["WIN_MAKES_5"]: 1.0}, 1, {D["M5_3_B"]: 1.0})
    mlp3b.add_step05({D["WIN_MAKES_UNSTOP"]: 1.0}, 1, {D["MU_3_B"]: 1.0})
    add_layer(None, mlp3b)

    # =========================================================================
    # Layer 3c (MLP-only): Minimax State-Machine & Virtual Board Updates
    # =========================================================================
    mlp3c = MLPBuilder(d_model, D["ONE"])

    # --- Phase 0 (End of Loop 0: Real Board 1-Ply Scan) ---
    mlp3c.add_step05(
        {D["ACT_PH0"]: 1.0, D["IS_CELL"]: 1.0, D["REAL_EMPTY"]: -1.0},
        2,
        {D["FINAL_SCORE"]: -500.0},
    )
    mlp3c.add_gated_nonneg(
        {D["CUR_PICK_SCORE"]: 1.0},
        {D["ACT_PH0"]: 1.0, D["REAL_EMPTY"]: 1.0},
        {D["S_BASE"]: 1.0, D["FINAL_SCORE"]: 1.0},
        gate_target=2,
        M=256.0,
    )
    mlp3c.add_step05(
        {D["ACT_PH0"]: 1.0, D["REAL_EMPTY"]: 1.0, D["CUR_MAKES_5"]: 1.0},
        3,
        {D["FINAL_SCORE"]: 1000.0},
    )
    mlp3c.add_step05(
        {D["ACT_PH0"]: 1.0, D["REAL_EMPTY"]: 1.0, D["IS_NEAR"]: 1.0, D["CUR_MAKES_5"]: -1.0},
        3,
        {D["FINAL_SCORE"]: 200.0},
    )
    mlp3c.add_step05({D["ACT_PH0"]: 1.0, D["HALT_NOW0"]: 1.0}, 2, {D["PH_HALT"]: 1.0})
    mlp3c.add_step05(
        {D["ACT_PH0"]: 1.0, D["REAL_EMPTY"]: 1.0, D["HALT_NOW0"]: -1.0, D["PICKED_CUR"]: -1.0},
        2,
        {D["UNTRIED"]: 1.0},
    )
    mlp3c.add_step05(
        {D["ACT_PH0"]: 1.0, D["PICKED_CUR"]: 1.0, D["HALT_NOW0"]: -1.0},
        2,
        {D["ACTIVE_ROOT"]: 1.0},
    )
    mlp3c.add_gated_signed(
        {D["REAL_OPP"]: 1.0, D["CUR_MY"]: -1.0},
        {D["ACT_PH0"]: 1.0, D["HALT_NOW0"]: -1.0},
        {D["CUR_MY"]: 1.0},
        gate_target=1,
        M=8.0,
    )
    mlp3c.add_gated_signed(
        {D["REAL_MY"]: 1.0, D["PICKED_CUR"]: 1.0, D["CUR_OPP"]: -1.0},
        {D["ACT_PH0"]: 1.0, D["HALT_NOW0"]: -1.0},
        {D["CUR_OPP"]: 1.0},
        gate_target=1,
        M=8.0,
    )
    mlp3c.add_step05({D["ACT_PH0"]: 1.0, D["HALT_NOW0"]: -1.0}, 1, {D["PH1"]: 1.0})

    # --- Phase 1 (End of Ply 2: Opponent's Best Counter-Move Found) ---
    mlp3c.add_gated_nonneg(
        {D["WIN_ATK_VAL"]: 1.0},
        {D["ACT_PH1"]: 1.0, D["ACTIVE_ROOT"]: 1.0},
        {D["V_OPP2"]: 1.0},
        gate_target=2,
        M=256.0,
    )
    mlp3c.add_step05(
        {D["ACT_PH1"]: 1.0, D["ACTIVE_ROOT"]: 1.0, D["M5_3_B"]: 1.0},
        3,
        {D["OPP_WINS2"]: 1.0},
    )
    mlp3c.add_step05(
        {D["ACT_PH1"]: 1.0, D["ACTIVE_ROOT"]: 1.0, D["MU_3_B"]: 1.0},
        3,
        {D["OPP_UNSTOP2"]: 1.0},
    )
    mlp3c.add_gated_signed(
        {D["REAL_MY"]: 1.0, D["ACTIVE_ROOT"]: 1.0, D["CUR_MY"]: -1.0},
        {D["ACT_PH1"]: 1.0},
        {D["CUR_MY"]: 1.0},
        gate_target=1,
        M=8.0,
    )
    mlp3c.add_gated_signed(
        {D["REAL_OPP"]: 1.0, D["PICKED_CUR"]: 1.0, D["CUR_OPP"]: -1.0},
        {D["ACT_PH1"]: 1.0},
        {D["CUR_OPP"]: 1.0},
        gate_target=1,
        M=8.0,
    )
    mlp3c.add_step05({D["ACT_PH1"]: 1.0}, 1, {D["PH1"]: -1.0, D["PH2"]: 1.0})

    # --- Phase 2 (End of Ply 3: Delta Update Keeping Unrounded S_BASE Intact!) ---
    # Remove the +200 active baseline iff ACT_PH2==1 AND ACTIVE_ROOT==1 AND FINAL_SCORE >= 100
    mlp3c.add_step05(
        {D["ACT_PH2"]: 100.0, D["ACTIVE_ROOT"]: 100.0, D["FINAL_SCORE"]: 0.01},
        201,
        {D["FINAL_SCORE"]: -200.0},
    )
    # Case 1 (OPP_WINS2 == 1): Ply-2 Blunder -> S_BASE + 20.0
    mlp3c.add_step05(
        {D["ACT_PH2"]: 1.0, D["ACTIVE_ROOT"]: 1.0, D["OPP_WINS2"]: 1.0},
        3,
        {D["FINAL_SCORE"]: 20.0},
    )
    # Case 2 (OPP_WINS2 == 0 and M5_3_B == 1): Verified Ply-3 5-in-a-row -> S_BASE + 800.0
    mlp3c.add_step05(
        {D["ACT_PH2"]: 1.0, D["ACTIVE_ROOT"]: 1.0, D["OPP_WINS2"]: -1.0, D["M5_3_B"]: 1.0},
        3,
        {D["FINAL_SCORE"]: 800.0},
    )
    # Case 3 (OPP_WINS2 == 0 and M5_3_B == 0 and OPP_UNSTOP2 == 1): Ply-4 Loss -> S_BASE + 55 + ReLU(25 - 0.2*V_OPP2)
    c3_gate = {D["ACT_PH2"]: 1.0, D["ACTIVE_ROOT"]: 1.0, D["OPP_WINS2"]: -1.0, D["M5_3_B"]: -1.0, D["OPP_UNSTOP2"]: 1.0}
    mlp3c.add_step05(c3_gate, 3, {D["FINAL_SCORE"]: 55.0})
    mlp3c.add_gated_nonneg(
        {D["V_OPP2"]: -0.20},
        c3_gate,
        {D["FINAL_SCORE"]: 1.0},
        val_bias=25.0,
        gate_target=3,
        M=256.0,
    )
    # Case 4a (OPP_WINS2==0, OPP_UNSTOP2==0, M5_3_B==0, MU_3_B==1): Verified 3-Ply VCF / Four-Three Win!
    c4a_gate = {D["ACT_PH2"]: 1.0, D["ACTIVE_ROOT"]: 1.0, D["OPP_WINS2"]: -1.0, D["OPP_UNSTOP2"]: -1.0, D["M5_3_B"]: -1.0, D["MU_3_B"]: 1.0}
    mlp3c.add_step05(c4a_gate, 3, {D["FINAL_SCORE"]: 580.0})
    mlp3c.add_gated_nonneg(
        {D["WIN_ATK_VAL"]: 0.50, D["V_OPP2"]: -0.30},
        c4a_gate,
        {D["FINAL_SCORE"]: 1.0},
        val_bias=20.0,
        gate_target=3,
        M=256.0,
    )
    # Case 4b (Normal 3-ply Minimax fight): S_BASE + 140 + ReLU(75 - 0.85*V_OPP2 + 0.70*WIN_ATK_VAL)
    norm_gate = {
        D["ACT_PH2"]: 1.0,
        D["ACTIVE_ROOT"]: 1.0,
        D["OPP_WINS2"]: -1.0,
        D["OPP_UNSTOP2"]: -1.0,
        D["M5_3_B"]: -1.0,
        D["MU_3_B"]: -1.0,
    }
    mlp3c.add_step05(norm_gate, 2, {D["FINAL_SCORE"]: 140.0})
    mlp3c.add_gated_nonneg(
        {D["V_OPP2"]: -0.85, D["WIN_ATK_VAL"]: 0.70},
        norm_gate,
        {D["FINAL_SCORE"]: 1.0},
        val_bias=75.0,
        gate_target=2,
        M=256.0,
    )

    # Clear old ACTIVE_ROOT (and its temporary Ply-2 fields)
    mlp3c.add_step05({D["ACT_PH2"]: 1.0, D["ACTIVE_ROOT"]: 1.0}, 2, {D["ACTIVE_ROOT"]: -1.0})
    mlp3c.add_gated_nonneg({D["V_OPP2"]: 1.0}, {D["ACT_PH2"]: 1.0, D["ACTIVE_ROOT"]: 1.0}, {D["V_OPP2"]: -1.0}, gate_target=2, M=256.0)
    mlp3c.add_gated_nonneg({D["OPP_WINS2"]: 1.0}, {D["ACT_PH2"]: 1.0, D["ACTIVE_ROOT"]: 1.0}, {D["OPP_WINS2"]: -1.0}, gate_target=2, M=8.0)
    mlp3c.add_gated_nonneg({D["OPP_UNSTOP2"]: 1.0}, {D["ACT_PH2"]: 1.0, D["ACTIVE_ROOT"]: 1.0}, {D["OPP_UNSTOP2"]: -1.0}, gate_target=2, M=8.0)

    # Launch next candidate (ACT_PH2=1 and HAS_NEXT_B=1) vs Halt (ACT_PH2=1 and HAS_NEXT_B=0)
    mlp3c.add_step05(
        {D["ACT_PH2"]: 1.0, D["HAS_NEXT_B"]: 1.0, D["PICKED_NEXT"]: 1.0},
        3,
        {D["ACTIVE_ROOT"]: 1.0, D["UNTRIED"]: -1.0},
    )
    mlp3c.add_gated_signed(
        {D["REAL_OPP"]: 1.0, D["CUR_MY"]: -1.0},
        {D["ACT_PH2"]: 1.0, D["HAS_NEXT_B"]: 1.0},
        {D["CUR_MY"]: 1.0},
        gate_target=2,
        M=8.0,
    )
    mlp3c.add_gated_signed(
        {D["REAL_MY"]: 1.0, D["PICKED_NEXT"]: 1.0, D["CUR_OPP"]: -1.0},
        {D["ACT_PH2"]: 1.0, D["HAS_NEXT_B"]: 1.0},
        {D["CUR_OPP"]: 1.0},
        gate_target=2,
        M=8.0,
    )
    mlp3c.add_step05({D["ACT_PH2"]: 1.0, D["HAS_NEXT_B"]: 1.0}, 2, {D["PH2"]: -1.0, D["PH1"]: 1.0})

    mlp3c.add_gated_signed(
        {D["REAL_MY"]: 1.0, D["CUR_MY"]: -1.0},
        {D["ACT_PH2"]: 1.0, D["HAS_NEXT_B"]: -1.0},
        {D["CUR_MY"]: 1.0},
        gate_target=1,
        M=8.0,
    )
    mlp3c.add_gated_signed(
        {D["REAL_OPP"]: 1.0, D["CUR_OPP"]: -1.0},
        {D["ACT_PH2"]: 1.0, D["HAS_NEXT_B"]: -1.0},
        {D["CUR_OPP"]: 1.0},
        gate_target=1,
        M=8.0,
    )
    mlp3c.add_step05({D["ACT_PH2"]: 1.0, D["HAS_NEXT_B"]: -1.0}, 1, {D["PH2"]: -1.0, D["PH_HALT"]: 1.0})
    add_layer(None, mlp3c)

    # =========================================================================
    # Layer 4: Anytime Best-Move Readout Broadcast to Token 0 (Col) & Token 1 (Row)
    # =========================================================================
    Wq4 = np.zeros((d_model, 1), dtype=np.float64)
    Wk4 = np.zeros((d_model, 1), dtype=np.float64)
    Wv4 = np.zeros((d_model, 2), dtype=np.float64)
    Wo4 = np.zeros((2, d_model), dtype=np.float64)

    Wq4[D["ONE"], 0] = 1.0
    Wk4[D["FINAL_SCORE"], 0] = 16384.0
    Wv4[D["COL"], 0] = 1.0
    Wv4[D["ROW"], 1] = 1.0
    Wo4[0, D["CUR_BEST_COL"]] = 1.0
    Wo4[1, D["CUR_BEST_ROW"]] = 1.0

    L4_heads = ([{"dk": 1, "dv": 2, "mask": "none"}], Wq4, Wk4, Wv4, Wo4)

    mlp4 = MLPBuilder(d_model, D["ONE"])
    mlp4.add_gated_signed(
        {D["CUR_BEST_COL"]: 1.0, D["BEST_COL"]: -1.0},
        {D["IS_OUT0"]: 1.0},
        {D["BEST_COL"]: 1.0},
        gate_target=1,
        M=32.0,
    )
    mlp4.add_gated_signed(
        {D["CUR_BEST_ROW"]: 1.0, D["BEST_ROW"]: -1.0},
        {D["IS_OUT1"]: 1.0},
        {D["BEST_ROW"]: 1.0},
        gate_target=1,
        M=32.0,
    )
    add_layer(L4_heads, mlp4)

    # =========================================================================
    # Linear Readout (Concave Parabola Decoder -> Coordinate String e.g. "H8")
    # =========================================================================
    col_labels = [chr(ord("A") + c) for c in range(BOARD_SIZE)]
    row_labels = [str(BOARD_SIZE - r) for r in range(BOARD_SIZE)]
    alphabet = [""] + col_labels + row_labels

    W_out = np.zeros((d_model, len(alphabet)), dtype=np.float64)
    b_out = np.zeros((len(alphabet),), dtype=np.float64)

    b_out[0] = 100.0
    W_out[D["IS_OUT0"], 0] = -600.0
    W_out[D["IS_OUT1"], 0] = -600.0

    for c in range(BOARD_SIZE):
        idx = 1 + c
        b_out[idx] = -500.0
        W_out[D["IS_OUT0"], idx] = 500.0 - float(c * c)
        W_out[D["BEST_COL"], idx] = float(2 * c)

    for r in range(BOARD_SIZE):
        idx = 1 + BOARD_SIZE + r
        b_out[idx] = -500.0
        W_out[D["IS_OUT1"], idx] = 500.0 - float(r * r)
        W_out[D["BEST_ROW"], idx] = float(2 * r)

    tensors["out.W"] = W_out
    tensors["out.b"] = b_out

    # =========================================================================
    # Save network.json, dims.json, example_input.txt, and sparse weights.npz
    # =========================================================================
    os.makedirs(out_dir, exist_ok=True)
    net_cfg = {
        "d_model": d_model,
        "fields": ["ascii_byte", "char_pos"],
        "layers": layers_cfg,
        "loops": {"const": 13, "lin": 0, "div": 1, "log2": 0},
        "alphabet": alphabet,
    }
    with open(os.path.join(out_dir, "network.json"), "w", encoding="utf-8") as f:
        json.dump(net_cfg, f, indent=2)

    with open(os.path.join(out_dir, "dims.json"), "w", encoding="utf-8") as f:
        json.dump(D.idx, f, indent=2)

    npz_dict = {}
    total_params = 0
    nonzero_params = 0
    for k, arr in tensors.items():
        total_params += arr.size
        nz = np.flatnonzero(arr)
        nonzero_params += len(nz)
        if arr.ndim == 2 and len(nz) * 3 < arr.size:
            npz_dict[f"{k}.shape"] = np.array(arr.shape, dtype=np.int64)
            npz_dict[f"{k}.idx"] = nz.astype(np.int64)
            npz_dict[f"{k}.val"] = arr.ravel()[nz].astype(np.float64)
        else:
            npz_dict[k] = arr.astype(np.float64)

    np.savez_compressed(os.path.join(out_dir, "weights.npz"), **npz_dict)

    board = [["." for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
    for r, c in [(7, 4), (7, 5), (7, 6), (6, 7), (8, 7)]:
        board[r][c] = "X"
    for r, c in [(7, 3), (2, 2), (2, 3), (12, 12), (12, 11)]:
        board[r][c] = "O"
    example_txt = "\n".join("".join(row) for row in board)
    with open(os.path.join(out_dir, "example_input.txt"), "w", encoding="utf-8") as f:
        f.write(example_txt)

    print(f"Compiled Gomoku LoopedWSP network -> {out_dir}")
    print(f"  d_model        : {d_model}")
    print(f"  layers / block : {len(layers_cfg)}")
    print(f"  default loops  : {net_cfg['loops']['const']} (1-ply root scan + Top-6 3-ply minimax rollouts)")
    print(f"  total params   : {total_params:,}")
    print(f"  nonzero params : {nonzero_params:,} ({100.0 * nonzero_params / total_params:.2f}% dense)")


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    compile_network(os.path.join(base, "gomoku_net"))
