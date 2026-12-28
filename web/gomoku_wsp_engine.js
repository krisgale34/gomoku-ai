/**
 * Gomoku LoopedWSP — Pure JavaScript Analytic Weight Compiler & Generic Looped Transformer Runner.
 *
 * Bit-for-bit identical to Python `write_weights.py` + `runner/looped.py`:
 *   1. Generic `tokenize(text)` -> (n, 2) array of [ascii_byte, char_pos] (zero Gomoku logic).
 *   2. Generic `runLoopedTransformer(net, text, R)`:
 *        h = emb[0][T[:,0]] + emb[1][T[:,1]]
 *        repeat R times, for each layer in shared block:
 *          h += concat_heads(softmax(Q K^T / sqrt(dk)) V) W_o
 *          h += ReLU(h W1 + b1) W2 + b2
 *        logits = h W_out + b_out
 *        output = "".join(alphabet[argmax(logits[i])])
 */
(function (root) {
  "use strict";

  const BOARD_SIZE = 15;
  const STRIDE = 16;
  const AXES = [
    [0, 1],
    [1, 0],
    [1, 1],
    [1, -1],
  ];
  const OFFSETS = [-4, -3, -2, -1, 1, 2, 3, 4];

  function tokenize(text) {
    const out = new Array(text.length);
    for (let i = 0; i < text.length; i++) {
      const code = text.charCodeAt(i);
      out[i] = [code < 0 ? 0 : code > 127 ? 127 : code, i > 255 ? 255 : i];
    }
    return out;
  }

  function rayName(a, off, kind) {
    const s = off > 0 ? "p" + off : "m" + -off;
    return `RAY_a${a}_${s}_${kind}`;
  }

  class Dims {
    constructor() {
      this.idx = {};
      this.names = [];
      this.scratchNonneg = [];
      this.scratchSigned = [];
    }
    alloc(name, scratch = null) {
      const i = this.names.length;
      this.idx[name] = i;
      this.names.push(name);
      if (scratch === "nonneg") this.scratchNonneg.push(i);
      else if (scratch === "signed") this.scratchSigned.push(i);
      return i;
    }
    get dModel() {
      return this.names.length;
    }
  }

  // Sparse 2D matrix in CSR format (rowPtr, c, v) so zero activations skip an entire row in 1 branch!
  function makeSparse2D(rows, cols, triplets) {
    const map = new Map();
    for (let i = 0; i < triplets.length; i++) {
      const [r, c, v] = triplets[i];
      if (v === 0) continue;
      const key = r * cols + c;
      map.set(key, (map.get(key) || 0) + v);
    }
    const rowBuckets = Array.from({ length: rows }, () => []);
    let nnz = 0;
    for (const [key, val] of map.entries()) {
      if (val !== 0) {
        const r = Math.floor(key / cols);
        const c = key - r * cols;
        rowBuckets[r].push([c, val]);
        nnz++;
      }
    }
    const rowPtr = new Int32Array(rows + 1);
    const cArr = new Int32Array(nnz);
    const vArr = new Float64Array(nnz);
    let ptr = 0;
    for (let r = 0; r < rows; r++) {
      rowPtr[r] = ptr;
      const bucket = rowBuckets[r];
      bucket.sort((a, b) => a[0] - b[0]);
      for (let k = 0; k < bucket.length; k++) {
        cArr[ptr] = bucket[k][0];
        vArr[ptr] = bucket[k][1];
        ptr++;
      }
    }
    rowPtr[rows] = ptr;
    return { rows, cols, nnz, rowPtr, c: cArr, v: vArr };
  }

  class MLPBuilder {
    constructor(dModel) {
      this.dModel = dModel;
      this.units = [];
    }
    addRelu(inObj, bias, outObj) {
      const inPairs = [];
      for (const [k, v] of Object.entries(inObj)) {
        if (v !== 0) inPairs.push([Number(k), Number(v)]);
      }
      const outPairs = [];
      for (const [k, v] of Object.entries(outObj)) {
        if (v !== 0) outPairs.push([Number(k), Number(v)]);
      }
      if (outPairs.length === 0) return;
      this.units.push({ inPairs, bias: Number(bias), outPairs });
    }
    clearNonneg(dim) {
      this.addRelu({ [dim]: 1.0 }, 0.0, { [dim]: -1.0 });
    }
    clearSigned(dim) {
      this.addRelu({ [dim]: 1.0 }, 0.0, { [dim]: -1.0 });
      this.addRelu({ [dim]: -1.0 }, 0.0, { [dim]: 1.0 });
    }
    addStep05(exprObj, k, outObj, extraBias = 0.0) {
      const bHi = extraBias - (k - 0.75);
      const bLo = extraBias - (k - 0.25);
      const outPos = {};
      const outNeg = {};
      for (const [d, w] of Object.entries(outObj)) {
        outPos[d] = 2.0 * w;
        outNeg[d] = -2.0 * w;
      }
      this.addRelu(exprObj, bHi, outPos);
      this.addRelu(exprObj, bLo, outNeg);
    }
    addGeInt05(exprObj, targetK, forbidObj, outObj) {
      const comb = { ...exprObj };
      for (const [d, w] of Object.entries(forbidObj)) {
        comb[d] = (comb[d] || 0) - 10.0 * w;
      }
      this.addStep05(comb, targetK, outObj);
    }
    addEqInt05(exprObj, targetK, forbidObj, outObj) {
      const comb = { ...exprObj };
      for (const [d, w] of Object.entries(forbidObj)) {
        comb[d] = (comb[d] || 0) - 10.0 * w;
      }
      this.addStep05(comb, targetK, outObj);
      const negOut = {};
      for (const [d, w] of Object.entries(outObj)) negOut[d] = -w;
      this.addStep05(comb, targetK + 1, negOut);
    }
    addGatedNonneg(valObj, gateObj, outObj, valBias = 0.0, gateTarget = 1, M = 256.0) {
      const inD = { ...valObj };
      for (const [d, w] of Object.entries(gateObj)) {
        inD[d] = (inD[d] || 0) + M * w;
      }
      this.addRelu(inD, valBias - M * gateTarget, outObj);
    }
    addGatedSigned(valObj, gateObj, outObj, valBias = 0.0, gateTarget = 1, M = 256.0) {
      const posIn = { ...valObj };
      const negIn = {};
      for (const [d, w] of Object.entries(valObj)) negIn[d] = -w;
      for (const [d, w] of Object.entries(gateObj)) {
        posIn[d] = (posIn[d] || 0) + M * w;
        negIn[d] = (negIn[d] || 0) + M * w;
      }
      this.addRelu(posIn, valBias - M * gateTarget, outObj);
      const negOut = {};
      for (const [d, w] of Object.entries(outObj)) negOut[d] = -w;
      this.addRelu(negIn, -valBias - M * gateTarget, negOut);
    }
    build() {
      const dModel = this.dModel;
      if (this.units.length === 0) {
        return {
          d_ff: 1,
          W1: makeSparse2D(dModel, 1, []),
          b1: new Float64Array(1),
          W2: makeSparse2D(1, dModel, []),
          b2: new Float64Array(dModel),
        };
      }
      const dFf = this.units.length;
      const t1 = [];
      const b1 = new Float64Array(dFf);
      const t2 = [];
      const b2 = new Float64Array(dModel);
      for (let m = 0; m < dFf; m++) {
        const u = this.units[m];
        b1[m] = u.bias;
        for (const [r, v] of u.inPairs) t1.push([r, m, v]);
        for (const [c, v] of u.outPairs) t2.push([m, c, v]);
      }
      return {
        d_ff: dFf,
        W1: makeSparse2D(dModel, dFf, t1),
        b1,
        W2: makeSparse2D(dFf, dModel, t2),
        b2,
      };
    }
  }

  function compileGomokuNetwork() {
    const D = new Dims();
    const I = D.idx;

    for (const name of [
      "ONE", "IS_CELL", "IS_SINK", "IS_OUT0", "IS_OUT1",
      "ROW", "COL", "R2C2", "TIE_PRIOR", "IS_X", "IS_O",
    ]) D.alloc(name);

    for (const name of [
      "INIT_DONE", "REAL_MY", "REAL_OPP", "REAL_EMPTY",
      "CUR_MY", "CUR_OPP", "PH1", "PH2", "PH_HALT",
      "S_BASE", "UNTRIED", "ACTIVE_ROOT",
      "V_OPP2", "OPP_WINS2", "OPP_UNSTOP2",
      "FINAL_SCORE", "BEST_COL", "BEST_ROW",
    ]) D.alloc(name);

    D.alloc("DIFF_XO", "signed");
    for (let a = 0; a < 4; a++) {
      for (const off of OFFSETS) {
        for (const kind of ["my", "opp", "wall"]) {
          D.alloc(rayName(a, off, kind), "nonneg");
        }
      }
    }

    D.alloc("MY_W5_SUM", "nonneg");
    D.alloc("OPP_W5_SUM", "nonneg");
    for (let a = 0; a < 4; a++) {
      D.alloc(`MY_F4_${a}`, "nonneg");
      D.alloc(`OPP_F4_${a}`, "nonneg");
      D.alloc(`MY_RAW_O3_${a}`, "nonneg");
      D.alloc(`OPP_RAW_O3_${a}`, "nonneg");
      D.alloc(`MY_O3_AX_${a}`, "nonneg");
      D.alloc(`OPP_O3_AX_${a}`, "nonneg");
    }

    for (const name of [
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
    ]) D.alloc(name, "nonneg");

    const dModel = D.dModel;

    // Embeddings
    const emb0 = new Float64Array(128 * dModel);
    emb0["X".charCodeAt(0) * dModel + I.IS_X] = 1.0;
    emb0["x".charCodeAt(0) * dModel + I.IS_X] = 1.0;
    emb0["O".charCodeAt(0) * dModel + I.IS_O] = 1.0;
    emb0["o".charCodeAt(0) * dModel + I.IS_O] = 1.0;

    const emb1 = new Float64Array(256 * dModel);
    for (let p = 0; p < 256; p++) emb1[p * dModel + I.ONE] = 1.0;
    emb1[0 * dModel + I.IS_OUT0] = 1.0;
    emb1[1 * dModel + I.IS_OUT1] = 1.0;
    emb1[15 * dModel + I.IS_SINK] = 1.0;

    const cellsOrder = [];
    for (let r = 0; r < BOARD_SIZE; r++) {
      for (let c = 0; c < BOARD_SIZE; c++) cellsOrder.push([r, c]);
    }
    cellsOrder.sort((a, b) => {
      const da = (a[0] - 7) ** 2 + (a[1] - 7) ** 2;
      const db = (b[0] - 7) ** 2 + (b[1] - 7) ** 2;
      if (da !== db) return da - db;
      if (a[0] !== b[0]) return a[0] - b[0];
      return a[1] - b[1];
    });
    const rankMap = new Map();
    cellsOrder.forEach(([r, c], rk) => rankMap.set(r * 15 + c, rk));

    for (let r = 0; r < BOARD_SIZE; r++) {
      for (let c = 0; c < BOARD_SIZE; c++) {
        const p = r * STRIDE + c;
        emb1[p * dModel + I.IS_CELL] = 1.0;
        emb1[p * dModel + I.ROW] = r;
        emb1[p * dModel + I.COL] = c;
        emb1[p * dModel + I.R2C2] = r * r + c * c;
        emb1[p * dModel + I.TIE_PRIOR] = 0.5 - 0.002 * rankMap.get(r * 15 + c);
      }
    }

    function makeShiftHead(dr, dc, valueMap, sinkValues, beta = 36.0) {
      const dk = 4;
      const dv = valueMap.length;
      const scaleK = beta * Math.sqrt(dk);
      const tq = [
        [I.ROW, 0, 2.0],
        [I.ONE, 0, 2.0 * dr],
        [I.COL, 1, 2.0],
        [I.ONE, 1, 2.0 * dc],
        [I.R2C2, 2, -1.0],
        [I.ROW, 2, -2.0 * dr],
        [I.COL, 2, -2.0 * dc],
        [I.ONE, 2, -(dr * dr + dc * dc)],
        [I.ONE, 3, 1.0],
      ];
      const tk = [
        [I.ROW, 0, scaleK],
        [I.COL, 1, scaleK],
        [I.IS_CELL, 2, scaleK],
        [I.R2C2, 3, -scaleK],
        [I.ONE, 3, -10.0 * scaleK],
        [I.IS_CELL, 3, 10.0 * scaleK],
        [I.IS_SINK, 3, 9.5 * scaleK],
      ];
      const tv = [];
      const to = [];
      for (let vIdx = 0; vIdx < dv; vIdx++) {
        const [srcDim, dstDim] = valueMap[vIdx];
        if (srcDim !== null) tv.push([srcDim, vIdx, 1.0]);
        if (sinkValues[vIdx] !== 0) tv.push([I.IS_SINK, vIdx, sinkValues[vIdx]]);
        to.push([vIdx, dstDim, 1.0]);
      }
      return { dk, dv, mask: "none", tq, tk, tv, to };
    }

    function packHeads(headsList) {
      if (!headsList || headsList.length === 0) return null;
      let qOff = 0;
      let vOff = 0;
      const tq = [];
      const tk = [];
      const tv = [];
      const to = [];
      const heads = [];
      for (const h of headsList) {
        heads.push({ dk: h.dk, dv: h.dv, mask: h.mask });
        for (const [r, c, v] of h.tq) tq.push([r, qOff + c, v]);
        for (const [r, c, v] of h.tk) tk.push([r, qOff + c, v]);
        for (const [r, c, v] of h.tv) tv.push([r, vOff + c, v]);
        for (const [r, c, v] of h.to) to.push([vOff + r, c, v]);
        qOff += h.dk;
        vOff += h.dv;
      }
      return {
        heads,
        Wq: makeSparse2D(dModel, qOff, tq),
        Wk: makeSparse2D(dModel, qOff, tk),
        Wv: makeSparse2D(dModel, vOff, tv),
        Wo: makeSparse2D(vOff, dModel, to),
      };
    }

    const layers = [];
    function addLayer(headsPack, mlpBuilder) {
      const mlp = mlpBuilder.build();
      layers.push({
        heads: headsPack ? headsPack.heads : [],
        Wq: headsPack ? headsPack.Wq : null,
        Wk: headsPack ? headsPack.Wk : null,
        Wv: headsPack ? headsPack.Wv : null,
        Wo: headsPack ? headsPack.Wo : null,
        ...mlp,
      });
    }

    // Layer 0
    const l0Head = packHeads([{
      dk: 1, dv: 1, mask: "none",
      tq: [[I.ONE, 0, 1.0]],
      tk: [[I.ONE, 0, -40.0], [I.IS_CELL, 0, 80.0]],
      tv: [[I.IS_X, 0, 225.0], [I.IS_O, 0, -225.0]],
      to: [[0, I.DIFF_XO, 1.0]],
    }]);
    const mlp0 = new MLPBuilder(dModel);
    for (const dim of D.scratchNonneg) mlp0.clearNonneg(dim);
    for (const dim of D.scratchSigned) mlp0.clearSigned(dim);

    const initCond = (extra, thresh, outs) => {
      const d = { [I.IS_CELL]: 500.0, [I.INIT_DONE]: -1000.0 };
      for (const [k, v] of Object.entries(extra)) d[k] = (d[k] || 0) + v;
      mlp0.addStep05(d, 500 + thresh, outs);
    };
    initCond({ [I.IS_X]: 500.0, [I.DIFF_XO]: -1.0 }, 500, { [I.REAL_MY]: 1.0, [I.CUR_MY]: 1.0 });
    initCond({ [I.IS_O]: 500.0, [I.DIFF_XO]: 1.0 }, 501, { [I.REAL_MY]: 1.0, [I.CUR_MY]: 1.0 });
    initCond({ [I.IS_O]: 500.0, [I.DIFF_XO]: -1.0 }, 500, { [I.REAL_OPP]: 1.0, [I.CUR_OPP]: 1.0 });
    initCond({ [I.IS_X]: 500.0, [I.DIFF_XO]: 1.0 }, 501, { [I.REAL_OPP]: 1.0, [I.CUR_OPP]: 1.0 });

    mlp0.addStep05({ [I.IS_CELL]: 1.0, [I.INIT_DONE]: -2.0, [I.IS_X]: -2.0, [I.IS_O]: -2.0 }, 1, { [I.REAL_EMPTY]: 1.0 });
    mlp0.addStep05({ [I.ONE]: 1.0, [I.IS_CELL]: -2.0, [I.INIT_DONE]: -2.0 }, 1, { [I.FINAL_SCORE]: -500.0 });
    mlp0.addStep05({ [I.ONE]: 1.0, [I.INIT_DONE]: -2.0 }, 1, { [I.INIT_DONE]: 1.0 });
    addLayer(l0Head, mlp0);

    // Layer 1
    const l1Heads = [];
    for (let a = 0; a < 4; a++) {
      const [dr, dc] = AXES[a];
      for (const s of [-1, 1]) {
        l1Heads.push(makeShiftHead(s * dr, s * dc, [
          [I.CUR_MY, I[rayName(a, s, "my")]],
          [I.CUR_OPP, I[rayName(a, s, "opp")]],
          [null, I[rayName(a, s, "wall")]],
        ], [0, 0, 1]));
      }
    }
    addLayer(packHeads(l1Heads), new MLPBuilder(dModel));

    // Layer 2
    const l2Heads = [];
    for (let a = 0; a < 4; a++) {
      const [dr, dc] = AXES[a];
      for (const s of [-1, 1]) {
        l2Heads.push(makeShiftHead(2 * s * dr, 2 * s * dc, [
          [I.CUR_MY, I[rayName(a, 2 * s, "my")]],
          [I.CUR_OPP, I[rayName(a, 2 * s, "opp")]],
          [null, I[rayName(a, 2 * s, "wall")]],
          [I[rayName(a, s, "my")], I[rayName(a, 3 * s, "my")]],
          [I[rayName(a, s, "opp")], I[rayName(a, 3 * s, "opp")]],
          [I[rayName(a, s, "wall")], I[rayName(a, 3 * s, "wall")]],
        ], [0, 0, 1, 0, 0, 1]));
        l2Heads.push(makeShiftHead(4 * s * dr, 4 * s * dc, [
          [I.CUR_MY, I[rayName(a, 4 * s, "my")]],
          [I.CUR_OPP, I[rayName(a, 4 * s, "opp")]],
          [null, I[rayName(a, 4 * s, "wall")]],
        ], [0, 0, 1]));
      }
    }

    const mlp2 = new MLPBuilder(dModel);
    const notEmpty = { [I.ONE]: 1.0, [I.IS_CELL]: -1.0, [I.CUR_MY]: 1.0, [I.CUR_OPP]: 1.0 };

    for (let a = 0; a < 4; a++) {
      for (let s = -4; s <= 0; s++) {
        const offs = [];
        for (let k = s; k < s + 5; k++) if (k !== 0) offs.push(k);
        const mySum = {};
        const oppSum = {};
        const myBlk = { ...notEmpty };
        const oppBlk = { ...notEmpty };
        for (const k of offs) {
          mySum[I[rayName(a, k, "my")]] = 1.0;
          oppSum[I[rayName(a, k, "opp")]] = 1.0;
          const dOpp = I[rayName(a, k, "opp")];
          const dMy = I[rayName(a, k, "my")];
          const dWall = I[rayName(a, k, "wall")];
          myBlk[dOpp] = (myBlk[dOpp] || 0) + 1.0;
          myBlk[dWall] = (myBlk[dWall] || 0) + 1.0;
          oppBlk[dMy] = (oppBlk[dMy] || 0) + 1.0;
          oppBlk[dWall] = (oppBlk[dWall] || 0) + 1.0;
        }
        mlp2.addGeInt05(mySum, 4, myBlk, { [I.MY_W5_SUM]: 1.0 });
        mlp2.addGeInt05(oppSum, 4, oppBlk, { [I.OPP_W5_SUM]: 1.0 });
        mlp2.addEqInt05(mySum, 3, myBlk, { [I[`MY_F4_${a}`]]: 1.0 });
        mlp2.addEqInt05(oppSum, 3, oppBlk, { [I[`OPP_F4_${a}`]]: 1.0 });
        mlp2.addEqInt05(mySum, 2, myBlk, { [I.MY_S3_SUM]: 1.0 });
        mlp2.addEqInt05(oppSum, 2, oppBlk, { [I.OPP_S3_SUM]: 1.0 });
        mlp2.addEqInt05(mySum, 1, myBlk, { [I.MY_S2_SUM]: 1.0 });
        mlp2.addEqInt05(oppSum, 1, oppBlk, { [I.OPP_S2_SUM]: 1.0 });
      }

      for (let t = -4; t < 0; t++) {
        const innerOffs = [];
        for (let k = t + 1; k < t + 5; k++) if (k !== 0) innerOffs.push(k);
        const allOffs = [];
        for (let k = t; k < t + 6; k++) if (k !== 0) allOffs.push(k);
        const ends = [t, t + 5];

        const myIn = {};
        const oppIn = {};
        for (const k of innerOffs) {
          myIn[I[rayName(a, k, "my")]] = 1.0;
          oppIn[I[rayName(a, k, "opp")]] = 1.0;
        }
        const myForbid = { ...notEmpty };
        const oppForbid = { ...notEmpty };
        for (const k of allOffs) {
          const dOpp = I[rayName(a, k, "opp")];
          const dMy = I[rayName(a, k, "my")];
          const dWall = I[rayName(a, k, "wall")];
          myForbid[dOpp] = (myForbid[dOpp] || 0) + 1.0;
          myForbid[dWall] = (myForbid[dWall] || 0) + 1.0;
          oppForbid[dMy] = (oppForbid[dMy] || 0) + 1.0;
          oppForbid[dWall] = (oppForbid[dWall] || 0) + 1.0;
        }
        for (const e of ends) {
          const dMyE = I[rayName(a, e, "my")];
          const dOppE = I[rayName(a, e, "opp")];
          myForbid[dMyE] = (myForbid[dMyE] || 0) + 1.0;
          oppForbid[dOppE] = (oppForbid[dOppE] || 0) + 1.0;
        }
        mlp2.addEqInt05(myIn, 2, myForbid, { [I[`MY_RAW_O3_${a}`]]: 1.0 });
        mlp2.addEqInt05(oppIn, 2, oppForbid, { [I[`OPP_RAW_O3_${a}`]]: 1.0 });
        mlp2.addEqInt05(myIn, 1, myForbid, { [I.MY_O2_SUM]: 1.0 });
        mlp2.addEqInt05(oppIn, 1, oppForbid, { [I.OPP_O2_SUM]: 1.0 });
      }
    }

    const nearExpr = {};
    for (let a = 0; a < 4; a++) {
      for (const off of OFFSETS) {
        nearExpr[I[rayName(a, off, "my")]] = 1.0;
        nearExpr[I[rayName(a, off, "opp")]] = 1.0;
      }
    }
    for (const [dNe, wNe] of Object.entries(notEmpty)) {
      nearExpr[dNe] = (nearExpr[dNe] || 0) - 40.0 * wNe;
    }
    mlp2.addRelu(nearExpr, 0.0, { [I.NEAR_STONE]: 1.0 });
    addLayer(packHeads(l2Heads), mlp2);

    // Layer 2b
    const mlp2b = new MLPBuilder(dModel);
    for (let a = 0; a < 4; a++) {
      mlp2b.addStep05({ [I[`MY_RAW_O3_${a}`]]: 1.0 }, 1, { [I[`MY_O3_AX_${a}`]]: 1.0 });
      mlp2b.addStep05({ [I[`OPP_RAW_O3_${a}`]]: 1.0 }, 1, { [I[`OPP_O3_AX_${a}`]]: 1.0 });
    }
    mlp2b.addStep05({ [I.MY_W5_SUM]: 1.0 }, 1, { [I.CUR_MAKES_5]: 1.0 });
    mlp2b.addStep05({ [I.OPP_W5_SUM]: 1.0 }, 1, { [I.OPP_MAKES_5]: 1.0 });

    const myF4All = {};
    const oppF4All = {};
    for (let a = 0; a < 4; a++) {
      myF4All[I[`MY_F4_${a}`]] = 1.0;
      oppF4All[I[`OPP_F4_${a}`]] = 1.0;
    }
    mlp2b.addStep05(myF4All, 2, { [I.MY_OPEN4_D4]: 1.0 });
    mlp2b.addStep05(oppF4All, 2, { [I.OPP_OPEN4_D4]: 1.0 });
    mlp2b.addStep05(myF4All, 1, { [I.MY_HAS_F4]: 1.0 });
    mlp2b.addStep05(oppF4All, 1, { [I.OPP_HAS_F4]: 1.0 });
    mlp2b.addStep05({ [I.NEAR_STONE]: 1.0 }, 1, { [I.IS_NEAR]: 1.0 });
    addLayer(null, mlp2b);

    // Layer 2c
    const mlp2c = new MLPBuilder(dModel);
    const myO3All = {};
    const oppO3All = {};
    for (let a = 0; a < 4; a++) {
      myO3All[I[`MY_O3_AX_${a}`]] = 1.0;
      oppO3All[I[`OPP_O3_AX_${a}`]] = 1.0;
    }
    const my43In = { ...myO3All, [I.MY_HAS_F4]: 4.0 };
    const opp43In = { ...oppO3All, [I.OPP_HAS_F4]: 4.0 };
    const unstopIn = { ...my43In, [I.CUR_MAKES_5]: 5.0, [I.MY_OPEN4_D4]: 5.0 };

    mlp2c.addStep05(unstopIn, 5, { [I.CUR_MAKES_UNSTOP]: 1.0 });
    mlp2c.addStep05(my43In, 5, { [I.CUR_PICK_SCORE]: 16.0, [I.CUR_ATK_VAL]: 25.0 });
    mlp2c.addStep05(opp43In, 5, { [I.CUR_PICK_SCORE]: 7.0 });
    mlp2c.addStep05(myO3All, 2, { [I.CUR_PICK_SCORE]: 5.5, [I.CUR_ATK_VAL]: 14.0 });
    mlp2c.addStep05(oppO3All, 2, { [I.CUR_PICK_SCORE]: 4.0 });
    mlp2c.addRelu(
      { [I.TIE_PRIOR]: 1.0, [I.IS_CELL]: 1.0, [I.ONE]: -1.0, [I.CUR_MY]: -1.0, [I.CUR_OPP]: -1.0 },
      0.0,
      { [I.CUR_PICK_SCORE]: 1.0 }
    );

    const pickTerms = {
      [I.IS_NEAR]: 0.60,
      [I.CUR_MAKES_5]: 100.0,
      [I.OPP_MAKES_5]: 55.0,
      [I.MY_OPEN4_D4]: 28.0,
      [I.OPP_OPEN4_D4]: 10.0,
      [I.MY_S3_SUM]: 0.18,
      [I.OPP_S3_SUM]: 0.10,
      [I.MY_O2_SUM]: 0.36,
      [I.OPP_O2_SUM]: 0.24,
      [I.MY_S2_SUM]: 0.05,
      [I.OPP_S2_SUM]: 0.03,
    };
    const atkTerms = {
      [I.CUR_MAKES_5]: 100.0,
      [I.MY_OPEN4_D4]: 40.0,
      [I.MY_S3_SUM]: 0.25,
      [I.MY_O2_SUM]: 0.65,
      [I.MY_S2_SUM]: 0.08,
      [I.OPP_O2_SUM]: 0.15,
    };
    for (let a = 0; a < 4; a++) {
      pickTerms[I[`MY_O3_AX_${a}`]] = 1.60;
      pickTerms[I[`MY_F4_${a}`]] = 1.15;
      pickTerms[I[`OPP_O3_AX_${a}`]] = 0.90;
      atkTerms[I[`MY_O3_AX_${a}`]] = 3.20;
      atkTerms[I[`MY_F4_${a}`]] = 1.00;
      atkTerms[I[`OPP_O3_AX_${a}`]] = 0.25;
    }
    mlp2c.addRelu(pickTerms, 0.0, { [I.CUR_PICK_SCORE]: 1.0 });
    mlp2c.addRelu(atkTerms, 0.0, { [I.CUR_ATK_VAL]: 1.0 });
    addLayer(null, mlp2c);

    // Layer 3
    const PENALTY_TRIED = 8388608.0;
    const l3Heads = packHeads([
      {
        dk: 1, dv: 6, mask: "none",
        tq: [[I.ONE, 0, 1.0]],
        tk: [
          [I.CUR_PICK_SCORE, 0, 16384.0],
          [I.ONE, 0, -500.0],
          [I.IS_CELL, 0, 500.0],
          [I.CUR_MY, 0, -500.0],
          [I.CUR_OPP, 0, -500.0],
          [I.IS_SINK, 0, 250.0],
        ],
        tv: [
          [I.ROW, 0, 1.0],
          [I.COL, 1, 1.0],
          [I.IS_CELL, 2, 1.0],
          [I.CUR_ATK_VAL, 3, 1.0],
          [I.CUR_MAKES_5, 4, 1.0],
          [I.CUR_MAKES_UNSTOP, 5, 1.0],
        ],
        to: [
          [0, I.WIN_ROW, 1.0],
          [1, I.WIN_COL, 1.0],
          [2, I.WIN_IS_CELL, 1.0],
          [3, I.WIN_ATK_VAL, 1.0],
          [4, I.WIN_MAKES_5, 1.0],
          [5, I.WIN_MAKES_UNSTOP, 1.0],
        ],
      },
      {
        dk: 1, dv: 3, mask: "none",
        tq: [[I.ONE, 0, 1.0]],
        tk: [
          [I.S_BASE, 0, 16384.0],
          [I.ONE, 0, -PENALTY_TRIED],
          [I.UNTRIED, 0, PENALTY_TRIED],
          [I.IS_SINK, 0, PENALTY_TRIED - 128.0],
        ],
        tv: [
          [I.ROW, 0, 1.0],
          [I.COL, 1, 1.0],
          [I.IS_CELL, 2, 1.0],
        ],
        to: [
          [0, I.NEXT_ROW, 1.0],
          [1, I.NEXT_COL, 1.0],
          [2, I.HAS_UNTRIED, 1.0],
        ],
      },
    ]);

    const mlp3 = new MLPBuilder(dModel);
    mlp3.addRelu({ [I.ROW]: 1.0, [I.WIN_ROW]: -1.0 }, 0.0, { [I.DIST_CUR]: 1.0 });
    mlp3.addRelu({ [I.WIN_ROW]: 1.0, [I.ROW]: -1.0 }, 0.0, { [I.DIST_CUR]: 1.0 });
    mlp3.addRelu({ [I.COL]: 1.0, [I.WIN_COL]: -1.0 }, 0.0, { [I.DIST_CUR]: 1.0 });
    mlp3.addRelu({ [I.WIN_COL]: 1.0, [I.COL]: -1.0 }, 0.0, { [I.DIST_CUR]: 1.0 });
    mlp3.addRelu({ [I.ROW]: 1.0, [I.NEXT_ROW]: -1.0 }, 0.0, { [I.DIST_NEXT]: 1.0 });
    mlp3.addRelu({ [I.NEXT_ROW]: 1.0, [I.ROW]: -1.0 }, 0.0, { [I.DIST_NEXT]: 1.0 });
    mlp3.addRelu({ [I.COL]: 1.0, [I.NEXT_COL]: -1.0 }, 0.0, { [I.DIST_NEXT]: 1.0 });
    mlp3.addRelu({ [I.NEXT_COL]: 1.0, [I.COL]: -1.0 }, 0.0, { [I.DIST_NEXT]: 1.0 });
    addLayer(l3Heads, mlp3);

    // Layer 3b
    const mlp3b = new MLPBuilder(dModel);
    mlp3b.addStep05({ [I.IS_CELL]: 2.0, [I.WIN_IS_CELL]: 2.0, [I.ONE]: -3.0, [I.DIST_CUR]: -1.0 }, 1, { [I.PICKED_CUR]: 1.0 });
    mlp3b.addStep05({ [I.IS_CELL]: 2.0, [I.HAS_UNTRIED]: 2.0, [I.ONE]: -3.0, [I.DIST_NEXT]: -1.0 }, 1, { [I.PICKED_NEXT]: 1.0 });
    mlp3b.addStep05({ [I.ONE]: 1.0, [I.PH1]: -1.0, [I.PH2]: -1.0, [I.PH_HALT]: -1.0 }, 1, { [I.ACT_PH0]: 1.0 });
    mlp3b.addStep05({ [I.PH1]: 1.0, [I.PH_HALT]: -1.0 }, 1, { [I.ACT_PH1]: 1.0 });
    mlp3b.addStep05({ [I.PH2]: 1.0, [I.PH_HALT]: -1.0 }, 1, { [I.ACT_PH2]: 1.0 });
    mlp3b.addStep05({ [I.WIN_MAKES_5]: 1.0, [I.ONE]: 1.0, [I.WIN_IS_CELL]: -1.0 }, 1, { [I.HALT_NOW0]: 1.0 });
    mlp3b.addStep05({ [I.HAS_UNTRIED]: 1.0 }, 1, { [I.HAS_NEXT_B]: 1.0 });
    mlp3b.addStep05({ [I.WIN_MAKES_5]: 1.0 }, 1, { [I.M5_3_B]: 1.0 });
    mlp3b.addStep05({ [I.WIN_MAKES_UNSTOP]: 1.0 }, 1, { [I.MU_3_B]: 1.0 });
    addLayer(null, mlp3b);

    // Layer 3c
    const mlp3c = new MLPBuilder(dModel);
    mlp3c.addStep05({ [I.ACT_PH0]: 1.0, [I.IS_CELL]: 1.0, [I.REAL_EMPTY]: -1.0 }, 2, { [I.FINAL_SCORE]: -500.0 });
    mlp3c.addGatedNonneg({ [I.CUR_PICK_SCORE]: 1.0 }, { [I.ACT_PH0]: 1.0, [I.REAL_EMPTY]: 1.0 }, { [I.S_BASE]: 1.0, [I.FINAL_SCORE]: 1.0 }, 0.0, 2, 256.0);
    mlp3c.addStep05({ [I.ACT_PH0]: 1.0, [I.REAL_EMPTY]: 1.0, [I.CUR_MAKES_5]: 1.0 }, 3, { [I.FINAL_SCORE]: 1000.0 });
    mlp3c.addStep05({ [I.ACT_PH0]: 1.0, [I.REAL_EMPTY]: 1.0, [I.IS_NEAR]: 1.0, [I.CUR_MAKES_5]: -1.0 }, 3, { [I.FINAL_SCORE]: 200.0 });
    mlp3c.addStep05({ [I.ACT_PH0]: 1.0, [I.HALT_NOW0]: 1.0 }, 2, { [I.PH_HALT]: 1.0 });
    mlp3c.addStep05({ [I.ACT_PH0]: 1.0, [I.REAL_EMPTY]: 1.0, [I.HALT_NOW0]: -1.0, [I.PICKED_CUR]: -1.0 }, 2, { [I.UNTRIED]: 1.0 });
    mlp3c.addStep05({ [I.ACT_PH0]: 1.0, [I.PICKED_CUR]: 1.0, [I.HALT_NOW0]: -1.0 }, 2, { [I.ACTIVE_ROOT]: 1.0 });
    mlp3c.addGatedSigned({ [I.REAL_OPP]: 1.0, [I.CUR_MY]: -1.0 }, { [I.ACT_PH0]: 1.0, [I.HALT_NOW0]: -1.0 }, { [I.CUR_MY]: 1.0 }, 0.0, 1, 8.0);
    mlp3c.addGatedSigned({ [I.REAL_MY]: 1.0, [I.PICKED_CUR]: 1.0, [I.CUR_OPP]: -1.0 }, { [I.ACT_PH0]: 1.0, [I.HALT_NOW0]: -1.0 }, { [I.CUR_OPP]: 1.0 }, 0.0, 1, 8.0);
    mlp3c.addStep05({ [I.ACT_PH0]: 1.0, [I.HALT_NOW0]: -1.0 }, 1, { [I.PH1]: 1.0 });

    // Phase 1
    mlp3c.addGatedNonneg({ [I.WIN_ATK_VAL]: 1.0 }, { [I.ACT_PH1]: 1.0, [I.ACTIVE_ROOT]: 1.0 }, { [I.V_OPP2]: 1.0 }, 0.0, 2, 256.0);
    mlp3c.addStep05({ [I.ACT_PH1]: 1.0, [I.ACTIVE_ROOT]: 1.0, [I.M5_3_B]: 1.0 }, 3, { [I.OPP_WINS2]: 1.0 });
    mlp3c.addStep05({ [I.ACT_PH1]: 1.0, [I.ACTIVE_ROOT]: 1.0, [I.MU_3_B]: 1.0 }, 3, { [I.OPP_UNSTOP2]: 1.0 });
    mlp3c.addGatedSigned({ [I.REAL_MY]: 1.0, [I.ACTIVE_ROOT]: 1.0, [I.CUR_MY]: -1.0 }, { [I.ACT_PH1]: 1.0 }, { [I.CUR_MY]: 1.0 }, 0.0, 1, 8.0);
    mlp3c.addGatedSigned({ [I.REAL_OPP]: 1.0, [I.PICKED_CUR]: 1.0, [I.CUR_OPP]: -1.0 }, { [I.ACT_PH1]: 1.0 }, { [I.CUR_OPP]: 1.0 }, 0.0, 1, 8.0);
    mlp3c.addStep05({ [I.ACT_PH1]: 1.0 }, 1, { [I.PH1]: -1.0, [I.PH2]: 1.0 });

    // Phase 2
    mlp3c.addStep05({ [I.ACT_PH2]: 100.0, [I.ACTIVE_ROOT]: 100.0, [I.FINAL_SCORE]: 0.01 }, 201, { [I.FINAL_SCORE]: -200.0 });
    mlp3c.addStep05({ [I.ACT_PH2]: 1.0, [I.ACTIVE_ROOT]: 1.0, [I.OPP_WINS2]: 1.0 }, 3, { [I.FINAL_SCORE]: 20.0 });
    mlp3c.addStep05({ [I.ACT_PH2]: 1.0, [I.ACTIVE_ROOT]: 1.0, [I.OPP_WINS2]: -1.0, [I.M5_3_B]: 1.0 }, 3, { [I.FINAL_SCORE]: 800.0 });

    const c3Gate = { [I.ACT_PH2]: 1.0, [I.ACTIVE_ROOT]: 1.0, [I.OPP_WINS2]: -1.0, [I.M5_3_B]: -1.0, [I.OPP_UNSTOP2]: 1.0 };
    mlp3c.addStep05(c3Gate, 3, { [I.FINAL_SCORE]: 55.0 });
    mlp3c.addGatedNonneg({ [I.V_OPP2]: -0.20 }, c3Gate, { [I.FINAL_SCORE]: 1.0 }, 25.0, 3, 256.0);

    const c4aGate = { [I.ACT_PH2]: 1.0, [I.ACTIVE_ROOT]: 1.0, [I.OPP_WINS2]: -1.0, [I.OPP_UNSTOP2]: -1.0, [I.M5_3_B]: -1.0, [I.MU_3_B]: 1.0 };
    mlp3c.addStep05(c4aGate, 3, { [I.FINAL_SCORE]: 580.0 });
    mlp3c.addGatedNonneg({ [I.WIN_ATK_VAL]: 0.50, [I.V_OPP2]: -0.30 }, c4aGate, { [I.FINAL_SCORE]: 1.0 }, 20.0, 3, 256.0);

    const normGate = { [I.ACT_PH2]: 1.0, [I.ACTIVE_ROOT]: 1.0, [I.OPP_WINS2]: -1.0, [I.OPP_UNSTOP2]: -1.0, [I.M5_3_B]: -1.0, [I.MU_3_B]: -1.0 };
    mlp3c.addStep05(normGate, 2, { [I.FINAL_SCORE]: 140.0 });
    mlp3c.addGatedNonneg({ [I.V_OPP2]: -0.85, [I.WIN_ATK_VAL]: 0.70 }, normGate, { [I.FINAL_SCORE]: 1.0 }, 75.0, 2, 256.0);

    mlp3c.addStep05({ [I.ACT_PH2]: 1.0, [I.ACTIVE_ROOT]: 1.0 }, 2, { [I.ACTIVE_ROOT]: -1.0 });
    mlp3c.addGatedNonneg({ [I.V_OPP2]: 1.0 }, { [I.ACT_PH2]: 1.0, [I.ACTIVE_ROOT]: 1.0 }, { [I.V_OPP2]: -1.0 }, 0.0, 2, 256.0);
    mlp3c.addGatedNonneg({ [I.OPP_WINS2]: 1.0 }, { [I.ACT_PH2]: 1.0, [I.ACTIVE_ROOT]: 1.0 }, { [I.OPP_WINS2]: -1.0 }, 0.0, 2, 8.0);
    mlp3c.addGatedNonneg({ [I.OPP_UNSTOP2]: 1.0 }, { [I.ACT_PH2]: 1.0, [I.ACTIVE_ROOT]: 1.0 }, { [I.OPP_UNSTOP2]: -1.0 }, 0.0, 2, 8.0);

    mlp3c.addStep05({ [I.ACT_PH2]: 1.0, [I.HAS_NEXT_B]: 1.0, [I.PICKED_NEXT]: 1.0 }, 3, { [I.ACTIVE_ROOT]: 1.0, [I.UNTRIED]: -1.0 });
    mlp3c.addGatedSigned({ [I.REAL_OPP]: 1.0, [I.CUR_MY]: -1.0 }, { [I.ACT_PH2]: 1.0, [I.HAS_NEXT_B]: 1.0 }, { [I.CUR_MY]: 1.0 }, 0.0, 2, 8.0);
    mlp3c.addGatedSigned({ [I.REAL_MY]: 1.0, [I.PICKED_NEXT]: 1.0, [I.CUR_OPP]: -1.0 }, { [I.ACT_PH2]: 1.0, [I.HAS_NEXT_B]: 1.0 }, { [I.CUR_OPP]: 1.0 }, 0.0, 2, 8.0);
    mlp3c.addStep05({ [I.ACT_PH2]: 1.0, [I.HAS_NEXT_B]: 1.0 }, 2, { [I.PH2]: -1.0, [I.PH1]: 1.0 });

    mlp3c.addGatedSigned({ [I.REAL_MY]: 1.0, [I.CUR_MY]: -1.0 }, { [I.ACT_PH2]: 1.0, [I.HAS_NEXT_B]: -1.0 }, { [I.CUR_MY]: 1.0 }, 0.0, 1, 8.0);
    mlp3c.addGatedSigned({ [I.REAL_OPP]: 1.0, [I.CUR_OPP]: -1.0 }, { [I.ACT_PH2]: 1.0, [I.HAS_NEXT_B]: -1.0 }, { [I.CUR_OPP]: 1.0 }, 0.0, 1, 8.0);
    mlp3c.addStep05({ [I.ACT_PH2]: 1.0, [I.HAS_NEXT_B]: -1.0 }, 1, { [I.PH2]: -1.0, [I.PH_HALT]: 1.0 });
    addLayer(null, mlp3c);

    // Layer 4
    const l4Head = packHeads([{
      dk: 1, dv: 2, mask: "none",
      tq: [[I.ONE, 0, 1.0]],
      tk: [[I.FINAL_SCORE, 0, 16384.0]],
      tv: [[I.COL, 0, 1.0], [I.ROW, 1, 1.0]],
      to: [[0, I.CUR_BEST_COL, 1.0], [1, I.CUR_BEST_ROW, 1.0]],
    }]);
    const mlp4 = new MLPBuilder(dModel);
    mlp4.addGatedSigned({ [I.CUR_BEST_COL]: 1.0, [I.BEST_COL]: -1.0 }, { [I.IS_OUT0]: 1.0 }, { [I.BEST_COL]: 1.0 }, 0.0, 1, 32.0);
    mlp4.addGatedSigned({ [I.CUR_BEST_ROW]: 1.0, [I.BEST_ROW]: -1.0 }, { [I.IS_OUT1]: 1.0 }, { [I.BEST_ROW]: 1.0 }, 0.0, 1, 32.0);
    addLayer(l4Head, mlp4);

    // Readout
    const alphabet = [""];
    for (let c = 0; c < BOARD_SIZE; c++) alphabet.push(String.fromCharCode(65 + c));
    for (let r = 0; r < BOARD_SIZE; r++) alphabet.push(String(BOARD_SIZE - r));

    const tOut = [
      [I.IS_OUT0, 0, -600.0],
      [I.IS_OUT1, 0, -600.0],
    ];
    const bOut = new Float64Array(alphabet.length);
    bOut[0] = 100.0;
    for (let c = 0; c < BOARD_SIZE; c++) {
      const idx = 1 + c;
      bOut[idx] = -500.0;
      tOut.push([I.IS_OUT0, idx, 500.0 - c * c]);
      tOut.push([I.BEST_COL, idx, 2.0 * c]);
    }
    for (let r = 0; r < BOARD_SIZE; r++) {
      const idx = 1 + BOARD_SIZE + r;
      bOut[idx] = -500.0;
      tOut.push([I.IS_OUT1, idx, 500.0 - r * r]);
      tOut.push([I.BEST_ROW, idx, 2.0 * r]);
    }
    const W_out = makeSparse2D(dModel, alphabet.length, tOut);

    let totalParams = 128 * dModel + 256 * dModel + dModel * alphabet.length + alphabet.length;
    let nonzeroParams = 4 + 256 + 3 + 225 * 5 + W_out.nnz + bOut.length;
    for (const L of layers) {
      totalParams += dModel * L.d_ff + L.d_ff + L.d_ff * dModel + dModel;
      nonzeroParams += L.W1.nnz + L.W2.nnz;
      for (let i = 0; i < L.b1.length; i++) if (L.b1[i] !== 0) nonzeroParams++;
      if (L.Wq) {
        totalParams += 2 * dModel * L.Wq.cols + dModel * L.Wv.cols + L.Wo.rows * dModel;
        nonzeroParams += L.Wq.nnz + L.Wk.nnz + L.Wv.nnz + L.Wo.nnz;
      }
    }

    return {
      dModel,
      dims: I,
      alphabet,
      emb0,
      emb1,
      layers,
      W_out,
      b_out: bOut,
      stats: { totalParams, nonzeroParams, numLayers: layers.length },
    };
  }

  // CSR Sparse matmul: Y (n x W.cols) = X (n x W.rows) @ W (+ optional bias)
  function sparseMatmul(X, n, inCols, W, bias = null, outBuf = null) {
    const outCols = W.cols;
    const Y = outBuf || new Float64Array(n * outCols);
    if (bias) {
      for (let i = 0; i < n; i++) Y.set(bias, i * outCols);
    } else {
      Y.fill(0.0);
    }
    const rowPtr = W.rowPtr;
    const cArr = W.c;
    const vArr = W.v;
    const rows = W.rows;
    for (let i = 0; i < n; i++) {
      const xBase = i * inCols;
      const yBase = i * outCols;
      for (let r = 0; r < rows; r++) {
        const xv = X[xBase + r];
        if (xv === 0.0) continue;
        const end = rowPtr[r + 1];
        for (let idx = rowPtr[r]; idx < end; idx++) {
          Y[yBase + cArr[idx]] += xv * vArr[idx];
        }
      }
    }
    return Y;
  }

  // CSR Sparse matmul-add into residual: H (n x dModel) += X (n x W.rows) @ W
  function sparseMatmulAdd(H, X, n, inCols, W) {
    const outCols = W.cols;
    const rowPtr = W.rowPtr;
    const cArr = W.c;
    const vArr = W.v;
    const rows = W.rows;
    for (let i = 0; i < n; i++) {
      const xBase = i * inCols;
      const hBase = i * outCols;
      for (let r = 0; r < rows; r++) {
        const xv = X[xBase + r];
        if (xv === 0.0) continue;
        const end = rowPtr[r + 1];
        for (let idx = rowPtr[r]; idx < end; idx++) {
          H[hBase + cArr[idx]] += xv * vArr[idx];
        }
      }
    }
  }

  function floatArraysEqual(a, b) {
    if (!a || !b || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) return false;
    }
    return true;
  }

  function decodeLogits(net, h, n) {
    const logits = sparseMatmul(h, n, net.dModel, net.W_out, net.b_out);
    const A = net.alphabet.length;
    let res = "";
    for (let i = 0; i < n; i++) {
      const base = i * A;
      let bestIdx = 0;
      let bestVal = logits[base];
      for (let a = 1; a < A; a++) {
        const val = logits[base + a];
        if (val > bestVal) {
          bestVal = val;
          bestIdx = a;
        }
      }
      res += net.alphabet[bestIdx];
    }
    return res;
  }

  /**
   * Generic LoopedWSP Forward Pass (`embed -> R x block -> linear readout`),
   * optionally capturing per-loop residual snapshots for interactive visual inspection.
   */
  function runLoopedTransformer(net, text, R = 13, captureSnapshots = true) {
    const t0 = performance.now();
    const T = tokenize(text);
    const n = T.length;
    const d = net.dModel;
    const D = net.dims;

    const h = new Float64Array(n * d);
    for (let i = 0; i < n; i++) {
      const f0 = T[i][0] * d;
      const f1 = T[i][1] * d;
      const dst = i * d;
      for (let j = 0; j < d; j++) {
        h[dst + j] = net.emb0[f0 + j] + net.emb1[f1 + j];
      }
    }

    const scoresBuf = new Float64Array(n);
    const activeIdx = new Int32Array(n);
    const attnMemo = new Array(net.layers.length).fill(null);
    const snapshots = [];

    for (let loop = 0; loop < R; loop++) {
      let loopVirtualMy = null;
      let loopVirtualOpp = null;
      let loopPickScores = null;
      let loopActiveRoot = -1;
      let phaseCode = "PH0";

      for (let lIdx = 0; lIdx < net.layers.length; lIdx++) {
        const L = net.layers[lIdx];
        if (L.heads.length > 0) {
          const sk = L.Wq.cols;
          const sv = L.Wv.cols;
          const Q = sparseMatmul(h, n, d, L.Wq);
          const K = sparseMatmul(h, n, d, L.Wk);
          const V = sparseMatmul(h, n, d, L.Wv);
          const attnOut = new Float64Array(n * sv);

          const memo = attnMemo[lIdx];
          if (memo && floatArraysEqual(Q, memo.Q) && floatArraysEqual(K, memo.K)) {
            // Q and K are bit-identical to previous loop: replay exact sparse softmax weights against new V!
            const nHeads = L.heads.length;
            let v0 = 0;
            for (let hIdx = 0; hIdx < nHeads; hIdx++) {
              const dv = L.heads[hIdx].dv;
              const headRows = memo.heads[hIdx];
              for (let i = 0; i < n; i++) {
                const outBase = i * sv + v0;
                const pairs = headRows[i];
                for (let p = 0; p < pairs.length; p += 2) {
                  const vjBase = pairs[p] * sv + v0;
                  const w = pairs[p + 1];
                  for (let u = 0; u < dv; u++) attnOut[outBase + u] += w * V[vjBase + u];
                }
              }
              v0 += dv;
            }
          } else {
            const savedHeads = new Array(L.heads.length);
            let q0 = 0;
            let v0 = 0;
            for (let hIdx = 0; hIdx < L.heads.length; hIdx++) {
              const dk = L.heads[hIdx].dk;
              const dv = L.heads[hIdx].dv;
              const invSqrtDk = 1.0 / Math.sqrt(dk);

              if (dk === 1) {
                const qConst = Q[q0];
                let isConst = true;
                for (let i = 1; i < n; i++) {
                  if (Q[i * sk + q0] !== qConst) { isConst = false; break; }
                }
                if (isConst) {
                  let maxS = -Infinity;
                  for (let j = 0; j < n; j++) {
                    const s = qConst * K[j * sk + q0];
                    scoresBuf[j] = s;
                    if (s > maxS) maxS = s;
                  }
                  let sumExp = 0.0, nAct = 0;
                  for (let j = 0; j < n; j++) {
                    const diff = scoresBuf[j] - maxS;
                    if (diff > -38.0) {
                      const e = diff === 0.0 ? 1.0 : Math.exp(diff);
                      scoresBuf[j] = e;
                      sumExp += e;
                      activeIdx[nAct++] = j;
                    }
                  }
                  const invSum = 1.0 / sumExp;
                  const rowOut = new Float64Array(dv);
                  const sharedPairs = [];
                  for (let a = 0; a < nAct; a++) {
                    const j = activeIdx[a];
                    const w = scoresBuf[j] * invSum;
                    sharedPairs.push(j, w);
                    const vjBase = j * sv + v0;
                    for (let u = 0; u < dv; u++) rowOut[u] += w * V[vjBase + u];
                  }
                  savedHeads[hIdx] = new Array(n).fill(sharedPairs);
                  for (let i = 0; i < n; i++) {
                    const outBase = i * sv + v0;
                    for (let u = 0; u < dv; u++) attnOut[outBase + u] = rowOut[u];
                  }
                  q0 += dk;
                  v0 += dv;
                  continue;
                }
              }

              const headRows = new Array(n);
              for (let i = 0; i < n; i++) {
                const qiBase = i * sk + q0;
                let maxS = -Infinity;
                if (dk === 4) {
                  const q0v = Q[qiBase], q1v = Q[qiBase + 1], q2v = Q[qiBase + 2], q3v = Q[qiBase + 3];
                  for (let j = 0; j < n; j++) {
                    const kj = j * sk + q0;
                    const s = (q0v * K[kj] + q1v * K[kj + 1] + q2v * K[kj + 2] + q3v * K[kj + 3]) * 0.5;
                    scoresBuf[j] = s;
                    if (s > maxS) maxS = s;
                  }
                } else {
                  for (let j = 0; j < n; j++) {
                    const kjBase = j * sk + q0;
                    let dot = 0.0;
                    for (let u = 0; u < dk; u++) dot += Q[qiBase + u] * K[kjBase + u];
                    const s = dot * invSqrtDk;
                    scoresBuf[j] = s;
                    if (s > maxS) maxS = s;
                  }
                }
                let sumExp = 0.0, nAct = 0;
                for (let j = 0; j < n; j++) {
                  const diff = scoresBuf[j] - maxS;
                  if (diff > -38.0) {
                    const e = diff === 0.0 ? 1.0 : Math.exp(diff);
                    scoresBuf[j] = e;
                    sumExp += e;
                    activeIdx[nAct++] = j;
                  }
                }
                const invSum = 1.0 / sumExp;
                const outBase = i * sv + v0;
                const pairs = [];
                for (let a = 0; a < nAct; a++) {
                  const j = activeIdx[a];
                  const w = scoresBuf[j] * invSum;
                  pairs.push(j, w);
                  const vjBase = j * sv + v0;
                  for (let u = 0; u < dv; u++) {
                    attnOut[outBase + u] += w * V[vjBase + u];
                  }
                }
                headRows[i] = pairs;
              }
              savedHeads[hIdx] = headRows;
              q0 += dk;
              v0 += dv;
            }
            attnMemo[lIdx] = { Q, K, heads: savedHeads };
          }
          sparseMatmulAdd(h, attnOut, n, sv, L.Wo);
        }

        // MLP: h += ReLU(h @ W1 + b1) @ W2
        const pre = sparseMatmul(h, n, d, L.W1, L.b1);
        for (let idx = 0; idx < pre.length; idx++) {
          if (pre[idx] < 0.0) pre[idx] = 0.0;
        }
        sparseMatmulAdd(h, pre, n, L.d_ff, L.W2);

        if (captureSnapshots && lIdx === 4) {
          loopVirtualMy = new Float32Array(225);
          loopVirtualOpp = new Float32Array(225);
          loopPickScores = new Float32Array(225);
          const ph1 = h[D.PH1] > 0.5;
          const ph2 = h[D.PH2] > 0.5;
          const halt = h[D.PH_HALT] > 0.5;
          phaseCode = halt ? "HALT" : (!ph1 && !ph2) ? "PH0" : ph1 ? "PH1" : "PH2";

          for (let r = 0; r < 15; r++) {
            for (let c = 0; c < 15; c++) {
              const p = r * 16 + c;
              const cellIdx = r * 15 + c;
              const base = p * d;
              loopVirtualMy[cellIdx] = h[base + D.CUR_MY];
              loopVirtualOpp[cellIdx] = h[base + D.CUR_OPP];
              loopPickScores[cellIdx] = h[base + D.CUR_PICK_SCORE];
              if (h[base + D.ACTIVE_ROOT] > 0.5) loopActiveRoot = cellIdx;
            }
          }
        }
      }

      if (captureSnapshots) {
        const finalScores = new Float32Array(225);
        const sBaseScores = new Float32Array(225);
        let virtualReplyCell = -1;
        for (let r = 0; r < 15; r++) {
          for (let c = 0; c < 15; c++) {
            const p = r * 16 + c;
            const cellIdx = r * 15 + c;
            const base = p * d;
            finalScores[cellIdx] = h[base + D.FINAL_SCORE];
            sBaseScores[cellIdx] = h[base + D.S_BASE];
            if (h[base + D.PICKED_CUR] > 0.5) virtualReplyCell = cellIdx;
          }
        }
        const move = decodeLogits(net, h, n);
        snapshots.push({
          loop: loop + 1,
          phaseCode,
          move,
          bestCol: Math.round(h[0 * d + D.BEST_COL]),
          bestRow: Math.round(h[1 * d + D.BEST_ROW]),
          activeRoot: loopActiveRoot,
          virtualReplyCell,
          finalScores,
          sBaseScores,
          pickScores: loopPickScores,
          virtualMy: loopVirtualMy,
          virtualOpp: loopVirtualOpp,
        });
      }
    }

    const move = snapshots.length > 0 ? snapshots[snapshots.length - 1].move : decodeLogits(net, h, n);
    const elapsedMs = performance.now() - t0;
    return { move, elapsedMs, snapshots };
  }

  const api = { compileGomokuNetwork, tokenize, runLoopedTransformer };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.GomokuWSP = api;
})(typeof globalThis !== "undefined" ? globalThis : window);
