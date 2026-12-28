/**
 * LoopedWSP Gomoku Studio — Bilingual (中文 / EN), Mobile-First Goban & Residual Inspector UI.
 * 100% Client-Side Standalone: runs zero-training Transformer weights directly in the browser.
 */
(function () {
  "use strict";

  const SIZE = 15;

  const I18N = {
    zh: {
      pageTitle: "LoopedWSP 五子棋 · 零训练手写循环 Transformer",
      appTitle: "LoopedWSP 五子棋",
      standaloneTag: "纯前端独立运行 · 零后端",
      subtitle: "零梯度训练 · 18,749 个解析权重在浏览器内循环执行 3-Ply 虚拟棋盘博弈树搜索",
      themeLight: "浅色",
      themeDark: "深色",
      youBlack: "你 · 黑棋 (X)",
      youWhite: "你 · 白棋 (O)",
      aiBlack: "LoopedWSP · 黑棋 (X)",
      aiWhite: "LoopedWSP · 白棋 (O)",
      firstMove: "先手执黑",
      secondMove: "后手执白",
      neuralEngine: "9层无归一化循环块",
      yourTurn: "轮到你落子",
      aiThinking: "AI 循环推理中…",
      puzzleInspect: "残局透视就绪",
      youWin: "你获胜了！",
      aiWin: "LoopedWSP 获胜！",
      drawGame: "平局",
      moveCount: (n) => `第 ${n} 手`,
      touchAimPrompt: (c) => `已瞄准 <code>${c}</code> · 再次点击或点右侧确认`,
      confirmPlace: (c) => `✓ 落子 ${c}`,
      btnNew: "新对局",
      btnUndo: "悔棋",
      btnAiMove: "AI 落子",
      heatFinal: "博弈估值",
      heatBase: "静态棋型",
      heatVirtual: "虚拟急迫",
      heatOff: "纯净棋盘",
      legBest: "当前最优落点",
      legCand: "候选博弈分",
      legRefuted: "3-Ply 证伪败着",
      legVirtual: "①→② 内部虚拟推演",
      tabInspector: "循环层透视",
      tabSettings: "模式与设置",
      inspectorTitle: "循环残差流透视仪",
      btnPlayAnim: "▶ 回放推演",
      btnStopAnim: "■ 停止",
      loopsLabel: "推理循环深度 R",
      scrubLabel: "透视第 r 轮状态",
      decodedOut: "解码输出",
      candTitle: "候选寄存器 Top-6",
      noSnapshot: "点击棋盘落子或选择右侧战术残局，即可逐轮透视 Transformer 内部博弈演化。",
      presetsTitle: "棋局模式与战术演示",
      pEmptyTitle: "标准 15×15 自由对弈",
      pEmptyDesc: "空盘开局，与 13 轮循环 Transformer 实时对弈",
      pTrapTitle: "3-Ply 反杀识破演示 (Loop 1 → Loop 3)",
      pTrapDesc: "拖动轮次滑块：看模型如何推翻 L1 贪心双三 (H8) 并改防白棋四三杀招 (D12)",
      p43Title: "冲四活三必胜算杀局",
      p43Desc: "演示多轴复合杀招识别与 3-Ply 必胜验证 (H8)",
      sideLabel: "玩家执子",
      playBlack: "执黑先手",
      playWhite: "执白后手",
      moveNumLabel: "手数编号",
      touchConfirmLabel: "触屏防误触确认",
      on: "开启",
      off: "关闭",
      phases: {
        PH0: "PH0 · 真实棋盘 1-Ply 全向扫描",
        PH1: "PH1 · 虚拟棋盘 Ply-2 对手反击模拟",
        PH2: "PH2 · 虚拟棋盘 Ply-3 后续杀招与回传",
        HALT: "HALT · 已收敛锁定不动点",
        WAIT: "等待推理",
      },
      narrPh0: (m) => `完成 4 轴 × 9 格二次坐标注意力扫描，首轮 1-Ply 静态最高分落点为 ${m}。`,
      narrPh1: (root, rep) => `残差流虚拟试下候选点 ① ${root} → 捕捉到对手最强反击/防守点 ② ${rep}。`,
      narrPh2: (root, fol) => `在对手反击基础上检验第 3 层后续 ${fol}，并将三步博弈估值写回候选点 ${root}。`,
      narrHalt: (m) => `搜索已收敛至不动点，最终锁定落子坐标 ${m}。`,
      badgeWin: "必胜杀招",
      badgeBest: "当前最优",
      badgeActive: "本轮试下",
      badgeRefuted: "3-Ply 证伪",
      badgeCand: "候选",
      specArch: "单块 9 层 · 无归一化",
      specWeights: "非零解析权重",
      specLatency: "单步推理耗时",
    },
    en: {
      pageTitle: "LoopedWSP Gomoku · Zero-Training Hand-Written Looped Transformer",
      appTitle: "LoopedWSP Gomoku",
      standaloneTag: "100% Client-Side · Zero Backend",
      subtitle: "Zero gradient training · 18,749 analytic weights execute 3-ply counterfactual minimax rollouts in-browser",
      themeLight: "Light",
      themeDark: "Dark",
      youBlack: "You · Black (X)",
      youWhite: "You · White (O)",
      aiBlack: "LoopedWSP · Black (X)",
      aiWhite: "LoopedWSP · White (O)",
      firstMove: "First Move",
      secondMove: "Second Move",
      neuralEngine: "9-Layer Shared Block",
      yourTurn: "Your Turn",
      aiThinking: "Looping Transformer…",
      puzzleInspect: "Puzzle Loaded",
      youWin: "You Win!",
      aiWin: "LoopedWSP Wins!",
      drawGame: "Draw",
      moveCount: (n) => `Move ${n}`,
      touchAimPrompt: (c) => `Aimed at <code>${c}</code> · Tap again or confirm`,
      confirmPlace: (c) => `✓ Place ${c}`,
      btnNew: "New Game",
      btnUndo: "Undo",
      btnAiMove: "AI Move",
      heatFinal: "Minimax",
      heatBase: "1-Ply Static",
      heatVirtual: "Virtual Ply",
      heatOff: "Clean",
      legBest: "Selected Best",
      legCand: "Minimax Score",
      legRefuted: "Refuted Blunder",
      legVirtual: "①→② Virtual Rollout",
      tabInspector: "Loop Inspector",
      tabSettings: "Mode & Settings",
      inspectorTitle: "Residual Stream Loop Inspector",
      btnPlayAnim: "▶ Replay Loops",
      btnStopAnim: "■ Stop",
      loopsLabel: "Transformer Loops (R)",
      scrubLabel: "Inspect Loop r",
      decodedOut: "Decoded Token",
      candTitle: "Top-6 Candidate Registers",
      noSnapshot: "Place a stone or load a tactical puzzle to scrub through the Transformer's internal counterfactual rollouts.",
      presetsTitle: "Scenarios & Tactical Demos",
      pEmptyTitle: "Standard 15×15 Match",
      pEmptyDesc: "Play live against the 13-loop hand-written Transformer",
      pTrapTitle: "3-Ply Trap Refutation (Loop 1 → Loop 3)",
      pTrapDesc: "Scrub L1 → L3: watch it refute greedy Double-Three (H8) & block White's Four-Three kill (D12)",
      p43Title: "Four-Three Forced Win",
      p43Desc: "Multi-axis compound threat detection & 3-ply win verification (H8)",
      sideLabel: "Your Stone",
      playBlack: "Black (First)",
      playWhite: "White (Second)",
      moveNumLabel: "Move Numbers",
      touchConfirmLabel: "Touch 2-Tap Confirm",
      on: "On",
      off: "Off",
      phases: {
        PH0: "PH0 · Real Board 1-Ply Ray Scan",
        PH1: "PH1 · Virtual Ply-2 Opponent Counter",
        PH2: "PH2 · Virtual Ply-3 Follow-Up & Backup",
        HALT: "HALT · Fixed-Point Reached",
        WAIT: "Idle",
      },
      narrPh0: (m) => `Scanned 4 axes × 9-cell windows via quadratic coordinate attention; top 1-ply move is ${m}.`,
      narrPh1: (root, rep) => `Simulating trial stone ① ${root} in residual stream → found opponent's sharpest counter ② ${rep}.`,
      narrPh2: (root, fol) => `Evaluated Ply-3 continuation ${fol} after opponent's reply and backed up 3-ply value to ${root}.`,
      narrHalt: (m) => `Converged to fixed point; locked optimal coordinate ${m}.`,
      badgeWin: "Forced Win",
      badgeBest: "Best Move",
      badgeActive: "Simulating",
      badgeRefuted: "3-Ply Refuted",
      badgeCand: "Candidate",
      specArch: "1 Shared Block · 9L No-Norm",
      specWeights: "Nonzero Weights",
      specLatency: "Inference Time",
    },
  };

  // Compile network once at startup (~3 ms)
  const net = GomokuWSP.compileGomokuNetwork();

  // State
  let lang = "zh";
  try {
    const saved = localStorage.getItem("gomoku_wsp_lang");
    if (saved === "en" || saved === "zh") lang = saved;
  } catch (_) {}

  let isDark = false;
  try {
    const savedTheme = localStorage.getItem("gomoku_wsp_theme");
    if (savedTheme === "dark") isDark = true;
  } catch (_) {}

  let grid = Array.from({ length: SIZE }, () => Array(SIZE).fill("."));
  let history = [];
  let humanSide = "X";
  let turn = "X";
  let winner = null;
  let winLine = null;
  let aiThinking = false;

  let hoverRC = null;
  let touchAimRC = null;
  let lastPointerWasTouch = false;
  let touchConfirmEnabled = true;
  let showMoveNums = false;
  let heatMode = "final";
  let activePreset = "empty";
  let mobileTab = "inspector";

  let lastTrace = null;
  let viewLoopIdx = 0;
  let animTimer = null;
  let dropAnim = null; // { r, c, start }

  // Cached procedural Kaya wood texture canvas
  let woodCache = { w: 0, dark: null, canvas: null };

  const canvas = document.getElementById("gomoku-board");
  const ctx = canvas.getContext("2d");

  function t(key) {
    return I18N[lang][key];
  }

  function rcToCoord(r, c) {
    return String.fromCharCode(65 + c) + String(15 - r);
  }

  function coordToRC(s) {
    if (!s || s.length < 2) return null;
    const c = s.charCodeAt(0) - 65;
    const num = parseInt(s.slice(1), 10);
    if (c < 0 || c >= 15 || isNaN(num) || num < 1 || num > 15) return null;
    return [15 - num, c];
  }

  function findWinLine(g) {
    for (let r = 0; r < SIZE; r++) {
      for (let c = 0; c < SIZE; c++) {
        const ch = g[r][c];
        if (ch === ".") continue;
        for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
          const pts = [];
          for (let k = 0; k < 5; k++) {
            const nr = r + k * dr, nc = c + k * dc;
            if (nr >= 0 && nr < SIZE && nc >= 0 && nc < SIZE && g[nr][nc] === ch) pts.push([nr, nc]);
            else break;
          }
          if (pts.length === 5) return { side: ch, pts };
        }
      }
    }
    return null;
  }

  function getWoodTexture(pxSize, darkTheme) {
    if (woodCache.canvas && woodCache.w === pxSize && woodCache.dark === darkTheme) {
      return woodCache.canvas;
    }
    const off = document.createElement("canvas");
    off.width = pxSize;
    off.height = pxSize;
    const octx = off.getContext("2d");

    const baseGrad = octx.createLinearGradient(0, 0, pxSize, pxSize);
    if (!darkTheme) {
      baseGrad.addColorStop(0, "#e7c589");
      baseGrad.addColorStop(0.5, "#dcB472");
      baseGrad.addColorStop(1, "#cfa15b");
    } else {
      baseGrad.addColorStop(0, "#c39b5d");
      baseGrad.addColorStop(0.5, "#b38a4c");
      baseGrad.addColorStop(1, "#a1793d");
    }
    octx.fillStyle = baseGrad;
    octx.fillRect(0, 0, pxSize, pxSize);

    // Procedural organic Kaya vertical wood fibers
    octx.save();
    const lines = Math.max(90, Math.floor(pxSize * 0.28));
    for (let i = 0; i < lines; i++) {
      const x0 = (i / lines) * pxSize;
      const amp = 3 + ((i * 17) % 9);
      const freq = 0.004 + ((i * 7) % 5) * 0.0012;
      const phase = (i * 1.7) % 6.28;
      octx.beginPath();
      for (let y = 0; y <= pxSize; y += 14) {
        const x = x0 + Math.sin(y * freq + phase) * amp;
        if (y === 0) octx.moveTo(x, y);
        else octx.lineTo(x, y);
      }
      octx.strokeStyle = i % 3 === 0
        ? "rgba(92, 58, 18, 0.048)"
        : "rgba(255, 240, 205, 0.045)";
      octx.lineWidth = 1 + (i % 2) * 0.6;
      octx.stroke();
    }

    // Subtle inner wood bevel rim
    octx.strokeStyle = "rgba(255, 246, 224, 0.35)";
    octx.lineWidth = 2;
    octx.strokeRect(1, 1, pxSize - 2, pxSize - 2);
    octx.strokeStyle = "rgba(68, 44, 14, 0.22)";
    octx.lineWidth = 2;
    octx.strokeRect(3, 3, pxSize - 6, pxSize - 6);
    octx.restore();

    woodCache = { w: pxSize, dark: darkTheme, canvas: off };
    return off;
  }

  function drawArrow(ctx, x1, y1, x2, y2, color, radOffset) {
    const dx = x2 - x1, dy = y2 - y1;
    const dist = Math.hypot(dx, dy);
    if (dist < radOffset * 2.1) return;
    const ux = dx / dist, uy = dy / dist;
    const sx = x1 + ux * radOffset, sy = y1 + uy * radOffset;
    const ex = x2 - ux * (radOffset + 3), ey = y2 - uy * (radOffset + 3);

    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    const headLen = Math.max(7, radOffset * 0.62);
    const angle = Math.atan2(dy, dx);
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - headLen * Math.cos(angle - 0.42), ey - headLen * Math.sin(angle - 0.42));
    ctx.lineTo(ex - headLen * Math.cos(angle + 0.42), ey - headLen * Math.sin(angle + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawBoard() {
    const dpr = window.devicePixelRatio || 1;
    const cssSize = canvas.clientWidth || 520;
    const pxSize = Math.round(cssSize * dpr);
    if (canvas.width !== pxSize) {
      canvas.width = pxSize;
      canvas.height = pxSize;
    }

    ctx.save();
    ctx.drawImage(getWoodTexture(pxSize, isDark), 0, 0);
    ctx.scale(dpr, dpr);

    const W = cssSize;
    const pad = W * 0.074;
    const step = (W - 2 * pad) / (SIZE - 1);
    const inkColor = isDark ? "rgba(32, 20, 6, 0.88)" : "rgba(56, 37, 13, 0.82)";

    // Traditional outer Goban frame line
    ctx.strokeStyle = inkColor;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(pad - 1.5, pad - 1.5, W - 2 * pad + 3, W - 2 * pad + 3);

    // 15x15 Grid lines
    ctx.lineWidth = 0.95;
    for (let i = 0; i < SIZE; i++) {
      const pos = pad + i * step;
      ctx.beginPath(); ctx.moveTo(pad, pos); ctx.lineTo(W - pad, pos); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pos, pad); ctx.lineTo(pos, W - pad); ctx.stroke();
    }

    // Marginal Coordinates
    ctx.fillStyle = isDark ? "rgba(30, 18, 5, 0.9)" : "rgba(62, 41, 14, 0.86)";
    ctx.font = `700 ${Math.max(10, Math.round(W * 0.0215))}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let i = 0; i < SIZE; i++) {
      const pos = pad + i * step;
      const colCh = String.fromCharCode(65 + i);
      ctx.fillText(colCh, pos, pad * 0.43);
      ctx.fillText(colCh, pos, W - pad * 0.43);
      const rowStr = String(15 - i);
      ctx.fillText(rowStr, pad * 0.43, pos);
      ctx.fillText(rowStr, W - pad * 0.43, pos);
    }

    // Hoshime Star Points
    for (const [sr, sc] of [[3, 3], [3, 11], [7, 7], [11, 3], [11, 11]]) {
      ctx.beginPath();
      ctx.arc(pad + sc * step, pad + sr * step, Math.max(2.6, step * 0.095), 0, Math.PI * 2);
      ctx.fillStyle = inkColor;
      ctx.fill();
    }

    const snap = lastTrace && lastTrace.snapshots[viewLoopIdx] ? lastTrace.snapshots[viewLoopIdx] : null;

    // Residual Heatmap & Counterfactual Virtual Stones
    if (snap && heatMode !== "off") {
      const arr = heatMode === "base" ? snap.sBaseScores : heatMode === "virtual" ? snap.pickScores : snap.finalScores;
      let maxVal = -Infinity;
      for (let i = 0; i < 225; i++) {
        const r = Math.floor(i / 15), c = i % 15;
        if (grid[r][c] === "." && arr[i] > maxVal) maxVal = arr[i];
      }

      for (let i = 0; i < 225; i++) {
        const r = Math.floor(i / 15), c = i % 15;
        const isPlacedAI = lastTrace.placedRC && lastTrace.placedRC[0] === r && lastTrace.placedRC[1] === c && viewLoopIdx < lastTrace.snapshots.length - 1;
        if (grid[r][c] !== "." && !isPlacedAI) continue;
        const val = arr[i];
        const x = pad + c * step, y = pad + r * step;

        if (heatMode === "final") {
          if (val <= 1.0 && maxVal > 50) continue;
          let color = "rgba(184, 107, 20, 0.34)", rad = step * 0.23;
          if (r === snap.bestRow && c === snap.bestCol) {
            color = "rgba(22, 145, 98, 0.62)";
            rad = step * 0.39;
          } else if (val >= 580) {
            color = "rgba(22, 145, 98, 0.45)";
            rad = step * 0.33;
          } else if (val < 120 && snap.sBaseScores[i] > 0.6) {
            color = "rgba(196, 48, 36, 0.52)";
            rad = step * 0.31;
          } else if (val >= 200) {
            const ratio = Math.min(1, Math.max(0.15, (val - 200) / Math.max(15, maxVal - 200)));
            color = `rgba(196, 112, 18, ${0.18 + 0.36 * ratio})`;
            rad = step * (0.18 + 0.14 * ratio);
          } else continue;
          ctx.beginPath();
          ctx.arc(x, y, rad, 0, Math.PI * 2);
          ctx.fillStyle = color;
          ctx.fill();
        } else {
          if (val <= 0.55 && maxVal > 1.0) continue;
          const ratio = Math.min(1, Math.max(0.12, val / Math.max(1, maxVal)));
          ctx.beginPath();
          ctx.arc(x, y, step * (0.16 + 0.22 * ratio), 0, Math.PI * 2);
          ctx.fillStyle = `rgba(25, 94, 75, ${0.18 + 0.48 * ratio})`;
          ctx.fill();
        }
      }

      // Target Reticle on Selected Best Output Cell
      if (snap.bestRow >= 0 && snap.bestRow < 15 && snap.bestCol >= 0 && snap.bestCol < 15) {
        const bx = pad + snap.bestCol * step, by = pad + snap.bestRow * step;
        ctx.save();
        ctx.beginPath();
        ctx.arc(bx, by, step * 0.43, 0, Math.PI * 2);
        ctx.strokeStyle = "#127858";
        ctx.lineWidth = 2.4;
        ctx.stroke();
        ctx.restore();
      }

      // Virtual Rollout Stones (① Trial Move -> ② Counter / Follow-Up)
      if (snap.virtualMy && snap.virtualOpp && (snap.phaseCode === "PH1" || snap.phaseCode === "PH2")) {
        const traceSide = lastTrace.side;
        const isPh1 = snap.phaseCode === "PH1";
        let rootPt = null;
        let replyPt = null;

        for (let i = 0; i < 225; i++) {
          const r = Math.floor(i / 15), c = i % 15;
          const isPlacedAI = lastTrace.placedRC && lastTrace.placedRC[0] === r && lastTrace.placedRC[1] === c;
          if (grid[r][c] !== "." && !isPlacedAI) continue;
          const vMy = snap.virtualMy[i] > 0.5, vOpp = snap.virtualOpp[i] > 0.5;
          if (!vMy && !vOpp) continue;
          const stoneSide = isPh1 ? (vOpp ? traceSide : (traceSide === "X" ? "O" : "X")) : (vMy ? traceSide : (traceSide === "X" ? "O" : "X"));
          const x = pad + c * step, y = pad + r * step;
          if (i === snap.activeRoot) rootPt = [x, y];
          else replyPt = [x, y];

          ctx.save();
          ctx.beginPath();
          ctx.arc(x, y, step * 0.39, 0, Math.PI * 2);
          ctx.fillStyle = stoneSide === "X" ? "rgba(18, 18, 18, 0.42)" : "rgba(255, 255, 255, 0.68)";
          ctx.fill();
          ctx.setLineDash([4, 3]);
          ctx.lineWidth = 2;
          ctx.strokeStyle = stoneSide === traceSide ? "#146c52" : "#b83a2d";
          ctx.stroke();

          ctx.setLineDash([]);
          ctx.fillStyle = stoneSide === "X" ? "#ffffff" : "#1b1916";
          ctx.font = `700 ${Math.max(10, Math.round(step * 0.36))}px sans-serif`;
          ctx.fillText(i === snap.activeRoot ? "1" : "2", x, y + 0.5);
          ctx.restore();
        }

        // Also highlight current loop's picked reply in PH1 if not yet on virtualOpp
        if (isPh1 && snap.virtualReplyCell >= 0 && !replyPt) {
          const rr = Math.floor(snap.virtualReplyCell / 15), rc = snap.virtualReplyCell % 15;
          const rx = pad + rc * step, ry = pad + rr * step;
          replyPt = [rx, ry];
          ctx.save();
          ctx.beginPath();
          ctx.arc(rx, ry, step * 0.37, 0, Math.PI * 2);
          ctx.setLineDash([3, 3]);
          ctx.lineWidth = 2.2;
          ctx.strokeStyle = "#b83a2d";
          ctx.stroke();
          ctx.fillStyle = "#b83a2d";
          ctx.font = `700 ${Math.max(10, Math.round(step * 0.36))}px sans-serif`;
          ctx.fillText("2", rx, ry + 0.5);
          ctx.restore();
        }

        if (rootPt && replyPt) {
          drawArrow(ctx, rootPt[0], rootPt[1], replyPt[0], replyPt[1], "#b83a2d", step * 0.42);
        }
      }
    }

    // Build move number lookup
    const moveNumMap = new Map();
    history.forEach((m, idx) => moveNumMap.set(m.r * 15 + m.c, idx + 1));
    const lastMove = history.length > 0 ? history[history.length - 1] : null;

    // Draw Real 3D Stones
    let needAnimFrame = false;
    const now = performance.now();

    for (let r = 0; r < SIZE; r++) {
      for (let c = 0; c < SIZE; c++) {
        const ch = grid[r][c];
        if (ch === ".") continue;

        const isInspectedAI =
          snap &&
          lastTrace &&
          lastTrace.placedRC &&
          lastTrace.placedRC[0] === r &&
          lastTrace.placedRC[1] === c &&
          viewLoopIdx < lastTrace.snapshots.length - 1;

        let scale = 1.0;
        if (dropAnim && dropAnim.r === r && dropAnim.c === c) {
          const p = Math.min(1, (now - dropAnim.start) / 150);
          if (p < 1) {
            scale = 1.18 - 0.18 * (1 - Math.pow(1 - p, 3));
            needAnimFrame = true;
          } else {
            dropAnim = null;
          }
        }

        const x = pad + c * step;
        const y = pad + r * step;
        const rad = step * 0.44 * scale;

        ctx.save();
        if (isInspectedAI) ctx.globalAlpha = 0.2;

        // Ambient + Contact Drop Shadow
        ctx.shadowColor = "rgba(18, 12, 4, 0.34)";
        ctx.shadowBlur = 5;
        ctx.shadowOffsetX = 1.5;
        ctx.shadowOffsetY = 2.2;

        const grad = ctx.createRadialGradient(x - rad * 0.32, y - rad * 0.32, rad * 0.08, x, y, rad);
        if (ch === "X") {
          grad.addColorStop(0, "#686868");
          grad.addColorStop(0.32, "#262626");
          grad.addColorStop(0.85, "#0d0d0d");
          grad.addColorStop(1, "#040404");
        } else {
          grad.addColorStop(0, "#ffffff");
          grad.addColorStop(0.55, "#f4f1ea");
          grad.addColorStop(0.88, "#dcd6ca");
          grad.addColorStop(1, "#c4bdb0");
        }
        ctx.beginPath();
        ctx.arc(x, y, rad, 0, Math.PI * 2);
        ctx.fillStyle = grad;
        ctx.fill();

        ctx.shadowColor = "transparent";
        if (ch === "O") {
          ctx.strokeStyle = "rgba(95, 86, 72, 0.38)";
          ctx.lineWidth = 0.9;
          ctx.stroke();
        }

        const mNum = moveNumMap.get(r * 15 + c);
        if (showMoveNums && mNum) {
          ctx.fillStyle = ch === "X" ? "rgba(255,255,255,0.9)" : "rgba(28,25,22,0.88)";
          ctx.font = `700 ${Math.max(9, Math.round(rad * 0.82))}px ui-monospace, SFMono-Regular, monospace`;
          ctx.fillText(String(mNum), x, y + 0.5);
        } else if (lastMove && lastMove.r === r && lastMove.c === c) {
          ctx.beginPath();
          ctx.arc(x, y, rad * 0.27, 0, Math.PI * 2);
          ctx.fillStyle = ch === "X" ? "#f59e0b" : "#dc2626";
          ctx.fill();
        }
        ctx.restore();
      }
    }

    // Winning 5-in-a-row Highlight Beam
    if (winLine) {
      const [r0, c0] = winLine.pts[0];
      const [r4, c4] = winLine.pts[4];
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pad + c0 * step, pad + r0 * step);
      ctx.lineTo(pad + c4 * step, pad + r4 * step);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
      ctx.lineWidth = 6.5;
      ctx.lineCap = "round";
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(pad + c0 * step, pad + r0 * step);
      ctx.lineTo(pad + c4 * step, pad + r4 * step);
      ctx.strokeStyle = "#d92d20";
      ctx.lineWidth = 3.8;
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.restore();
    }

    // Desktop Mouse Hover Ghost Stone
    if (!winner && !aiThinking && !lastPointerWasTouch && hoverRC && grid[hoverRC[0]][hoverRC[1]] === ".") {
      const [hr, hc] = hoverRC;
      const hx = pad + hc * step, hy = pad + hr * step;
      ctx.beginPath();
      ctx.arc(hx, hy, step * 0.42, 0, Math.PI * 2);
      ctx.fillStyle = turn === "X" ? "rgba(15, 15, 15, 0.34)" : "rgba(255, 255, 255, 0.62)";
      ctx.fill();
    }

    // Mobile Touch Precision Crosshair & Offset Loupe Pill (never covered by thumb!)
    if (!winner && !aiThinking && touchAimRC && grid[touchAimRC[0]][touchAimRC[1]] === ".") {
      const [tr, tc] = touchAimRC;
      const tx = pad + tc * step, ty = pad + tr * step;
      ctx.save();
      // Full-row/col subtle guide hairlines
      ctx.strokeStyle = "rgba(25, 94, 75, 0.45)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(pad, ty); ctx.lineTo(W - pad, ty); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(tx, pad); ctx.lineTo(tx, W - pad); ctx.stroke();
      ctx.setLineDash([]);

      // Preview stone + jade aiming ring
      ctx.beginPath();
      ctx.arc(tx, ty, step * 0.43, 0, Math.PI * 2);
      ctx.fillStyle = turn === "X" ? "rgba(18, 18, 18, 0.55)" : "rgba(255, 255, 255, 0.78)";
      ctx.fill();
      ctx.lineWidth = 2.4;
      ctx.strokeStyle = "#195e4b";
      ctx.stroke();

      // Floating coordinate badge offset ABOVE the finger
      const coordTxt = rcToCoord(tr, tc);
      const badgeY = ty > pad + step * 2.2 ? ty - step * 1.45 : ty + step * 1.45;
      const bw = Math.max(40, step * 1.55), bh = Math.max(22, step * 0.85);
      ctx.fillStyle = "#195e4b";
      ctx.beginPath();
      ctx.roundRect(tx - bw / 2, badgeY - bh / 2, bw, bh, 6);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.font = `700 ${Math.max(11, Math.round(step * 0.42))}px ui-monospace, SFMono-Regular, monospace`;
      ctx.fillText(coordTxt, tx, badgeY + 0.5);
      ctx.restore();
    }

    ctx.restore();
    if (needAnimFrame) requestAnimationFrame(drawBoard);
  }

  function applyStaticTranslations() {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    document.title = t("pageTitle");

    document.getElementById("i18n-title").textContent = t("appTitle");
    document.getElementById("i18n-standalone").textContent = t("standaloneTag");
    document.getElementById("i18n-subtitle").textContent = t("subtitle");
    document.getElementById("btn-theme").textContent = isDark ? `☀ ${t("themeLight")}` : `☾ ${t("themeDark")}`;

    document.querySelectorAll("[data-lang-btn]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-lang-btn") === lang);
    });

    document.getElementById("btn-new").textContent = t("btnNew");
    document.getElementById("btn-undo").textContent = t("btnUndo");
    document.getElementById("btn-ai-move").textContent = t("btnAiMove");

    document.getElementById("heat-final").textContent = t("heatFinal");
    document.getElementById("heat-base").textContent = t("heatBase");
    document.getElementById("heat-virtual").textContent = t("heatVirtual");
    document.getElementById("heat-off").textContent = t("heatOff");

    document.getElementById("leg-best").textContent = t("legBest");
    document.getElementById("leg-cand").textContent = t("legCand");
    document.getElementById("leg-refuted").textContent = t("legRefuted");
    document.getElementById("leg-virtual").textContent = t("legVirtual");

    document.getElementById("tab-btn-inspector").textContent = t("tabInspector");
    document.getElementById("tab-btn-settings").textContent = t("tabSettings");

    document.getElementById("i18n-inspector-title").textContent = t("inspectorTitle");
    document.getElementById("btn-play-loops").textContent = animTimer ? t("btnStopAnim") : t("btnPlayAnim");
    document.getElementById("i18n-loops-label").textContent = t("loopsLabel");
    document.getElementById("i18n-scrub-label").textContent = t("scrubLabel");
    document.getElementById("i18n-decoded").textContent = t("decodedOut");
    document.getElementById("i18n-cand-title").textContent = t("candTitle");

    document.getElementById("i18n-presets-title").textContent = t("presetsTitle");
    document.getElementById("p-empty-title").textContent = t("pEmptyTitle");
    document.getElementById("p-empty-desc").textContent = t("pEmptyDesc");
    document.getElementById("p-trap-title").textContent = t("pTrapTitle");
    document.getElementById("p-trap-desc").textContent = t("pTrapDesc");
    document.getElementById("p-43-title").textContent = t("p43Title");
    document.getElementById("p-43-desc").textContent = t("p43Desc");

    document.getElementById("i18n-side-label").textContent = t("sideLabel");
    document.getElementById("side-x").textContent = t("playBlack");
    document.getElementById("side-o").textContent = t("playWhite");
    document.getElementById("i18n-movenum-label").textContent = t("moveNumLabel");
    document.getElementById("btn-movenum").textContent = showMoveNums ? t("on") : t("off");
    document.getElementById("i18n-touch-label").textContent = t("touchConfirmLabel");
    document.getElementById("btn-touch-mode").textContent = touchConfirmEnabled ? t("on") : t("off");

    document.getElementById("i18n-spec-arch").textContent = t("specArch");
    document.getElementById("i18n-spec-weights").textContent = t("specWeights");
    document.getElementById("i18n-spec-latency").textContent = t("specLatency");

    updateMatchStripUI();
    updateTouchBarUI();
    updateInspectorUI();
  }

  function updateMatchStripUI() {
    const pBlackName = document.getElementById("p-black-name");
    const pBlackSub = document.getElementById("p-black-sub");
    const pWhiteName = document.getElementById("p-white-name");
    const pWhiteSub = document.getElementById("p-white-sub");
    const cardBlack = document.getElementById("card-black");
    const cardWhite = document.getElementById("card-white");
    const statusPill = document.getElementById("center-status-pill");
    const moveCounter = document.getElementById("move-counter");

    if (humanSide === "X") {
      pBlackName.textContent = t("youBlack");
      pBlackSub.textContent = t("firstMove");
      pWhiteName.textContent = t("aiWhite");
      pWhiteSub.textContent = t("neuralEngine");
    } else {
      pBlackName.textContent = t("aiBlack");
      pBlackSub.textContent = t("neuralEngine");
      pWhiteName.textContent = t("youWhite");
      pWhiteSub.textContent = t("secondMove");
    }

    cardBlack.classList.toggle("active-turn", !winner && turn === "X");
    cardWhite.classList.toggle("active-turn", !winner && turn === "O");

    statusPill.classList.toggle("win", Boolean(winner));
    if (winner) {
      statusPill.textContent = winner === humanSide ? t("youWin") : t("aiWin");
    } else if (aiThinking) {
      statusPill.textContent = t("aiThinking");
    } else if (activePreset !== "empty" && history.length === 0) {
      statusPill.textContent = t("puzzleInspect");
    } else {
      statusPill.textContent = t("yourTurn");
    }
    moveCounter.textContent = t("moveCount")(history.length);
  }

  function updateTouchBarUI() {
    const bar = document.getElementById("touch-confirm-bar");
    if (!winner && !aiThinking && touchAimRC && grid[touchAimRC[0]][touchAimRC[1]] === ".") {
      const coord = rcToCoord(touchAimRC[0], touchAimRC[1]);
      document.getElementById("touch-confirm-text").innerHTML = t("touchAimPrompt")(coord);
      document.getElementById("btn-touch-confirm").textContent = t("confirmPlace")(coord);
      bar.classList.add("visible");
    } else {
      bar.classList.remove("visible");
    }
  }

  function updateInspectorUI() {
    const elTimeline = document.getElementById("loop-timeline");
    const elPhase = document.getElementById("loop-phase-tag");
    const elEmit = document.getElementById("loop-emit-val");
    const elNarr = document.getElementById("loop-narrative");
    const elCandList = document.getElementById("cand-list");
    const elScrubSlider = document.getElementById("scrub-slider");
    const elScrubVal = document.getElementById("scrub-val");

    if (!lastTrace || !lastTrace.snapshots.length) {
      elTimeline.innerHTML = "";
      elPhase.textContent = t("phases").WAIT;
      elEmit.textContent = "--";
      elNarr.textContent = t("noSnapshot");
      elCandList.innerHTML = `<div style="text-align:center;color:var(--text-muted);padding:14px 6px;font-size:0.8rem;">${t("noSnapshot")}</div>`;
      return;
    }

    const snaps = lastTrace.snapshots;
    const total = snaps.length;
    viewLoopIdx = Math.max(0, Math.min(total - 1, viewLoopIdx));
    const snap = snaps[viewLoopIdx];

    elScrubSlider.max = String(total);
    elScrubSlider.value = String(viewLoopIdx + 1);
    elScrubVal.textContent = `L${snap.loop} / ${total}`;
    elPhase.textContent = t("phases")[snap.phaseCode] || snap.phaseCode;
    elEmit.textContent = snap.move;

    // Build clickable visual loop timeline chips
    elTimeline.innerHTML = snaps.map((s, idx) => {
      const changed = idx > 0 && s.move !== snaps[idx - 1].move;
      const cls = ["loop-node", idx === viewLoopIdx ? "active" : "", changed ? "changed" : ""].filter(Boolean).join(" ");
      return `<button type="button" class="${cls}" data-loop-idx="${idx}">L${s.loop}<span class="node-move">${s.move}</span></button>`;
    }).join("");

    elTimeline.querySelectorAll("[data-loop-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopAnim();
        viewLoopIdx = parseInt(btn.getAttribute("data-loop-idx"), 10);
        updateInspectorUI();
        drawBoard();
      });
    });

    // Bilingual Causal Narrative
    if (snap.phaseCode === "PH0") {
      elNarr.textContent = t("narrPh0")(snap.move);
    } else if (snap.phaseCode === "PH1" && snap.activeRoot >= 0 && snap.virtualReplyCell >= 0) {
      const rootC = rcToCoord(Math.floor(snap.activeRoot / 15), snap.activeRoot % 15);
      const repC = rcToCoord(Math.floor(snap.virtualReplyCell / 15), snap.virtualReplyCell % 15);
      elNarr.textContent = t("narrPh1")(rootC, repC);
    } else if (snap.phaseCode === "PH2" && snap.activeRoot >= 0 && snap.virtualReplyCell >= 0) {
      const rootC = rcToCoord(Math.floor(snap.activeRoot / 15), snap.activeRoot % 15);
      const folC = rcToCoord(Math.floor(snap.virtualReplyCell / 15), snap.virtualReplyCell % 15);
      elNarr.textContent = t("narrPh2")(rootC, folC);
    } else {
      elNarr.textContent = t("narrHalt")(snap.move);
    }

    // Top-6 Candidate Register Bars
    const cands = [];
    for (let i = 0; i < 225; i++) {
      const fs = snap.finalScores[i];
      if (fs > -100) {
        cands.push({
          idx: i,
          coord: rcToCoord(Math.floor(i / 15), i % 15),
          sBase: snap.sBaseScores[i],
          finalScore: fs,
          isActive: i === snap.activeRoot,
        });
      }
    }
    cands.sort((a, b) => b.finalScore - a.finalScore);
    const top6 = cands.slice(0, 6);
    const maxScore = Math.max(250, top6.length ? top6[0].finalScore : 250);

    elCandList.innerHTML = top6.map((c, rk) => {
      let badgeCls = "badge-neutral", badgeTxt = t("badgeCand"), barColor = "var(--text-muted)";
      if (c.finalScore >= 580) {
        badgeCls = "badge-win"; badgeTxt = t("badgeWin"); barColor = "var(--jade)";
      } else if (c.finalScore < 120 && c.sBase > 0.6) {
        badgeCls = "badge-refuted"; badgeTxt = t("badgeRefuted"); barColor = "var(--vermilion)";
      } else if (c.isActive) {
        badgeCls = "badge-active"; badgeTxt = t("badgeActive"); barColor = "var(--amber)";
      } else if (rk === 0) {
        badgeCls = "badge-win"; badgeTxt = t("badgeBest"); barColor = "var(--jade)";
      }
      const pct = Math.min(100, Math.max(6, (Math.max(0, c.finalScore) / maxScore) * 100));
      return `<div class="cand-row">
        <div class="cand-coord">${c.coord}</div>
        <div class="cand-bar-wrap">
          <div class="cand-bar-track"><div class="cand-bar-fill" style="width:${pct.toFixed(1)}%;background:${barColor};"></div></div>
          <div class="cand-metrics">1-Ply ${c.sBase.toFixed(2)} → 3-Ply <strong>${c.finalScore.toFixed(1)}</strong></div>
        </div>
        <span class="badge ${badgeCls}">${badgeTxt}</span>
      </div>`;
    }).join("");
  }

  function placeHumanStone(r, c) {
    if (winner || aiThinking || grid[r][c] !== ".") return;
    touchAimRC = null;
    updateTouchBarUI();

    grid[r][c] = turn;
    history.push({ r, c, side: turn });
    dropAnim = { r, c, start: performance.now() };

    const wl = findWinLine(grid);
    if (wl) {
      winner = wl.side;
      winLine = wl;
      updateMatchStripUI();
      drawBoard();
      return;
    }
    turn = turn === "X" ? "O" : "X";
    updateMatchStripUI();
    drawBoard();
    if (turn !== humanSide) {
      runAI(true);
    }
  }

  function runAI(autoPlace = true) {
    if (winner || aiThinking) return;
    aiThinking = true;
    touchAimRC = null;
    updateTouchBarUI();
    updateMatchStripUI();
    drawBoard();

    requestAnimationFrame(() => {
      setTimeout(() => {
        const R = parseInt(document.getElementById("loops-slider").value, 10);
        const btxt = grid.map((row) => row.join("")).join("\n");
        const traceSide = turn;
        const res = GomokuWSP.runLoopedTransformer(net, btxt, R, true);
        document.getElementById("stat-latency").textContent = `${res.elapsedMs.toFixed(0)} ms`;

        const rc = coordToRC(res.move);
        let placedRC = null;
        if (autoPlace && rc && grid[rc[0]][rc[1]] === ".") {
          grid[rc[0]][rc[1]] = turn;
          history.push({ r: rc[0], c: rc[1], side: turn });
          placedRC = rc;
          dropAnim = { r: rc[0], c: rc[1], start: performance.now() };
          const wl = findWinLine(grid);
          if (wl) {
            winner = wl.side;
            winLine = wl;
          }
          turn = turn === "X" ? "O" : "X";
        }

        lastTrace = { ...res, side: traceSide, placedRC };
        viewLoopIdx = res.snapshots.length - 1;
        aiThinking = false;
        updateMatchStripUI();
        updateInspectorUI();
        drawBoard();
      }, 18);
    });
  }

  function stopAnim() {
    if (animTimer) {
      clearInterval(animTimer);
      animTimer = null;
      document.getElementById("btn-play-loops").textContent = t("btnPlayAnim");
    }
  }

  function loadPreset(name) {
    stopAnim();
    activePreset = name;
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-preset") === name);
    });

    grid = Array.from({ length: SIZE }, () => Array(SIZE).fill("."));
    history = [];
    winner = null;
    winLine = null;
    lastTrace = null;
    touchAimRC = null;
    updateTouchBarUI();

    if (name === "trap3ply") {
      for (const [r, c] of [[7, 5], [7, 6], [5, 7], [6, 7], [3, 0]]) grid[r][c] = "X";
      for (const [r, c] of [[3, 1], [3, 2], [3, 4], [2, 3], [4, 3]]) grid[r][c] = "O";
      turn = "X";
      setMobileTab("inspector");
      updateMatchStripUI();
      runAI(false);
      return;
    } else if (name === "fourthree") {
      for (const [r, c] of [[7, 4], [7, 5], [7, 6], [6, 7], [8, 7]]) grid[r][c] = "X";
      for (const [r, c] of [[7, 3], [2, 2], [2, 3], [12, 12], [12, 11]]) grid[r][c] = "O";
      turn = "X";
      setMobileTab("inspector");
      updateMatchStripUI();
      runAI(false);
      return;
    }

    turn = "X";
    updateMatchStripUI();
    updateInspectorUI();
    drawBoard();
    if (humanSide === "O") {
      runAI(true);
    }
  }

  function setMobileTab(tab) {
    mobileTab = tab;
    document.getElementById("tab-btn-inspector").classList.toggle("active", tab === "inspector");
    document.getElementById("tab-btn-settings").classList.toggle("active", tab === "settings");
    document.getElementById("panel-inspector").setAttribute("data-mobile-hidden", tab !== "inspector" ? "true" : "false");
    document.getElementById("panel-settings").setAttribute("data-mobile-hidden", tab !== "settings" ? "true" : "false");
  }

  function pointerToRC(e) {
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const W = rect.width;
    const pad = W * 0.074;
    const step = (W - 2 * pad) / (SIZE - 1);
    const c = Math.max(0, Math.min(SIZE - 1, Math.round((x - pad) / step)));
    const r = Math.max(0, Math.min(SIZE - 1, Math.round((y - pad) / step)));
    const dx = x - (pad + c * step);
    const dy = y - (pad + r * step);
    if (Math.hypot(dx, dy) <= step * 0.62) return [r, c];
    return null;
  }

  // Unified Pointer Events for Desktop Mouse + Mobile Touch Precision Aiming
  let isTouchDragging = false;
  let tapStartSameAim = false;

  canvas.addEventListener("pointerdown", (e) => {
    if (winner || aiThinking) return;
    lastPointerWasTouch = e.pointerType === "touch";
    const rc = pointerToRC(e);

    if (e.pointerType === "touch" && touchConfirmEnabled) {
      e.preventDefault();
      canvas.setPointerCapture(e.pointerId);
      isTouchDragging = true;
      tapStartSameAim = Boolean(rc && touchAimRC && rc[0] === touchAimRC[0] && rc[1] === touchAimRC[1]);
      if (rc && grid[rc[0]][rc[1]] === ".") {
        touchAimRC = rc;
        updateTouchBarUI();
        drawBoard();
      }
    } else if (rc && grid[rc[0]][rc[1]] === ".") {
      placeHumanStone(rc[0], rc[1]);
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") {
      if (!isTouchDragging || !touchConfirmEnabled) return;
      const rc = pointerToRC(e);
      if (rc && grid[rc[0]][rc[1]] === ".") {
        if (!touchAimRC || rc[0] !== touchAimRC[0] || rc[1] !== touchAimRC[1]) {
          tapStartSameAim = false;
          touchAimRC = rc;
          updateTouchBarUI();
          drawBoard();
        }
      }
    } else {
      lastPointerWasTouch = false;
      const rc = pointerToRC(e);
      const changed = (!rc && hoverRC) || (rc && (!hoverRC || rc[0] !== hoverRC[0] || rc[1] !== hoverRC[1]));
      hoverRC = rc;
      if (changed) drawBoard();
    }
  });

  canvas.addEventListener("pointerup", (e) => {
    if (e.pointerType === "touch" && touchConfirmEnabled) {
      isTouchDragging = false;
      if (tapStartSameAim && touchAimRC && grid[touchAimRC[0]][touchAimRC[1]] === ".") {
        placeHumanStone(touchAimRC[0], touchAimRC[1]);
      }
    }
  });

  canvas.addEventListener("pointerleave", (e) => {
    if (e.pointerType !== "touch") {
      hoverRC = null;
      drawBoard();
    }
  });

  // Wire UI Controls
  document.getElementById("stat-nnz").textContent = net.stats.nonzeroParams.toLocaleString();
  document.documentElement.classList.toggle("dark", isDark);

  document.querySelectorAll("[data-lang-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      lang = btn.getAttribute("data-lang-btn");
      try { localStorage.setItem("gomoku_wsp_lang", lang); } catch (_) {}
      applyStaticTranslations();
      drawBoard();
    });
  });

  document.getElementById("btn-theme").addEventListener("click", () => {
    isDark = !isDark;
    document.documentElement.classList.toggle("dark", isDark);
    try { localStorage.setItem("gomoku_wsp_theme", isDark ? "dark" : "light"); } catch (_) {}
    applyStaticTranslations();
    drawBoard();
  });

  document.getElementById("btn-touch-confirm").addEventListener("click", () => {
    if (touchAimRC) placeHumanStone(touchAimRC[0], touchAimRC[1]);
  });

  document.getElementById("btn-new").addEventListener("click", () => loadPreset("empty"));
  document.getElementById("btn-ai-move").addEventListener("click", () => runAI(true));
  document.getElementById("btn-undo").addEventListener("click", () => {
    if (aiThinking || !history.length) return;
    stopAnim();
    touchAimRC = null;
    updateTouchBarUI();
    const count = history.length >= 2 && history[history.length - 1].side !== humanSide ? 2 : 1;
    for (let k = 0; k < count && history.length; k++) {
      const m = history.pop();
      grid[m.r][m.c] = ".";
      turn = m.side;
    }
    winner = null;
    winLine = null;
    lastTrace = null;
    updateMatchStripUI();
    updateInspectorUI();
    drawBoard();
  });

  document.querySelectorAll("[data-heat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      heatMode = btn.getAttribute("data-heat");
      document.querySelectorAll("[data-heat]").forEach((b) => b.classList.toggle("active", b === btn));
      drawBoard();
    });
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => loadPreset(btn.getAttribute("data-preset")));
  });

  document.querySelectorAll("[data-side]").forEach((btn) => {
    btn.addEventListener("click", () => {
      humanSide = btn.getAttribute("data-side");
      document.querySelectorAll("[data-side]").forEach((b) => b.classList.toggle("active", b === btn));
      loadPreset("empty");
    });
  });

  document.getElementById("btn-movenum").addEventListener("click", () => {
    showMoveNums = !showMoveNums;
    document.getElementById("btn-movenum").textContent = showMoveNums ? t("on") : t("off");
    drawBoard();
  });

  document.getElementById("btn-touch-mode").addEventListener("click", () => {
    touchConfirmEnabled = !touchConfirmEnabled;
    if (!touchConfirmEnabled) {
      touchAimRC = null;
      updateTouchBarUI();
    }
    document.getElementById("btn-touch-mode").textContent = touchConfirmEnabled ? t("on") : t("off");
    drawBoard();
  });

  document.getElementById("tab-btn-inspector").addEventListener("click", () => setMobileTab("inspector"));
  document.getElementById("tab-btn-settings").addEventListener("click", () => setMobileTab("settings"));

  const elLoopsSlider = document.getElementById("loops-slider");
  elLoopsSlider.addEventListener("input", () => {
    document.getElementById("loops-val").textContent = `${elLoopsSlider.value}`;
  });
  elLoopsSlider.addEventListener("change", () => {
    if (activePreset !== "empty" && history.length === 0) runAI(false);
  });

  const elScrubSlider = document.getElementById("scrub-slider");
  elScrubSlider.addEventListener("input", () => {
    stopAnim();
    viewLoopIdx = parseInt(elScrubSlider.value, 10) - 1;
    updateInspectorUI();
    drawBoard();
  });

  document.getElementById("btn-play-loops").addEventListener("click", () => {
    if (!lastTrace || !lastTrace.snapshots.length) return;
    if (animTimer) {
      stopAnim();
      return;
    }
    viewLoopIdx = 0;
    updateInspectorUI();
    drawBoard();
    document.getElementById("btn-play-loops").textContent = t("btnStopAnim");
    animTimer = setInterval(() => {
      if (!lastTrace || viewLoopIdx >= lastTrace.snapshots.length - 1) {
        stopAnim();
        return;
      }
      viewLoopIdx++;
      updateInspectorUI();
      drawBoard();
    }, 620);
  });

  window.addEventListener("resize", drawBoard);
  setMobileTab("inspector");
  applyStaticTranslations();
  loadPreset("empty");
})();
