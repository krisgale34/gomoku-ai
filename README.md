# Gomoku LoopedWSP — 零训练手写循环 Transformer 五子棋 AI

基于 [mbzuai-oryx/LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP)（*Looped Weight-Space Programming*）方法构建的 **零梯度训练、纯权重空间编程 15×15 五子棋循环 Transformer**，完全兼容官方未经修改的通用推理引擎 `runner/looped.py`，并提供 **100% 纯前端独立运行（零后端）** 的中英双语 & 移动端适配 Web 对弈与残差流透视应用。

---

## 核心特性 / Features

- **零梯度训练（Zero Gradient Training）**：`write_weights.py` 通过解析数学公式直接生成 `d_model = 191`、单共享 9 层无归一化（No-Norm）Transformer Block 的全部 **18,718 个非零权重**（稀疏度 96.85%，`weights.npz` 仅 61 KB）。
- **无作弊通用分词器（Task-Agnostic Tokenizer）**：`gomoku_net/tokenizer.py` 仅将任意输入字符串逐字符映射为 `(ascii_byte, char_pos)` 二元组，不含任何五子棋规则解析。
- **循环 3-Ply 虚拟棋盘博弈树（Looped 3-Ply Counterfactual Minimax）**：
  - `Loop 1 (PH0)`：自动检测当前执子方（`#X - #O`），利用 4 维二次坐标注意力（`dk = 4`）扫描 4 轴 `±1..±4` 邻域并经噪声恢复数字 ReLU 门识别连五、活四、双四、冲四、冲四活三、双活三、连/跳活三、眠三、活二，生成 1-Ply 估值。
  - `Loops 2..13 (PH1 / PH2)`：在残差流虚拟棋盘寄存器（`CUR_MY / CUR_OPP`）中逐一对前 6 个候选点展开「我方试下 → 对手最强反击/防守 → 我方第 3 层后续杀招」三步博弈树验证与回传。
- **纯前端免后端部署（100% Client-Side Standalone Web App）**：
  - 整套 Web 资源仅 ~115 KB，无任何后端 API 或外部 CDN 依赖；
  - 支持 **中英双语即时切换（`中文 | EN`）**、**浅色/深色主题**、**榧木纹理棋盘与 3D 棋子渲染**；
  - 深度适配 **移动端触屏（防误触十字准星 + 拇指上方偏移悬浮坐标气泡二次确认 + 窄屏双页签折叠）**；
  - 内置 **循环残差流透视仪**，可点击 `L1..L13` 时间轴逐轮查看 `① ──▶ ②` 内部虚拟推演与博弈估值变化。

---

## 快速体验 / Quick Start

### 1. Web 版（零依赖，直接静态部署或本地双击运行）
- **本地运行**：直接用浏览器打开仓库根目录的 `index.html`（或 `web/index.html`）。
- **静态部署**：支持直接通过 **GitHub Pages**（Branch: `main`, Folder: `/ (root)`）、**Vercel**、**Cloudflare Pages** 或任意静态服务器一键托管。

### 2. Python 官方 Runner 验证与命令行对弈（仅需 Python 3 + NumPy）
```bash
# 1. 重新编译生成 gomoku_net/{network.json, weights.npz, dims.json}
python3 write_weights.py

# 2. 使用未经修改的官方 LoopedWSP runner 在 float64 / float32 下推理
python3 runner/looped.py gomoku_net gomoku_net/example_input.txt --backend numpy
python3 runner/looped.py gomoku_net gomoku_net/example_input.txt --backend numpy32

# 3. 运行战术、双精度一致性、不动点收敛与 3-Ply 反杀识破回归测试
python3 test_gomoku.py

# 4. 命令行人机对弈
python3 play_cli.py --human X --loops 13
```

---

## 目录结构 / Directory Structure

```text
├── index.html               # 根目录静态入口（方便 GitHub Pages / Vercel 零配置部署）
├── web/
│   ├── index.html           # 独立 Web 应用入口
│   ├── index.css            # 榧木棋盘与响应式移动端/桌面端样式系统
│   ├── app.js               # 中英双语交互控制、触屏防误触瞄准与残差流可视化
│   └── gomoku_wsp_engine.js # 纯 JS 解析权重编译器 + CSR 稀疏循环 Transformer 引擎
├── write_weights.py         # Python 解析权重空间编译器
├── gomoku_net/              # 标准 LoopedWSP 模型包 (network.json, weights.npz, tokenizer.py)
├── runner/                  # 官方未修改的 LoopedWSP 通用推理器 (looped.py, flops.py)
├── test_gomoku.py           # 战术题库、float64/float32 一致性与 3-Ply 循环测试
└── play_cli.py              # 终端命令行人机对弈脚本
```