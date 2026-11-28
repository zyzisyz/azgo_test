# azgo — 围棋 / 五子棋 AlphaGo Zero（PyTorch）

一个**可读、可复现、单卡可跑**的小型 AlphaZero：

- 完整围棋规则：提子、禁自杀、**位置超劫**、双 pass 终局、数子法 + 贴目
- PUCT 蒙特卡洛树搜索：Dirichlet 根噪声、温度采样、**树复用**、跨局批量推理
- 残差策略/价值网络（PyTorch，AMP/bf16）
- 向量化自对弈 + replay buffer + 8 重对称增广
- 训练 / 评估 / 人机对战 / 导出 SGF / 吞吐基准，全部内置
- 默认 7×7 围棋；改 `game.rules: gomoku` 即切换为**无禁手五子棋**（9×9 / 15×15）

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 规则/网络/MCTS/自对弈的单元测试（41 个，几秒钟）
python -m unittest discover -s tests -v

# 2. 5×5 端到端冒烟（约 1 分钟，验证整条流水线）
python main.py train --config configs/5x5_debug.yaml

# 3. 7×7 演示训练（单卡约 20–30 分钟）
python main.py train --config configs/7x7_fast.yaml

# 4. 和训练好的 AI 下棋
python main.py play --config configs/7x7.yaml --checkpoint runs/7x7/best.pt

# 5. 五子棋（无禁手）
python main.py train --config configs/9x9_gomoku_fast.yaml   # 约 2-3 分钟
python main.py play  --config configs/9x9_gomoku_fast.yaml --checkpoint runs/gomoku9/best.pt
```

训练日志在 `runs/<name>/log.csv`，包含每轮的 policy/value loss、自对弈耗时、对随机棋手的胜率。

---

## 与 AlphaGo Zero 论文的对应关系

| 论文组件 | 本仓库 |
|---|---|
| 棋盘特征 $s$ | `features.encode`：己方/对方/空点/最后一手，4 个平面（颜色相对化） |
| 网络 $f_\theta(s)=(p,v)$ | `network.AZNet`：stem + 4×ResBlock(64) + policy head + value head |
| PUCT 搜索 | `mcts.MCTS`：$Q+c_{puct}P\sqrt{N}/(1+n)$，批量下降/回传 |
| 根节点 Dirichlet 噪声 | `MCTS._add_noise`：$\alpha=0.3,\ \epsilon=0.25$ |
| 温度采样 | 前 `temp_moves` 手 $\tau=1$，之后 $\tau\to0$（argmax） |
| 自对弈数据 $(\pi,z)$ | `selfplay.SelfPlayEngine`：$\pi$ 为访问次数分布，$z$ 为终局胜负 |
| 损失 $ (z-v)^2-\pi^\top\log p+\lambda\|\theta\|^2 $ | `train.train`：MSE + 交叉熵 + AdamW weight decay |
| 对称增广 | `features.augment_torch`：棋盘 8 种二面体变换 |
| 评估 | `evaluate.play_matches`：对随机棋手 / 对旧 checkpoint，先后手各半 |

实现上没有使用任何人类棋谱，从随机权重开始纯自对弈。

---

## 项目结构

```
azgo/
  go.py        围棋规则：Board、提子/超劫/数子、push/pop、Zobrist
  gomoku.py    五子棋规则：GomokuBoard、五连检测、满盘和棋
  games.py     规则工厂：make_board / has_pass
  features.py  局面编码 + 8 重对称变换
  network.py   残差策略/价值网络、保存/加载
  mcts.py      Node + PUCT + 批量 search_batch + 树复用
  selfplay.py  多局同步自对弈（一次前向 = 每局一个叶子）
  replay.py    环形 replay buffer + 随机对称增广
  evaluate.py  批量对局（随机 / checkpoint 对手）
  train.py     训练循环、余弦学习率、checkpoint、CSV 日志
  sgf.py       SGF 导出
  utils.py     种子、棋盘显示、坐标解析
configs/
  7x7.yaml            围棋完整配置（160 sims，100 轮）
  7x7_fast.yaml       围棋单卡演示（128 sims，20 轮）
  5x5_debug.yaml      冒烟测试
  9x9_gomoku_fast.yaml  五子棋 9×9 快速演示
  15x15_gomoku.yaml     五子棋 15×15 标准棋盘
main.py          CLI：train / selfplay / eval / play / bench
tests/           规则、特征、网络、MCTS、自对弈、replay 测试
```

---

## 算法要点

**搜索**（每步 `sims` 次模拟，所有对局同步推进）：

1. 从根按 PUCT 选子，直到未展开节点；
2. 取该叶子局面做一次网络前向，得到先验 $p$ 和价值 $v$；
3. 用 $p$ 展开子节点（合法着法 + pass），把 $v$ 沿路径回传；
4. 下一手把选中的子节点设为新根（**树复用**，省掉大量重复模拟）。

**自对弈**：同时开 `parallel_games` 局，每轮模拟对每局各走一个叶子，拼成一个 batch 前向。这样单卡也能把 GPU 喂饱，而不是一局一局串行。

**训练**：每轮先自对弈 `games_per_iter` 局写入 buffer，再做 `steps_per_iter` 次梯度更新；每 `eval_every` 轮对随机棋手打 `eval_games` 局，按胜率保存 `best.pt`。

---

## 实测性能（RTX 4060 Ti 16GB / 16 核 / PyTorch 2.11 + CUDA 13.0）

7×7，64 通道 × 4 残差块，582k 参数：

| 项目 | 实测 |
|---|---|
| 自对弈（160 sims，16–32 并行局） | **≈0.39 局/秒**（约 4.8k 次网络评估/秒，~30 局面/秒） |
| 自对弈（96 sims，32 并行局） | ≈0.69 局/秒（约 4.7k 评估/秒） |
| 训练（batch 128，bf16） | **≈100 步/秒，约 1.28 万样本/秒** |
| 一轮（32 局 @160 sims + 100 步） | 约 80 秒 |
| 前向+反向 单样本成本 | 远低于生成成本 → **瓶颈在自对弈，不在训练** |

> 这个比例与 AlphaGo Zero 一致：论文里生成端用了 64 个 GPU worker，训练端只有 4 块 TPU。想加速，优先优化自对弈吞吐（更大的 batch、CUDA Graph、把 MCTS 放到 C++/Rust），而不是换更大的网络。

### 7×7 训练时间预期（160 sims，单卡）

| 目标 | 大致局数 | 墙钟时间 |
|---|---|---|
| 跑通、稳定胜随机 | 200–500 | 10–25 分钟 |
| 会吃子、能做眼、明显强于随机 | 1k–3k | 1–2 小时 |
| 有棋形、接近业余水平 | 1 万–3 万 | 7–20 小时 |
| 很强（小棋盘上限附近） | 10 万+ | 3 天+ |

局数是经验值，取决于网络大小、sims 和评估标准；以 `log.csv` 里的胜率曲线为准。

---

## 演示运行结果（本机实测，`runs/7x7-demo`）

`configs/7x7_fast.yaml`，20 轮 × 32 局 = 640 局，128 sims，约 20 分钟：

| 轮次 | policy loss | value loss | 对随机胜率（20 局） |
|---|---|---|---|
| 1 | 3.51 | 0.66 | – |
| 5 | 2.85 | 0.69 | 0.50 |
| 10 | 2.71 | 0.68 | **0.85** |
| 15 | 2.68 | 0.66 | **0.85** |
| 20 | 2.65 | 0.66 | 0.70 |

policy loss 单调下降，说明网络确实在拟合搜索分布；胜率在 640 局时已明显高于随机（20 局评估的噪声约 ±0.2，最后一轮回落属于正常波动）。完整曲线见 `runs/7x7-demo/log.csv`。

**这只是一个 20 分钟的演示**：640 局远不足以形成棋形。按上表 0.39 局/秒计算，1 万局约 7 小时，才是 7×7 开始“像棋”的量级。

## 五子棋（freestyle，无禁手）

只换规则层，搜索/训练/网络全部复用：

- 15×15（或任意方形棋盘），黑先，**无提子、无劫、无贴目、无 pass**
- 横向/纵向/两条对角线，**连成 ≥5 即胜**（长连也算胜，无禁手）
- 棋盘下满未分胜负为和棋（$z=0$）
- 动作空间：$size^2$（不再有 pass 维）；网络 `policy_size` 同步变化

```bash
python main.py train --config configs/9x9_gomoku_fast.yaml   # 约 2-3 分钟
python main.py train --config configs/15x15_gomoku.yaml      # 15 路，约 30 分钟
python main.py play  --config configs/9x9_gomoku_fast.yaml --checkpoint runs/gomoku9/best.pt
```

### 实测吞吐

| 配置 | 自对弈 | 训练 |
|---|---|---|
| 9×9，64ch/4b，80 sims，24 并行 | **≈2 局/秒** | 与围棋相同量级 |
| 15×15，96ch/6b，120 sims，4 并行 | ≈0.27 局/秒（≈1.7k evals/s） | ≈2.6k 样本/秒 |

15×15 的扩展成本主要来自 225 个候选点：每个节点要建约 200 个子节点，比 7 路围棋贵一个数量级。要提速可加“只考虑已有棋子附近 2 格”的候选点裁剪。

### 9×9 演示结果（`runs/gomoku9-demo`，15 轮 × 24 局 ≈ 2.3 分钟）

| 轮次 | policy loss | value loss | 对随机胜率（20 局） |
|---|---|---|---|
| 1 | 4.37 | 0.54 | – |
| 5 | 3.78 | 0.54 | 1.00 |
| 10 | 3.36 | 0.27 | 1.00 |
| 15 | 3.09 | 0.17 | **1.00** |

约 2 分钟就从随机初始化练到完胜随机棋手。注意**对随机胜率在五子棋里很快饱和**（随机几乎不会连五），后续强弱应改用“对上一版 checkpoint”或带战术的基线来评估。

### 先手优势（重要）

freestyle 15×15 五子棋在理论上**黑棋必胜**。纯自对弈会让价值头迅速偏向“黑棋赢”，白棋学到的防守信号变弱，评估也会被颜色主导。三种处理：

1. 换 **Renju 连珠规则**（黑棋三三/四四/长连禁手）——本仓库预留了 `game.rules` 扩展点，但禁手判定尚未实现；
2. 或用 **Swap2 开局协议** / 随机交换先后手；
3. 或接受它，训练与评估都**分颜色**统计（黑棋练进攻，白棋练防守）。

## 配置说明（`configs/*.yaml`）

| 字段 | 含义 | 建议 |
|---|---|---|
| `game.size` | 棋盘大小 | 7；改成 9/19 需同步调大网络与 sims |
| `game.komi` | 贴目 | 7×7 用 7.5；改成整数会出现和棋（代码已支持 $z=0$） |
| `net.channels/blocks` | 网络宽度/深度 | 7×7：64/4；9×9：64–96/6；19×19：128–256/10+ |
| `mcts.sims` | 每步模拟次数 | 7×7：128–400；越大越强、越慢 |
| `mcts.c_puct` | 探索系数 | 1.5–2.5（小棋盘比论文的 5 小） |
| `mcts.dirichlet_alpha` | 根噪声 | 小棋盘 0.2–0.4 |
| `selfplay.parallel_games` | 同时进行的对局数 | 16–48，越大 GPU 利用率越高（受内存限制） |
| `selfplay.temp_moves` | 温度采样手数 | ≈棋盘边长的 1.5–2 倍 |
| `train.batch_size` | 训练 batch | 128–512 |
| `train.buffer_size` | replay 容量 | ≥ 最近几千局的局面数 |

常用覆盖参数：

```bash
python main.py train --config configs/7x7.yaml --iterations 200 --minutes 120
python main.py train --config configs/7x7.yaml --resume runs/7x7/latest.pt
python main.py bench --config configs/7x7.yaml --games 16 --sims 160
python main.py eval  --config configs/7x7.yaml --checkpoint runs/7x7/best.pt --games 100
python main.py eval  --config configs/7x7.yaml --checkpoint runs/7x7/latest.pt \
    --opponent checkpoint --opponent-checkpoint runs/7x7/iter_0050.pt
python main.py selfplay --config configs/7x7.yaml --checkpoint runs/7x7/best.pt \
    --games 10 --out runs/sgf
```

---

## 已实现 / 未实现

**已实现**

- 规则：提子、禁自杀、位置超劫（可判和棋）、双 pass、数子法、贴目
- 搜索：PUCT、根噪声、温度、树复用、批量叶子评估、pass 动作
- 训练：自对弈闭环、replay、8 重对称、AMP、余弦学习率、断点续训、best/latest 保存
- 工程：CSV 日志、SGF 导出、终端人机对战、吞吐基准、22 个单元测试

**未实现（有意留白，便于阅读）**

- 认输机制（AlphaZero 的 value-threshold resign）
- ownership / score 辅助头、playout cap randomization、forced playouts（KataGo 的提效技巧）
- 多进程 actor、GTP 协议、CUDA Graph、分布式训练
- 19×19 的工程优化（当前实现能跑，但吞吐不适合大规模 19 路训练）

---

## 扩展到 9×9 / 19×19

1. 改 `game.size`，网络会自动适配（策略维度 = $size^2+1$）；
2. 同时调大 `net.channels/blocks` 与 `mcts.sims`（9×9 建议 sims ≥ 400，19×19 ≥ 800）；
3. `selfplay.parallel_games` 受显存和内存限制，19×19 建议从 8–16 起步；
4. 想要 19×19 的强棋力，纯自对弈在单卡上不划算：更实际的做法是用 KataGo 的棋谱/访问分布做蒸馏，再少量自对弈微调。

## 测试

```bash
python -m unittest discover -s tests -v
```

覆盖：提子/禁自杀/劫与超劫/数子/push-pop 一致性/随机对局合法性、特征平面与 8 重对称、网络前向与保存加载、MCTS 访问数守恒与棋盘还原、自对弈记录一致性、replay 采样与增广。
