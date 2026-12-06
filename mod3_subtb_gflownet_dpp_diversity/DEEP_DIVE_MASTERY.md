# 语法精化掩码 `SubTB(λ)` 生成流网络、流式薄 QR 残差池与 $O(K^2 N)$ 增量 Cholesky `k-DPP` 多样性选择深度精读与实测复现

> **模块路径**：`.\mod3_subtb_gflownet_dpp_diversity\`  
> **核心复现文献**：  
> 1. Madan et al., *Learning GFlowNets from Partial Episodes for Improved Convergence and Stability* (`SubTB(λ)`, **ICML 2023**, `arXiv:2209.12782`)  
> 2. Tiapkin et al., *Generative Flow Networks as Entropy-Regularized RL* (**AISTATS 2024**, `arXiv:2310.12934`)  
> 3. Chen et al., *AlphaSAGE: Structure-Aware Alpha Mining via Generative Flow Networks* (**2025 / ICLR 2026**) & Yu et al., *AlphaGen: Generating Synergistic Formulaic Alpha Collections via RL* (**KDD 2023**)  
> 4. Tenachi et al., *Physical Symbolic Optimization (`PhySO`)* (**ApJ 2023**)  
> 5. Chen, Zhang & Zhou, *Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity* (`FastGreedy k-DPP`, **NeurIPS 2018**)  
> **实测硬件环境**：`NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`cuda:0`, PyTorch `2.11.0+cu128`, 峰值显存占用仅 **`42.525 MB`**，严格低于 `80 MB` 礼让上限) + `GCC 16.1.0` 原生 `C++17` 编译验证。  
> **单元测试覆盖**：[`tests/test_gflownet_kdpp.py`](./tests/test_gflownet_kdpp.py) 共 **`46` 项严格数学不变量与边界测试，`100%` 通过（`0` 失败）**。

---

## 1. 核心痛点与旧方案失效的数学根源

在全栈量化因子递归自进化（`Project V7 -> V8`，存量正交因子库规模 $D_{\text{inc}} \in [78, 1000+]$）与NPU 加速器 NPU 多路由算子自动调优（`KernelAgent` / `NPU-Bench` Season 2 多 Shape 异构负载）两大工业闭环中，搜索空间均表现为**带严苛静态语义约束的组合符号有向无环图（Pointed Compositional DAG）**。传统强化学习、启发式树搜索与朴素贪心筛选在该空间上存在四重根本性数学失效机制。

### 1.1 标准奖励最大化 RL（`PPO` / `GRPO` / `AlphaGen`）的单纯形极点坍缩与早期重数陷阱

设规范化终端对象集合为 $\mathcal{X}$，其上存在 $M = 8$ 个两两正交的高回报结构盆地 $\mathcal{X} = \bigsqcup_{m=0}^{M-1} \mathcal{B}_m \sqcup \mathcal{X}_{\text{bg}}$，各盆地峰值回报记为 $R_m^* = \max_{x \in \mathcal{B}_m} R_\perp(x)$。标准策略梯度算法最大化线性期望泛函：

$$\mathcal{J}_{\text{RL}}(\pi) = \sum_{x \in \mathcal{X}} \pi(x) R_\perp(x)^\beta, \qquad \pi \in \Delta(\mathcal{X})$$

根据凸多面体线性规划基本定理，$\mathcal{J}_{\text{RL}}(\pi)$ 的全局最优支撑集必然收缩至单一全局极大值子集 $\text{supp}(\pi^*) \subseteq \arg\max_{x \in \mathcal{X}} R_\perp(x)$。在自然策略梯度流 $\dot{\theta}_x = R_\perp(x)^\beta - \mathbb{E}_{\pi_\theta}[R_\perp^\beta]$ 下，任意次优正交盆地 $x \in \mathcal{B}_m$（即便回报仅微弱落后 $\Delta = R_0^* - R_m^* > 0$）相对峰值 $x_0^*$ 的对数概率比呈指数衰减：

$$\frac{d}{dt} \ln \frac{\pi_\theta(x)}{\pi_\theta(x_0^*)} = R_\perp(x)^\beta - (R_0^*)^\beta \le -\Delta < 0 \implies \pi_\theta(\mathcal{B}_m, t) = O(e^{-\Delta t}) \xrightarrow{t \to \infty} 0$$

更致命的现象出现在规范化 DAG 上：若全局最高峰 $x_0^*$（如非对称比值因子 `Tanh(DivDimless(CloseRet, VWAPRet))`，$R_0^* = 14.0$）仅有唯一构造路径 $N_{\text{paths}}(x_0^*) = 1$，而次优对称盆地 $x_6^*$（如三阶可交换投影算子 `Proj_BandA[Proj_BandB[Proj_BandC[SpreadZ]]]`，$R_6^* = 10.0$）拥有 $N_{\text{paths}}(x_6^*) = 3! = 6$ 条等价构造轨迹，则在初始均匀探索阶段，$x_6^*$ 捕获的期望梯度流强度正比于 $N_{\text{paths}}(x_6^*) R_6^* = 60.0 \gg 1 \times 14.0$。随着熵系数退火，在线同策略 `PPO` 直接锁死在局部对称次优峰 $x_6^*$ 上（实测 `Mode 6` 独占 **`99.748%`** 采样质量，全局最高峰 `Mode 0` 采样率为 **`0.000%`**），彻底摧毁主动管理基本定律 $\text{IR}_{\text{pool}} = \overline{\text{IC}} \sqrt{\text{BR}}$ 中的有效投资广度 $\text{BR}$。

### 1.2 树假设最大熵 RL（`MaxEnt RL` / `PCL`）在规范化 DAG 上的路径重数偏置（Path-Multiplicity Bias）

为缓解模式坍缩，常见改进方案在轨迹层引入固定温度的香农熵正则项（`Soft Actor-Critic` 或路径一致性学习 `PCL`）：

$$\mathcal{J}_{\text{MaxEnt}}(P_F) = \mathbb{E}_{\tau \sim P_F} \left[ \beta \ln R_\perp(x(\tau)) - \sum_{t=0}^{n-1} \ln P_F(s_{t+1} \mid s_t) \right] = -D_{\text{KL}}\!\left( P_F(\tau) \,\Big\|\, \frac{R_\perp(x(\tau))^\beta}{Z_{\text{path}}} \right) + \ln Z_{\text{path}}$$

在代数等价归约（如 `Add(A, B) == Add(B, A)`、`Mul(A, B) == Mul(B, A)` 以及可交换算子流水线集合 `{MOD_A, MOD_B, MOD_C}`）合并同构子树后，状态空间构成**非树有向无环图（Non-Tree DAG）**。此时轨迹熵最大化赋予**每条动作序列 $\tau$** 正比于 $R_\perp(x(\tau))^\beta$ 的概率。对通往同一规范化终端对象 $x$ 的全部 $N_{\text{paths}}(x)$ 条轨迹求和，得到的终端边缘分布发生严重畸变（`Tiapkin et al., AISTATS 2024`）：

$$P_T^{\text{MaxEnt}}(x) = \sum_{\tau : x(\tau) = x} P_F^{\text{MaxEnt}}(\tau) = \frac{N_{\text{paths}}(x) \cdot R_\perp(x)^\beta}{\sum_{x' \in \mathcal{X}} N_{\text{paths}}(x') \cdot R_\perp(x')^\beta}$$

由于对称二元算子产生 $2^k$ 重路径、$k$ 个可交换修饰/调度 pass 产生 $k!$ 重路径，$P_T^{\text{MaxEnt}}(x)$ 系统性地按 $2^k \cdot k!$ 倍过采样冗余对称表达式，挤压单路径高信息量非对称原语（如 `Sub`、`Div`、因果滞后差分）的采样份额。

### 1.3 存量因子库共线淹没（`录音 Q30`）与朴素 RPN 语法掩码的语义失明

1. **存量库共线冗余**：当生产池已持有 $D_{\text{inc}} = 78$ 乃至 $1,000$ 个强因子时，直接以单因子原始 `IC` 训练生成器，超过 $95\%$ 的高分候选实为存量因子的线性旋转组合；而将上千条公式塞入提示词要求“生成低相关因子”会引发上下文分辨率坍缩。
2. **仅栈高度掩码的高废片率**：`AlphaGen` 仅维护后缀表达式栈高度 $h(s_t) = \sum_{u < t} (1 - \text{arity}(a_u))$。该语法掩码无法拦截物理量纲冲突（如 `CloseRet + VolRatio`、对有量纲节点施加非线性超越函数 `Tanh(CloseRet)`）、未来函数泄露（`lag > 0` 或 `clock > 1500`）以及NPU AI Core 硬件越界（`UB > 248 KiB` 或非 `16x16` 分形对齐 Tile），实测废片率仍高达 **`77.90%`**。

### 1.4 批量筛选中 `Top-K` 贪心排序的谱条件数爆炸

即便生成器产出了覆盖多盆地的 $N = 4,096$ 个候选对象，若下游筛选器直接按单候选个体得分 $q_i$ 截取 `Top-K`（$K = 32$），只要某一拥挤簇（如动量变体簇或大矩阵密集 Tile 簇）的样本内个体均值微弱占优，全部 $32$ 个名额就会被同一共线簇垄断，导致选中子集相关矩阵条件数 $\kappa(\mathbf{S}_S) > 1900$、有效秩跌至 `1.30`，样本外组合夏普与多 Shape 包络得分双双腰斩。

---

## 2. 论文核心算法与公式逐行拆解

本模块通过四个紧密咬合的数学引擎彻底根除上述四类失效机制，全部源码位于 [`src/`](./src/) 目录。

### 2.1 统一规范化 DAG 环境与在线依赖精化类型掩码（[`src/dag_grammar_env.py`](./src/dag_grammar_env.py)）

#### （1）双域范畴同构与严格分级无环不变量
每个部分构造树节点 [`CanonicalASTNode`](./src/dag_grammar_env.py#L140-L162) 携带跨领域共享的五元组精化类型 [`RefinementType`](./src/dag_grammar_env.py#L34-L48)：

$$\Gamma \vdash e : \bigl(\mathbf{d} \in \mathbb{Z}^2,\; \delta_{\text{lag}} \in \mathbb{Z},\; t_{\text{clock}} \in \mathbb{N},\; B_{\text{UB}} \in \mathbb{N},\; \text{aligned} \in \mathbb{B}\bigr)$$

- **量化 `PCQ-IR` 语义解释**：$\mathbf{d} = (d_{\text{ret}}, d_{\text{vol}})$ 表征收益率与成交量物理量纲指数；$\delta_{\text{lag}} \le 0$ 强制 $\mathcal{F}_t$ 因果可测性；$t_{\text{clock}} \le 1500$ 拦截盘后信息泄露；`Add`/`Sub` 要求子式量纲严格齐次 $\mathbf{d}(c_1) = \mathbf{d}(c_2)$；`DivDimless` 将同量纲且非自消的比值映射为无量纲 $\mathbf{d} = (0, 0)$；超越函数 `Tanh` 遵循 `PhySO` 定律，仅允许作用于无量纲输入 $\mathbf{d}(c_1) = (0, 0)$。
- **NPU `AscendKernelGate`（`dav-c310` `Ascend 950DT`）语义解释**：`aligned == True` 强制 Cube 分形粒度 $M_t, N_t \equiv 0 \pmod{16}$；每个节点精确累加片上 Unified Buffer 字节占用 $B_{\text{UB}} \le 253,952\text{ B}$（`248 KiB`），动态拦截 `Pipe_DoubleBuffer48K` 叠加后超限的流水线配置。
- **无死胡同前瞻不等式（Zero-Dead-End Horizon & UB Reserve）**：在栈状态 $s = (t_1, \dots, t_h)$ 处，记当前累计构造步数为 $\Phi(s) = \sum_{r=1}^h \text{size}(t_r)$。由于任意每次叶子压栈、一元修饰或二元归约均使 $\Phi(s)$ **严格递增 $+1$**，状态图天然构成无自环、无环路的分级 DAG（Graded DAG）。为确保任意可达状态 $100\%$ 存在通往终止符 `STOP` 的合法完成路径，[`_ub_min_completion`](./src/dag_grammar_env.py#L502-L509) 实时校验栈归约保底预算：

$$\text{UB}_{\text{reserve}}(s') = \sum_{r=1}^{h'} B_{\text{UB}}(t'_r) + \max(0, h' - 1) \cdot B_{\text{mul\_ovh}} + \max\!\bigl(0, L_{\min} - (\Phi(s') + \max(0, h' - 1))\bigr) \cdot B_{\text{mod\_min}} \le B_{\text{UB}}^{\max}$$

配合剩余步数约束 $\Phi(s') + \max(0, h' - 1) \le L_{\max}$，所有非法动作在策略前向阶段直接执行硬掩码 `masked_logits = raw_logits.masked_fill(~valid_mask, -1e9)`。

#### （2）Walsh-Hadamard 交换谱反射与解析式 $O(1)$ 父节点反演
- 二元可交换算子（`Add`、`Mul`）在构造时按子节点的规范化签名 `canonical_key` 字典序重排 $(c_{\min}, c_{\max})$，产生 $2^k$ 路径合并。
- 三个可交换流水线/截面算子 `{MOD_A, MOD_B, MOD_C}` 在实值面板 $\mathbb{R}^{512}$ 上由共享正交基 $\mathbf{U}_{\text{frame}} \in O(512)$ 下的 Walsh-Hadamard 对角反射矩阵实现：
  $$\mathbf{P}_m = \mathbf{U}_{\text{frame}} \operatorname{diag}\!\left((-1)^{\text{bit}_m(k)}\right) \mathbf{U}_{\text{frame}}^\top, \qquad m \in \{0, 1, 2\}$$
  对角矩阵乘法天然满足机器精度交换律 $\mathbf{P}_A \mathbf{P}_B \mathbf{v} = \mathbf{P}_B \mathbf{P}_A \mathbf{v}$，使不同轨迹序列在张量求值层满足严格代数同态（`test_06` 验证最大浮点偏差 $< 10^{-5}$），同时令 $3! = 6$ 种排列精确坍缩至同一规范化节点 `base_key|M:13,14,15`。
- [`get_valid_parents_analytic(state)`](./src/dag_grammar_env.py#L579-L614) 无需全图遍历即可在 $O(1)$ 时间内精确反演出当前规范化状态的全部合法父状态集合 $\operatorname{Parents}(s')$：若栈顶节点含外层可交换修饰集 $M_{\text{mod}}$，则逐一剥离每个 $m \in M_{\text{mod}}$ 生成 $|M_{\text{mod}}|$ 个父栈；若栈顶为可交换二元算子且 $c_1 \neq c_2$，则同时还原 $(c_1, c_2)$ 与 $(c_2, c_1)$ 两个父栈（`test_07` 对全图 `865` 个状态逐一比对，匹配率 `100%`）。

### 2.2 流式薄 QR 正交残差投影（[`StreamingThinQROrthogonalizer`](./src/dag_grammar_env.py#L276-L348)）

针对存量因子矩阵 $\mathbf{F}_{\text{inc}} \in \mathbb{R}^{M \times D_{\text{inc}}}$，初始化阶段通过 `torch.linalg.qr(..., mode="reduced")` 提取列正交基 $\mathbf{Q}_{\text{bank}} \in \mathbb{R}^{M \times r}$（满足 $\mathbf{Q}_{\text{bank}}^\top \mathbf{Q}_{\text{bank}} = \mathbf{I}_r$）。对任意中心化并单位化的候选面板向量 $\tilde{\mathbf{f}} \in \mathbb{S}^{M-1}$，Frisch–Waugh–Lovell（FWL）正交残差与存量解释度在 $O(M r)$ 矩阵乘法内完成：

$$\mathbf{f}_\perp = \tilde{\mathbf{f}} - \mathbf{Q}_{\text{bank}}\bigl(\mathbf{Q}_{\text{bank}}^\top \tilde{\mathbf{f}}\bigr), \qquad R_{\text{explained}}^2 = \bigl\|\mathbf{Q}_{\text{bank}}^\top \tilde{\mathbf{f}}\bigr\|_2^2 \in [0, 1]$$

当新因子通过样本外检验准入因子池时，[`append_factor_streaming`](./src/dag_grammar_env.py#L317-L341) 执行**两次迭代修正 Gram-Schmidt（Two-Pass MGS）**正交化更新：

$$\mathbf{u}_1 = \tilde{\mathbf{f}}_{\text{new}} - \mathbf{Q}_{\text{bank}}(\mathbf{Q}_{\text{bank}}^\top \tilde{\mathbf{f}}_{\text{new}}), \qquad \mathbf{u}_2 = \mathbf{u}_1 - \mathbf{Q}_{\text{bank}}(\mathbf{Q}_{\text{bank}}^\top \mathbf{u}_1), \qquad \mathbf{q}_{\text{new}} = \frac{\mathbf{u}_2}{\|\mathbf{u}_2\|_2}$$

两次投影彻底消除了单精度浮点舍入导致的灾难性抵消（Loss of Orthogonality），在 `78 -> 104` 连续扩基后最大正交缺陷 $\max_{i,j}|(\mathbf{Q}^\top\mathbf{Q} - \mathbf{I})_{ij}|$ 稳定保持在 **`3.58e-07`**。

### 2.3 向量化前缀和 `SubTB(λ)` 生成流网络（[`src/subtb_gflownet_gpu.py`](./src/subtb_gflownet_gpu.py)）

对于完整构造轨迹 $\tau = (s_0 \xrightarrow{a_0} s_1 \dots \xrightarrow{a_{m-1}} s_m = x \xrightarrow{\texttt{STOP}} s_n = s_f)$（总转移步数 $n = m + 1$），定义终端边界条件 $\ln F(s_n) \equiv \beta \ln R_\perp(s_m)$ 以及终止步反向对数概率 $\ln P_B(s_m \mid s_n) \equiv 0$。对任意子轨迹 $0 \le i < j \le n$，流平衡对数残差为：

$$\Delta_{i, j}(\tau; \theta) = \ln F_\theta(s_i) + \sum_{t=i}^{j-1} \ln P_F(s_{t+1} \mid s_t; \theta) - \ln F_\theta(s_j) - \sum_{t=i}^{j-1} \ln P_B(s_t \mid s_{t+1})$$

`Madan et al. (ICML 2023)` 提出的 `SubTB(λ)` 损失对全部 $\binom{n+1}{2}$ 条子轨迹按几何衰减权重 $\lambda^{j-i-1}$ 加权平均：

$$\mathcal{L}_{\text{SubTB}(\lambda)}(\tau; \theta) = \frac{\sum_{0 \le i < j \le n} \lambda^{j - i - 1} \, \Delta_{i, j}(\tau; \theta)^2}{\sum_{0 \le i < j \le n} \lambda^{j - i - 1}}$$

#### 关键工程与数值稳定性设计：
1. **$O(n^2)$ 零循环前缀和张量化**：[`subtb_lambda_loss_vectorized`](./src/subtb_gflownet_gpu.py#L64-L125) 预计算差分前缀和 $C_k = \sum_{t=0}^{k-1} (\ln P_F(s_{t+1}\mid s_t) - \ln P_B(s_t\mid s_{t+1}))$，利用广播一次性生成三维残差张量 $\Delta_{b, i, j} = \ln F_\theta(s_{b,i}) + (C_{b,j} - C_{b,i}) - \ln F_\theta(s_{b,j})$。在求平方前通过 `torch.where(valid_pairs, residuals, 0.0)` 屏蔽变长序列填充位 $j > n_b$，彻底杜绝 `0.0 * inf = NaN` 梯度污染（`test_22` 验证填充区注入 $\pm 10^6$ 时梯度零泄漏）。
2. **双学习率根流解耦**：模型 [`DAGPolicyFlowNet`](./src/subtb_gflownet_gpu.py#L132-L214)（隐藏层维度严格限制为 `hidden_dim = 128`）在根节点 $s_0$ 处引入独立可学习标量偏置 `log_Z_offset`，对其赋予 `lr_logz = 3e-2`（主干网络 `lr_net = 3e-3`），使全局配分函数估计 $F_\theta(s_0) \to Z = \sum_{x \in \mathcal{X}} R_\perp(x)^\beta$ 快速收敛且避免早期流梯度震荡。
3. **双模式 DAG 反向策略 $P_B(s \mid s')$**：同时支持精确均匀父节点分布 $\ln P_B^{\text{unif}}(s \mid s') = -\ln |\operatorname{Parents}(s')|$ 与**双线性父子边打分网络**（[`score_learned_pb`](./src/subtb_gflownet_gpu.py#L194-L214)），后者在合法父集掩码上做精确 `log_softmax`，确保 $\sum_{s \in \operatorname{Parents}(s')} P_B(s \mid s'; \theta_B) \equiv 1$ 恒成立，从根源上抵消 $N_{\text{paths}}(x)$ 重数偏置。
4. **去重 `MAP-Elites` 优先回放与反向轨迹重采样**：[`PrioritizedMAPElitesReplayBuffer`](./src/subtb_gflownet_gpu.py#L228-L337) 按终端状态 `term_idx` 严格去重存储，杜绝多路径状态在回放池中堆积；采样回放批次时调用 `_reconstruct_backward_trajectory` 从精英终端 $x$ 沿 $P_B$ 反向随机游走回源点 $s_0$，使同一高分终端的所有等价对称分支均匀获得离策略流守恒信用分配。

### 2.4 $O(K^2 N)$ 增量 Cholesky `k-DPP` 选择器（[`src/fast_greedy_kdpp.py`](./src/fast_greedy_kdpp.py)）

给定 $N$ 个候选对象的质量得分 $q_i > 0$ 与单位化特征签名 $\boldsymbol{\phi}_i \in \mathbb{S}^{D-1}$，Kulesza–Taskar 质量-多样性核定义为 $L_{ij} = q_i^\alpha (\boldsymbol{\phi}_i^\top \boldsymbol{\phi}_j + \varepsilon \delta_{ij}) q_j^\alpha$。对大小为 $K$ 的子集 $S$，对数行列式目标同时最大化个体质量与特征张成平行多面体体积：

$$\ln \det(\mathbf{L}_S) = 2\alpha \sum_{i \in S} \ln q_i + \ln \det\!\left(\boldsymbol{\Phi}_S^\top \boldsymbol{\Phi}_S + \varepsilon \mathbf{I}_K\right)$$

朴素贪心每步对全部剩余候选重算行列式需 $O(K^4 N)$ 时间并显式实例化 $N \times N$ 稠密核矩阵。本模块完整实现 `Chen, Zhang & Zhou (NeurIPS 2018)` 算法 1（[`FastGreedyCholeskyKDPP`](./src/fast_greedy_kdpp.py#L29-L237)）：维护已选子集下三角 Cholesky 因子行矩阵 $\mathbf{C} \in \mathbb{R}^{K \times N}$ 与 Schur 补条件对角元 $d_i^2 = \det(\mathbf{L}_{S_k \cup \{i\}}) / \det(\mathbf{L}_{S_k})$：

1. **初始化**：$d_i^2 \leftarrow q_i^{2\alpha}(1 + \varepsilon)$，无需分配 $N \times N$ 矩阵（内存开销从 $O(N^2)$ 降至 $O(K N)$）。
2. **贪心极值选取（第 $k$ 步）**：选取 $j^* = \arg\max_{i \notin S_k} d_i^2$；若 $d_{j^*}^2 \le \tau_{\min}$（数值秩耗尽），提前安全终止。
3. **按需单行低秩核求值**：仅计算选中行 $\mathbf{l}_{j^*} = q_{j^*}^\alpha (\boldsymbol{\Phi} \boldsymbol{\phi}_{j^*}) \odot \mathbf{q}^\alpha \in \mathbb{R}^N$，计算量 $O(N D)$。
4. **增量 Cholesky 正交消元**：
   $$\mathbf{e} = \frac{\mathbf{l}_{j^*} - \mathbf{C}_{0:k, j^*}^\top \mathbf{C}_{0:k, :}}{\sqrt{d_{j^*}^2}}, \qquad \mathbf{C}_{k, :} \leftarrow \mathbf{e}, \qquad \mathbf{d}^2 \leftarrow \max\!\left(0, \, \mathbf{d}^2 - \mathbf{e} \odot \mathbf{e}\right)$$

任意与 $j^*$ 共线的克隆候选满足 $e_i^2 \approx d_i^2$，其条件增益 $d_i^2$ 在一步向量减法内瞬间归零，整体复杂度严格控制在 $O(K^2 N + K N D)$。

---

## 3. 对照消融实测结果解读（基于 `artifacts/report.json` 真实运行数据）

运行 [`run_benchmarks.py`](./run_benchmarks.py)（固定随机种子 `seed = 42`，硬件设备 `cuda:0: NVIDIA GeForce RTX 5070 Ti Laptop GPU`，PyTorch 峰值显存 **`42.525 MB`**），全部实测数据落盘于 [`artifacts/report.json`](./artifacts/report.json)。

### 3.1 实验一：规范化 DAG 精确分布拟合、模式坍缩与路径重数偏置消融

环境规模：总规范化状态数 $|\mathcal{S}| = 865$，合法规范化终端数 $|\mathcal{X}| = 575$，存量薄 QR 正交基维度 $D_{\text{inc}} = 128$（正交缺陷 `3.58e-07`），路径重数集合 $N_{\text{paths}}(x) \in \{1, 2, 6\}$。8 个两两正交的目标盆地中，`Mode 0`（单路径）设全局最高回报 $14.0$，`Modes 1..3`（单路径，$N_{\text{paths}}=1$）与 `Modes 4..7`（多路径，$N_{\text{paths}} \in \{6, 6, 6, 2\}$，均值 $5.0$）严格等回报 $10.0$。精确配分函数 $Z = 108.6802$，真实目标分布下等回报多路径与单路径采样比理论值为 **`1.000x`**，而忽略 DAG 父结构的树假设 MaxEnt 理论偏置比为 **`5.000x`**。各算法在完全相同神经网络主干（`hidden_dim = 128`）上采样 `24,576` 条完整轨迹的实测对比如下：

| 对比算法 | 对 $P^*(x)$ 的 TV 距离 $\downarrow$ | 对 $P^*(x)$ 的 $L_1$ 距离 $\downarrow$ | 发现正交模式数（共 8 个） $\uparrow$ | 等回报多路径/单路径采样比（真值 `1.000x`） | 配分函数估计 $\hat{Z}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline A: 熵退火裁剪 `PPO`** | `0.9055` | `1.8109` | `1 / 8` | 坍缩至单一多路径峰（单路径采样 `0.0%`） | N/A（价值网络） |
| **Baseline B: 路径盲视 `MaxEnt RL` ($\ln P_B \equiv 0$)** | `0.3872` | `0.7744` | `8 / 8` | **`5.038x`**（严重重数偏置） | `276.82`（偏向路径和 `275.46`） |
| **Frontier: `SubTB(λ=0.9)` + 均匀 DAG $P_B$** | **`0.0381`** | **`0.0761`** | **`8 / 8`** | **`0.954x`**（无偏守恒） | **`109.04`**（误差 `0.33%`） |
| **Frontier: `SubTB(λ=0.9)` + 可学习双线性 DAG $P_B$** | **`0.0387`** | **`0.0775`** | **`8 / 8`** | **`0.947x`**（无偏守恒） | **`107.41`**（误差 `1.17%`） |

**核心实证发现**：
1. **`PPO` 的双重崩溃**：`PPO` 最终策略熵跌至 `0.0222`，`99.748%` 的采样质量坍缩在 `Mode 6`（$N_{\text{paths}} = 6$，$R_\perp = 10.0$），其余 7 个正交盆地（包括回报高达 $14.0$ 的全局最优单路径峰 `Mode 0`）全部丢失，TV 距离高达 `0.9055`。
2. **`Path-Blind MaxEnt RL` 精确复现定理 4.2 偏置**：忽略 $-\ln P_B$ 后，模型虽覆盖了 `8/8` 个盆地，但其收敛分布对路径加权分布 $P_{\text{MaxEnt}}(x) \propto N_{\text{paths}}(x) R_\perp(x)^\beta$ 的 TV 距离仅为 `0.0251`，导致对真实目标分布 $P^*(x)$ 的 TV 距离恶化至 `0.3872`，等回报多路径状态被过采样 **`5.038` 倍**（与理论推导值 `5.000x` 误差仅 `0.76%`）。
3. **`SubTB(λ=0.9) GFlowNet` 的精确分布对齐**：引入精确 DAG $P_B$ 与去重 `MAP-Elites` 反向回放后，TV 距离骤降至 **`0.0381`**（较 `PPO` 降低 **`23.8` 倍**，较 `Path-Blind MaxEnt` 降低 **`10.2` 倍**），8 个正交盆地全面均衡覆盖，学到的根流 $\hat{Z} = 109.04$ 与精确真值 $108.6802$ 相对误差仅 **`0.33%`**。

### 3.2 实验二：$O(K^2 N)$ 增量 Cholesky `k-DPP` 对比 `Top-K` 贪心选择（$N = 4,096 \to K = 32$）

在包含 `960` 个高样本内得分共线克隆（`Cluster 0`，相关性 `0.985`）与 `31` 个独立正交信号簇（`Clusters 1..31`）的 `4,096` 候选池上筛选 $K = 32$ 个代表：

| 筛选策略 | 计算耗时 (ms) | 覆盖真实簇数 | 相关矩阵条件数 $\kappa(\mathbf{S}_S)$ $\downarrow$ | Roy-Vetterli 有效秩 $\uparrow$ | 平均两两绝对相关 $\downarrow$ | 样本外组合夏普 $\uparrow$ | NPU 20-Shape HAP 包络 $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline: `Top-K` 质量贪心** | `0.283` | `1 / 32` | `1908.67` | `1.30 / 32` | `0.9654` | `2.5257` | `46.54` |
| **Frontier: `FastGreedy Cholesky k-DPP`** | **`12.032`** | **`32 / 32`** | **`2.07`** | **`31.34 / 32`** | **`0.0298`** | **`5.9018`** | **`92.62`** |

- **数值精确性与加速比验证**：在 $N = 160, K = 20$ 子问题上与 $O(K^4 N)$ 暴力 `slogdet` 逐步比对，两者选出的下标序列 **`100%` 逐位一致**，总对数行列式绝对误差仅为 **`1.78e-15`**（达 IEEE-754 双精度机器精度极限），同时计算耗时从 `39.647 ms` 降至 **`0.220 ms`**（加速 **`180.1` 倍**）；在 $N = 4,096, K = 32$ 全量规模下仅需 **`12.032 ms`**（远低于 `< 25 ms` 实时延迟红线），将相关矩阵条件数改善 **`923` 倍**，样本外组合夏普提升 **`+133.7%`**（`2.526 -> 5.902`）。

### 3.3 实验三：在线依赖精化类型与硬件安全掩码效率（`10,000` 次轨迹采样）

| 生成掩码层级 | 合法率 (%) $\uparrow$ | 废片率 (%) $\downarrow$ | 拦截的核心失效模式分布 |
| :--- | :---: | :---: | :--- |
| **无掩码随机采样 (`Unmasked`)** | `0.15%` | `99.85%` | 栈下溢 `5,730`、因果/对齐违例 `997`、时钟/UB 溢出 `992`、非单根终止 `710` 等 |
| **仅 RPN 语法栈掩码 (`AlphaGen` 同款)** | `22.10%` | `77.90%` | 因果滞后/16x16 对齐违例 `2,072`、物理量纲不齐次 `2,055`、盘后时钟/`UB>248KB` 溢出 `1,951`、有量纲超越函数 `1,247` |
| **在线 `PCQ-IR + AscendKernelGate` 精化掩码** | **`100.00%`** | **`0.00%`** | **零语法错误、零未来函数泄露、零量纲冲突、零 UB 溢出（`0` 违例）** |

### 3.4 实验四：双栖生产适配器端到端闭环实测

1. **NPU `NPU-Bench` 20-Shape 组合调度器（`AscendMultiShapePortfolioSelector`）**：
   - 在 `512` 个通过 `AscendKernelGate` 校验的多 DSL 核函数候选中，耗时 **`1.196 ms`** 选出 $K = 4$ 的异构组合（涵盖小分块 `AscendC_RegBase` `DataCopyPad+MC2`、瘦矩阵 `split_k=4` 分块、中尺度平衡核与大矩阵 `CATLASS` `256x16x32` `MC2` 重叠核）。
   - 20-Shape 综合 `EachOperatorScore (EOS)` 从单一全局核的 `71.142`（伴随 **`2` 个 Shape 性能倒退**）跃升至 **`84.563`**，且实现 **`0` 个 Shape 倒退**。
   - 自动生成的 `C++17` `constexpr` 查表分发器经 `g++.exe -O3 -std=c++17` 编译为原生 `.dll`，20 个异构 Shape 分发槽位与 Python 精确解 **`20 / 20` 全匹配**，跨 `ctypes` FFI 边界单次调用耗时 **`291.09 ns`**（纯 C++ 进程内数组寻址约 `2 ns`）。
2. **全栈量化 `Project V8` 协同因子扩池引擎（`QuantV8SynergisticAlphaGenerator`）**：
   - 从 `78` 个存量正交主干因子出发，经 4 轮迭代发布 `GapTicket`（未解释残差方差比从 `0.60743` 单调压降至 `0.43697 -> 0.39908 -> 0.36905`）。
   - 每轮经 `PCQ-IR` 掩码 `SubTB(0.9) GFlowNet` 采样、`FastGreedy k-DPP` 提取 `14` 个正交入围者，再经可预测博彩鞅 `E-Process` 与任意依赖 `e-BH`（$\alpha_{\text{FDR}} = 0.05$）严格核准，累计新增 **`26` 个附带 SHA-256 证书的 `ContractedSkill` 资产**，将正交因子库规模从 **`78` 扩充至 `104`**，流式薄 QR 基正交缺陷保持在 **`3.58e-07`**，`PCQ-IR` 废片率恒为 **`0.00%`**。

---

## 4. 双栖接入指南

### 4.1 接入NPU 算子配置化与编译优化 / `KernelAgent` / `NPU-Bench` 算子进化栈

在 `KernelAgent-CAKE` 与 `PANKO` 多轮算子调优流水线中，单一 Tiling 配置无法同时适配 Prefill 大矩阵（Cube 受限）、Decode 瘦长矩阵（Launch / HBM 延迟受限）、非对齐尾块（需 `DataCopyPad`）与 `CloudMatrix384` 多卡通信重叠（`MC2`）四类工况。按以下三步直接挂载本模块：

1. **阶段一（生成期在线硬件掩码）**：在 `KernelAgent` 符号 Tiling / Pass 序列生成器前挂载 [`CanonicalDAGGrammarEnv`](./src/dag_grammar_env.py) 的 `AscendKernelGate` 精化谓词（针对 `Ascend 910B dav-c220` 设 `ub_limit_bytes = 196_608`，针对 `Ascend 950DT dav-c310` 设 `ub_limit_bytes = 253_952`），在每次动作采样前屏除破坏 `16x16` Cube 分形同余或超出片上 UB 容量的配置，省去无效 `bisheng` 编译耗时。
2. **阶段二（多模式配置探针生成）**：使用 [`SubTBGFlowNetTrainer`](./src/subtb_gflownet_gpu.py)（`lam = 0.9, pb_mode = "uniform_dag"`）对可交换流水线修饰（如 `DoubleBuffer`、`L2Swizzle`、`MTEOverlap`）消除 $k!$ 路径偏置，按 Roofline 预估增益分布并行采样多样化候选集，并用 [`FastGreedyCholeskyKDPP`](./src/fast_greedy_kdpp.py) 在 `< 15 ms` 内压缩出 $M_{\text{probe}} = 32$ 个谱正交硬件探针送入 `msprof` 实测。
3. **阶段三（次模零倒退组合与 C++17 `O(1)` 算子分发落盘）**：将 `msprof` 实测的 `CS-HAP` 效用矩阵传入 [`AscendMultiShapePortfolioSelector.select_portfolio`](./src/dual_adapters.py#L289-L361)，最大化次模包络泛函：
   $$F_{\text{EOS}}(\mathcal{A}) = \frac{100}{N_{\text{shapes}}} \sum_{i=1}^{N_{\text{shapes}}} \max_{g \in \mathcal{A}} u_i(g)$$
   随后调用 `emit_cpp17_dispatcher_source` 生成无分支 `constexpr` 查表头文件，直接嵌入 `Ascend C` Host Tiling 函数或 `TorchAir / npugraph_ex` 图算融合分发层，以零运行时神经网络开销根除多 Shape 调优回归。

```python
from pathlib import Path
from src.dual_adapters import AscendMultiShapePortfolioSelector

selector = AscendMultiShapePortfolioSelector()
candidates = selector.synthesize_candidate_pool(num_candidates=512, seed=42)
u_matrix, latencies_us = selector.evaluate_candidate_utility_matrix(candidates)

# 1. k-DPP 预筛 + 次模贪心选出 K=4 零倒退调度组合
portfolio = selector.select_portfolio(u_matrix, k=4, kdpp_prefilter_size=32)
chosen = [candidates[idx] for idx in portfolio["portfolio_indices"]]

# 2. 导出并编译 C++17 O(1) Host Tiling 分发器
cpp_code = selector.emit_cpp17_dispatcher_source(chosen, portfolio["shape_to_portfolio_slot"])
verify_info = selector.compile_and_verify_cpp17_dispatcher(
    cpp_code, build_dir=Path("artifacts/cpp_dispatch_build"),
    expected_slots=portfolio["shape_to_portfolio_slot"],
)
```

### 4.2 接入全栈量化 `Project V8` `1,000+` 正交因子挖掘闭环

在 `Project V7 -> V8` 的 `L0–L7` 永续自进化引擎中，本模块直接替换传统的单因子 GP / 同策略 `AlphaGen` PPO 搜索器，打通从存量正交基到认证 `ContractedSkill` 入库的完整闭环：

1. **`L3` 增量薄 QR 残差场构建**：将生产库 `[Barra_Style, Shenwan_Ind, F_0001..F_1000]` 载入 [`StreamingThinQROrthogonalizer`](./src/dag_grammar_env.py#L276-L348)，每轮调用 `emit_gap_ticket` 提取残差收益向量 $\mathbf{e}_\perp = \mathbf{y} - \mathbf{Q}_{\text{bank}}(\mathbf{Q}_{\text{bank}}^\top \mathbf{y})$ 能量最高的市场切片，编译为紧凑的 `GapTicket`，避免向生成模型暴露上千条历史公式文本。
2. **`L0–L4` `PCQ-IR` 精化掩码 `SubTB(0.9) GFlowNet` 采样**：在 `PCQ-IR` 量纲齐次与 $\delta_{\text{lag}} \le 0$ 硬掩码保护下，以正交残差信息比 $R_\perp(x)$ 训练 `SubTB(λ=0.9)` 网络，同时覆盖所有未被存量池解释的正交因子家族；对已入库及已完成了样本外检验的终端施加饱和排斥（Saturation Repulsion），驱使流向持续迁徙至未知残差子空间。
3. **`L5–L6` `FastGreedy k-DPP` 批内去冗余与 `Betting E-Process / e-BH` 准入**：每轮从数百个合法候选中经 $O(K^2 N)$ Cholesky `k-DPP` 瞬时提取两两近似正交的 $K$ 个代表，仅对这 $K$ 个代表执行样本外滚动检验。通过 [`PredictableBettingEProcessGate`](./src/dual_adapters.py#L446-L482) 计算 $\mathcal{F}_{t-1}$ 可测博彩鞅财富 $E_T = \prod_{t=1}^T (1 + \lambda_t z_t)$，经任意依赖 `e-BH` 控制全局假发现率 $\text{FDR} \le 0.05$ 后，调用 `append_factor_streaming` 执行二阶 MGS 薄 QR 增量扩基，并固化带 `SHA-256` 谱系指纹的 `ContractedSkill`。

```python
import torch
from src.dual_adapters import QuantV8SynergisticAlphaGenerator

v8_engine = QuantV8SynergisticAlphaGenerator(
    initial_bank_size=78, seed=42, device=torch.device("cpu")
)
summary = v8_engine.run_synergistic_expansion(
    target_pool_size=104,
    max_rounds=6,
    batch_candidates_per_round=512,
    kdpp_finalists_per_round=14,
    alpha_fdr=0.05,
)
print(f"Pool expanded: {summary['initial_pool_size']} -> {summary['final_pool_size']}, "
      f"QR defect: {summary['max_qr_orthogonality_defect']:.2e}")
```
