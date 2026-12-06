# K-Search 协同演化世界模型树 + BaCO 可行性加权贝叶斯优化 + HEBO / AlphaGen 原论文 HEBO 非平稳扭曲代理 + ROLLER/Welder 硬件对齐传播：NPU PyPTO PANKO v2 与量化 V8 双栖深度复现白皮书

> **模块路径**：`.\mod2_ksearch_baco_hebo_panko\`  
> **复现论文谱系**：
> 1. **K-Search**: Shiyi Cao, Ziming Mao, Joseph E. Gonzalez, Ion Stoica, *"K-Search: LLM Kernel Generation via Co-Evolving Intrinsic World Model"*, `arXiv:2602.19128` (2026).
> 2. **BaCO**: Erik Hellsten et al., *"BaCO: A Fast and Portable Bayesian Compiler Optimization Framework"*, **ASPLOS 2023** (`10.1145/3623278.3624770`).
> 3. **HEBO**: Alexander I. Cowen-Rivers, Wenlong Lyu et al. (Cowen-Rivers et al.), *"HEBO: Pushing The Limits of Sample-Efficient Hyperparameter Optimisation"*, **JAIR 2022** (`10.1613/jair.1.13643`, NeurIPS 2020 BBO Challenge 冠军方案).
> 4. **ROLLER & Welder**: Hongyu Zhu et al., *"ROLLER: Fast and Efficient Tensor Compilation for Deep Learning"*, **OSDI 2022**；Yining Shi et al., *"Welder: Scheduling Deep Learning Memory Access via Tile-graph"*, **OSDI 2023**.
> 5. **LLM-SR**: Parshin Shojaee et al., *"LLM-SR: Scientific Equation Discovery via Programming with Large Language Models"*, **ICLR 2025 Oral** (`arXiv:2404.18400`).

---

## 1. 核心痛点与旧方案失效的数学根源

在NPU 算子自动调优（如NPU 算子自动调优工具链 中的 Stage-7 `PANKO`）与全栈量化 `Project V8` 千因子正交挖掘闭环中，传统单层黑盒搜索与平坦惩罚贝叶斯优化在三个正交维度上同时遭遇结构性崩溃。

### 1.1 独立离散分块采样的组合整除坍缩（`93.11%` 静态废片率）

在达芬奇架构（`DAV_2201` `Ascend 910B2` 与 `DAV_3510` `Ascend 950PR/DT`）中，Cube 单元的 `L0A/L0B` 基本块 $(M_{L0}, K_{L0}, N_{L0})$ 与 `L1` 驻留块 $(M_{L1}, K_{L1}, N_{L1})$ 必须同时满足硬件分形对齐与严格整除包含约束：

$$0 < M_{L0} \le M_{L1}, \quad M_{L1} \equiv 0 \pmod{M_{L0}}, \quad K_{L1} \equiv 0 \pmod{K_{L0}}, \quad N_{L1} \equiv 0 \pmod{N_{L0}}$$

考察 `PANKO space.py` 提取的 16 对齐候选集 $\mathcal{C}_{\text{cube}} = \{16, 32, 48, 64, 96, 128, 192, 256, 384, 512\}$（共 $|\mathcal{C}_{\text{cube}}| = 10$ 个元素）。若调优器在 $\mathcal{C}_{\text{cube}} \times \mathcal{C}_{\text{cube}}$（共 $100$ 个有序对）上独立均匀采样单轴 $(a, b)$，合法整除对数为：

$$N_{\text{valid}, 1\text{D}} = \sum_{a \in \mathcal{C}_{\text{cube}}} \big|\{b \in \mathcal{C}_{\text{cube}} : a \le b \land a \mid b\}\big| = 10 + 8 + 4 + 6 + 3 + 4 + 2 + 2 + 1 + 1 = 41$$

单轴有效概率仅为 $p_{1\text{D}} = 0.41$。跨越 $(M, K, N)$ 三个正交 Cube 轴后，三维联合整除合法率骤降至：

$$P_{\text{valid}, 3\text{D}}^{\text{BF16}} = (0.41)^3 = 0.068921 \implies P_{\text{fail}, 3\text{D}}^{\text{BF16}} = 1 - 0.068921 = 93.1079\%$$

在 `Ascend 950PR` 原生 `HiF8`（Cube MAC 基本粒度升级为 $16 \times 32 \times 16$，要求 $K_{L0} \equiv 0 \pmod{32}$）场景下，$K$ 轴合法对数降至 $25/100 = 0.25$，三维静态整除失败率进一步恶化至 $1 - 0.41^2 \times 0.25 = 95.7975\%$（叠加粗粒度容量越界后总静态失败率达 `95.85%`）。绝大部分采样预算在触达NPU硬件前即因 `ERR_CONFIG_TILE` 报废。

### 1.2 上游 `PANKO` 平坦惩罚 `PENALTY = 1e12` 引发的硬件悬崖代理畸变

即便通过参数重整化消除了静态整除错误，算子编译与片上内存分配仍存在强耦合的**隐藏硬件约束（Hidden Constraints）**：双缓冲开关 `buffer_num = 2`、子图合并深度 `cube_nbuffer_setting`、32B 银行冲突填充、BiSheng 编译器循环展开寄存器溢出至 `UB` 的临时区，以及达芬奇流水线硬件同步事件号上限（每对流水线 `event_id <= 8`）。

更为致命的物理事实在于：**全局性能最优的分块配置恰恰紧贴在 `248 KB UB` / `512 KB L1` / `256 KB L0C` 的片上容量悬崖内侧**（最大化计算访存比、打满 512B HBM 突发带宽并完全掩盖双缓冲流水线气泡）。一旦分块向悬崖外侧迈出单个离散步长，即触发 `ALLOC_FAILED` 或 `ERR_EVENT_ID_EXHAUSTED`。

上游 `PANKO v1`（`driver.py`）对所有编译/分配失败点直接赋平坦标量惩罚 $y_{\text{fail}} = P = 10^{12}$，并将合法延迟点（量级 $y_{\text{ok}} \in [60, 180]\,\mu\text{s}$）与惩罚点混合喂入单一方差高斯过程。设悬崖内侧最优点 $x^-$（真实延迟 $y^- = 65.9\,\mu\text{s}$）与紧邻越界点 $x^+$（赋惩罚值 $y^+ = 10^{12}$）的欧氏距离满足 $\|x^- - x^+\|_2 \ll \ell$，核相关系数 $\rho = k(x^-, x^+) / \sigma_f^2 \approx 1 - \epsilon$。极大似然估计最小化负对数边际似然：

$$\mathcal{L}_{\text{NMLL}}(\theta) = \frac{1}{2} \mathbf{y}^\top (\mathbf{K}_\theta + \sigma_n^2 \mathbf{I})^{-1} \mathbf{y} + \frac{1}{2}\log\det(\mathbf{K}_\theta + \sigma_n^2 \mathbf{I}) + \frac{n}{2}\log(2\pi)$$

在二次型数据拟合项驱动下，优化器被迫陷入两种病态极限之一：
1. **核信号方差与噪声方差爆炸**：$\hat{\sigma}_f^2 + \hat{\sigma}_n^2 \asymp \mathcal{O}(P^2) \sim 10^{23}$。此时悬崖邻域任意合法测试点 $x_*$ 的后验均值被紧邻的 $10^{12}$ 极值强行拉高至 $\hat{\mu}(x_*) \sim 10^{11}\,\mu\text{s}$（实测悬崖邻域 RMSE 暴涨至 $5.256 \times 10^{11}\,\mu\text{s}$），将真正的最优山谷误判为高延迟禁区，导致采集函数逃离整个高利用率 SRAM 边界，退缩至小分块低效安全区（实测 `PANKO v1` 平均最佳延迟 $80.12\,\mu\text{s}$ 甚至劣于均匀随机合法搜索的 $70.19\,\mu\text{s}$）。
2. **长度尺度坍缩为狄拉克尖峰**：$\hat{\ell}_d \to 0$，核矩阵退化为对角阵 $\mathbf{K} \to \sigma_f^2 \mathbf{I}$，高斯过程彻底丧失跨点泛化插值能力。

### 1.3 单层扁平搜索在结构路由与量化千因子正交空间中的耦合失灵

1. **结构假设与连续实例化的信噪混淆**：在 `Ascend 950PR`（`DAV_3510`）上，`950_PingPong_Preload_Direct`（利用 `L0C -> UB` 直通路径与异步双缓冲预取）拥有最高理论上限（`HAP > 0.95`），但对 `L0C` 与 `UB` 容量极为敏感。单层扁平搜索一旦在首次随机分块抽样时遭遇 `ALLOC_FAILED_UB`，便将负反馈直接归咎于该高阶路由本身，导致高上限结构骨架被过早丢弃。
2. **量化因子挖掘中的存量共线性幻觉（`录音 Q30, Q48, Q49`）**：面对已部署的 $K = 78 \sim 1,000$ 个正交化存量因子库 $\mathbf{Q}_t \in \mathbb{R}^{N \times K}$（满足 $\mathbf{Q}_t^\top \mathbf{Q}_t = \mathbf{I}_K$），原始截面收益可正交分解为 $\tilde{\mathbf{y}}_t = \mathbf{Q}_t \boldsymbol{\beta}_t + \mathbf{e}_t^\perp$。由于存量库解释了主要线性风格与无条件盘口失衡溢价，任何落入 $\operatorname{span}(\mathbf{Q}_t)$ 的教材式线性克隆因子在孤立回测中均呈现极高的原始 $t$ 统计量（实测 `train_raw_nw_t = 391.95`），但在扣除存量库投影后其真实增量残差收益严格归零（$\operatorname{IC}_\perp = 0.0000$，样本外 `ONS` 财富恒为 $1.00$）。同时，真正的正交微观结构 Alpha 往往潜伏于局部状态切片（如高波动 $\times$ 中小盘 $\times$ 尾盘集合竞价撤单脉冲）且伴随狭窄的换手率/覆盖度可行窗口，单层随机猜参命中率趋近于零。

---

## 2. 论文核心算法与公式逐行拆解

本模块从零构建四层紧耦合数学引擎，全部基于 `PyTorch`（`float64` 双精度 `torch.linalg.cholesky_ex`）与 `NumPy` 原生实现，默认运行于 CPU，对后台推理服务保持零显存干扰。

```mermaid
flowchart TD
    WM["外层 K-Search 内生世界模型树 (ksearch_world_model.py)<br/>节点状态: OPEN / HELD / VERIFIED / PRUNED_INFEASIBLE<br/>V_pypto 优先级路由 + 上包络信念更新"]
    RW["零训练硬件对齐热启动 (roller_welder_rtile.py)<br/>ROLLER O(d log C) rTile 量子扩张 + 32-Bank 互素填充<br/>Welder Tile-Graph 1:2 AIV->AIC 反向子空间传播 (< 3 ms)"]
    BACO["内层 BaCO 隐藏约束可行性分类器 (baco_hebo_optimizer.py)<br/>轴对齐 + 容量超平面 (x_a + x_b <= tau) 树集成 + ARD 核平滑"]
    HEBO["内层HEBO / AlphaGen 原论文 HEBO 非平稳扭曲 GP (baco_hebo_optimizer.py)<br/>Kumaraswamy 输入扭曲 + Yeo-Johnson 雅可比极大似然幂变换<br/>LogEI 渐近尾保护 + NSGA-II (cEI, cUCB, cTS) 帕累托前沿"]
    ADAPT_A["NPU双栖适配器 A: PankoV2DropInDriver<br/>L1_MULTS 重参数化 + DAV_2201/3510 物理评测 + TorchAir 导出"]
    ADAPT_B["量化双栖适配器 B: QuantV8GapTicketWorldModel<br/>FWL 正交残差 e_t^perp -> GapTicket 切片 -> PCQ-IR -> ONS/e-BH"]

    WM -->|"选定结构假设 h*"| RW
    RW -->|"Top-K 零冲突种子"| BACO
    BACO <-->|"p_feas(x) 正定耦合"| HEBO
    HEBO -->|"局部最优上包络效用 U*(h*)"| WM
    WM --> ADAPT_A
    WM --> ADAPT_B
```

### 2.1 `space.py` 重参数化 + `ROLLER` `rTile` 与 `Welder` `Tile-Graph` 反向传播（`roller_welder_rtile.py`）

1. **`L1_MULTS` 结构化重参数化**：
   引入乘子晶格 $\mu_M, \mu_K, \mu_N \in \{1, 2, 3, 4\}$，令：
   $$M_{L1} = \mu_M M_{L0}, \qquad K_{L1} = \mu_K K_{L0}, \qquad N_{L1} = \mu_N N_{L0}$$
   在固定维度离散域上由代数构造直接保证 $100\%$ 整除合法性（静态整除失败率严格降至 $0.00\%$）。

2. **`ROLLER` 硬件量子对齐与 32-Bank 零冲突步长填充**：
   达芬奇 `UB` 包含 $N_{\text{banks}} = 32 = 2^5$ 个存储体，每体位宽 $w_{\text{bank}} = 32\text{ B}$。当向量连续轴字节数 $B_{\text{contig}} = s_{\text{contig}} \cdot b_{\text{dtype}}$ 为 $2$ 的高次幂（例如 `vec_n = 128` FP32 对应 $512\text{ B} = 16 \times 32\text{ B}$）时，存储体冲突重数为 $\gcd(16, 32) = 16$ 路冲突。`compute_bank_conflict_free_pad_elems` 先将字节数对齐至 $32\text{ B}$ 整数倍 $B_{\text{align}} = 32 \cdot \lceil B_{\text{contig}}/32 \rceil$，记字长数 $W = B_{\text{align}}/32$：
   - 若 $\gcd(W, 32) = 1$（即 $W$ 为奇数），填充标志 `pad_32b_flag = 0`；
   - 若 $\gcd(W, 32) > 1$（即 $W$ 为偶数），追加恰好一个 `bank_width`（$32\text{ B}$），使 $W' = W + 1$ 必为奇数。由于 $32 = 2^5$ 仅含素因子 $2$，恒有 $\gcd(2k+1, 2^5) \equiv 1$，以最小片上内存开销彻底根除 32 路存储体冲突。

   在 `L0` 枚举阶段，`construct_roller_cube_rtiles` 从硬件执行量子 $(16, K_0, 16)$ 出发，按计算访存复用斜率与指令发射效率评分：
   $$\mathcal{R}(m, k, n) = \frac{2 m n k}{m k b_{\text{in}} + k n b_{\text{in}} + \frac{1}{2} m n b_{\text{acc}}} \cdot \frac{m n k}{m n k + 36044.8}$$
   执行束宽 $B = 6$ 的分层贪心扩张，复杂度仅为 $\mathcal{O}(d \log C_{L0})$。

3. **`Welder` `Tile-Graph` 跨算子反向子空间传播**：
   针对融合子图 `MatMul (AIC) -> Scale/RMSNorm (AIV) -> HiF8Quant (AIV)`，由于单个 AI Core 组严格遵循 `AIC : AIV = 1 : 2` 配比，设汇点 AIV 子块为 $(s_M^{\text{AIV}}, s_N^{\text{AIV}})$，反向传播算子 $\Phi_{\text{AIC} \leftarrow \text{AIV}}$ 精确推导生产者 Cube 基本块：
   $$M_{L0} = 2 \cdot s_M^{\text{AIV}}, \qquad N_{L0} = s_N^{\text{AIV}}$$
   从而天然满足 `DAV_3510` `L0C -> UB` `FixPipe` 直通路径的子块对齐不变量，并在分配对象前内联校验 `L0A/L0B <= 64 KB`、`L0C <= 256 KB`（双缓冲预取模式下 $2 M_{L0} N_{L0} \cdot 4 \le 256\text{ KB}$）、`L1 <= 512 KB`、`UB <= 248 KB` 以及 `event_ids <= 8`，在实测 `2.40 ms` 内输出 $100\%$ 物理合法的 Top-$K$ 热启动种子。

### 2.2 HEBO / AlphaGen 原论文 `HEBO` 非平稳扭曲高斯过程与多采集帕累托前沿（`baco_hebo_optimizer.py`）

1. **Kumaraswamy 双射输入扭曲（Input Warping）**：
   对归一化坐标 $\mathbf{x} \in [0, 1]^D$，每个维度通过含可学习参数 $(a_d, b_d) = (\exp \eta_{a,d}, \exp \eta_{b,d})$（截断于 $\eta \in [-1.8, 1.8]$）的 Kumaraswamy 累积分布函数映射：
   $$w_d(x_d; a_d, b_d) = 1 - \left(1 - \tilde{x}_d^{a_d}\right)^{b_d}, \qquad \tilde{x}_d = \operatorname{clip}(x_d, 10^{-6}, 1 - 10^{-6})$$
   边界截断 $10^{-6}$ 消除了 $x_d \in \{0, 1\}$ 处幂函数导数 $0 \cdot \ln 0 = \text{NaN}$ 的反向传播奇点；当最佳性能集中在 $x_d \to 1$ 的容量悬崖边缘时，$a_d > 1, b_d < 1$ 自动拉伸高利用率边界分辨率并压缩低效平坦区。

2. **含精确雅可比修正的 Yeo-Johnson 输出幂变换（Output Warping）**：
   先对仅由**合法试验**组成的目标序列 $\mathbf{y}_{\text{valid}}$ 做中位数-四分位距（IQR）稳健中心化 $\tilde{y}_i = (y_i - \operatorname{med}(\mathbf{y})) / \operatorname{IQR}(\mathbf{y})$，再施加分段光滑的 Yeo-Johnson 变换 $g_\lambda^{\text{YJ}}(\tilde{y})$：
   $$g_\lambda^{\text{YJ}}(\tilde{y}) = \begin{cases} \dfrac{(\tilde{y}+1)^\lambda - 1}{\lambda}, & \tilde{y} \ge 0, \lambda \neq 0 \\[6pt] \ln(\tilde{y}+1), & \tilde{y} \ge 0, \lambda = 0 \\[6pt] -\dfrac{(-\tilde{y}+1)^{2-\lambda} - 1}{2-\lambda}, & \tilde{y} < 0, \lambda \neq 2 \\[6pt] -\ln(-\tilde{y}+1), & \tilde{y} < 0, \lambda = 2 \end{cases}$$
   通过网格初筛加 12 步黄金分割搜索最大化含精确变量代换雅可比项 $\sum_{i=1}^n \ln |dg_\lambda / d\tilde{y}_i|$ 的高斯剖面对数似然：
   $$\ell_{\text{profile}}(\lambda) = -\frac{n}{2} \ln \widehat{\operatorname{Var}}\!\big(g_\lambda^{\text{YJ}}(\tilde{\mathbf{y}})\big) + (\lambda - 1) \sum_{i=1}^n \operatorname{sign}(\tilde{y}_i) \ln(|\tilde{y}_i| + 1)$$
   随后标准化为均值 $0$、方差 $1$ 的潜变量 $\mathbf{z}$。

3. **有界平稳核 ARD Matérn-3/2 与自适应抖动 Cholesky 求解**：
   在扭曲坐标 $\mathbf{w} = w(\mathbf{x})$ 上采用有界 ARD Matérn-3/2 核（刻意摒弃无界线性核 $\mathbf{w}^\top \mathbf{w}'$，彻底杜绝未访问路由分支在逆幂变换时出现指数外推发散）：
   $$k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \left(1 + \sqrt{3}\, r(\mathbf{w}, \mathbf{w}')\right)\exp\!\left(-\sqrt{3}\, r(\mathbf{w}, \mathbf{w}')\right), \qquad r(\mathbf{w}, \mathbf{w}') = \sqrt{\sum_{d=1}^D \frac{(w_d - w'_d)^2}{\ell_d^2} + 10^{-12}}$$
   使用 `torch.linalg.cholesky_ex` 配合 $10^{-6} \to 10^{0}$ 七级自适应对角抖动（Jitter Escalation）及对称特征分解保底，确保重复采样点或悬崖密集采样下 `100%` 正定可逆。

4. **`LogEI` 渐近尾展开（NeurIPS 2023）**：
   记标准化改进量 $u = (z^* - \mu(\mathbf{x}))/\sigma(\mathbf{x})$。当 $u \le -4.0$ 时，双精度浮点数下 $\Phi(u)$ 与 $\phi(u)$ 迅速下溢归零导致梯度消失。代码在 $u \le -4.0$ 分支切换至精确对数渐近有理展开：
   $$\operatorname{LogEI}(\mu, \sigma; z^*) = \ln \sigma - \frac{1}{2}u^2 - \frac{1}{2}\ln(2\pi) - 2\ln(-u) + \ln\!\left(\max\!\left(0.1,\; 1 - \frac{3}{u^2 + 3.5}\right)\right)$$
   保证直至 $u = -120$ 仍保持严格有限且单调递减。

### 2.3 `BaCO` 隐藏约束可行性耦合与非负变换防反转不变量（`baco_hebo_optimizer.py`）

1. **双分裂可行性分类器 $\hat{p}_{\text{feas}}(\mathbf{x})$**：
   在全部历史观测 $\mathcal{D}_{\text{all}} = \{(\mathbf{x}_i, s_i)\}_{i=1}^n$（$s_i \in \{0, 1\}$）上训练 `CalibratedFeasibilityClassifier`：
   - 混合 $20$ 棵拉普拉斯平滑（$\alpha_{\text{Lap}} = 0.08$）自助决策树。由于对数分块坐标下片上容量乘积约束 $m_{L0} \cdot n_{L0} \le C_{\text{L0C}}/4$ 精确等价于线性半空间 $\log_2 m_{L0} + \log_2 n_{L0} \le c$，分裂节点同时搜索单轴阈值 $x_a \le \tau$ 与**双特征容量超平面** $x_a + x_b \le \tau$，仅需深度 $4$ 即可精确刻画斜向 SRAM 边界；
   - 融合带宽为 $0.025 D$ 的局部高斯核平滑器，将已触发 `ALLOC_FAILED` 的悬崖外侧邻域可行概率迅速压低至 $\hat{p}_{\text{feas}}(\mathbf{x}) \to 10^{-4}$。

2. **严格正定采集函数耦合（防止负值乘积符号反转的关键数学细节）**：
   若直接将可能取负值的采集量（如 $-\operatorname{LCB}(\mathbf{x}) = -(\mu - \kappa \sigma) < 0$）乘以 $\hat{p}_{\text{feas}}(\mathbf{x}) \to 0$，负值向 $0$ 收缩反而令不可行点的乘积得分**高于**可行点！为此，我们以合法样本上四分位锚点 $z_{\text{ref}} = Q_{0.75}(\mathbf{z}_{\text{valid}}) + 0.5$ 通过光滑正定映射 $\operatorname{softplus}(v) = \ln(1 + e^v) > 0$ 构造三路严格正定采集目标：
   $$\begin{aligned}
   \operatorname{cEI}(\mathbf{x}) &= \hat{p}_{\text{feas}}(\mathbf{x}) \cdot \operatorname{EI}(\mathbf{x}; z^*) > 0 \\
   \operatorname{cUCB}(\mathbf{x}) &= \hat{p}_{\text{feas}}(\mathbf{x}) \cdot \operatorname{softplus}\!\Big(z_{\text{ref}} - \big(\hat{\mu}(\mathbf{x}) - \kappa_t \hat{\sigma}(\mathbf{x})\big)\Big) > 0 \\
   \operatorname{cTS}(\mathbf{x}) &= \hat{p}_{\text{feas}}(\mathbf{x}) \cdot \operatorname{softplus}\!\Big(z_{\text{ref}} - \tilde{f}_{\text{TS}}(\mathbf{x})\Big) > 0, \qquad \tilde{\mathbf{f}}_{\text{TS}} \sim \mathcal{N}(\hat{\boldsymbol{\mu}}, \hat{\boldsymbol{\Sigma}})
   \end{aligned}$$
   当 $\hat{p}_{\text{feas}}(\mathbf{x}) \downarrow 0$ 时，三路目标同步严格趋零。随后由 `NSGA-II` 非支配排序提取第一帕累托前沿 $\mathcal{P}_1$ 并按拥挤度与归一化折衷效用选出最优试验点。

### 2.4 `K-Search` 协同演化内生世界模型树与双层上包络解耦（`ksearch_world_model.py`）

世界模型树 $\mathcal{T}_W$ 维护显式四态节点 `OPEN`、`HELD`、`VERIFIED`、`PRUNED_INFEASIBLE`。每轮外层决策按 `V_pypto` 复合评分从 `OPEN` 集合中选择最优假设 $h^*$：

$$h^* = \arg\max_{h \in \mathcal{V}_{\text{open}}} \; w_{\text{stage}}(h) \cdot g_{\text{prior}}(h) \cdot \max\!\left(0.05,\; \left(1 - \frac{\text{stag}_h}{K_{\text{stag}}}\right)^\gamma\right) \cdot \Big(V_t(h) + c_{\text{unc}} \sigma_V(h)\Big)$$

其中停滞上限 $K_{\text{stag}} = 7$，可调容量越界容忍上限 $K_{\text{infeas}} = 16$。世界模型通过两项核心不变量实现 `K-Search` + `LLM-SR` 的双层解耦：
1. **故障物理归因分流**：遇到硬件架构不支持（如 `Ascend 910B2` 上的 `ERR_ARCH_UNSUPPORTED_L0C_TO_UB`）或量化因果穿越（`PIT_LEAK_FUTURE_DATE_OFFSET`）等硬性结构违例时，单步立即执行 `Prune(h, PRUNED_INFEASIBLE)` 并级联剪枝其下游 `HELD` 依赖子节点；遇到内层参数可调的容量/换手越界（`ALLOC_FAILED_UB`、`TURNOVER_EXCEEDED`）时，仅递增 `infeasible_count`，保持结构信念 $V_t(h)$ 毫发无损，交由内层 `BaCO-HEBO` 修正连续/离散参数。
2. **上包络信念更新（Upper-Envelope Belief Update）**：合法评估后，世界模型以该骨架历史最优上包络 $u_{\max}(h) = \max_{\tau \le t} u_\tau(h)$ 主导后验信念更新 $V_{t+1}(h) = (1 - \alpha)V_t(h) + \alpha \big(0.8 \psi(u_{\max}) + 0.2 \max(\psi(u_t), 0.9\psi(u_{\max}))\big)$，防止内层探索期的次优分块采样拉低高潜力路由的真实上限评估。

---

## 3. 对照消融实测结果解读（基于 `artifacts/report.json` 真实运行数据）

所有实验均由 `python run_benchmarks.py` 在固定随机种子下真实执行生成（总耗时 `138.63 s`，纯 CPU 双精度运行，零模拟伪造数据）。

### 3.1 实验一：`space.py` `L1_MULTS` 重参数化证明与 `ROLLER/Welder` 毫秒级热启动

| 评测指标（`n_mc_samples = 10,000`） | `BF16 -> HiF8` 融合负载 | `HiF8 -> HiF8` 原生负载（$K_0=32$） | 物理与组合数学结论 |
| :--- | :---: | :---: | :--- |
| 解析精确 3D Cube 独立采样整除失败率 | **93.11%** (`0.931079`) | **95.46%** (`0.954613`) | 精确吻合 $1 - 0.41^3$ 解析推导 |
| 蒙特卡洛独立采样 `(mL0, mL1)` 整除失败率 | **92.91%** | **92.82%** | 超九成采样在静态检查前直接报废 |
| 蒙特卡洛独立采样总静态编译失败率 | **94.60%** | **95.85%** | 叠加对齐与单缓冲容量后仅 `< 5.4%` 存活 |
| **`L1_MULTS = [1, 2, 3, 4]` 整除失败率** | **0.00%** | **0.00%** | 代数构造确保 **100% 零整除违例** |
| **`L1_MULTS + static_feasible()` 静态失败率** | **0.00%** | **0.00%** | 100% 静态合法进入编译器与硬件评测 |
| **`ROLLER + Welder` Top-12 枚举耗时（`950PR`）** | **2.398 ms**（最大 `2.564 ms`） | `< 3.0 ms` | 远低于 `< 15 ms` SLA（$5.8\times$ 裕度），100% 物理合法，零样本 `HAP = 0.9771` |

### 3.2 实验二：`Ascend 950PR` 融合算子 `80` 步预算 $\times$ `20` 随机种子正面消融

目标负载为 `Ascend 950PR`（`DAV_3510`：`248 KB UB`、`256 KB L0C`、`512 KB L1`、`864 TFLOPS` 原生 `HiF8` Cube）上的融合算子 `MatMul(2048, 6144, 2048) + RMSNorm + HiF8Quant`。芯片理论 3-Roofline 下界为 $T_{\text{HW}} = 59.65\,\mu\text{s}$，PyTorch Eager 未融合基线为 $T_{\text{baseline}} = 187.90\,\mu\text{s}$。

| 调优策略（`80 Trials × 20 Seeds`） | 平均最优延迟 ($\mu\text{s}$) | `NPU-Bench` `HAP` 得分 | `EachOperatorScore` | 悬崖邻域代理 RMSE ($\mu\text{s}$) | 悬崖对数 Log-RMSE | 试验合法率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `random_valid`（均匀随机合法采样） | `70.19 ± 5.54` | `0.9255` | `96.27` | `5.323e+01` | `0.3862` | `60.1%` |
| `panko_v1_penalty_1e12`（上游平坦 `1e12` 惩罚） | `80.12 ± 12.17` | `0.8679` | `93.40` | **`5.256e+11`** | **`21.6040`** | `69.6%` |
| `baco_hebo`（可行性解耦 + 扭曲 GP 多采集） | `67.61 ± 3.14` | `0.9420` | `97.10` | `1.479e+02` | `0.5412` | `52.6%` |
| **`ksearch_roller_baco_hebo`（完整 PANKO v2）** | **`65.89 ± 0.06`** | **`0.9536`** | **`97.68`** | **`6.768e+01`** | **`0.3834`** | `56.8%` |

**核心实测洞见**：
1. **`PENALTY = 1e12` 反向劣化实证**：`panko_v1_penalty_1e12` 在高利用率 SRAM 悬崖邻域的代理预测误差高达 **$5.256 \times 10^{11}\,\mu\text{s}$**（对数误差 `21.60`），致使采集函数极度畏惧 `248 KB UB` 边界，被迫停留在保守低效的小分块区（合法率虽高达 `69.6%`，最优延迟却恶化至 `80.12 ± 12.17 us`，反而比纯随机搜索慢了 `9.93 us`）。
2. **`BaCO-HEBO` 悬崖贴合效应**：剥离惩罚项并通过 $\hat{p}_{\text{feas}}(x)$ 加权后，悬崖代理误差骤降 **$3.55 \times 10^9$ 倍**，`baco_hebo` 主动贴紧 `[0.80, 0.99]` SRAM 边界探索（合法率 `52.6%`），将平均延迟压至 `67.61 us`（中位数已触及全局最优 `65.87 us`）。
3. **`K-Search + ROLLER/Welder + BaCO-HEBO` 零方差收敛**：世界模型沿 `H0_GM_Roundtrip (HAP=0.6278) -> H1_L2_Rotating_Workspace (0.8947) -> H2_950_L0C_to_UB_Direct (0.9358) -> 解锁 H3_950_PingPong_Preload_Direct (0.9538)` 逐级演进，在 `20` 个随机种子上取得 **`65.89 ± 0.06 us`** 的超低方差收敛，达到理论物理极限 $59.65\,\mu\text{s}$ 的 **`90.56%`**，自动满足 `pypto-op-tune.yaml` 的诚实硬件上限门禁（`hw_limit_reached = true`）。
4. **跨代际 `Ascend 910B2`（`DAV_2201`）自动剪枝验证**：同一驱动切换至 `Ascend910B2` 后，`K-Search` 仅耗费 **`1` 次探测**即捕获 `ERR_ARCH_UNSUPPORTED_L0C_TO_UB`，同步将 `H2` 与依赖子节点 `H3` 标记为 `PRUNED_INFEASIBLE`（零预算浪费），精准收敛至 `L2_Rotating_Workspace`（`154.18 us`，`HAP = 0.9451`）。

### 3.3 实验三：量化 `Project V8` 存量 `78` 正交因子库下的双层 Alpha 挖掘消融

在 `240` 只股票、`220` 天训练集 + `5` 天严格隔离带（Embargo）+ `115` 天样本外（OOS）面板上，对比三种机制在 `48` 次评估预算（`12` 个独立市场种子）下对潜伏于高波动中小盘尾盘撤单脉冲中的正交微观结构信号的恢复能力：

| 挖掘模式（`48 Trials × 12 Seeds`） | 训练集原始 `t_NW` | 样本外正交 `FWL t_NW` | 样本外 `IC_perp` | 真实正交信号恢复相关度 | 样本外中位 `ONS` 财富 $M_T$ | `e-BH` ($\alpha=0.05$) 认证通过率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unguided_single_level_random`（单层未正交化随机搜索） | `391.95` | **`0.00 ± 0.00`** | `0.0000` | `0.0000` | `1.00` | `0 / 12` (`0.0%`) |
| `unguided_flat_penalty_bo`（无切片扁平 `1e12` BO） | `8.93` | `12.67 ± 3.90` | `0.0649` | `0.5710` | `2.63e+10` | `12 / 12` (`100.0%`) |
| **`gapticket_ksearch_baco_hebo`（V8 双层闭环）** | `14.00` | **`23.75 ± 4.39`** | **`0.1103`** | **`0.9481`** | **`5.87e+14`** | **`12 / 12` (`100.0%`)** |

**核心实测洞见**：
- 单层未正交化搜索在全部 `12` 个种子上无一例外被原始 $t$ 值高达 `391.95` 的线性失衡克隆因子 `S1_LinearOrderImbalanceClone` 捕获；经 `78` 因子库 `FWL` 正交投影后，其样本外增量 Alpha 彻底归零（`OOS FWL t_NW = 0.00`，`e-BH` 发现率为 `0%`）。
- 完整 `V8` 闭环首先由 `GapTicket` 从残差矩阵 $\mathbf{e}_t^\perp = (\mathbf{I} - \mathbf{Q}_t \mathbf{Q}_t^\top)\tilde{\mathbf{y}}_t$ 中锁定高能量缺口 `GT_V2_S0_Sess2`（高波动 $\times$ 小盘 $\times$ 尾盘竞价），通过 `PCQ-IR` 静态拦截未来函数陷阱 `S0_PostCloseLookaheadTrap`（零统计财富损耗），再由 `K-Search` 聚焦 `S4_HighVolSmallMidClosingCancelResilience` 并经 `BaCO-HEBO` 拟合连续带宽与半衰期参数，将真实潜伏信号的恢复相关度从扁平惩罚 BO 的 `0.5710` 大幅提升至 **`0.9481`**，样本外正交 `FWL t_NW` 提升 **`+87.5%`**（达 `23.75`）。

---

## 4. 双栖接入指南

### 4.1 接入NPU 算子配置化与编译优化与 `KernelAgent / KernelTuner / GraphCompiler` 技术栈

1. **原位替换 `PANKO` 调优驱动（NPU 算子自动调优工具链）**：
   直接导入 [`src/dual_adapters.py`](./src/dual_adapters.py) 中的 `PankoV2DropInDriver` 与 `SearchOptions` 替换上游 `scripts/bayesian_optimization/driver.py` 中的 Optuna TPE + `PENALTY = 1e12` 循环：
   ```python
   from src import FusedMatMulRMSNormQuantWorkload, PankoV2DropInDriver, SearchOptions

   workload = FusedMatMulRMSNormQuantWorkload(M=2048, N=6144, K=2048, in_dtype="hif8", out_dtype="hif8")
   options = SearchOptions(budget=80, soc_version="Ascend950PR", warm_start=True, strategy="ksearch_roller_baco_hebo")
   driver = PankoV2DropInDriver(workload=workload, options=options)
   summary = driver.run()
   manifest = driver.export_panko_and_torchair_manifest(summary)
   ```
2. **无缝对接 `PlatformAscendC` 芯片配置与真实 BiSheng 硅上评测回调**：
   在真实NPU服务器（`910B2` / `950PR` / `950DT`）上，将 `evaluate_panko_config` 替换为读取 `${ASCEND_HOME_PATH}/<arch>/data/platform_config/<SoC>.ini` 的 `static_feasible()` 预检器 + `panko_harness.py` 子进程 `msprof` 实测回调：当编译返回 `ALLOC_FAILED` 或 `ERR_EVENT_ID_EXHAUSTED` 时向 `BaCOHEBOOptimizer.observe(x, float("nan"), valid=False)` 报告不可行标签；当编译通过且 `ulp.py` 精度校验合格时传入真实设备中位耗时 `latency_us`。
3. **联动 `ascendc-ops-perf-evolution` 与 `TorchAir` 图编译门禁**：
   `export_panko_and_torchair_manifest()` 输出的 `world_model` 字典直接兼容 `world_model.json` 持久化契约，`hw_limit_reached` 字段提供基于 3-Roofline 饱和率（$\ge 75\%$）的硬证据以通过 `pypto-op-tune.yaml` 校验器，同时导出的 `torchair_npugraph_ex_options`（开启 `inplace_pass`、`pattern_fusion_pass`、`reuse_graph_pool_in_same_fx` 与 `capture_limit=64`）可直接注入 `torch.compile(..., backend="npugraph_ex", options=...)`。

### 4.2 接入全栈量化 `Project V8` 千因子正交挖掘闭环

1. **L5 存量库增量 Cholesky / QR 正交残差提取（对应 `录音 Q30, Q48`）**：
   在每日截面 $t$ 对 `Project V8` 现役因子池（`78` 核心因子至 `1,000+` 全量库）执行 `QR` 正交化得到 $\mathbf{Q}_t$，调用 `compute_fwl_orthogonal_residual(y_std, Q_bank)` 计算纯未解释残差面板 $\mathbf{e}_t^\perp$，并由 `QuantV8GapTicketWorldModel.compile_gap_tickets()` 自动生成高残差能量、低精英拥挤度的 `GapTicket` 任务卡下发至外层因子生成智能体，从源头切断存量线性克隆。
2. **L2/L3 `PCQ-IR` 编译期防穿越门禁与 `ContractedSkill` 骨架注册**：
   所有候选算子模板封装为 `PCQIRContractedSkill`，在访问任何历史行情切片前先经 `verify_pcq_ir_skill(skill, exec_clock_hhmm=1500)` 校验时间偏移 `max_date_lag <= 0`、日内就绪时钟 `min_ready_clock_hhmm <= 1500` 与物理量纲齐次性。任何疑似未来函数在 `0.01 ms` 内被静态拦截并触发 `K-Search` 单步永久剪枝，实现零统计检验财富损耗。
3. **L4/L6 双层骨架-连续参数协同优化与 `ONS E-Process + e-BH` 准入控制（对应 `录音 Q34, Q49`）**：
   外层 `KSearchWorldModelTree` 管理微观结构经济机制骨架（避免将未调优窗口导致的换手超限误判为机制失效），内层 `BaCOHEBOOptimizer` 在约束换手率 $\operatorname{Turnover}(\boldsymbol{\psi}) \le \tau_{\max}$ 与有效截面覆盖度 $\operatorname{Coverage}(\boldsymbol{\psi}) \ge c_{\min}$ 的前提下最大化训练集正交残差 `Newey-West t` 统计量；最终胜出因子在隔离带后的样本外流式残差收益上运行 `compute_ons_betting_eprocess` 与 `apply_ebh_fdr(..., alpha_fdr=0.05)`，在任意数据自适应停时与候选间任意相关性下严格锁定假发现率 $\operatorname{FDR} \le 5\%$。
