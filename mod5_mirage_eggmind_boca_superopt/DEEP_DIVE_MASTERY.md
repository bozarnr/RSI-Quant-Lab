# `Mirage` (`OSDI'25`) 双素数有限域代数验证 + `EggMind` (`arXiv:2604.17364`) 策略引导等式饱和 + `BOCA` (`ICSE'21`) 120 开关编译器调优：从零复现与双栖工程精解

> **模块路径**：`.\mod5_mirage_eggmind_boca_superopt\`  
> **复现论文矩阵**：
> 1. **`Mirage`**：Mengdi Wu, Xinhao Cheng, Shengyu Liu, Chunan Shi, Jianan Ji, Man Kit Ao, Praveen Velliengiri, Xupeng Miao, Oded Padon, Zhihao Jia, *"Mirage: A Multi-Level Superoptimizer for Tensor Programs"*, **OSDI 2025** (`arXiv:2405.05751`).
> 2. **`EggMind`**：Chenyun Yin, Youwei Xiao, Yuze Luo, Yuxuan Zou, Yun Liang, *"LLM-Guided Strategy Synthesis for Scalable Equality Saturation"*, **arXiv:2604.17364** (`2026`).
> 3. **`BOCA`**：Junjie Chen, Ningxin Xu, Peiqi Chen, Hongyu Zhang, *"Efficient Compiler Autotuning via Bayesian Optimization"*, **ICSE 2021** (`DOI: 10.1109/ICSE43902.2021.00110`).
> **实测验证状态**：原生 `GCC 16.1.0 C++17 (-O3 -mavx2)` 动态库 `mirage_fp.dll` 零警告编译通过；`44 / 44` 项 `unittest` 数学不变量与边界测试 `100%` 通过；全部实验指标源自 [`artifacts/report.json`](./artifacts/report.json) 真实运行输出。

---

## 1. 核心痛点与旧方案失效的数学根源

在NPU计算图超优化（`TorchAir` / `GE` / `KernelAgent`）与量化因子自动挖掘闭环（`Project V8` `L0–L7` RSI）中，**等价性判定、代数重写与高维开关配置**构成了决定系统上限的三大底层基石。传统启发式工程方案在这三个环节同时遭遇严格的数学失效：

### 1.1 浮点随机张量差分（FP16 / BF16 Diffing）的双重失效：非结合律假阴性与边界缺陷假阳性

IEEE 754 有限精度浮点加法与乘法违反代数结合律与分配律：

$$
(a \oplus_{\text{FP16}} b) \oplus_{\text{FP16}} c \neq a \oplus_{\text{FP16}} (b \oplus_{\text{FP16}} c), \qquad a \otimes_{\text{FP16}} (b \oplus_{\text{FP16}} c) \neq (a \otimes_{\text{FP16}} b) \oplus_{\text{FP16}} (a \otimes_{\text{FP16}} c)
$$

当NPU算子编译器执行合法的跨层分块规约重写（例如 `Split-K` Cube 分块累加、`MC²` 分片流水 `AllGather + MatMul`、`RMSNorm` 通道缩放权重吸收 `diag(gamma) @ W`、以及 `FlashAttention` 在线分母重缩放）时，Transformer 激活张量中的重尾离群通道（Outlier Channels）会放大累加顺序改变带来的舍入漂移。在本模块实测的 `25` 组完全合法的跨层重结合张量图上，`FP16` 与参考图的逐元素最大绝对偏差高达 **`0.75`**，导致严格阈值（$\tau = 10^{-3}$）产生 **`21 / 25`（`84%`）假阴性误杀**，`BF16`（$\tau = 10^{-2}$）产生 **`25 / 25`（`100%`）假阴性误杀**。

反之，若为了容忍重结合舍入误差而将 `FP16` 校验阈值放宽至 $\tau = 5 \times 10^{-2}$，针对尾部小幅值分片注入的 `Off-by-1` 切片越界缺陷或尾块漏乘在线重缩放因子缺陷（最小 `FP16` 偏差仅为 **`0.02344`**）便会直接穿透阈值，造成 **`9 / 25`（`36%`）致命假阳性漏检**。同理，在量化因子库去重中，语法树哈希（AST Hashing）无法识别 $-f(x)$、$c \cdot f(x)$、$\frac{x^2 - y^2}{x - y}$ 与 $\operatorname{CSZScore}(a x + b)$ 等代数伪装克隆，白白消耗昂贵的全市场回测算力与在线多重检验统计财富。

### 1.2 无引导全规则等式饱和（Naive Equality Saturation）的 `AC` 组合爆炸

E-Graph 通过并查集（Union-Find）与哈希驻留（Hashconsing）紧凑表示等价程序集合。然而，一旦将交换律（$a + b = b + a$）、结合律（$(a + b) + c = a + (b + c)$）与双向分配律（$(a + b)c \leftrightarrow ac + bc$）同简化规则、硬件融合规则混在同一阶段无差别迭代，含 $m$ 个加项的子图会在消除死分支（如 $\text{expr} \times 0 \to 0$）之前分裂出 $(2m - 3)!!$ 量级的等价结合树与 $O(3^m)$ 分配展开项。死分支孤儿等价类滞留于哈希表中持续触发模式匹配，瞬间耗尽节点内存上限（`AC-Explosion`），阻塞后续跨层算子融合。

### 1.3 `120` 维布尔编译开关空间（$|\mathcal{X}| = 2^{120} \approx 1.33 \times 10^{36}$）的高阶上位性（Epistasis）陷阱

NPU 加速器 `GE` 图编译器通过 `fusion_switch.cfg` 暴露超过 `120` 个 `GraphFusion` 与 `UBFusion` 布尔开关。其性能景观呈现两大数学特征：
1. **非可分高阶上位性冲突（Non-Separable Epistatic Valley）**：同时开启 `AddRmsNormFusionGraphPass` 与 `QuantBatchMatmulFusionPass` 可消除片外 HBM 往返并带来 **`-28%`** 延迟下降（$\times 0.72$），前提是关闭 `LegacyCastInsertPass`；一旦 `LegacyCastInsertPass=on`（`ALL:on` 默认开启），编译器在两算子间强行插入 `FP32 Cast` 屏障节点并触发静态图切分，造成 **`+45%`** 严重性能倒退（$\times 1.45$）。
2. **传统搜索器全面失灵**：
   - **单比特坐标爬山法（Coordinate Hill-Climbing）**：一方面 `60` 次评估预算不足以遍历 `120` 个维度的一半；另一方面从 `ALL:on` 出发时，若先随机翻转到 `AddRmsNormFusionGraphPass -> off`，关闭正向融合同样能解除 `+45%` 图切分惩罚，贪心单比特接受准则会错误地**永久关停核心融合算子**，跌入次优局部极小值（实测平均延迟停滞在 **`30.0177 ms`**）。
   - **无分解高维贝叶斯优化（Vanilla BO）**：在 $\{0, 1\}^{120}$ 中均匀随机采样候选池以最大化采集函数时，任意随机向量在 `25` 个活跃交互开关上同时命中最优配置的二项分布概率仅为 $2^{-25} \approx 2.98 \times 10^{-8}$，每次全局采样均会破坏历史最优解中已锁定的关键开关组合。

---

## 2. 论文核心算法与公式逐行拆解（含关键超参与数值稳定性细节）

```mermaid
flowchart LR
    subgraph S1["Stage 1: EggMind 策略引导等式饱和 (eggmind_eqsat.py)"]
        E1["Phase 1: CANON_FOLD<br/>恒等化简 + 孤儿等价类压缩"] --> E2["Phase 2: MOTIF + Bounded AC<br/>证明母题缓存 + eclass_cap=4 + 指数退避"]
        E2 --> E3["Phase 3: DOMAIN_FUSION<br/>NPU MC2 / AddRMSNormQuant & PCQ-IR 融合"]
        E3 --> E4["Tensat 多根共享 DAG 提取<br/>无环拓扑约束 + 跨根公共子图去重计费"]
    end

    subgraph S2["Stage 2: Mirage C++17 AVX2 双素数验证 (mirage_fp_verifier.cpp)"]
        M1["Mersenne p1=2^31-1 & Crandall p2=2^31-19<br/>零硬件除法模乘 + Fermat 逆元 a^(p-2)"] --> M2["Z_{p-1} -> F_p^* 同态指数 & 2-Sylow 特征标<br/>在线 FlashAttention 重缩放与仿射不变归一"]
        M2 --> M3["Schwartz-Zippel 双素数指纹<br/>碰撞上界 < 10^-16 / 零回测克隆拦截"]
    end

    subgraph S3["Stage 3: BOCA 120 开关自动调优 (boca_pass_autotuner.py)"]
        B1["二元随机森林代理 (B=32, BLAS 向量化分裂)<br/>全方差定律认知+偶然不确定性"] --> B2["Gini 增益重要性分解<br/>Top-K=8 (2^8=256 穷举) x K_rest 衰减邻域翻转"]
        B2 --> B3["随机破平局 EI 采集最大化<br/>生成NPU 平台 GE fusion_switch.cfg"]
    end

    S1 -->|"候选融合子图 / 压缩因子技能"| S2
    S2 -->|"代数等价证书"| S3
```

### 2.1 `Mirage` (`OSDI'25`) 原生 C++17 双素数有限域引擎（`src/mirage_fp_verifier.cpp` & `src/mirage_fp.py`）

#### （1）双素数选取与零除法指令（Division-Free）模乘优化
选用两个互素大素数构造直积环 $\mathbb{F}_{p_1} \times \mathbb{F}_{p_2}$：

$$
p_1 = 2^{31} - 1 = 2147483647 \quad (\text{本原根 } g_1 = 7), \qquad p_2 = 2^{31} - 19 = 2147483629 \quad (\text{本原根 } g_2 = 2)
$$

为彻底消除 x86-64 硬件整数除法指令 `divq`（单条延迟高达 `20–40` 周期），`mirage_fp_verifier.cpp` 利用梅森素数与伪梅森（Crandall）恒等式 $2^{31} \equiv 1 \pmod{p_1}$ 及 $2^{31} \equiv 19 \pmod{p_2}$，将 `uint64_t` 乘积 $\pi = a \cdot b < 2^{62}$ 纯靠移位与掩码约简：

$$
\begin{aligned}
\text{Mersenne } \mathbb{F}_{p_1}: &\quad r_1 = (\pi \mathbin{\&} \text{0x7FFFFFFF}) + (\pi \gg 31), \quad r_2 = (r_1 \mathbin{\&} \text{0x7FFFFFFF}) + (r_1 \gg 31) \\
\text{Crandall } \mathbb{F}_{p_2}: &\quad r_1 = (\pi \mathbin{\&} \text{0x7FFFFFFF}) + 19 \cdot (\pi \gg 31), \quad r_2 = (r_1 \mathbin{\&} \text{0x7FFFFFFF}) + 19 \cdot (r_1 \gg 31)
\end{aligned}
$$

由于 $r_1 < 20 \cdot 2^{31} \implies (r_1 \gg 31) \le 19$，有 $r_2 \le (2^{31}-1) + 19 \times 19 = 2147484008 < 2 p_2$，仅需一次无分支条件减法即可严格落入 $[0, p_2 - 1]$。在 `PANEL_TOT_SZ = 128`（$T_{\text{tot}} = 16, N = 8$）面板上，模加、模减与 $\mathbb{F}_{p_1}$ 模乘直接编译为 `_mm256_add_epi32`、`_mm256_mul_epu32` 与 `_mm256_blendv_epi8` 等 `AVX2` 256-bit SIMD 指令；矩阵乘法内积则在 `__uint128_t` 累加器中无溢出累加完毕后一次性取模。

#### （2）有理常数嵌入、费马逆元与 `FlashAttention` 同态指数映射
任意有理/十进制常数 $c = \frac{u}{v} \in \mathbb{Q}$（$v \not\equiv 0 \pmod p$）与除法运算 $a / b$ 通过费马小定理逆元精确映射为有限域元素：

$$
\iota_p\!\left(\frac{u}{v}\right) = (u \bmod p) \cdot (v \bmod p)^{p - 2} \bmod p
$$

从而保证 `0.5 * x + 0.5 * x == x` 与 `(1/3) * x + (2/3) * x == x` 在 $\mathbb{F}_p$ 中精确成立。针对 `FlashAttention` 在线分块重缩放恒等式 $\exp(S - m_1) \cdot \exp(m_1 - m_2) = \exp(S - m_2)$，若将指数输入直接对 $p$ 取模，由于乘法群 $\mathbb{F}_p^\times$ 的阶为 $p - 1$，跨模周期会导致同态失效。本实现严格为每个张量同步维护**双余数对** $(\text{val}_p \in \mathbb{Z}_p, \, \text{val}_{p-1} \in \mathbb{Z}_{p-1})$：所有多项式线性/矩阵运算同步在交换环 $\mathbb{Z}_{p-1}$ 中精确推进，`EXP_HOM` 算子则执行群同态提升：

$$
\operatorname{Exp}_{\text{Mirage}}(u) = g_p^{\, u.\text{val}_{p-1}} \bmod p \in \mathbb{F}_p^\times
$$

由 $g_p^{p-1} \equiv 1 \pmod p$，任意分块平移量 $m_1, m_2$ 满足 $g_p^{(S - m_1) \bmod (p-1)} \cdot g_p^{(m_1 - m_2) \bmod (p-1)} \equiv g_p^{(S - m_2) \bmod (p-1)} \pmod p$ **零误差恒等**。非指数超越算子（`rmsnorm_rsqrt`、`silu`）采用混入素数盐值的 `SplitMix64` 未解释规范哈希函数 $H_p(\text{op\_id}, x) \in [1, p-1]$。

#### （3）射影尺度/符号不变归一化、2-Sylow 奇挠特征标与 Schwartz-Zippel 碰撞界
为在 $O(1)$ 哈希查找中捕获任意非零常数缩放克隆 $g(\mathbf{X}) = c \cdot f(\mathbf{X})$（含 $c = -1$ 符号翻转），取面板首个非零坐标 $k^* = \min\{m : y_m \not\equiv 0 \pmod p\}$ 作为射影锚点：

$$
\tilde{y}_m = y_m \cdot y_{k^*}^{p - 2} \bmod p, \qquad m \in \{0, \dots, S - 1\}
$$

对于截面算子 $\operatorname{CSZScore}(c X + b)$ 与 $\operatorname{CSRank}(c X + b)$，为使所有时间行 $t$ 在乘上任意常数 $c \in \mathbb{Q}^\times$ 时共享同一个与 $t$ 无关的全局方向因子、同时满足 $c = -1$ 时严格反号（即 $\operatorname{CSZScore}(-X + b) = -\operatorname{CSZScore}(X)$ 与 $\operatorname{CSRank}(-X + b) = 1 - \operatorname{CSRank}(X)$），我们将 $p - 1 = 2^s \cdot m_{\text{odd}}$ 分解出奇数部分 $m_{\text{odd}}$（对 $p_1$ 有 $m_{\text{odd},1} = 1073741823$，对 $p_2$ 有 $m_{\text{odd},2} = 536870907$），构造 **2-Sylow 奇挠乘法特征标**：

$$
\psi_p(u) = u^{m_{\text{odd}}} \bmod p \implies \psi_p(c \cdot u) \equiv \psi_p(c)\psi_p(u) \pmod p \;\;\wedge\;\; \psi_p(-1) = (-1)^{m_{\text{odd}}} \equiv -1 \pmod p
$$

由 Schwartz-Zippel 引理，在 $\mathbb{F}_{p_1}$ 与 $\mathbb{F}_{p_2}$ 上使用独立随机种子赋值时，任意两个不等价的总次数 $\le d$ 有理/多项式计算图发生双素数同时碰撞的概率上界为：

$$
\Pr[\text{False Positive}] \le \frac{d}{p_1} \cdot \frac{d}{p_2} = \frac{d^2}{2147483647 \times 2147483629}
$$

当 $d = 16$ 时，碰撞上界仅为 **`5.55 × 10⁻¹⁷`**（严格小于 $10^{-16}$）。

---

### 2.2 `EggMind` (`arXiv:2604.17364`) 策略合成等式饱和与多根共享提取（`src/eggmind_eqsat.py`）

`EggMind` 将重写策略抽象为可检查、可合成的领域专用语言 **`EqSatL`**，通过三阶段协同调度彻底根除 `AC` 爆炸：

1. **校准集可解性引导目标函数（`EggMindStrategySynthesizer`）**：
   给定候选策略 $\pi \in \Pi_{\text{EqSatL}}$，在校准图集 $\mathcal{G}_{\text{cal}}$ 上最小化代价与峰值内存联合目标（$\lambda_{\text{mem}} = 0.25, N_{\text{budget}} = 2500$）：
   $$
   \mathcal{J}_{\text{EggMind}}(\pi) = \frac{1}{|\mathcal{G}_{\text{cal}}|} \sum_{g \in \mathcal{G}_{\text{cal}}} \left( \frac{\operatorname{Cost}_{\text{DAG}}(g; \pi)}{\operatorname{Cost}_{\text{DAG}}^{\text{init}}(g)} + \lambda_{\text{mem}} \cdot \frac{\operatorname{PeakENodes}(g; \pi)}{N_{\text{budget}}} \right)
   $$
2. **三阶段 `EqSatL` 最优策略拆解（`EggMind_Phased_Motif_Capped`）**：
   - **Phase 1（`P1_Canon_And_Fold` + 相位边界孤儿压缩 `compact_for_roots`）**：仅运行合流消减规则（`x + 0 -> x`、`x * 0 -> 0`、`Cast` 链折叠、`CSDemean` 幂等与平移消除）及常量格折叠分析；随后将已证明等于常量的等价类折叠为单节点 `[Const(v)]`，并按多根可达性垃圾回收所有断连的死子树孤儿等价类。
   - **Phase 2（`P2_Motif_Factor_BoundedAC`）**：加载证明导出的多步重写母题（`MOTIF_MACRO`，如 `(x + y) - y -> x`、`AllReduce(MatMul(x, w1)) + AllReduce(MatMul(x, w2)) -> MC2MatMulAllReduce(x, w1 + w2)`、`TSMean(x + y, w) - TSMean(y, w) -> TSMean(x, w)`）与因式提取规则，同时对扩张性 `AC_DISTRIBUTE` 规则施加三重护栏：等价类容量上限 **`eclass_size_cap = 4`**、单轮匹配配额 **`rule_match_quota = 18`**（超限触发 $2^{\min(k, 4)}$ 轮指数退避禁赛）以及阶段节点增量预算 **`phase_growth_cap = 160`**。
   - **Phase 3（`P3_Domain_Kernel_Fusion`）**：在干净紧凑的等价图上饱和执行硬件融合规则（NPU `FusedAddRMSNormQuant`、`MC2MatMulAllReduce`、`MC2AllGatherMatMul`、`FusedSwiGLUMatMul`；量化 `FusedCSVolZScore`、`FusedMomentumRank`、`FusedSmoothZScore`）。
3. **无环多根公共子表达式（CSE）精确提取（`extract_optimal_multi_root_dag`）**：
   先以 Bellman-Ford 自底向上松弛求取严格无自环/有向环的拓扑基准解，再在多根可达集合 $\mathcal{R}_{\text{reach}}(\mathbf{c})$ 上执行坐标精细化搜索，使跨根共享的昂贵算子（如被 `Q / K / V / SwiGLU` 四路共同消费的 `FusedAddRMSNormQuant`）在总代价 $\sum_{c \in \mathcal{R}_{\text{reach}}} w(\text{choice}[c])$ 中**仅计费一次**。

---

### 2.3 `BOCA` (`ICSE'21`) 二元随机森林 Gini 重要性分解调优器（`src/boca_pass_autotuner.py`）

针对 `120` 维布尔开关向量 $\mathbf{x} \in \{0, 1\}^{120}$：
1. **BLAS 向量化二元随机森林代理（`BinaryRandomForestSurrogate`）**：
   训练 $B = 32$ 棵 Bootstrap 回归树（`max_depth = 8`, `min_samples_split = 2`, `max_features = 120`）。由于所有特征均为布尔值 $x_j \in \{0, 1\}$，节点 $v$ 在全部候选特征上的方差缩减（Gini 分裂增益）可通过单次矩阵向量内积 $\mathbf{s}_1 = \mathbf{y}_v^\top \mathbf{X}_v$ 一次性精确算出：
   $$
   \Delta \mathcal{I}(v, j) = \frac{(\sum_{i \in v} y_i - s_{1,j})^2}{n_{0,j}} + \frac{s_{1,j}^2}{n_{1,j}} - \frac{(\sum_{i \in v} y_i)^2}{n_v}
   $$
   汇总全部内部节点分裂增益得到归一化开关重要性 $I_j$；预测均值与不确定性严格遵循全方差定律（Law of Total Variance）：
   $$
   \hat{\mu}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^B \mu_{\ell_b(\mathbf{x})}, \qquad \hat{\sigma}(\mathbf{x}) = \sqrt{\frac{1}{B} \sum_{b=1}^B \sigma^2_{\ell_b(\mathbf{x})} + \frac{1}{B} \sum_{b=1}^B \big(\mu_{\ell_b(\mathbf{x})} - \hat{\mu}(\mathbf{x})\big)^2 + 10^{-9}}
   $$
2. **Top-$K$ 穷举与衰减邻域耦合搜索 + 叶子平局破除细节**：
   按 $I_j$ 降序将 `120` 个开关划分为高影响集 $\mathcal{K}_{\text{top}}$（$|\mathcal{K}_{\text{top}}| = K = 8$）与次要集 $\mathcal{K}_{\text{rest}}$（`112` 个开关）。每轮围绕历史最优精英在 $\mathcal{K}_{\text{rest}}$ 上按指数衰减半径 $r(t) = \max\!\big(1, \lfloor 6 \times 0.5^{t / 12} \rfloor\big)$ 生成局部邻域基底，并与 $\mathcal{K}_{\text{top}}$ 的全部 **$2^8 = 256$ 种组合**做笛卡尔拼接。
   - **关键数值细节**：树模型在离散布尔空间常对尚未分裂的开关组合给出完全相等的 $(\hat{\mu}, \hat{\sigma})$ 与 `EI` 值。若直接调用确定性 `argmax(EI)`，索引 `0`（对应 `00000000`）会系统性地将未分裂的正向融合开关全部压制为 `off`。我们在 `EI` 上注入 $\text{Unif}(0, 10^{-8})$ 随机微扰破除平局，并使用 `np.packbits` 将 `120` 比特压缩为 `15` 字节进行高速去重。

---

## 3. 对照消融实测结果解读（引用 `artifacts/report.json` 真实运行指标）

### 3.1 实验一：原生 C++17 `Mirage` 双素数验证吞吐率与零误差完备性

#### （A）`5,000` 个伪装卖方/LLM 候选因子零回测筛查实测
基于 `1,000` 个已入库 `Project V8` 正交因子（索引耗时 **`20.255 ms`**），对包含 `4,000` 个五类代数伪装克隆（反号、有理数缩放、分配律展开、平方差有理伪装、多跳伸缩抵消）、`950` 个全新高阶非线性因子与 `50` 个 `TSDelay(x, -1)` 未来函数违规公式的 `5,000` 规模批次进行筛查：

| 评测指标 | 实测数值（`artifacts/report.json`） | 工程与统计意义解读 |
| :--- | :---: | :--- |
| **5,000 图 C++17 总耗时** | **`172.5522 ms`** | 含双素数 `128` 格面板求值与射影归一化 |
| **C++17 图验证吞吐率** | **`28,976.7 graphs/sec`** | 等效每秒完成 **`3.71 × 10⁶`** 次有限域节点面板运算 |
| **C++17 AVX2 对比纯 Python 加速比** | **`95.27x`** | `250` 图子集耗时 `9.170 ms` 对比纯 Python `873.57 ms` |
| **伪装克隆捕获率（Recall）** | **`4,000 / 4,000 (100.0%)`** | 五类代数/截面仿射伪装克隆无一漏网 |
| **全新因子误杀数（False Positives）** | **`0 / 950 (0.0%)`** | 实证双素数 Schwartz-Zippel 上界 `$5.55 \times 10^{-17}$` |
| **`PCQ-IR` 未来函数拦截数** | **`50 / 50 (100.0%)`** | 编译期零成本阻断时序穿越 |
| **节省回测次数 / `e-BH` 阈值压缩倍数** | **`4,050` 次 / `5.2632x`** | 将多重检验分母 $N_{\text{tested}}$ 从 `5,000` 压降至 `950` |

#### （B）`50` 组NPU跨层分块/融合张量 `µGraph`（`25` 组合法重写 + `25` 组微缺陷注入）对照消融

| 等价性验证方法 | 假阳性（漏放缺陷图 / 25） | 假阴性（误杀合法图 / 25） | 判定总耗时 | 失效根因诊断 |
| :--- | :---: | :---: | :---: | :--- |
| **`FP16` 严格差分 ($\tau = 10^{-3}$)** | `0 / 25` | **`21 / 25` (`84%`)** | PyTorch 逐图执行 | 合法 `Split-K` / `FlashAttention` 重结合最大漂移达 **`0.75`** |
| **`FP16` 宽松差分 ($\tau = 5 \times 10^{-2}$)** | **`9 / 25` (`36%`)** | **`8 / 25` (`32%`)** | PyTorch 逐图执行 | 尾列 `Off-by-1` 切片缺陷最小偏差仅 **`0.02344`**，直接漏检 |
| **`BF16` 差分 ($\tau = 10^{-2}$)** | `0 / 25` | **`25 / 25` (`100%`)** | PyTorch 逐图执行 | `7-bit` 尾数在重尾通道内积重排下全部越界 |
| **原生 C++17 `Mirage` ($\mathbb{F}_{p_1} \times \mathbb{F}_{p_2}$)** | **`0 / 25` (`0.0%`)** | **`0 / 25` (`0.0%`)** | **`3.913 ms`（50 对总计）** | 有限域结合律/分配律与 $\mathbb{Z}_{p-1}$ 指数同态严格成立 |

---

### 3.2 实验二：`EggMind` 引导分段饱和 vs 无引导全规则饱和（`12` 组复杂多根图）

涵盖 `6` 组NPU Transformer/MoE 四根计算图与 `6` 组量化 `PCQ-IR` 四根因子图（节点硬上限 `2,500`）：

| 饱和策略方案 | 平均峰值 E-Nodes | 峰值内存降幅 | 平均饱和耗时 | 墙钟加速比 | 提取后多根共享 DAG 代价 | 多根 CSE 额外节省率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive All-Rules Saturation** | `2,500.0`（`12/12` 触顶爆表） | 基准 | `1,191.042 ms` | `1.00x` | `99.85` | — |
| **`EggMind_Phased_Motif_Capped`** | **`60.5`**（NPU `77` / 量化 `44`） | **`-97.58%`** | **`6.187 ms`** | **`192.50x`** | **`99.85`**（NPU `-48.74%` / 量化 `-56.84%`） | NPU **`22.20%`** / 量化 **`18.12%`** |

在策略合成排行榜（`strategy_synthesis_leaderboard`）中，若移除 `eclass_cap` 与母题缓存（`Cand_Phased_NoCap_NoMotif`），Phase 2 瞬间触及 `2,501` 节点上限并截断融合探索，导致代价比率恶化至 `0.720827`（综合目标值 `0.970927`）；`EggMind_Phased_Motif_Capped` 将峰值节点压至 `77.0`、代价比率降至最优 `0.512555`（综合目标值 **`0.520255`**）。

---

### 3.3 实验三：`BOCA` 对比四大基线调优 `120` 开关NPU 平台 `GE fusion_switch.cfg`（`20` 随机种子 $\times$ `60` 轮评估）

理论硬件 Roofline 下界 $T_{\text{HW}} = 3.0\text{ ms}$，未融合 `ALL:off` 延迟 `24.0 ms`，近似全局最优 Oracle 延迟 `5.5781 ms`（`HAP = 0.9709`）：

| 调优算法（`20` Seeds, `60` Trials） | 平均最优延迟 $\pm$ 标准差 (`ms`) | 中位延迟 (`ms`) | 最佳单次延迟 (`ms`) | 平均 `NPU-Bench HAP` | 相对 `ALL:on` 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Default ALL:on`（默认配置）** | `88.9280 ± 0.0000` | `88.9280` | `88.9280` | `0.5000` | `1.00x` |
| **`Coordinate_Hill_Climbing`（单比特爬山）** | `30.0177 ± 12.2678` | `29.5112` | `13.2668` | `0.7696` | `3.57x` |
| **`Random_Search`（均匀随机搜索）** | `16.9390 ± 1.7242` | `16.9995` | `14.2369` | `0.8607` | `5.30x` |
| **`Vanilla_BO_NoDecomposition`（无分解 BO）** | `14.2414 ± 2.0703` | `14.0943` | `9.7574` | `0.8847` | `6.39x` |
| **`BOCA_RF_Gini_TopK8`（本文复现）** | **`12.1838 ± 3.2292`** | **`11.4605`** | **`7.5092`** | **`0.9045`** | **`7.81x`** |

**关键消融洞察**：
1. **精准揪出真实上位性核心开关**：跨 `20` 个随机种子聚合的随机森林 Gini 重要性前 9 名依次为 `LegacyCastInsertPass`（`0.19192`）、`MatmulAllReduceMC2FusionPass`（`0.08463`）、`AddRmsNormFusionGraphPass`（`0.07289`）、`RotaryPositionEmbeddingFusionPass`（`0.04422`）、`FlashAttentionScoreFusionPass`（`0.04417`）、`QuantBatchMatmulFusionPass`（`0.03494`）、`L0CToUBDirectChannelPass`（`0.03376`）、`ForceUnknownShapeFallbackPass`（`0.02512`）与 `HcomStreamSyncElimPass`（`0.02481`），**前 9 名 `100%` 命中真实物理交互开关**，完全滤除了 `75` 个无关视觉/RNN 历史遗留开关。
2. **收敛速度与计算开销双优**：在相同候选评估池规模（每步 `2,304` 个候选向量）下，`BOCA` 相比无分解 `Vanilla BO` 将中位延迟从 `14.0943 ms` 压低至 **`11.4605 ms`**，`HAP` 提升至 **`0.9045`**，同时单种子代理寻优墙钟耗时从 `2,762.98 ms` 降至 **`2,497.93 ms`**。

---

## 4. 双栖接入指南

### 4.1 接入NPU 算子配置化与编译优化 / `KernelAgent` / `GraphCompiler` / `GE` 栈（`AscendGraphFusionAndSwitchTuner`）

在 [`src/dual_adapters.py`](./src/dual_adapters.py) 中，`AscendGraphFusionAndSwitchTuner` 提供了面向 `TorchAir` 图模式、`GE PatternFusionPassV2` 与 `KernelAgent-CAKE` 演化闭环的直接落盘接口：

1. **图级融合发现与编译期门禁（接入 `npugraph_ex` 与 `GE`）**：
   - 将 FX / Ascend IR 多输出子图送入 `EggMind` 三阶段饱和器，提取消除冗余 `Cast` 并完成 `FusedAddRMSNormQuant`、`MC2MatMulAllReduce`、`MC2AllGatherMatMul` 及 `FusedSwiGLUMatMul` 融合的最小 `HAP` 代价共享 DAG（实测适配器端到端算子代价削减 **`48.38%`**）。
   - 在生成 `Ascend C` / `CATLASS` / `TileLang-Ascend` 分块核代码前，将原图与候选分块 `µGraph` 送入 `MirageDualPrimeVerifier.verify_tensor_mugraphs(...)`；一旦存在分块越界或漏乘重缩放因子，在 **`< 150 μs`** 内直接抛出异常拦截，省去数十秒 `bisheng` 编译与上板排障开销。
2. **`fusion_switch.cfg` 与 `CompilerConfig` 自动生成（接入 `torchair` 与 `PANKO`）**：
   - `compile_and_tune(...)` 直接导出符合NPU `GE` 官方规范的 `fusion_switch.cfg` 字典（含完整 `Switch.GraphFusion` 72 项与 `Switch.UBFusion` 48 项 `"on"/"off"` 映射）以及 `config.ge_config.optimization_switch` 字符串（实测端到端调优后延迟降至 **`10.4403 ms`**，`HAP` 达 **`0.9203`**），可直接挂载至 `config.fusion_config.fusion_switch_file`。

### 4.2 接入全栈量化 `Project V8` 因子挖掘闭环（`QuantV8ZeroBacktestDeduplicator`）

在 `Project V8` 的 `1,000+` 正交因子库扩容流水线（`L0–L7`）中，`QuantV8ZeroBacktestDeduplicator` 部署于 **Rung `r_0`（零回测编译期门禁层）**：

1. **存量库一次性双素数建库**：
   启动时调用 `index_production_library(...)`，在 **`20.255 ms`** 内为全部 `1,000` 个存量生产因子生成射影尺度/符号不变 `128-bit` 指纹表 `fp_index: Dict[Tuple[uint64, uint64], factor_id]`。
2. **毫秒级卖方研报与 LLM 候选流筛查**：
   每批新生成的 `5,000` 个候选公式调用 `screen_candidates(...)`：
   - 先通过 `expr_min_causal_lag` 执行 `PCQ-IR` 第一公理静态时序因果校验（拦截全部 `min_lag < 0` 未来数据穿越）；
   - 再调用 C++17 `mirage_batch_ast_fingerprints` 在 **`172.55 ms`** 内完成库外与批内双重代数克隆去重，实现**零回测算力浪费**。
3. **`ContractedSkill` 压缩与 `GapTicket` / `e-BH` 检验财富保护**：
   对通过去重与因果门禁的正交新因子，自动调用 `EggMind` 压缩为融合算子形态的 `ContractedSkill`（如将 `CSRank(close - TSDelay(close, 4) + 9.0)` 自动压缩为 `FusedMomentumRank[4](Var(close))`），签发携带 `128-bit` 指纹与因果证明的 `GapTicket`。由于剔除了 `81%` 的冗余克隆与违规项，`e-BH` 在线错误发现率控制（$\text{FDR} \le 0.05$）的拒绝阈值 $\frac{N_{\text{tested}}}{k \cdot \alpha_{\text{FDR}}}$ 直接降低 **`5.2632` 倍**，显著提升真实正交 Alpha 的统计检出功效。
