# `PACE` 配对博弈鞅早停门控 + `ADDIS` 零损耗无限视界在线 FDR + `e-BH` 深度精读与双栖工程实战手册

> **模块路径**：`.\mod1_pace_addis_accept_gate\`  
> **核心复现论文**：
> 1. **`PACE`**：Zayx Shawn (2026), *PACE: Anytime-Valid Acceptance Tests for Self-Evolving Agents*, `arXiv:2606.08106`.
> 2. **`Betting Martingales & EB-CS`**：Ian Waudby-Smith & Aaditya Ramdas (2024), *Estimating means of bounded random variables by betting*, **JRSSB**, `DOI: 10.1093/jrsssb/qkad009`.
> 3. **`ADDIS`**：Jinjin Tian & Aaditya Ramdas (2019), *ADDIS: an adaptive discarding algorithm for online FDR control with conservative nulls*, **NeurIPS 2019**, `arXiv:1905.11465`.
> 4. **`e-BH` & `e-LOND`**：Ruodu Wang & Aaditya Ramdas (2022), *False Discovery Rate Control with E-values*, **JRSSB**；Ziyu Xu & Aaditya Ramdas (2024), *Online multiple testing with e-values*, **AISTATS 2024**.

---

## 1. 核心痛点与旧方案失效的数学根源

在长周期递归自我演进（Recursive Self-Improvement, RSI）系统中——无论是NPU 加速器算子自动调优闭环（`KernelAgent-CAKE` / `PANKO` 连续探索 $10^4$ 组 Tiling 与流水线配置），还是全栈量化因子挖掘系统（`Project V8` 围绕 `1,000` 因子正交基日夜流式生成候选 AST）——行业普遍将研发重心倾注于前端生成器（Proposer），却在后端准入门控（Acceptor）上沿用静态均值比较或经典固定视界假设检验。当演化轮数 $J \to 10^4$ 且真实有效突破占比低于 $2\%\sim 10\%$ 时，传统准入规则在三个正交维度上发生系统性数学崩溃。

### 1.1 贪心准入漂移（Greedy Drift）与连续偷看导致的自我 P-Hacking

设当前基线（Incumbent）与第 $g$ 轮候选突变（Candidate）在第 $t$ 个配对评估实例上的真实边际增益为 $\mu_g = \mathbb{E}[D_{g, t}]$，单实例评估噪声方差为 $\sigma^2 > 0$。

1. **贪心规则（`Keep if Dev Mean > 0`）的假阳性爆炸与幻影锁死**：  
   对于零增益噪声突变（$\mu_g = 0$），有限样本均值 $\bar{D}_{g, N} = \frac{1}{N}\sum_{t=1}^N D_{g, t}$ 满足 $\mathbb{P}(\bar{D}_{g, N} > 0) = 0.50$；即便对于真实退化的有害突变（$\mu_g < 0$，例如小形状算子尾块退化或高换手微结构过拟合），仍有 $\Phi(\sqrt{N}\mu_g / \sigma)$ 的概率因正向噪声尖峰被误判准入。在 `300` 代演化中，系统持续吞入有害修改造成真实性能向下漂移；一旦某次极端噪声尖峰造就虚高表观记录，后续真正具备正向增益的候选反而因无法超越该幻影记录而遭系统性拒斥（硬件评测版的 Winner's Curse）。

2. **经典 $t$ 检验在自适应早停（Optional Peeking）下的重对数律发散**：  
   为节省昂贵的 NPU 上板 Profiling 或全截面历史回测开销，工程团队常在流式评估过程中每隔若干样本检查一次单侧 Student-$t$ 统计量 $T_n = \frac{\sqrt{n}\bar{D}_n}{S_n} \ge t_{n-1, 1-\alpha}$。由 **Hartman–Wintner 重对数律（Law of the Iterated Logarithm, LIL）**，在原假设 $H_0: \mu = 0$ 下：
   $$\limsup_{n \to \infty} \frac{\sum_{i=1}^n D_i}{\sqrt{2 n \sigma^2 \ln \ln n}} = +1 \quad \text{a.s.} \implies \limsup_{n \to \infty} \frac{T_n}{\sqrt{2 \ln \ln n}} = +1 \quad \text{a.s.}$$
   这意味着只要允许无保护的序列偷看（Optional Stopping），固定显著性水平 $\alpha = 0.05$ 下的渐近第一类错误率严格发散至 $100\%$。在有限预算 $N_{\max}=160$（每 5 步检查一次）下，本仓库实测零增益原假设的假阳性率从名义 $5\%$ 飙升至 **`14.15%`**，整体错误提交率（FCR）高达 **`56.05%`**。

### 1.2 保守原假设流（Conservative Nulls）诱发的在线 $\alpha$-财富枯竭（$\alpha$-Death）

单次决策受控后，跨越 $j = 1, 2, \dots, 10000$ 轮的无限视界多重检验面临第二重死结：
- **Bonferroni / 静态 $\alpha$-Spending 的幂律窒息**：采用 $\alpha_j = \alpha \gamma_j$（其中 $\gamma_j \propto j^{-1.6}, \sum_{j=1}^\infty \gamma_j = 1$）时，因缺乏发现回血机制，到第 $9000$ 轮阈值已坍缩至 $\alpha_{9000} \approx 1.04 \times 10^{-8}$，后期发现功效归零。
- **`LORD++` 在保守原假设下的时钟膨胀**：`LORD++`（Javanmard & Montanari, 2018）虽引入每次发现奖励 $\alpha$ 的财富补充机制：
  $$\alpha_j^{\text{LORD++}} = W_0 \gamma_j + (\alpha - W_0)\gamma_{j - \tau_1} + \alpha \sum_{m \ge 2 : \tau_m < j} \gamma_{j - \tau_m}$$
  但该公式隐含全部原假设均服从边界均匀分布 $p_j \sim \text{Unif}[0, 1]$ 的假定，每测试一个候选就强制令全局衰减时钟 $j \leftarrow j + 1$。然而在真实 RSI 闭环中，超过 **`90%`** 的 LLM 算子变异或残差因子属于**严格劣于基线的保守原假设**（$\mu_j < \delta_{\text{margin}}$，其 $p$ 值随机占优于均匀分布 $p_j \succ \text{Unif}[0, 1]$，大量聚集在 $p_j \in (0.5, 1.0]$）。`LORD++` 在成千上万个显而易见的劣质变异上照单全收地推进 $\gamma_{j - \tau_m}$ 衰减步长，导致两次真实突破之间的有效滞后拉长近十倍，引发严重的后期 $\alpha$-财富饥饿。

### 1.3 NPU DVFS 热节流漂移对顺序基准测试（Sequential Benchmarking）的物理污染

在NPU `Ascend 910B (dav-c220)` 与 `Ascend 950PR/DT (dav-c310)` 硬件实测中，算子延迟受片上温度与动态电压频率调节（DVFS）影响，在时间槽 $s = 0, 1, 2, \dots$ 上呈现正弦周期波动叠加一阶自回归热漂移 $\text{drift}(s) \in [-6\%, +6\%]$：
$$T_g(s) = \mu_g \bigl(1 + d_0 + d_1 s + \tfrac{1}{2} d_2 s^2 + \dots\bigr) + \xi_s$$
传统评测脚本先连续运行 $R$ 次基线算子（槽位 $0 \dots R-1$），再连续运行 $R$ 次候选算子（槽位 $R \dots 2R-1$）。此时两组均值的期望差为：
$$\mathbb{E}\bigl[\bar{T}_{\text{inc}}^{\text{seq}} - \bar{T}_{\text{cand}}^{\text{seq}}\bigr] = (\mu_{\text{inc}} - \mu_{\text{cand}})(1 + d_0) - \mu_{\text{cand}} \cdot d_1 R + O(R^2 d_2)$$
即便候选算子毫无真实加速（$\mu_{\text{cand}} = \mu_{\text{inc}} = 100\,\mu\text{s}$），只要芯片在后半段处于微弱降温升频斜坡（例如 $d_1 R = -0.025$），顺序测试便会产生 $+2.5\,\mu\text{s}$ 的系统性伪加速偏差，且 $R$ 越大，标准误 $\sigma / \sqrt{R}$ 越小，$t$ 统计量反而以更高置信度将该热漂移幻觉锁死为“显著突破”！

---

## 2. 论文核心算法与公式逐行拆解（含关键超参与数值稳定性细节）

本模块在 [`src/`](./src/) 下从零实现了无任何外部统计库依赖（纯 `torch` / `numpy` / `math`）的三层数学防线。

```mermaid
flowchart LR
    Pair["配对实例评估 / ABBA 热抵消块<br/>(u_cand,t , u_inc,t)"] --> Clip["非对称有界截断<br/>D_t in [-l, u]"]
    Clip --> FwdONS["正向 ONS 博弈财富过程 M_t<br/>检验 H_0: E[D_t | F_{t-1}] <= delta_margin"]
    Clip --> RevFut["双向早停拒绝防线<br/>反向鞅 M_t^rev(delta_min) + EB 上置信序列 U_t^EB"]
    FwdONS -->|"M_t >= 1 / alpha_j"| Commit["早停认证准入 + 停止 e 值 M_tau"]
    RevFut -->|"M_t^rev >= 1/beta 或 U_t^EB <= delta_margin"| Kill["早停丢弃劣质候选 (节省 40%~74% 预算)<br/>p_j > tau => ADDIS 零财富损耗!"]
    Commit --> ADDIS["ADDIS 无限视界在线 FDR + 批次 e-BH<br/>动态更新 alpha_{j+1} 并回血 (alpha - W_0)"]
    Kill --> ADDIS
    ADDIS -->|"前瞻可测阈值 peek_next_alpha()"| FwdONS
```

### 2.1 `PACE` 配对可测博弈鞅与双向随时有效早停（[`pace_martingale_gate.py`](./src/pace_martingale_gate.py)）

#### （1）非对称有界支撑归一化与严格正定安全约束
给定第 $t$ 个配对实例得分 $(u_{\text{cand}, t}, u_{\text{inc}, t})$、尺度因子 $B > 0$ 与有界支撑 $[-l, u]$（$l, u > 0$），构造有界配对差分：
$$D_t = \operatorname{clip}\!\left(\frac{u_{\text{cand}, t} - u_{\text{inc}, t}}{B},\; -l,\; u\right)$$
待检验原假设为 $H_0: \mathbb{E}[D_t \mid \mathcal{F}_{t-1}] \le \delta_{\text{margin}}$，其中 $\delta_{\text{margin}} \in (-l, u)$。博弈财富过程定义为：
$$M_0 = 1, \qquad M_t = \prod_{i=1}^t \bigl(1 + \lambda_i (D_i - \delta_{\text{margin}})\bigr)$$
**核心可测性与正定性不变量**：
- **严格 $\mathcal{F}_{i-1}$-可测性（Predictability）**：下注比例 $\lambda_i$ 必须在观测 $D_i$ 之前仅由历史序列 $(D_1, \dots, D_{i-1})$ 唯一确定（代码见 [`OnsBettingProcess.step`](./src/pace_martingale_gate.py#L266-L302) 先读取 `self.current_lambda` 计算 $M_t$，再根据 $D_t$ 更新下一步的 `self.current_lambda`）。
- **跨尺度正定性安全帽**：当 $D_i$ 取最坏下界 $-l$ 时，$D_i - \delta_{\text{margin}} = -(l + \delta_{\text{margin}}) < 0$。为确保任意极端路径下乘子 $1 + \lambda_i(D_i - \delta_{\text{margin}}) \ge 1 - c_{\text{safe}} > 0$（默认 $c_{\text{safe}} = 0.75$），有效物理下注上限设为：
  $$\lambda_{\max, \text{eff}} = \min\!\left(\lambda_{\max},\; \frac{c_{\text{safe}}}{l + \delta_{\text{margin}}}\right)$$
  同时引入跨度尺度 $R_{\text{span}} = \max(l + \delta_{\text{margin}},\, u - \delta_{\text{margin}})$，将超额收益无量纲化为 $g_t = \frac{D_t - \delta_{\text{margin}}}{R_{\text{span}}} \in [-1, 1]$，对应无量纲赌注 $\tilde{\lambda}_t = \lambda_t R_{\text{span}} \in [0, \lambda_{\max, \text{eff}} R_{\text{span}}]$。在对称标准情形 $l=u=1, \delta_{\text{margin}}=0, \lambda_{\max}=0.5$ 下，$R_{\text{span}}=1, \lambda_{\max,\text{eff}}=0.5$，所有公式精确退化为经典形式。
- **对数域防溢出累积**：当强突破信号在长序列上使 $M_t > 10^{308}$ 时，直接连乘会产生 `float64` 上溢 `inf`。实现中全程累加 `self.log_wealth += math.log(mult)`，输出时以 `math.exp(min(self.log_wealth, 700.0))` 截断保护。

#### （2）Online Newton Step (`ONS`) 二阶自适应赌注更新
为使对数财富增长率逼近事后最优常数 Kelly 比例，对凸损失 $\ell_t(\tilde{\lambda}) = -\ln(1 + \tilde{\lambda} g_t)$ 执行在线牛顿步（Cutkosky & Orabona 2018；Waudby-Smith & Ramdas 2024 Eq. 16）：
$$z_t = \frac{g_t}{1 + \tilde{\lambda}_t g_t}, \qquad A_t = 1 + \sum_{s=1}^t z_s^2, \qquad \tilde{\lambda}_{t+1} = \Pi_{[0,\, \tilde{\lambda}_{\max}]}\!\left(\tilde{\lambda}_t + \frac{2}{2 - \ln 3} \frac{z_t}{A_t}\right), \qquad \lambda_{t+1} = \frac{\tilde{\lambda}_{t+1}}{R_{\text{span}}}$$
其中指数凹常数 $\frac{2}{2 - \ln 3} \approx 2.218794$。在 $H_0$ 下，因 $\lambda_t \ge 0$ 关于 $\mathcal{F}_{t-1}$ 可测且 $\mathbb{E}[D_t - \delta_{\text{margin}} \mid \mathcal{F}_{t-1}] \le 0$：
$$\mathbb{E}[M_t \mid \mathcal{F}_{t-1}] = M_{t-1}\bigl(1 + \lambda_t \mathbb{E}[D_t - \delta_{\text{margin}} \mid \mathcal{F}_{t-1}]\bigr) \le M_{t-1}$$
故 $\{M_t\}_{t \ge 0}$ 构成非负上鞅。由 **Ville 不等式（Ville, 1939）**，对**任意**自适应停时 $\tau$：
$$\mathbb{P}_{H_0}\!\left(\exists t \ge 1 : M_t \ge \frac{1}{\alpha}\right) \le \alpha M_0 = \alpha, \qquad \mathbb{E}_{H_0}[M_\tau] \le 1$$

#### （3）双向随时有效早停：反向 ONS 无效性鞅 + 可测 Empirical Bernstein 上置信序列
单向优效检验只能在候选极强时早停，面对占比 $90\%$ 的平庸或有害候选仍会耗尽全部预算 $N_{\max}$。[`PaceMartingaleGate`](./src/pace_martingale_gate.py#L406-L657) 构建双通道早停拒绝防线（在 $t \ge n_{\min}$ 后激活）：
1. **针对最小有价值增益 $H_1: \mu \ge \delta_{\min}$ 的反向 ONS 鞅 $M_t^{\text{rev}}$**：  
   令反向观测 $R_t = -D_t \in [-u, l]$，在 $H_1: \mathbb{E}[D_t \mid \mathcal{F}_{t-1}] \ge \delta_{\min}$（$\delta_{\min} > \delta_{\text{margin}}$）下有 $\mathbb{E}[R_t \mid \mathcal{F}_{t-1}] \le -\delta_{\min}$。构造反向财富过程：
   $$M_t^{\text{rev}} = \prod_{i=1}^t \bigl(1 + \lambda_i^{\text{rev}}(\delta_{\min} - D_i)\bigr)$$
   一旦 $M_t^{\text{rev}} \ge 1 / \beta_{\text{rev}}$，立即判定候选无实用优化价值并早停，误杀真实增益 $\ge \delta_{\min}$ 候选的概率严格不超过 $\beta_{\text{rev}}$。
2. **可测插值 Empirical Bernstein 上置信序列（[`EmpiricalBernsteinCS`](./src/pace_martingale_gate.py#L101-L195)）**：  
   将 $D_i \in [-l, u]$ 仿射映射至 $Z_i = \frac{D_i + l}{l + u} \in [0, 1]$，维护严格 $\mathcal{F}_{i-1}$-可测的经验均值与方差估计：
   $$\hat{\mu}_{i-1} = \frac{1/2 + \sum_{j=1}^{i-1} Z_j}{i}, \qquad \hat{\sigma}_{i-1}^2 = \frac{1/4 + \sum_{j=1}^{i-1}(Z_j - \hat{\mu}_j)^2}{i}, \qquad \gamma_i = \min\!\left(c_{\text{eb}},\, \sqrt{\frac{2 \ln(1/\beta_{\text{ucs}})}{\hat{\sigma}_{i-1}^2 \, i \ln(i + 1)}}\right)$$
   利用次指数 CGF 上界函数 $\psi_E(\gamma) = -\ln(1 - \gamma) - \gamma$（在 $\gamma < 10^{-8}$ 处采用四阶泰勒展开 $\frac{\gamma^2}{2} + \frac{\gamma^3}{3} + \frac{\gamma^4}{4}$ 消除浮点相减有效位丢失），由 Fan–Howard–WSR 超鞅不等式得到 $O(1)$ 递推的随时有效交集上置信界：
   $$U_t^{\text{EB}} = -l + (l + u) \min_{1 \le s \le t} \left\{ \frac{\sum_{i=1}^s \gamma_i Z_i + \ln(1/\beta_{\text{ucs}}) + \sum_{i=1}^s (Z_i - \hat{\mu}_{i-1})^2 \psi_E(\gamma_i)}{\sum_{i=1}^s \gamma_i} \right\}$$
   当 `futility_mode="both"` 时，取并集界分配 $\beta_{\text{rev}} = \beta_{\text{ucs}} = \beta_{\text{futility}} / 2$；只要 $M_t^{\text{rev}} \ge 1/\beta_{\text{rev}}$ 或 $U_t^{\text{EB}} \le \delta_{\text{margin}}$，立即终止采样并拒绝提交。

---

### 2.2 `ADDIS` 自适应丢弃在线 FDR 与动态阈值耦合（[`addis_online_fdr.py`](./src/addis_online_fdr.py)）

#### （1）精确 `ADDIS` 递推律与保守原假设零损耗定理
设定目标 FDR 上界 $\alpha \in (0, 1)$、丢弃阈值 $\tau \in (0, 1)$（默认 `0.50`）、可测候选阈值 $\lambda \in (0, \tau)$（默认 `0.25`）、初始财富 $W_0 \in (0, \alpha)$（默认 $\alpha/2$）。对第 $j$ 轮到达的 $p_j \in [0, 1]$，定义非丢弃指示变量 $S_j = \mathbb{I}\{p_j \le \tau\}$ 与可测候选指示变量 $C_j = \mathbb{I}\{p_j \le \lambda\}$：
- **标准精确模式（`candidate_masking=False`）**：有效候选时钟 $t_j = \sum_{i=1}^j S_i$ **仅在 $p_j \le \tau$ 时递增**；在第 $j$ 轮判别事件 $\{p_j \le \tau\}$ 上，测试阈值为：
  $$\alpha_j = \min\!\left(\lambda,\; (\tau - \lambda)\left(W_0 \gamma_{t_j} + (\alpha - W_0) \sum_{k < j : R_k = 1} \gamma_{t_j - \tau_k^*}\right)\right)$$
  其中 $\tau_k^* = t_k$ 为历史第 $k$ 次发现时的有效时钟快照，当且仅当 $p_j \le \alpha_j$ 时拒绝 $H_j$（记 $R_j = 1$）。
- **候选掩码增强模式（`candidate_masking=True`，Tian & Ramdas 完整形式）**：仅在 $\lambda < p_i \le \tau$（即 $S_i(1 - C_i) = 1$）时递增计费计数器 $K_j = \sum_{i \le j} S_i(1 - C_i)$，首次发现回血 $\alpha - W_0$，后续发现（$m \ge 2$）回血全额 $\alpha$。
- **保守原假设凸性保持证明**：若保守原假设服从递增密度分布（如 $p_j \sim \text{Beta}(a, 1), a \ge 1$），其分布函数 $F(x) = x^a$ 在 $[0, 1]$ 上严格凸且 $F(0)=0$。只要 $\alpha_j \le \lambda < \tau$，由凸函数割线斜率单调性立得：
  $$\frac{\mathbb{P}_{H_0}(p_j \le \alpha_j)}{\mathbb{P}_{H_0}(\lambda < p_j \le \tau)} = \frac{\alpha_j^a - 0}{\tau^a - \lambda^a} \le \frac{\alpha_j}{\tau - \lambda} \implies \mathbb{E}_{H_0}[R_j \mid \mathcal{F}_{j-1}] \le \mathbb{E}_{H_0}\!\left[\frac{\alpha_j}{\tau - \lambda}(S_j - C_j) \,\Big|\, \mathcal{F}_{j-1}\right]$$
  同时对**任意** $p_j > \tau$，$S_j = 0$，时钟 $t_j = t_{j-1}$ 与 $K_j = K_{j-1}$ 纹丝不动，当轮消耗的 $\alpha$-财富恒等于 **`0.0`**！
- **Euler–Maclaurin 无限视界精确归一化**：[`riemann_zeta_euler_maclaurin`](./src/addis_online_fdr.py#L30-L49) 对前 $10,000$ 项直接求和并加上五阶 Euler–Maclaurin 渐近余项，在不引入 `scipy` 的前提下使 $\zeta(q) = \sum_{m=1}^\infty m^{-q}$（默认 $q = 1.6$）达到 $10^{-15}$ 机器精度（已通过 $\zeta(2)=\pi^2/6$ 与 $\zeta(4)=\pi^4/90$ 单元测试验证），严格保障 $\sum_{m=1}^\infty \gamma_m = 1$ 对真正无穷视界成立。

#### （2）关键工程发现：`PACE` 早停阈值与 `ADDIS` 在线阈值的动态可测耦合
若 `PACE` 内部静态固定早停门槛 $1/\alpha = 20$，则真突破候选会在 $M_\tau \approx 21$ 时过早停止采样，导致转换后的随时有效 $p$ 值 $p_j = 1 / M_\tau \approx 0.047$ 永远无法通过 `ADDIS` 的多重检验阈值 $\alpha_j \approx 10^{-3}$！因为 `addis.peek_next_alpha()` 严格关于前序历史 $\mathcal{F}_{j-1}$ 可测，[`QuantV8InfiniteDiscoveryGate`](./src/dual_adapters.py#L657-L664) 与 [`AscendInterleavedBenchGate`](./src/dual_adapters.py#L231-L232) 在评估第 $j$ 个候选前动态注入：
$$\text{accept\_threshold}_j = \frac{1}{\texttt{addis.peek\_next\_alpha()}}$$
由此实现闭环协同：真突破持续累积证据直至跨越 $1/\alpha_j$ 后立即早停准入并触发 `ADDIS` 财富回血；劣质候选则被反向鞅/EB-UCS 迅速早停，停止时 $\max_{1 \le s \le \tau} M_s < 2.0 \implies p_j = \min(1, 1/\max M_s) > 0.5 = \tau$，进入 `ADDIS` 后被**零成本丢弃**！

#### （3）任意对抗依赖下的批次 `e-BH` 与在线 `e-LOND`
当多智能体/多 Worker 并行评估基于同一残差池生成的强耦合候选时，[`ebh_discoveries`](./src/addis_online_fdr.py#L387-L433) 将停止 e 值降序排列 $E_{(1)} \ge \dots \ge E_{(K)}$，寻找最大阶数：
$$k^* = \max\left\{ k \in \{1, \dots, K\} : \frac{k \, E_{(k)}}{K} \ge \frac{1}{\alpha} \right\}$$
无需 PRDS 正相关假设或 Benjamini–Yekutieli 的 $\sum_{i=1}^K \frac{1}{i} \approx \ln K$ 保守惩罚，直接由 Markov 不等式严格保证任意未知依赖下的有限样本 $\text{FDR} \le \frac{|\mathcal{H}_0|}{K}\alpha \le \alpha$。

---

## 3. 对照消融实测结果解读（基于 [`artifacts/report.json`](./artifacts/report.json) 真实运行指标）

所有基准实验均由 [`run_benchmarks.py`](./run_benchmarks.py) 在固定随机种子下真实执行产出（总耗时 `75.378s`）。

### 3.1 实验 1：`300` 代自我演进漂移与偷看 P-Hacking 消融（`50` 个随机种子，单代上限 $N_{\max}=160$）

设定每代候选突变中 `45%` 为零增益噪声（$\Delta = 0$）、`45%` 为轻微退化（$\Delta \sim \text{Unif}[-0.105, -0.015]$）、`10%` 为真实突破（$\Delta \sim \text{Unif}[+0.130, +0.200]$），并同步执行纯零/负向突变压力测试（`Pure-Null Drift`）：

| 准入门控方法 | 错误提交率 `FCR (%)` | 单次原假设 `FPR (%)` | 真实突破保留率 `TPR (%)` | 最终留出集累积真实增益 | 纯噪声场景累积退化漂移 | 评估样本节省率 `Saved (%)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Greedy_MeanUp`（均值上升即留） | `71.51%` | `27.86%` | `100.00%` | `+4.7058 ± 0.7821` | `-0.4865`（误交 `94.02` 次） | `0.00%` |
| `Peeking_TTest`（每 5 步偷看 $t$ 检验） | `56.05%` | `14.15%` | `100.00%` | `+4.6448 ± 0.7770` | `-0.3560`（误交 `46.30` 次） | `18.13%` |
| `FixedHorizon_TTest`（全预算静态 $t$ 检验） | `18.26%` | `2.50%` | `100.00%` | `+4.9430 ± 0.7803` | `-0.0101`（误交 `8.22` 次） | `0.00%` |
| **`PACE_Paired_ONS`（本模块双向鞅门控）** | **`4.12%`** | **`0.47%`** | **`99.00%`** | **`+4.9028 ± 0.7560`** | **`-0.0027`（误交 `1.38` 次）** | **`39.23%`** |

**核心实证结论**：
1. `Greedy_MeanUp` 平均每轮演化混入 `75.24` 次错误提交（其中 `8.06` 次为实质有害退化），错误提交占比高达 **`71.51%`**；在无真实改进可用的纯噪声压力测试中，贪心策略发生 `94.02` 次虚假自修改，导致留出集真实性能净跌 **`-0.4865`**。
2. `Peeking_TTest` 虽节省 `18.13%` 样本，但重对数律效应使其原假设假阳性率膨胀至 **`14.15%`**（名义阈值 $\alpha=5\%$ 的 `2.83` 倍），累积真实增益甚至劣于贪心基线（`+4.6448`）。
3. **`PACE_Paired_ONS`** 将错误提交率压降至 **`4.12%`**（有害提交均值仅 `0.02` 次/300代），纯噪声漂移收敛至 **`-0.0027`**（较贪心降低 **`180` 倍**），在保留 **`99.00%`** 真实突破、取得更低留出集方差（`0.7560`）的同时，通过双向早停直接节省 **`39.23%`** 的评估算力（平均节省 `18,831.8` 次配对评估）。

---

### 3.2 实验 2：`10,000` 轮无限视界 RSI 存活实验（`50` 个随机种子，`94%` $\text{Beta}(3,1)$ 保守原假设 + `4%` 均匀原假设 + `2%` 真实突破）

| 在线多重检验控制器 | 实测 `FDR`（目标 $\le 0.05$） | 早期功效（`1..2000` 轮） | 晚期功效（`8001..10000` 轮） | 晚/早期功效保持率 | 第 `10,000` 轮有效时钟计数 | 晚期平均阈值 $\bar{\alpha}_{\text{late}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Bonferroni_Spending` ($\alpha \gamma_j$) | `0.00000` | `6.67%` | **`0.00%`** | `0.00%` | `10000.0` | `1.04e-08` |
| `LORD_PlusPlus`（无自适应丢弃） | `0.00164` | `51.75%` | `59.47%` | `114.93%` | `10000.0` | `5.982e-04` |
| **`ADDIS_Exact` ($\tau=0.5, \lambda=0.25$)** | **`0.00136`** | **`87.58%`** | **`92.55%`** | **`105.67%`** | **`1580.5`** | **`7.408e-04`** |
| **`ADDIS_CandidateMasked`（完整双掩码）** | **`0.00562`** | **`97.41%`** | **`99.62%`** | **`102.27%`** | **`1580.5`** | **`2.203e-03`** |

**核心实证结论**：
1. `Bonferroni_Spending` 在晚期（`8001..10000` 轮）阈值跌至 `1.04e-08`，晚期发现功效彻底归零（**`0.00%`**）。
2. `LORD_PlusPlus` 因未丢弃保守原假设，在 `10,000` 轮结束时有效时钟走满 `10,000.0` 步，损失超过 `33~40` 个百分点的绝对发现功效。
3. **`ADDIS_Exact`** 与 **`ADDIS_CandidateMasked`** 自动识别并零成本丢弃了平均 **`8,419.5`** 个 $p_j > 0.5$ 的劣质变异（`10,000` 轮走完后有效时钟仅推进至 **`1580.5`**），在严格控制实测 FDR（`0.00136` 与 `0.00562` 远低于 `0.05`）的前提下，将晚期（`8001..10000` 轮）发现功效分别维持在 **`92.55%`** 与 **`99.62%`**，彻底根除后期 $\alpha$-财富饥饿。

---

### 3.3 实验 3 & 4：NPU `±6%` DVFS 热漂移算子门控与量化 `Project V8` 全生命周期实测

**表 3A：NPU 910B/950DT `±6%` 正弦+AR(1) DVFS 热漂移下的 `5,000` 次算子提交评测**（基线 `100.0 us`，硬件 Roofline `40.0 us`）

| 硬件计时与门控协议 | 错误提交率 `FCR (%)` | 原假设误放率 `FPR (%)` | 真实加速保留率 `TPR (%)` | 提交算子真实 `HAP` 净增 | 硬件上板运行节省率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Sequential_Naive_TTest`（先跑全基线再跑全候选） | `47.74%` | `15.49%` | `94.97%` | `+0.01063` | `0.00%` |
| `ABBA_L2Flush_PeekingTTest`（ABBA + 偷看 $t$ 检验） | `2.37%` | `0.45%` | `100.00%` | `+0.02049` | `14.62%` |
| **`ABBA_L2Flush_PACE`（ABBA + PACE 双向早停）** | **`0.00%`** | **`0.00%`** | **`100.00%`** | **`+0.02099`** | **`53.59%`** |
| **`ABBA_L2Flush_PACE_ADDIS`（全闭环多轮门控）** | **`0.00%`** | **`0.00%`** | **`100.00%`** | **`+0.02099`** | **`50.84%`** |

- 顺序基准测试（`Sequential_Naive_TTest`）在 `±6%` 热节流漂移下近半数提交均为热漂移假阳性（**`FCR = 47.74%`**），导致平均 `NPU-Bench HAP` 增益被腰斩（`+0.01063` vs `+0.02099`）。
- **`ABBA_L2Flush_PACE_ADDIS`** 在 `5,000` 次评测中实现 **`0.00%` 错误提交率** 与 **`100.00%` 真实加速捕获率**，同时通过早停淘汰慢算子直接节省 **`50.84% ~ 53.59%`** 的 NPU 硬件上板计时次数。

**表 3B：全栈量化 `Project V8` 流式样本外（`252` 交易日）准入与在线衰减熔断（`6,000` 候选因子评测）**
- **样本外准入实测 FDR**：**`0.00000`**（严格 $\le 0.05$），真实正交 Alpha 捕获率 **`100.00%`**；
- **回测交易日节省率**：**`74.21%`**（劣质因子在 ~25–45 个交易日内即触发反向鞅/EB-UCS 早停）；
- **`ADDIS` 零财富损耗丢弃率**：**`88.27%`** 的候选因子停止 $p$ 值 $> 0.50$，不消耗分毫在线显著性预算；
- **实盘衰减自动熔断（`OnsLiveDecayBreaker`）**：拥挤失效因子平均在 **`37.66`** 个交易日被自动熔断清退，而健康实盘因子的存活保持率达 **`100.00%`**。

---

## 4. 双栖接入指南：NPU 算子配置化与编译优化栈与全栈量化 `Project V8`

### 4.1 接入指南 ①：NPU 算子配置化与编译优化 / `KernelAgent` / `KernelTuner` / `NPU-Bench` 栈

#### （1）为什么必须采用 `ABBA` 四槽镜像交错（对比顺序执行与简单 `ABAB`）？
设单块 4 次上板发射槽位居中于 $t_0$：$s_1 = t_0 - \frac{3}{2}\Delta,\; s_2 = t_0 - \frac{1}{2}\Delta,\; s_3 = t_0 + \frac{1}{2}\Delta,\; s_4 = t_0 + \frac{3}{2}\Delta$。对光滑热漂移函数 $d(s) = d_0 + d_1(s - t_0) + \frac{1}{2}d_2(s - t_0)^2 + O(\Delta^3)$：
- 基线算子 `A`（槽位 $s_1, s_4$）均值漂移：$\frac{1}{2}\bigl(d(s_1) + d(s_4)\bigr) = d_0 + 0 \cdot d_1 + \frac{9}{8}d_2 \Delta^2$；
- 候选算子 `B`（槽位 $s_2, s_3$）均值漂移：$\frac{1}{2}\bigl(d(s_2) + d(s_3)\bigr) = d_0 + 0 \cdot d_1 + \frac{1}{8}d_2 \Delta^2$。  
零阶温差偏置 $d_0$ 与**一阶线性温升/降温斜率项 $d_1(s - t_0)$ 恒等归零**（对比之下，`ABAB` 仍残留 $-\frac{1}{2}d_1\Delta$ 一阶偏差，该性质已在 [`test_37`](./tests/test_pace_addis.py#L463-L484) 中精确验证）。每次发射前强制插入清大小等于二级缓存容量（`Ascend 910B` 192MB / `Ascend 950DT` 更大 LLC）的无依赖 `L2Flush` 算子，彻底消除跨次 L2 驻留污染。

#### （2）在 `PANKO`（`panko_harness.py`）与 `KernelAgent-CAKE` 演化环中的标准接入代码
在 NPU 算子自动调优工具链、`TorchAir/GE` 图融合搜索或 `CloudMatrix384 MC²` `tileCnt` 调优循环中，将原本固定跑满 `N=100` 次求均值的评测器直接替换为 [`AscendInterleavedBenchGate`](./src/dual_adapters.py#L171-L398)：

```python
from src import AscendInterleavedBenchGate, compute_cann_bench_hap

# 初始化NPU多轮演化门控：要求至少 +0.5% 真实硬件加速，+1.8% 为有价值加速目标，开启 ADDIS 无限轮保护
ascend_gate = AscendInterleavedBenchGate(
    min_speedup_margin=0.005,
    worthwhile_speedup_min=0.018,
    speedup_clip_scale=0.10,
    alpha=0.05,
    beta_futility=0.10,
    min_blocks=6,
    use_addis_fdr=True,
    addis_tau=0.50,
    addis_lam=0.25,
)

# 在 PANKO / KernelAgent-CAKE 单轮候选 Tiling 通过 AscendKernelGate 静态校验与 ulp 精度比对后：
target_alpha_j = ascend_gate.addis.peek_next_alpha()
ascend_gate.pace_gate.reset(accept_alpha_override=target_alpha_j)

for block_idx in range(65):
    # 真实NPU环境：在同一 ACL Stream 内按 A -> L2Flush -> B -> L2Flush -> B -> L2Flush -> A 采集 aclrtEventElapsedTime
    t_a1, t_b1, t_b2, t_a2 = run_acl_abba_l2_flushed_block(incumbent_op, candidate_op)
    bar_inc = 0.5 * (t_a1 + t_a2)
    bar_cand = 0.5 * (t_b1 + t_b2)
    rel_gain = (bar_inc - bar_cand) / max(bar_inc, 1e-9)
    state = ascend_gate.pace_gate.step_bounded_diff(rel_gain / ascend_gate.speedup_clip_scale)
    if state.status in ("COMMIT", "REJECT_FUTILITY"):
        break  # 慢算子在第 6~15 块直接熔断退出，节省 >50% NPU 独占机时！

fdr_step = ascend_gate.addis.step(ascend_gate.pace_gate.fwd_ons.anytime_p_value())
if fdr_step.rejected:
    hap_score = compute_cann_bench_hap(bar_cand, bar_inc, t_hw_roofline_us=40.0)
    commit_to_map_elites_archive(candidate_op, hap_score=hap_score)
```

---

### 4.2 接入指南 ②：全栈量化 `Project V8` 千因子正交挖掘与实盘衰减治理闭环

直接对齐 `Project V8` 架构升级（闭合 `录音 Q12, Q30, Q34, Q35, Q48`）：
1. **前置零损耗拦截（不触碰统计预算）**：候选 `ContractedSkillSpec` 先经 `verify_pcq_ir()` 验证无未来函数（`delta_lag_days <= 0` 且 `arrival_clock_hhmm <= 1500`），再经 `GapTicketSpec` 的 `Gate A` 验证 E-Graph 结构新颖度 $N_{\text{sem}} \ge 0.25$ 与千因子增量 QR 正交残差新颖度 $N_{\text{orth}} \ge 0.35$。不合规或代数克隆因子在 `< 1 ms` 内直接拦截，**绝不推进 `ADDIS` 步数**。
2. **流式 FWL 残差配对检验与零损耗在线 FDR**：对通过前置门控的候选，按时间顺序逐日喂入扣费后组合边际残差 IC / PnL 序列 $(u_{\text{pool}\cup\{\text{cand}\}, t},\, u_{\text{pool}, t})$。`PACE` 在无效候选上提前终止回测节省 `74%` 矩阵算力，输出 $p_j > 0.5$ 使 `ADDIS` 保持零财富损耗；对于每批次经 Cholesky `k-DPP` 筛选出的正交决赛圈候选，可调用 `audit_cohort_ebh(selected_only=True)` 执行任意相关结构下的批次 `e-BH` 复核。
3. **实盘拥挤衰减自动退池（`OnsLiveDecayBreaker`）**：因子入库后自动挂载专属反向 ONS 衰减监控器，逐日追踪实盘净残差收益，一旦衰减财富 $M_t^{\text{decay}} \ge 1/\alpha_{\text{decay}} = 20.0$ 立即触发原子级冻结退池（`RETIRED_DECAY`），同时严格保证对健康因子的误清退率 $\le 5\%$。

```python
from src import ContractedSkillSpec, GapTicketSpec, QuantV8InfiniteDiscoveryGate

v8_gate = QuantV8InfiniteDiscoveryGate(
    fdr_alpha=0.05,
    pace_alpha=0.05,
    pace_beta_futility=0.10,
    ic_scale_b=0.06,
    delta_ic_margin=0.0,
    delta_ic_min=0.005,
    min_eval_days=20,
    addis_tau=0.50,
    addis_lam=0.25,
    decay_alpha=0.05,
)

# 1. 准入评估：绑定 PCQ-IR 静态契约与千因子残差切片 GapTicket
record = v8_gate.evaluate_candidate(
    candidate_id="V8_SheafCurl_OrderImbalance_15m",
    cand_daily_ic=oos_pool_plus_cand_net_ic,  # T=252 流式样本外净残差 IC
    inc_daily_ic=oos_incumbent_pool_net_ic,
    skill=ContractedSkillSpec(
        skill_id="Skill_SheafCurl_15m",
        delta_lag_days=0,
        arrival_clock_hhmm=1500,
        unit_dim=(0, 0, 0, 1),
        adj_lattice="DIMLESS",
    ),
    ticket=GapTicketSpec(
        ticket_id="Gap_2026Q4_ChiQuakeHigh",
        target_residual_slice="HighQuake_MidCap_Afternoon",
        fwl_subspace_novelty=0.89,
        egraph_structural_novelty=0.84,
    ),
)

# 2. 实盘期逐日监控拥挤度与 Alpha 衰减：自动熔断失效因子
if record.admitted_to_pool:
    retired, retire_day, decay_wealth = v8_gate.monitor_live_factor(
        candidate_id=record.candidate_id,
        live_daily_residual_ic=live_post_admission_net_ic_stream,
    )
```
