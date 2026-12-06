# RSI-Quant-Lab: Frontier Recursive Self-Improvement Reproduction Suite

From-scratch, self-contained implementations and controlled ablation benchmarks of **20 frontier papers (2018–2026)** across statistical acceptance gating, constrained Bayesian optimization, GFlowNet + k-DPP diversity, heavy-tailed tree search, C++17 algebraic superoptimization, MoE RLVR + adversarial process critics, and bilevel closed-loop self-improvement — verified by **315/315 unit tests** and a **SHA-256 Merkle-sealed manifest**.

Built with **pure Python + PyTorch + NumPy + standard C++17 (`-O3 -mavx2`)**, with **zero external ML/optimization framework dependencies** (no `scipy`, `sklearn`, `optuna`, or `pandas`).

---

## Architecture Overview

```mermaid
flowchart LR
    M7["Mod 7: Bilevel & Closed-Loop RSI<br/>LLM-SR · LaSR · DGM+RRSI · RD-Agent(Q)"] --> M2["Mod 2: Constrained World-Model BO<br/>K-Search · BaCO · HEBO · ROLLER · Welder"]
    M7 --> M3["Mod 3: Diverse DAG Generation<br/>SubTB(lambda) GFlowNet · AlphaSAGE · k-DPP"]
    M2 --> M4["Mod 4: Heavy-Tailed Tree Search & Memory<br/>AB-MCTS · QoMax-SDA · ShinkaEvolve · SAGE ATU"]
    M3 --> M5["Mod 5: Algebraic Superoptimization<br/>Mirage C++17 F_p · EggMind · BOCA"]
    M4 --> M6["Mod 6: RLVR & Process Verification<br/>Dr.GRPO · GSPO · Kevin · ATRL · SPC · Trace"]
    M5 --> M1["Mod 1: Anytime-Valid Acceptance Gate<br/>PACE · ADDIS · ONS Betting Martingale · e-BH"]
    M6 --> M1
    M1 -->|"Certified Discoveries & Rejections"| M7
```

---

## The 7 Frontier RSI Modules (315/315 Unit Tests)

| Module | Reproduced Papers & Algorithms | Key Empirical Results (see each `artifacts/report.json`) | Unit Tests |
| :--- | :--- | :--- | :---: |
| [`mod1_pace_addis_accept_gate`](mod1_pace_addis_accept_gate) | **PACE** (`arXiv:2606.08106`) · **ADDIS** (`NeurIPS'19`) · **ONS Betting Martingale** · **e-BH / e-LOND** | False commit rate cut **`71.51% -> 4.12%`** (`-39.2%` eval samples); 10k-step online FDR late power **`0% (Bonf) / 59.5% (LORD++) -> 92.6%–99.6%`**; thermal-drift false speedups **`47.74% -> 0.00%`** | **46 / 46** |
| [`mod2_ksearch_baco_hebo_panko`](mod2_ksearch_baco_hebo_panko) | **K-Search** (`arXiv:2602.19128`) · **BaCO** (`ASPLOS'23`) · **HEBO** (`JAIR'22`) · **ROLLER** (`OSDI'22`) · **Welder** (`OSDI'23`) | Eliminates naive `93.11%` divisibility waste via `L1_MULTS` (`0.00%` invalid); `2.40 ms` warm-start seeds; removes `1e12` penalty cliff distortion (`80.12 -> 65.89 us`, `HAP=0.9536`) | **45 / 45** |
| [`mod3_subtb_gflownet_dpp_diversity`](mod3_subtb_gflownet_dpp_diversity) | **SubTB(lambda) GFlowNet** (`ICML'23`) · **AlphaSAGE** (`ICLR'26`) · **AlphaGen** (`KDD'23`) · **Fast Greedy k-DPP** (`NeurIPS'18`) | Canonical 8-mode DAG benchmark: PPO collapses to `1/8` (`TV=0.9055`), naive MaxEnt exhibits `5.04x` path-multiplicity bias, `SubTB(0.9)` recovers **`8/8`** (`TV=0.0381`); `k-DPP` selects `32/4,096` in `12.0 ms` (cond **`1908.7 -> 2.07`**) | **46 / 46** |
| [`mod4_abmcts_qomax_sage_memory`](mod4_abmcts_qomax_sage_memory) | **AB-MCTS** (`arXiv:2503.04412`) · **QoMax-SDA** (`AISTATS'22`) · **ShinkaEvolve** (`arXiv:2509.19349`) · **SAGE** (`arXiv:2609.35568`) · **ASCENDEVOLVE** (`arXiv:2610.27588`) | Heavy-tailed breakthrough discovery rate: UCT `15.0%`, PW-MCTS `29.5%` -> `AB-MCTS + QoMax-SDA` **`86.0%`**; `SAGE ATU` evicts **`100%`** superstitious prompts (`-80.5%–92.8%` tokens) | **46 / 46** |
| [`mod5_mirage_eggmind_boca_superopt`](mod5_mirage_eggmind_boca_superopt) | **Mirage** (`OSDI'25`, C++17 AVX2 dual-prime $\mathbb{F}_p$) · **EggMind** (`arXiv:2604.17364`) · **BOCA** (`ICSE'21`) | C++17 AVX2 **`28,977` graphs/s** (`95.3x` faster than Python); `5,000` disguised ASTs deduplicated in `172.5 ms`; `50` tensor muGraph pairs with `0` FP / `0` FN; `EggMind` `-97.58%` memory; `BOCA` 120-switch **`7.81x`** speedup | **44 / 44** |
| [`mod6_rlvr_kevin_atrl_azr_spc`](mod6_rlvr_kevin_atrl_azr_spc) | **Dr.GRPO** · **GSPO (MoE)** · **Kevin** (`arXiv:2507.11948`) · **ATRL** (`arXiv:2610.23950`) · **SPC** (`NeurIPS'25`) · **Trace** (`NeurIPS'24`) · **Alpa/DistServe/FLUX** | Sparse MoE off-policy ratio variance reduced **`11.46x`**, eliminates `+12.2` token length inflation, solve rate **`6.25% -> 25.0%`**; `SPC` 3-round self-play reaches **`100%`** subtle-bug localization; disaggregated solver **`2.655x`** geomean goodput | **46 / 46** |
| [`mod7_bilevel_dgm_rdagent_closed_loop`](mod7_bilevel_dgm_rdagent_closed_loop) | **LLM-SR** (`ICLR'25 Oral`) · **LaSR** (`NeurIPS'24`) · **Darwin Godel Machine** (`arXiv:2505.22954`) · **RRSI** (`arXiv:2609.24972`) · **RD-Agent(Q)** (`NeurIPS'25`) · **EVOQUANT** (`arXiv:2607.12455`) | Bilevel L-BFGS lifts validation $R^2$ from `-0.23` to **`0.9136`**; `DGM + RRSI` valley-crossing **`0% -> 45.0%`** with `-20.8%` LOC; `RD-Agent(Q)` co-optimization improves **`+367.3%`** over single-sided search | **42 / 42** |

Each module includes:
- `src/`: clean, dependency-free algorithm implementations + dual-domain adapters (accelerator kernel autotuning & quantitative orthogonal alpha discovery)
- `tests/`: comprehensive `unittest` suite (`42–46` tests per module)
- `run_benchmarks.py`: deterministic seed-locked experiment runner regenerating `artifacts/report.json`
- `DEEP_DIVE_MASTERY.md`: detailed mathematical & engineering derivations

---

## Quickstart & Verification

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

> **Optional C++17 Toolchain**: Modules 3 and 5 compile native C++17 shared libraries on demand via `g++` (`-std=c++17 -O3 -mavx2`). Ensure `g++` is on your `PATH` (or set `MINGW_BIN_DIR` on Windows).

### 2. Run Full Suite & Merkle-Sealed Verification

```bash
python run_all_reproductions_and_seal.py
```

This executes isolated `unittest` discovery across all 7 modules, verifies zero test failures/errors and zero report gaps, cleans transient C++ build artifacts, and computes a deterministic SHA-256 Merkle root over all tracked source and artifact files in [`SEALED_REPRODUCTION_MANIFEST.json`](SEALED_REPRODUCTION_MANIFEST.json):

- **Modules verified**: `7 / 7`
- **Total unit tests executed**: `315 / 315` passing (`0` failures, `0` errors)
- **Sealed manifest**: [`SEALED_REPRODUCTION_MANIFEST.json`](SEALED_REPRODUCTION_MANIFEST.json)

You can also run any individual module directly with `unittest` (zero extra test-runner dependencies):

```bash
cd mod1_pace_addis_accept_gate && python -m unittest discover -s tests -v
```

---

## Scope & Claim Boundaries

- **Self-contained research reproductions**: All 7 modules implement the reproduced mathematical algorithms and analytical/synthetic benchmark simulators from scratch using fixed random seeds, with no external proprietary datasets, precompiled binaries, or production hardware dependencies.
- **Reported metrics**: Every quantitative figure in the summary table corresponds directly to the deterministic outputs recorded in each module's `artifacts/report.json` and verified by the 315-test suite.
- **License**: Released under the [MIT License](LICENSE).
