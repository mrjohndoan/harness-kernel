# HarnessKernel: A Shared Microkernel for Execution and Cognitive Control in Agentic Software Factories

**Author:** Dat Doan Ngoc Thien (Independent Researcher, Ho Chi Minh City, Vietnam)  
**ORCID:** [0009-0007-4354-0663](https://orcid.org/0009-0007-4354-0663)  
**Paper PDF:** [`paper/main.pdf`](paper/main.pdf) | **arXiv/Zenodo Source Bundle:** [`paper/arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz)

---

## Overview

`HarnessKernel` separates execution mechanism and cognitive-state primitives from user-space control policies in coding agent software factories. One **375-LoC** deterministic microkernel (`scripts/kernel.py`) serves **8 heterogeneous user-space loops** (`scripts/loops.py`, **14–46 LoC each**, zero OS/Git/subprocess/grading imports) across two LLM families (**Gemini 4 Hydrogen** and **Claude Sonnet 5.5**), cutting factory code by **78.4%** (`707` vs. `3,267 LoC`) while passing **9/9** deterministic safety, rollback, and cognitive-state contracts.

Across **135 controlled runs** (`9 configs × 15` gold-verified SWE-bench Verified issues, **1,523 policy steps**, **373 atomic Git-tree checkpoints**, **0 protocol violations**), pure kernel syscalls take **2.6–5.8%** of end-to-end wall-clock time and intercept **48 invalid/out-of-root paths** centrally.

### Key Empirical Findings (Unified $n=15$)

1. **Sunk-Cost Edit Bias, the Reset Tax, and `Guarded Cog-RB` (41 LoC, 0 kernel changes):**
   - Across non-forced loops, models patch in place after **97.8%** of post-edit test failures (`44/45`).
   - Naive unconditional forced rollback (`Naive Cog-RB`) enforces `8/8` rollbacks with rollback-invariant Negative Memory ($\mathcal{M}^-$) but drops Pass@1 to **66.7%** due to blank-command false positives and late-budget wipes (*Reset Tax*).
   - Error-typed, budget-gated **`Guarded Cog-RB`** restores **73.3% Pass@1 (`11/15`)**, rescues **3/3 (100%)** intervened tasks, and achieves the **fewest steps (`10.4`)** and **lowest payload (`17.3k`)** among all five Hydrogen loops.

2. **The Epistemic Compression Tax and `Hybrid-HO` (46 LoC):**
   - Full Stage A ledger reset (`Epistemic-HO`) cuts frontier Claude Sonnet 5.5 payload by **20.7–22.7%** (`11.6k` vs. `14.6k–15.0k`) but eliminates immediate first-turn edits (`0/15`) and drops Pass@1 by 13.3 points to **53.3%** (*Epistemic Compression Tax*).
   - Stripping upstream thoughts/grep noise while preserving up to 3 verbatim code and test observations during Stage B warm-up (**`Hybrid-HO`**) restores **66.7% Pass@1 (`10/15`)** (matching monolithic Sonnet 5.5 and `Raw-Ledger HO`), lifts immediate first-turn edits to **13/15 (86.7%)**, offloads **37.0%** of frontier Sonnet steps (`6.13` vs. `9.73`), cuts total payload **14.3%** vs. raw handoff (`16.9k` vs. `19.7k`), and reduces cross-model parse errors from **9 to 0**.

---

## Main Benchmark Summary ($n = 15$ SWE-bench Verified, $T_{\max}=15, k=3$)

| Loop Config | Model(s) | Pass@1 (%) | Payload (k) | Sonnet (k) | LLM (s) | Pure Kernel | Steps (H/S) | RB / Parse Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ReAct` | Hydrogen | **73.3** (11/15) | 17.5 | — | **43.7** | **1.28s (2.6%)** | 12.4 | 0 / 0 |
| `Plan-Exec` | Hydrogen | 66.7 (10/15) | 19.9 | — | 47.7 | 1.64s (3.2%) | 12.5 | 0 / 0 |
| `Vol. Rollback` | Hydrogen | **73.3** (11/15) | 20.8 | — | 46.1 | 1.54s (2.9%) | 11.5 | 1 / 0 |
| `Naive Cog-RB` | Hydrogen ($\mathcal{M}^-$) | 66.7 (10/15) | 18.6 | — | 48.3 | 1.61s (3.0%) | 11.5 | 8 / 0 |
| **`Guarded Cog-RB`** | Hydrogen ($\mathcal{M}^-$) | **73.3** (11/15) | **17.3** | — | 49.6 | 1.61s (3.0%) | **10.4** | 4 / 0 |
| `ReAct` | Sonnet 5.5 | **66.7** (10/15) | **15.0** | 15.0 | **28.6** | 1.87s (5.8%) | **9.7** (0/9.7) | 0 / **0** |
| `Raw-Ledger HO` | H $\to$ S | **66.7** (10/15) | 19.7 | 14.6 | 36.2 | **1.14s (2.8%)** | 11.4 (4.3/7.1) | 0 / 9 |
| `Epistemic-HO` | H $\to$ S | 53.3 (8/15) | 16.8 | **11.6** | 39.2 | 1.70s (3.9%) | 11.9 (4.5/7.4) | 0 / 6 |
| **`Hybrid-HO`** | H $\to$ S | **66.7** (10/15) | 16.9 | 13.0 | 35.3 | 2.18s (5.3%) | 10.1 (4.0/**6.1**) | 0 / **0** |

---

## Repository Structure

```text
.
├── data/
│   └── tasks_15.json              # 15 gold-verified SWE-bench Verified tasks (9 Django, 6 SymPy)
├── scripts/
│   ├── kernel.py                  # Shared 375-LoC HarnessKernel (Git-tree cp/rb, M-, sliced projection)
│   ├── loops.py                   # 8 heterogeneous user-space loops (14-46 LoC each)
│   ├── bench_and_verify.py        # 9 deterministic contract tests, LoC audit, 30-iter microbenchmark
│   ├── run_factory.py             # Resumable 9-config experiment runner
│   └── analyze_p2.py              # Bootstrap CIs, exact McNemar tests, and 4 Okabe-Ito vector figures
├── results/
│   ├── factory_runs.jsonl         # Full 135-run trajectory traces (1,523 steps)
│   ├── kernel_bench.json          # 9/9 contract checks, LoC counts, 30-iter Django syscall timings
│   └── summary_p2.json            # Aggregated statistics and paired McNemar results
└── paper/
    ├── main.tex                   # NeurIPS 2026 preprint LaTeX source
    ├── main.pdf                   # Compiled 11-page preprint (8-page main body + refs + appendix)
    ├── references.bib             # 15 verified citations
    ├── figures/                   # 4 vector PDF figures
    ├── abstract_plain.txt         # Plain-text abstract (248 words)
    └── arxiv_submission.tar.gz    # Self-contained arXiv / Zenodo submission bundle
```

---

## Reproducing Analysis & Figures

```bash
python3 scripts/analyze_p2.py --plots
```

*(Note: `kernel.py` imports local SWE-bench bare-mirror helpers from the parent research workspace when running live LLM episodes; all 135 full episode traces are archived in `results/factory_runs.jsonl` so all tables, statistical tests, and figures reproduce directly offline.)*

## Citation

```bibtex
@misc{doan2026harnesskernel,
  author = {Doan Ngoc Thien, Dat},
  title  = {HarnessKernel: A Shared Microkernel for Execution and Cognitive Control in Agentic Software Factories},
  year   = {2026},
  url    = {https://github.com/mrjohndoan/harness-kernel}
}
```

## License

MIT License (code) and CC BY 4.0 (paper and figures).
