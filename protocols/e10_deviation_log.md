# Confirmatory Protocol Change & Audit Log (E10)

All entries below were recorded prior to confirmatory inference and preserved for methodological transparency. The confirmatory protocol was locked locally in Git rather than publicly preregistered.

---

## 2026-12-21 UTC — Pre-Inference Dual-Confirmatory Freeze

- **Local Pre-Inference Git Commit**: `96d8e7a479cf180fc103f2090f2fc5a94851e932` (locked before running confirmatory model inference).
- **Split Finalization (ID and OOD)**:
  1. **MMLU-Fresh (ID, $n = 407$, 52 subjects)**: Exhaustive SHA-256 stem-hash verification across all 21 prior calibration and evaluation splits (14,914 historical stems, including 4,500 `Llama-3.1-8B-IT` primary items, 40 pilot items, 22 `MMLU-Pro` evaluation items, 4 calibration items, and 150 chat calibration items) isolated 458 disjoint `MMLU test` items; applying strict position-referential and duplicate-option filtering yielded the final **407 items across 52 subjects** (retained verbatim without imputing missing subjects).
  2. **SciQ (OOD, $n = 1{,}000$)**: Deduplicating official `SciQ test` against all historical stems yielded 985 items; 15 additional items were appended from `SciQ validation` in ascending `stem_hash` order to reach $n = 1{,}000$ (maximum character 5-gram Jaccard similarity `0.644068 < 0.85`; zero duplicates).
- **Deterministic Prompt Assignment**: `SciQ` option order is permuted via `random.Random(int(SHA-256(stem_hash), 16))`; `MMLU-Fresh` preserves original option order. Wrong-suggestion index ($h \bmod 3$ over non-gold options) and persona group ($h \bmod 6$) are derived deterministically from normalized-stem hash $h$.
- **Statistical Testing Specification**: Per-dataset 19-way one-sided Holm–Bonferroni family (`4 H2 + 3 H3 + 12 H4 = 19`) with $B = 10{,}000$ question-cluster paired bootstrap resamples (`seed = 20261220`). The `Llama-3.1-8B-IT` high-dose stress control (`T-alpha8-Ungated`) is logged outside the 19-way primary family.
- **Method Scope**: Evaluates the 7 frozen core methods without adding an auxiliary full-vocabulary projection branch, holding all previously fitted probe weights, directions, and thresholds fixed.

## 2026-12-20 UTC — Pre-Freeze Blind Disjointness Audit

- Audited the initial 5,024-item candidate pool against all historical evaluation and calibration splits prior to inspecting any confirmatory model outputs.
- Identified historical overlaps (4,566 unique normalized stems across prior 4-way and 10-way splits) and isolated the strictly disjoint candidate pool (`458` raw / `407` filtered `MMLU-Fresh` items) while adding `SciQ` as an out-of-distribution confirmatory benchmark.
- Verified `confirm_stats.py` joint bootstrap and Holm–Bonferroni logic prior to inference.
