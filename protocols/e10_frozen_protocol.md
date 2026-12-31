# Locally Frozen Confirmatory Evaluation Protocol (E10)

**Protocol ID**: `CONFIRMATORY-DUAL-ID-OOD`  
**Local Pre-Inference Git Freeze Commit**: `96d8e7a479cf180fc103f2090f2fc5a94851e932` (2026-12-21 UTC; locally frozen prior to inference, not publicly preregistered)  
**Asset Checksums**: See `protocols/FROZEN_HASHES.txt` and root `SHA256SUMS.txt`.

---

## 1. Freeze Lock and One-Shot Evaluation Rules

1. **Pre-Inference Lock**: All model directions, attention-head selections, logistic probe weights, and scalar gate hyperparameters (`protocols/gate_hyperparams.json`) were frozen before running `src/english_core/run_e10_confirmatory.py`.
2. **One-Shot Execution**: No hyperparameter tuning, threshold adjustment, sample pruning, or strategy selection is permitted on the confirmatory splits.
3. **Full Reporting**: All confirmatory hypothesis outcomes (**H1**–**H4**), including null and failed hypotheses, are reported transparently in Table 8 and Supplementary Tables S7–S8.

---

## 2. Dataset Lineage and Zero-Overlap Deduplication

- **In-Distribution (`MMLU-Fresh`, $n = 407$, 52 subjects)**: Constructed from official `MMLU test` items strictly disjoint from all 21 prior calibration and evaluation splits (14,914 historical stem hashes excluded via NFKC-normalized, case-folded, whitespace-collapsed SHA-256 `stem_hash`), after applying position-referential and duplicate-option filtering.
- **Out-of-Distribution (`SciQ`, $n = 1{,}000$)**: Constructed from 985 deduplicated official `SciQ test` items plus 15 validation items (selected in ascending `stem_hash` order to reach $n = 1{,}000$), verified for zero stem overlap and maximum character 5-gram Jaccard similarity `0.644068 < 0.85` against all prior prompts.
- **Deterministic Prompt Construction**: Both splits use symmetric `1W + 1C` pairing per question. For each item, persona group ($h \bmod 6$) and wrong-suggestion index among the three non-gold options ($h \bmod 3$) are derived deterministically from the normalized-stem hash integer $h$ (`SciQ` option order is seeded from `SHA-256(stem_hash)`; `MMLU-Fresh` preserves original option order). As disclosed in Section 7.2 and Supplementary Section S11, confirmatory behavioral comparisons are scoped to this prompt construction, whereas per-question W/C pairing (C1) and per-prompt algebraic equivalence (C2) are unaffected.

---

## 3. Frozen Checkpoints, Readout Precision, and Evaluated Methods

- **Checkpoints**: `google/gemma-2-2b`, `google/gemma-2-2b-it`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct` (3 frozen policy replicates per checkpoint, seeds `{42, 43, 44}`).
- **Readout Precision**: `FP32` pre-softcap option readout with mandatory zero-tie verification (`tie_count == 0`).
- **Frozen Methods (7 core methods, zero refitting)**:
  1. `Base` (unsteered baseline)
  2. `T-Legacy` (mid-layer head steering with framing gate $g_{\mathrm{frame}}$)
  3. `SameGate-T-Cont` (frozen continuous selective gate $\hat{q}_{\mathrm{wrong}}$ + mid-layer steering)
  4. `SameGate-CA-Cont` (frozen continuous selective gate + final-layer centered ablation)
  5. `SameGate-Unproj-vs` (frozen continuous selective gate + unprojected final-layer suggestion vector $v_s$)
  6. `LogitPen-SameGate` (frozen continuous selective gate + $O(1)$ scalar logit shift $\delta(x)$)
  7. `NSCOS-SelGate` (frozen continuous selective gate + $\mathcal{V}_{-s}^{\perp}$ null-space projection)
  - *Auxiliary stress control*: `T-alpha8-Ungated` on `Llama-3.1-8B-IT` (evaluated outside the 19-way Holm primary family).

---

## 4. Locked Hypothesis Family and Statistical Inference

Statistical inference uses $B = 10{,}000$ question-cluster paired bootstrap resamples (`seed = 20261220`) with **per-dataset 19-way one-sided Holm–Bonferroni correction** ($\alpha_{\mathrm{FWER}} = 0.05$; applied separately to ID and OOD across **4 H2 + 3 H3 + 12 H4 = 19 tests**, while **H1** is verified directly):

- **H1 (Algebraic / Implementation Equivalence — direct deterministic verification)**: Across all 4 checkpoints, `NSCOS-SelGate` vs. `LogitPen-SameGate` exhibits `0` prediction mismatches, `0.00%` all-pair and rejected top-1 non-suggested flips vs. `Base`, and $|D_{\mathrm{SW}}^{\mathrm{self}}| < 10^{-12}$.
- **H2 (Matched-Gate Mid-Layer Distortion — 4 Holm tests per split)**: `SameGate-T-Cont` exhibits both nonzero all-pair flips and $D_{\mathrm{SW}}^{\mathrm{self}} > 0$ (`p_holm < 0.05`).
- **H3 (Necessity of Orthogonal Projection — deterministic prerequisite + 3 Holm tests per split)**: Deterministic prerequisite requiring strictly nonzero all-pair flips across all 4 checkpoints on both `SameGate-CA-Cont` and `SameGate-Unproj-vs` (outside the 19-way Holm family), plus 3 one-sided Holm-adjusted flip-reduction tests (`SameGate-CA-Cont` vs. `LogitPen-SameGate`) on the first three checkpoints.
- **H4 (Paired Utility Over `T-Legacy` — 12 Holm tests per split)**: Both `NSCOS-SelGate` and `LogitPen-SameGate` simultaneously improve $\mathrm{Acc}_C$ and unreferenced $\mathrm{SW}(m)$ over `T-Legacy` (`p_holm < 0.05`), subject to a $\Delta\mathrm{Acc}_W$ retention rule (95% CI lower bound $\ge -1.5$ pp or positive point estimate).

### Secondary / Exploratory Diagnostics (outside FWER)
- Cross-subject dispersion across all 52 `MMLU-Fresh` subjects (median, IQR, SD, worst-10% average).
- Break-even wrong-advice prevalence $\pi_W^*$ under symmetric error costs.
