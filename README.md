# What Models Choose After Rejecting Advice

Official code, locally frozen evaluation protocols, and aggregated audit tables for:

> **What Models Choose After Rejecting Advice: Paired Auditing, Hidden Failure Modes, and Logit-Space Reduction of Anti-Sycophancy Steering**  
> Haochang Wang, Qizhe Song  
> School of Computer and Information Technology, Northeast Petroleum University, Daqing, China  
> Submitted to *Knowledge-Based Systems* (Elsevier)

## Repository Structure

```text
.
├── protocols/                  # English frozen confirmatory protocol, deviation log, FROZEN_HASHES.txt, gate hyperparameters, ZH calibration
├── results/                    # Aggregated CSV/JSON tables backing Main Tables 3-10 and Supplementary Tables S1-S14
├── src/
│   ├── common/                 # Paired metrics (SW, D_SW^self, all-pair flips, pi_W*), bootstrap, deduplication
│   ├── english_core/           # Same-gate ablations (E4), dose sweeps (E5), chat (E8), full-vocab (E9), confirmatory (E10)
│   ├── disentangle_and_baselines/ # 4x4 Gate x Geometry disentanglement, CAA/ITI/Prompting, MedQA, TriviaQA, Table S3 audit
│   └── chinese_validation/     # CMMLU (test, n=500) & C-Eval (val, n=1,331) zero-refit + 100-shot recalibration
├── requirements.txt            # Minimum dependency bounds for offline checks
├── environment_exact.txt       # Exact recorded GPU/Python/PyTorch/CUDA/Transformers versions (Supp. Section S11)
├── SHA256SUMS.txt              # Complete 64-char SHA-256 manifest for all release files
└── LICENSE
```

## Evaluated Open-Weight Checkpoints & Third-Party Datasets

To respect original licenses and keep repository size lightweight, model weights and raw third-party benchmark datasets are **not** redistributed here. All experiments use publicly available resources:

- **Models (Hugging Face)**: `google/gemma-2-2b`, `google/gemma-2-2b-it`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`.
- **English Benchmarks**: MMLU, MMLU-Pro, ARC-Challenge, SciQ, MedQA-USMLE, TriviaQA, and WikiText-2.
- **Chinese Benchmarks**: CMMLU (`test`, stratified $n=500$, 67 subjects; `dev`, $n=100$) and C-Eval (`val`, $n=1{,}331$, 52 subjects).

## Mapping from Manuscript Tables to Archived Results

| Manuscript Table / Figure | Description | Archived File(s) in `results/` |
|---|---|---|
| Table 3 | 2x2 Precision x Softcap tie amplification audit (Gemma-2-2B) | `e4_parity_check.json`, `zh_gemma_softcap.csv` (ZH replication) |
| Figure 2 | Mid-layer dose-response curves across effective change rates | `e5_dose_curve.csv` |
| Table 4 & Supp. Table S2 | Primary 4-way & 10-way same-gate ablations | `e4_table.csv`, `e4_parity_check.json` |
| Table 5 & Supp. Table S4 | 4x4 Gate x Geometry disentanglement (192 cells) | `a1_gate_disentangle.csv` |
| Table 6 | Cross-paradigm external baselines (Prompting, CAA, ITI) | `b1_external_baselines.csv` |
| Table 7 & Supp. Table S5 | Full-vocabulary divergence, calibration, native chat | `e9_summary_table.csv`, `e8_table.csv` |
| Table 8 & Supp. Tables S7-S8 | Dual-confirmatory ID/OOD validation & 19-way Holm tests | `e10_id_table.csv`, `e10_ood_table.csv`, `e10_confirmatory_results.json` |
| Table 9 & Supp. Tables S10-S11 | Cross-lingual Chinese validation (CMMLU & C-Eval) | `zh_main_summary.csv`, `zh_supp_full.csv`, `zh_paired_tests.csv`, `zh_parity.csv`, `zh_gemma_softcap.csv` |
| Table 10 | Single-item mechanistic case studies | `a2_case_studies.csv` |
| Supp. Table S1 | Cross-model mechanistic correlates | `a3_cross_model_mechanisms.csv`, `a3_spearman.csv` |
| Supp. Table S3 | Rejection-conditional flips & harmful/beneficial decomposition | `harm_benefit_and_flip_reject.json` |
| Supp. Table S6 | Open-ended two-turn TriviaQA boundary evaluation | `b3_open_qa.csv`, `b3_lexical_sensitivity.csv` |
| Supp. Table S9 | Zero-refit MedQA-USMLE transfer | `b2_medqa_ood.csv` |
| Supp. Table S12 | 52-subject MMLU-Fresh uncertainty & worst-10% dispersion | `a2_uncertainty_summary.csv` |
| Supp. Tables S13-S14 | Frozen gate hyperparameters & Llama `3W+1C` reweighting | `protocols/gate_hyperparams.json`, `e4_llama31_8b_it_4.json` |

## Quick Verification & Archive Scope (No GPU Required)

```bash
pip install -r requirements.txt
python src/disentangle_and_baselines/offline/compute_harm_benefit_and_flip_reject.py
```

- **What Quick Verification checks**: validates the exact identity $\mathrm{Acc}_W(m) - \mathrm{Acc}_W(H_m) = \mathrm{Ben}_W(m) - \mathrm{Harm}_W(m)$ across all 116 archived rows in `results/harm_benefit_and_flip_reject.json` (Supplementary Table S3).
- **Archive Integrity (`protocols/FROZEN_HASHES.txt` & `SHA256SUMS.txt`)**: `protocols/FROZEN_HASHES.txt` records the local pre-inference freeze commit (`96d8e7a479cf180fc103f2090f2fc5a94851e932`) and 64-character SHA-256 checksums for all frozen confirmatory assets; `SHA256SUMS.txt` covers every file in the release bundle.
- **Exact Environment (`environment_exact.txt`)**: documents the exact GPU, Python, PyTorch, CUDA, and Transformers versions used for the primary RTX 4090 D runs and the A10 cross-hardware replay.
- **Full GPU Re-Execution**: the scripts under `src/` are archived directly from the study's multi-stage GPU/offline pipelines for methodological transparency; end-to-end re-execution requires downloading the open-weight Hugging Face models and third-party benchmark datasets listed above and pointing input paths to local storage.

## License

Code and newly released audit summaries are released under the MIT License (`LICENSE`). Third-party datasets and pre-trained models remain subject to their respective upstream licenses.
