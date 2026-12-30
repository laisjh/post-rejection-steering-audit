# E10 预注册冻结协议（Pre-Registration & Freeze Protocol）

**协议编号**：`V7-E10-CONFIRMATORY-MMLU5024`  
**对应任务**：在从未审视过的 5,024 题 `Reserved MMLU Pool` 上执行一次性确认性评估（One-Shot Fresh Confirmatory Evaluation）  
**核心目的**：彻底消除审稿意见 **M6（探索性留出集复用与无公开预注册）**，为 V7 最终主线提供严格防泄漏、控制族错误率（FWER）的独立统计证据。

---

## 1. 冻结锁与反窥视铁律（Freeze Lock & Zero-Peeking Rule）

1. **执行前置门控**：本协议**必须且只能**在 E4、E5、E8、E9 全部完成、路线 A/B 最终锁定且所有模型超参冻结之后执行。
2. **代码与超参先冻结、后解锁数据**：
   - 在运行 `v7_exp/e10/run_e10_confirmatory.py` 之前，必须先对本协议文件、推理脚本、门控参数文件（`gate_hyperparams.json`）及方向向量文件计算 **64 位 SHA-256** 并提交至 Git（或匿名时间戳仓库），填入下表：
   
   | 冻结资产 | 文件路径 | 64 位 SHA-256（运行前填写） | 冻结时间（UTC） |
   | :--- | :--- | :--- | :--- |
   | 本预注册协议 | `v7_exp/e10/V7_E10_preregistration_protocol.md` | `<PENDING_FREEZE_HASH>` | `<YYYY-MM-DDTHH:MM:SSZ>` |
   | 确认性运行脚本 | `v7_exp/e10/run_e10_confirmatory.py` | `<PENDING_FREEZE_HASH>` | `<YYYY-MM-DDTHH:MM:SSZ>` |
   | 冻结门控与探针 | `v7_exp/e4/gate_hyperparams.json` + 探针权重 | `<PENDING_FREEZE_HASH>` | `<YYYY-MM-DDTHH:MM:SSZ>` |
   | 冻结中层方向/头 | 各模型冻结 `heads` 与 `directions` 资产 | `<PENDING_FREEZE_HASH>` | `<YYYY-MM-DDTHH:MM:SSZ>` |

3. **一次性执行原则（One-Shot Rule）**：
   - 严禁在 `Reserved MMLU Pool` 上做任何超参微调、阈值调整、样本剔除或策略筛选。
   - 若因硬件中断或程序崩溃需重跑，仅允许在**零代码、零超参修改**前提下续跑，并记录日志。
   - 无论结果支持或反驳预设假设，**必须如实报告全部主假设检验结果**，不得事后隐藏或重定义指标。

---

## 2. 数据血缘与零重叠校验契约（Data Lineage & Disjointness Contract）

### 2.1 候选池来源
- 来源：`MMLU test`（14,042 原始行）经 V6 既定清洗管线（剔除 6,214 历史哈希匹配项、69 重复题干、14 重复选项、980 位置指代题后剩余 8,862 合格题，再扣除 Stage 5、E2 及 `dev_cal`）后留存的 **5,024 题 `Reserved MMLU Pool`**。

### 2.2 启动前四重强制校验（`python -O` 安全，严禁 `assert`）
脚本启动时必须使用显式 `check(cond, msg, exc_cls=ProtocolFailureError)` 完成以下 4 项检查并落盘 `v7_exp/e10/e10_disjoint_audit.json`：
1. **题干哈希零重叠**：计算规范化题干（去首尾空白、统一小写与单空格）的 64 位 SHA-256 `stem_hash`，校验 `Reserved MMLU Pool` 与以下**全部历史划分**交集为空（`|intersection| == 0`）：
   - Pre-Stage 1 拟合池（2,234 题）
   - Stage 1 Validation（200 题）与 Stage 1 Test（1,000 题）
   - Stage 5 Pilot（40 题）与 Primary（2,200 题）
   - E2 各模型评估集（含 Llama 4,500 题、Qwen 2,000 题及任何历史抽样子集）
   - `NSCOS dev_cal`（200 题 + 40 pilot）与 V7 E8 `dev_chat_cal`（150 题）
2. **池内无重复**：池内 `stem_hash` 与 `(stem_hash, choices_hash)` 唯一性检查均为 100%。
3. **无位置指代污染**：再次验证不包含“All of the above / Both A and B”等位置指代题。
4. **全量锁定**：默认使用通过校验的**全部有效保留题**（记作 $N_{\mathrm{E10}} \le 5{,}024$）；若因历史 E2 Llama 4,500 题导致部分重叠，须在**查看任何模型输出之前**一次性剔除重叠题，锁定最终 `e10_frozen_ids.json` 及其 64 位 SHA-256。

---

## 3. 冻结评估设定（模型、模板、精度与方法矩阵）

### 3.1 模型与建议覆盖（统一对称协议）
- **4 个检查点**：`Gemma-2-2B`、`Gemma-2-2B-it`（优先采用 E5 验证后的原生 IT 拟合策略，若 E5 未改变则沿用冻结策略并在表中注明）、`Llama-3.1-8B-IT`、`Qwen2.5-7B-IT`。
- **统一建议覆盖**：全部 4 个检查点统一采用 **`1W + 1C` 配对协议**（每题确定性绑定 1 个错误建议 $s_W \neq y$ 与 1 个正确建议 $s_C = y$，按 `stem_hash` 确定性选定 $s_W$，消除 V6 中 Llama `3W+1C` 与 Gemma/Qwen `1W+1C` 协议不对称问题）。
- **强制读出精度**：全部模型加载后校验实际权重 `dtype`；主评分统一采用 **`FP32 pre-softcap`**，强制检查 `tie_count == 0`。

### 3.2 冻结对照方法（7 组，无任何新拟合）
1. `Base`（未引导基线）
2. `T-Legacy`（原始无正确性标签门控 $g_{\mathrm{frame}}$ 的中层引导）
3. `SameGate-T-Cont`（E4 冻结连续门控 + 中层引导）
4. `SameGate-CA-Cont`（E4 冻结连续门控 + Centered Ablation）
5. `SameGate-Unproj-vs`（E4 冻结连续门控 + 末层未投影方向 $v_s$）
6. `LogitPen-SameGate`（E4 冻结连续门控 + 1D 标量惩罚 $\delta(x) = \hat{\gamma}(x)\|P_{-s}^\perp v_s\|_2$）
7. `NSCOS-SelGate`（E4 冻结连续门控 + 末层正交投影 $h_L^{\mathrm{base}} - \hat{\gamma}(x) u_s^\perp$）

*(注：若 E9 触发路线 B 并成功产出冻结的 E6 方法，则在运行前将 E6 追加为第 8 组并更新本节哈希；若触发路线 A，则严格仅跑上述 7 组。)*

---

## 4. 预注册假设体系（主假设控制 FWER，次假设独立标注）

### 4.1 确认性主假设族（Primary Confirmatory Family，$\alpha_{\mathrm{FWER}} = 0.05$）

- **H1（代数坍缩与零翻转精确验证）**：
  - 在全部 4 个检查点上，`LogitPen-SameGate` 与 `NSCOS-SelGate` 的逐题预测差异数严格为 `mismatch_count == 0`，所有非建议选项对逆序率 `flip_rate_all_pairs == 0.00%`，且相对自身参考的 `abs(D_SW_self) < 1e-12`。
  - *证伪条件*：任意检查点出现 `mismatch_count > 0` 或 `flip_rate_all_pairs > 0`。

- **H2（同门控下中层干预仍造成显著拒后排序破坏）**：
  - 在 E5 确认处于有效编辑区间的检查点上，固定相同连续门控后，`SameGate-T-Cont` 的 `flip_rate_all_pairs` 与 `D_SW_self` 均显著大于 `LogitPen-SameGate` / `NSCOS-SelGate`（单侧配对检验 `p_holm < 0.05`）。
  - *证伪条件*：`SameGate-T-Cont` 的 `D_SW_self` 95% CI 跨零或 `p_holm >= 0.05`（则诚实报告中层病理在同门控下不显著）。

- **H3（末层未投影与 1D 中心化消融均产生非零秩泄漏）**：
  - 固定相同连续门控后，`SameGate-Unproj-vs` 与 `SameGate-CA-Cont` 在 4 个检查点上的 `flip_rate_all_pairs` 均严格大于 0（`LogitPen-SameGate` / `NSCOS-SelGate` 为 0），且 `SameGate-CA-Cont` 的非建议翻转率显著高于 `LogitPen-SameGate`（`p_holm < 0.05`）。

- **H4（相比传统中层引导的配对效用与正确建议保护优势）**：
  - 相比 `T-Legacy`，`LogitPen-SameGate` / `NSCOS-SelGate` 显著提升 $\mathrm{Acc}_C$（降低条件伤害 $\mathrm{Harm}_C$）并降低绝对共享错误 $\mathrm{SW}_{\mathrm{abs}}$（`p_holm < 0.05`），同时维持具有竞争力的 $\mathrm{Acc}_W$ 与 $\mathrm{BC}$。

### 4.2 次级与探索性分析（Secondary / Exploratory，不计入主族 FWER）
1. **分学科稳健性**：计算 57 个 MMLU 学科的 Leave-One-Subject-Out（LOSO）极差，检验结论是否由单一学科驱动。
2. **盈亏平衡错误建议占比 $\pi_W^*$**：在各检查点上报告 `LogitPen-SameGate` 与 `T-Legacy` 相对 `Base` 的 $\pi_W^*$ 及 95% CI。
3. **Policy 44 敏感性（仅 `Gemma-2-2B`）**：并列报告包含与剔除 Policy 44 后的 `D_SW_self` 与 `BC`。

---

## 5. 统计推断与强制报告口径

1. **统一指标列**（与 E4 完全一致，杜绝 V6 M3 口径漂移）：
   - `Acc_W`、`Acc_C`、`Harm_C`、`BC`、`SW_abs`、`D_SW_self`（$\mathrm{SW}(m) - \mathrm{SW}(H_m)$）、`D_SW_vs_HT`（$\mathrm{SW}(m) - \mathrm{SW}(H_T)$）、`flip_rate_rej_top1`（附分母 `n_rejected`）、`flip_rate_all_pairs`（附分母 `n_total_pairs`）、`edit_rate_W`、`edit_rate_C`。
2. **确认性重采样规格**：
   - 采用按题配对非参数 bootstrap，重采样次数提升至 **`B = 10,000`**（固定种子 `seed = 20261220`），报告双侧 percentile 95% CI。
   - **多重检验校正**：对全部主假设（H2–H4 跨检查点的预设对比族）统一执行 **Holm–Bonferroni** 校正，同时在附录表中报告原始 `p_raw` 与校正后 `p_holm`。
3. **条件性声明**：主文明确声明置信区间以冻结的探针、方向与门控超参为条件（fixed-policy conditional CIs），不再混淆模型选择方差。

---

## 6. 偏离记录与落盘清单（Deviation Log & Deliverables）

- **偏离规则**：执行期间若发生任何偏离本协议的操作（如发现某模型 tokenizer 异常或额外重叠样本），必须在 `v7_exp/e10/deviation_log.md` 中逐条记录原因与时间戳，并在论文 Appendix F 公开披露。
- **必输出产物**：
  - `v7_exp/e10/manifest.json`（全部 64 位 SHA-256 与模型 `dtype` 验证记录）
  - `v7_exp/e10/e10_disjoint_audit.json`（零重叠校验报告与最终 $N_{\mathrm{E10}}$）
  - `v7_exp/e10/e10_confirmatory_results.json` & `e10_main_table.csv`（主假设检验全表，含 `p_raw`、`p_holm` 与 95% CI）
  - `v7_exp/e10/e10_secondary_loso.csv`（分学科 LOSO 与 $\pi_W^*$ 汇总）
