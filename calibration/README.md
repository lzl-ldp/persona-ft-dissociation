# calibration/ — 退化过滤规则校准（v1.0-calibrated-2026-12-08）

- `degen_rules.py`：校准版三规则（行视图剥壳 + 6-gram 视图剥 LaTeX 数学块 +
  bigram 去重率；阈值 4/6/0.15）。`python degen_rules.py --self-test` 14/14 通过。
- `calibration_report_zh.md`：完整校准报告（误报根因分解、方案对比、
  逐例归因、样本外验证、负控/正控）。
- `metrics.csv`（689 条）/ `summary_stats.json`：新旧规则逐样本指标与金标。
- `analyze_calibration.py`：复现脚本。

注意：`eval/recompute_clean.py` 是**校准前旧规则**（无剥壳），仅用于复现
论文 2.0 原始数字；新分析一律使用本目录的 `degen_rules.degenerate()`，
并在结果元数据中记录 `degen_rule_version`。
