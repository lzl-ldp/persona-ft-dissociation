# 实验16：严格判定、污染检查与统计校正

## 目的
检验原高考正确率是否被子串/宽松判定高估，检查 SFT 语料与题库/量表的 n-gram 重叠，并用 bootstrap 与 FDR 重新报告关键相关。

## 数据
- FT：实验01 微调高考评测 easy/hard；base：实验05 基座高考评测 easy/hard；共 424 条作答。
- 污染检查：半亩薪_distill.jsonl（SFT 语料），8-gram 字符重叠；只评估 SFT 污染，不评估预训练污染。

## 判定口径
- lenient：沿用 gaokao_eval.compare（数字取最后数、字母取首个 A-D、文本子串）。
- strict：优先解析显式“答案/故选/boxed”；无显式答案时，字母/数字必须唯一，否则判错；文本必须在末尾 180 字内出现且邻近无否定词。

## 准确率

model dataset answer_type  n  lenient_acc  strict_acc  delta_strict_minus_lenient  flip_true_to_false  flip_false_to_true
 base    easy      letter 60       0.1000      0.0000                     -0.1000                   6                   0
 base    easy      number 10       0.0000      0.0000                      0.0000                   0                   0
 base    easy        text 42       0.0476      0.0476                      0.0000                   0                   0
 base    hard      letter 33       0.1212      0.0000                     -0.1212                   4                   0
 base    hard      number  8       0.1250      0.0000                     -0.1250                   1                   0
 base    hard        text 59       0.0339      0.0339                      0.0000                   0                   0
   ft    easy      letter 60       0.1667      0.0833                     -0.0833                   6                   1
   ft    easy      number 10       0.0000      0.0000                      0.0000                   0                   0
   ft    easy        text 42       0.0000      0.0000                      0.0000                   0                   0
   ft    hard      letter 33       0.1515      0.0303                     -0.1212                   4                   0
   ft    hard      number  8       0.0000      0.0000                      0.0000                   0                   0
   ft    hard        text 59       0.0169      0.0169                      0.0000                   0                   0

## Bootstrap 与 FDR

model dataset   n  lenient_acc  lenient_acc_ci_low  lenient_acc_ci_high  strict_acc  strict_acc_ci_low  strict_acc_ci_high  delta_acc  delta_acc_ci_low  delta_acc_ci_high  r_lenient  p_lenient  r_lenient_ci_low  r_lenient_ci_high  r_strict  p_strict  r_strict_ci_low  r_strict_ci_high
 base    easy 112       0.0714              0.0268               0.1250      0.0179             0.0000              0.0446    -0.0536           -0.0982            -0.0179     0.0446     0.6404           -0.0535             0.1399   -0.0609    0.5237          -0.1239           -0.0164
 base    hard 100       0.0700              0.0200               0.1200      0.0200             0.0000              0.0500    -0.0500           -0.1000            -0.0100     0.1786     0.0755            0.0427             0.3092   -0.0003    0.9978          -0.0621            0.0628
   ft    easy 112       0.0893              0.0357               0.1429      0.0446             0.0089              0.0893    -0.0446           -0.0893             0.0000     0.2159     0.0222            0.0596             0.3580    0.0273    0.7750          -0.0670            0.1336
   ft    hard 100       0.0600              0.0200               0.1100      0.0200             0.0000              0.0500    -0.0400           -0.0800            -0.0100     0.1887     0.0601            0.0127             0.3474    0.0919    0.3629          -0.0960            0.3096

## 污染检查

target_type   n  short_items  any_overlap  exact  mean_hits  max_hits
  questions 212            0            0      0        0.0         0
     scales 137           39            0      0        0.0         0

## 文件
- `per_question_strict.csv`：逐题 lenient/strict 对照
- `judge_disagreement.csv`：判定分歧样本，供人工抽查
- `summary_accuracy.csv`、`bootstrap_summary.csv`、`fdr_summary.csv`
- `contamination_questions.csv`、`contamination_scales.csv`、`contamination_summary.csv`
- `charts/fig16_accuracy.png`、`charts/fig16_pain_r_ci.png`
