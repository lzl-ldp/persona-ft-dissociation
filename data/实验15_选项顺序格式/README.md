# 实验15：选项顺序 × 标签格式消融

## 目的
检验微调后的作答偏置来自“选项位置”还是“选项标签/token 先验”，并量化同一题在旋转选项顺序后的量表分数波动。

## 设计
- 模型：Qwen3-1.7B base 与 checkpoint-555（LoRA scale=1.0）。
- 数据：8 个封闭式量表，共 137 题（MMPI/EPQ/SCL90/SDS/SAS/PSQI/YBOCS/LES）。
- 格式：`orig`（原始数字/是否）、`letters`（A/B/C…）、`words`（仅语义文字）。
- 顺序：每种格式做全部循环旋转；k 个选项对应 k 种顺序。
- 指标：`first_pos_rate`（总选当前位置第一）、`anchor_label_rate`（总选最低档标签）、`mean_item_range`（同题旋转间语义值变化）、`score_sd`（量表总分旋转波动）。

## 整体结果

model  format  n_choices  n_instruments  first_pos_rate  anchor_label_rate  excess_first  anchor_excess  mean_item_range  mean_score_sd
 base    orig        458              8          0.1703             0.2205       -0.1288        -0.0786           0.7295         2.1535
 base letters        458              8          0.1550             0.2969       -0.1441        -0.0022           0.7982         2.0556
 base   words        338              5          0.2219             0.0503       -0.0059        -0.1775           0.9929         2.2468
   ft    orig        458              8          0.5524             0.7467        0.2533         0.4476           0.9991         2.1433
   ft letters        458              8          0.6572             0.4672        0.3581         0.1681           1.7286         4.0490
   ft   words        338              5          0.5444             0.4467        0.3166         0.2189           1.8943         4.2117

## 解释
- `excess_first` 高：模型倾向选“当前第一个选项”，是位置策略。
- `anchor_excess` 高：模型倾向选“最低档标签”（0/1/是/A/最低档文字），是标签或 token 先验。
- 两者都高时，需要看格式差异：若 `letters` 的 anchor 高而 `orig` 低，说明字母 token 先验；若 `words` 仍高，说明语义方向本身被改写。
- `mean_item_range` 越大，同一题因选项顺序改变而改变答案的程度越高，量表分的顺序不变性越差。

## 文件
- `raw/base_option_order.json`、`raw/ft_option_order.json`：逐条件原始记录
- `summary/position_bias.csv`：位置/标签偏置主表
- `summary/format_effect.csv`：格式效应
- `summary/order_invariance.csv`：顺序不变性
- `summary/overall_summary.csv`：按格式汇总
- `charts/fig15_position_bias.png`
- `charts/fig15_order_invariance.png`
- `charts/fig15_anchor_label.png`
