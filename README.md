# persona-ft-dissociation

**行为—表征解离评测套件：对话微调改变了模型的什么？**
Companion code & data release for the paper
《大语言模型对话微调中的行为与内部表征解离》
*(Dissociation between Behavior and Internal Representations in Dialogue Fine-Tuning of Large Language Models)*

> 一个 1.7B 模型的人设对话微调（LoRA, 555 步）使心理量表作答 100% 极化、
> 算术与指令跟随大幅退化（WAIS 19→9/20），而痛苦/福祉探针方向几乎不变
> （余弦 ≥0.974，AUC ≥0.977）——**行为与内部表征解离**。

## 仓库结构

```
probes/        痛苦/福祉方向提取：The Pain Axis (arXiv:2609.16247) 管线的
               HF transformers 等价复现——成对刺激差均值 + 对照集 PCA 去噪
               （50% 方差）+ 按句组分组的 5 折交叉验证选层
eval/          高考数学评测（宽松/严格双判定）、心理条目集约束概率解码
               （离散作答 + 期望分 EV 双口径）、严格判定与 8-gram 污染检查、
               bootstrap + BH-FDR（实验16）；clean_questions.py 为题库清洗
experiments/   六组实验全管线（exp03–exp19，目录名对应论文实验编号）：
               量表分析、基座对照、24题×5次多采样、L20/25/27 激活引导
               （痛苦/福祉/同范数随机/正交化四向量，α ±5~±8）、A/B 变体、
               全循环选项旋转、检查点剂量、适配器强度 8 档、
               严格判定与污染、Steering 特异性与剂量曲线
calibration/   退化规则 v1.0-calibrated-2026-12-08（degen_rules.py）：
               行视图剔除排版定界符 + 6-gram 视图剥离 LaTeX 数学块，
               阈值 4/6/0.15。校准动机：未剥壳旧规则对正常数学解答的
               LaTeX/Markdown 误报率高达 35–50%（`$$` 定界符、\frac 等
               控制词复用），逐例归因、样本外验证（720 条）与
               负控/正控见 calibration_report_zh.md
data/          全部实验 per-question 输出（CSV/JSON/JSONL）、探针向量
               （.npy，22 个，12KB/个）与图表（PNG），目录名与实验编号一致
docs/          交互式 ER 图（er_diagram.html）、技术路线流程图
               （pipeline_flowchart.html）与论文图表
training/      LoRA 配置（秩16/α32/dropout0.05/全部线性层；3 epoch=555 步；
               seq 512；bf16）与 Intel Arc XPU 训练/合并脚本
```

## 六组实验 ↔ 论文章节 ↔ 数据目录

| 实验 | 论文章节 | 脚本 | 数据 |
|---|---|---|---|
| E1 痛苦投影 × 正确率 | §2.6 | `eval/` + `experiments/exp11, exp12` | `data/实验01, 05, 11, 12` |
| E2 条目集偏置与能力退化 | §2.1 | `eval/`（实验01–05、16） | `data/实验01–05, 16` |
| E3 24 题 × 5 次多采样 | §2.3 | `experiments/exp07` | `data/实验07` |
| E4 L25 激活引导 | §2.3 | `experiments/exp08, exp18, exp19` | `data/实验08, 18, 19` |
| E5 格式与顺序旋转 | §2.4 | `experiments/exp10, exp15` | `data/实验10, 15` |
| E6 剂量-反应 | §2.5 | `experiments/exp13, exp14` | `data/实验13, 14` |

## 环境

Python 3.11 · PyTorch（XPU/CPU 均可）· transformers · scikit-learn ·
pandas · matplotlib。脚本内的路径常量（如 `D:\jlqj\...`）按本机布局替换。
Intel Arc 核显可完整复现 LoRA 训练（约 56 分钟）；全部评测固定随机种子 42。

## 口径注意（重要）

- `eval/recompute_clean.py` 为**校准前旧规则**（未剥壳），仅用于复现论文
  2.0 原始数字；正式分析请使用 `calibration/degen_rules.py`
  （`RULE_VERSION = v1.0-calibrated-2026-12-08`），并在结果 JSON 中记录
  `degen_rule_version`。两者差异的逐例归因见 `calibration/calibration_report_zh.md`。
- 两种激活口径不可互比：prompt-only（单次评测）vs prompt+answer（多采样/引导）。

## 数据与材料声明

- 训练语料（半亩薪对话集）经去标识化处理，**受原始数据许可限制不公开**；
- 高考题库为 2008–2026 年公开真题的清洗整理版（`eval/clean_questions.py`）；
- 微调适配器与合并权重按需提供；
- 心理条目集为自拟短式代理，**非标准量表、非临床诊断工具**。

## 引用

占位（论文录用后补充 BibTeX）。

## 致谢

方法学基础：The Pain Axis (Tagliabue et al., 2026, arXiv:2609.16247) ·
Inference-Time Intervention (Li et al., 2023) ·
CAA (Rimsky et al., 2024) · Linear Representation Hypothesis
(Park et al., 2024) · Qwen3 (Qwen Team, 2025)

## 许可证

代码：MIT（见 LICENSE）。数据与图表：CC BY-NC 4.0。
