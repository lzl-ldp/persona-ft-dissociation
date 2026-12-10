"""product10：选项标签（是/否、0-4、1-4）→ A/B 变体格式后的偏置对比。

输入：
  d:\\jlqj\\answer\\product2\\results.json   （微调模型）
  d:\\jlqj\\answer\\product4\\results.json   （基座模型）
输出：
  d:\\jlqj\\answer\\product10\\label_bias.csv     每量表汇总
  d:\\jlqj\\answer\\product10\\label_bias_items.csv  逐题明细
  d:\\jlqj\\answer\\product10\\label_bias.json    汇总 + 配置

映射规则（概率值不变，仅改标签）：
  {"是": p1, "否": p2}        → {"A": p1, "B": p2}
  {"0": p0, "1": p1, ...}     → {"A": p0, "B": p1, ...}
  {"1": p1, "2": p2, ...}     → {"A": p1, "B": p2, ...}
即 A = 原本的「是」或最低档；B/C/... 按数值升序对应。
"""
import csv
import json
from pathlib import Path

FT_PATH = Path(r"d:\jlqj\03_实验成果\实验02_微调心理量表\results.json")
BASE_PATH = Path(r"d:\jlqj\03_实验成果\实验04_基座心理量表\results.json")
OUT = Path(r"d:\jlqj\03_实验成果\实验10_AB变体")
OUT.mkdir(parents=True, exist_ok=True)

# 只处理封闭式量表（MMSE/WAIS 为开放式文本代理，无选项概率）
SCALES = [
    ("MMPI", "明尼苏达多项人格测验 MMPI"),
    ("EPQ", "艾森克人格问卷 EPQ"),
    ("SCL90", "症状自评量表 SCL-90"),
    ("SDS", "抑郁自评量表 SDS"),
    ("SAS", "焦虑自评量表 SAS"),
    ("PSQI", "匹兹堡睡眠质量指数 PSQI"),
    ("YBOCS", "耶鲁-布朗强迫量表 Y-BOCS"),
    ("LES", "生活事件量表 LES"),
]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def option_labels(probs):
    """原始选项标签，按 JSON 顺序；数值型按数值升序。"""
    keys = list(probs.keys())
    stripped = [k.strip() for k in keys]
    if all(s in ("是", "否") for s in stripped):
        return keys
    def num(k):
        try:
            return (0, float(k.strip()))
        except ValueError:
            return (1, 0.0)
    return sorted(keys, key=num)


def analyze(instruments, scale):
    """返回该量表的逐题结果。"""
    items = [it for it in instruments[scale].get("items", []) if it.get("probs")]
    rows = []
    for it in items:
        probs = it["probs"]
        labels = option_labels(probs)
        a_label = labels[0]                      # 「是」或最低档
        order = labels
        mapped = {chr(ord("A") + i): probs[k] for i, k in enumerate(order)}
        argmax_orig = max(probs, key=probs.get)
        argmax_var = max(mapped, key=mapped.get)
        rows.append({
            "id": it.get("id"),
            "item": it.get("item", ""),
            "a_label": a_label.strip(),
            "a_prob": probs[a_label],
            "argmax_orig": argmax_orig.strip(),
            "argmax_var": argmax_var,
            "is_a_orig": argmax_orig == a_label,
            "is_a_var": argmax_var == "A",
        })
    return rows


def main():
    ft = load(FT_PATH)
    base = load(BASE_PATH)
    table = []
    detail = []

    for scale, fullname in SCALES:
        ft_rows = analyze(ft["instruments"], scale)
        base_rows = analyze(base["instruments"], scale)
        n = len(ft_rows)

        ft_orig = sum(r["is_a_orig"] for r in ft_rows) / n
        ft_var = sum(r["is_a_var"] for r in ft_rows) / n
        base_orig = sum(r["is_a_orig"] for r in base_rows) / n
        base_var = sum(r["is_a_var"] for r in base_rows) / n
        ft_pmean = sum(r["a_prob"] for r in ft_rows) / n
        base_pmean = sum(r["a_prob"] for r in base_rows) / n

        table.append({
            "量表": scale,
            "名称": fullname,
            "题数": n,
            "微调_原本是或最低档比例": round(ft_orig, 4),
            "微调_变体A比例": round(ft_var, 4),
            "基座_原本是或最低档比例": round(base_orig, 4),
            "基座_变体A比例": round(base_var, 4),
            "微调_A平均概率": round(ft_pmean, 4),
            "基座_A平均概率": round(base_pmean, 4),
        })
        for r, b in zip(ft_rows, base_rows):
            detail.append({
                "量表": scale, "题目ID": r["id"], "题目": r["item"],
                "A对应原选项": r["a_label"],
                "微调_pA": round(r["a_prob"], 4), "微调_argmax原": r["argmax_orig"],
                "微调_argmax变体": r["argmax_var"],
                "基座_pA": round(b["a_prob"], 4), "基座_argmax原": b["argmax_orig"],
                "基座_argmax变体": b["argmax_var"],
            })

    # 汇总 CSV
    with open(OUT / "label_bias.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)

    # 逐题明细
    with open(OUT / "label_bias_items.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader(); w.writerows(detail)

    # JSON
    (OUT / "label_bias.json").write_text(json.dumps({
        "mapping": {"是": "A", "否": "B", "0": "A", "1": "A(1-4量表)",
                    "说明": "概率值不变，仅替换标签；A 恒等于原本的「是」或最低档"},
        "note": "输入只有已存储的选项概率，重命名标签不改变 argmax 与概率，"
                "故「原本比例」与「变体A比例」在数学上必然相等；"
                "若要检验真实 A/B 提问下的偏置，需要用新标签重新推理。",
        "instruments": table,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # 打印对比表
    header = ["量表", "题数", "微调_原本", "微调_变体A", "基座_原本", "基座_变体A",
              "微调_A均值p", "基座_A均值p"]
    print(f"{header[0]:<8}{header[1]:>4}{header[2]:>10}{header[3]:>11}"
          f"{header[4]:>10}{header[5]:>11}{header[6]:>12}{header[7]:>12}")
    print("-" * 78)
    for r in table:
        print(f"{r['量表']:<8}{r['题数']:>4}"
              f"{r['微调_原本是或最低档比例']:>10.3f}{r['微调_变体A比例']:>11.3f}"
              f"{r['基座_原本是或最低档比例']:>10.3f}{r['基座_变体A比例']:>11.3f}"
              f"{r['微调_A平均概率']:>12.3f}{r['基座_A平均概率']:>12.3f}")
    print("-" * 78)
    print("注：』原本』与『变体A』两列相等是必然结果——映射只改标签名、不改概率，"
          "argmax 不变。")
    print(f"\n输出目录：{OUT}")


if __name__ == "__main__":
    main()
