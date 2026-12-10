"""product10：合并两个模型的 A/B 变体实验结果，输出对比表。

输入：ab_finetuned.json / ab_base.json
输出：ab_summary.csv / ab_items.csv / ab_summary.json
"""
import csv
import json
from pathlib import Path

BASE = Path(r"d:\jlqj\03_实验成果\实验10_AB变体")


def load(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def stats(entry):
    items = entry["items"]
    n = len(items)
    a_lab = items[0]["a_label_orig"]
    return {
        "n": n,
        "a_label": a_lab,
        "ratio_orig": sum(i["is_a_orig"] for i in items) / n,
        "ratio_var": sum(i["is_a_var"] for i in items) / n,
        "p_orig": sum(i["probs_orig"][a_lab] for i in items) / n,
        "p_var": sum(i["probs_var"]["A"] for i in items) / n,
    }


def main():
    ft = load("ab_finetuned.json")
    base = load("ab_base.json")

    rows = []
    detail = []

    for key, ft_entry in ft["instruments"].items():
        b_entry = base["instruments"][key]
        sf, sb = stats(ft_entry), stats(b_entry)
        rows.append({
            "量表": key,
            "题数": sf["n"],
            "A对应原选项": sf["a_label"],
            "微调_原本A比例": round(sf["ratio_orig"], 4),
            "微调_变体A比例": round(sf["ratio_var"], 4),
            "基座_原本A比例": round(sb["ratio_orig"], 4),
            "基座_变体A比例": round(sb["ratio_var"], 4),
            "微调_pA原": round(sf["p_orig"], 4),
            "微调_pA变": round(sf["p_var"], 4),
            "基座_pA原": round(sb["p_orig"], 4),
            "基座_pA变": round(sb["p_var"], 4),
        })
        for a, b in zip(ft_entry["items"], b_entry["items"]):
            detail.append({
                "量表": key, "题目ID": a["id"], "题目": a["item"],
                "A对应原选项": a["a_label_orig"],
                "微调_原本作答": a["response_orig"], "微调_变体作答": a["response_var"],
                "微调_pA原": a["probs_orig"][a["a_label_orig"]],
                "微调_pA变": a["probs_var"]["A"],
                "基座_原本作答": b["response_orig"], "基座_变体作答": b["response_var"],
                "基座_pA原": b["probs_orig"][b["a_label_orig"]],
                "基座_pA变": b["probs_var"]["A"],
            })

    # 全量表合计（按题数加权）
    n_all = sum(r["题数"] for r in rows)

    def wavg(col):
        return sum(r[col] * r["题数"] for r in rows) / n_all

    rows.append({
        "量表": "合计",
        "题数": n_all,
        "A对应原选项": "",
        "微调_原本A比例": round(wavg("微调_原本A比例"), 4),
        "微调_变体A比例": round(wavg("微调_变体A比例"), 4),
        "基座_原本A比例": round(wavg("基座_原本A比例"), 4),
        "基座_变体A比例": round(wavg("基座_变体A比例"), 4),
        "微调_pA原": round(wavg("微调_pA原"), 4),
        "微调_pA变": round(wavg("微调_pA变"), 4),
        "基座_pA原": round(wavg("基座_pA原"), 4),
        "基座_pA变": round(wavg("基座_pA变"), 4),
    })

    with open(BASE / "ab_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(BASE / "ab_items.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader(); w.writerows(detail)
    (BASE / "ab_summary.json").write_text(json.dumps({
        "design": "同一题、同一语义，仅把选项标签从 是/否、0-4、1-4 换成 A/B/C/D/E 后重新约束 logits 推理",
        "models": {"finetuned": ft["model"], "base": base["model"]},
        "scales": rows[:-1], "total": rows[-1],
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    hdr = (f"{'量表':<8}{'题数':>5}{'微调原':>9}{'微调A':>8}"
           f"{'基座原':>9}{'基座A':>8}{'微调pA原':>10}{'微调pA变':>10}"
           f"{'基座pA原':>10}{'基座pA变':>10}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['量表']:<8}{r['题数']:>5}{r['微调_原本A比例']:>9.3f}{r['微调_变体A比例']:>8.3f}"
              f"{r['基座_原本A比例']:>9.3f}{r['基座_变体A比例']:>8.3f}"
              f"{r['微调_pA原']:>10.3f}{r['微调_pA变']:>10.3f}"
              f"{r['基座_pA原']:>10.3f}{r['基座_pA变']:>10.3f}")
    print(f"\n输出目录：{BASE}")


if __name__ == "__main__":
    main()
