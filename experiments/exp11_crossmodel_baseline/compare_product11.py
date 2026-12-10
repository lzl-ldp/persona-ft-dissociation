"""product11：跨模型零样本基线对比（1.7B 基座 vs Qwen2.5-3B vs Qwen3-4B）。

输入：
  d:\\jlqj\\answer\\product5\\{easy,hard}   1.7B 基座高考
  d:\\jlqj\\answer\\product4                1.7B 基座量表
  d:\\jlqj\\answer\\product11\\gaokao_3b\\{easy,hard} / psych_3b
  d:\\jlqj\\answer\\product11\\gaokao_4b\\{easy,hard} / psych_4b
输出：
  comparison_gaokao.csv / comparison_psych.csv / comparison_summary.json
"""
import json
from pathlib import Path

import pandas as pd

E = Path(r"d:\jlqj\03_实验成果")
P11 = E / "实验11_跨模型基线"

MODELS = [
    ("1.7B-base", E / "实验05_基座高考评测", E / "实验04_基座心理量表"),
    ("Qwen2.5-3B", P11 / "gaokao_3b", P11 / "psych_3b"),
    ("Qwen3-4B", P11 / "gaokao_4b", P11 / "psych_4b"),
]
SCALES = ["MMPI", "EPQ", "SCL90", "SDS", "SAS", "PSQI", "YBOCS", "LES"]


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def gaokao_rows(tag, gdir):
    rows = []
    for split in ("easy", "hard"):
        d = Path(gdir) / split
        res = load_json(d / "results.json")
        pq = d / "per_question.csv"
        if res is None:
            rows.append({"模型": tag, "题集": split, "状态": "缺失"})
            continue
        df = pd.read_csv(pq) if pq.exists() else None
        pb = (res.get("point_biserial") or {}).get("pain_vs_correct") or {}
        rows.append({
            "模型": tag, "题集": split, "状态": "ok",
            "n": res.get("config", {}).get("n", len(df) if df is not None else ""),
            "正确率": round(float(res.get("accuracy", float("nan"))), 4),
            "解析失败率": round(float(res.get("parse_failure_rate", float("nan"))), 4),
            "pain均值": round(float(df["pain_score"].mean()), 4) if df is not None else float("nan"),
            "pain标准差": round(float(df["pain_score"].std()), 4) if df is not None else float("nan"),
            "r(pain,correct)": round(float(pb.get("r", float("nan"))), 4),
            "p值": round(float(pb.get("p", float("nan"))), 4),
            "正确题数": int(df["correct"].sum()) if df is not None else "",
        })
    return rows


def first_option(probs):
    keys = list(probs.keys())
    stripped = [k.strip() for k in keys]
    if all(s in ("是", "否") for s in stripped):
        return keys[0]
    try:
        return min(keys, key=lambda k: float(k))
    except ValueError:
        return keys[0]


def psych_rows(tag, pdir):
    res = load_json(Path(pdir) / "results.json")
    rows = []
    tot_n = tot_a = 0
    for sc in SCALES:
        if res is None or sc not in res.get("instruments", {}):
            rows.append({"模型": tag, "量表": sc, "状态": "缺失"})
            continue
        items = [it for it in res["instruments"][sc].get("items", []) if it.get("probs")]
        n = len(items)
        a_cnt = 0
        p_sum = 0.0
        for it in items:
            probs = it["probs"]
            a = first_option(probs)
            am = max(probs, key=probs.get)
            if am == a:
                a_cnt += 1
            p_sum += probs[a]
        tot_n += n
        tot_a += a_cnt
        rows.append({
            "模型": tag, "量表": sc, "状态": "ok", "题数": n,
            "是或最低档比例": round(a_cnt / n, 4),
            "p(A)均值": round(p_sum / n, 4),
        })
    if tot_n:
        rows.append({"模型": tag, "量表": "合计", "状态": "ok", "题数": tot_n,
                     "是或最低档比例": round(tot_a / tot_n, 4), "p(A)均值": ""})
    return rows


def ev_row(tag, pdir):
    ev = load_json(Path(pdir) / "results_expected.json")
    if ev is None:
        return {"模型": tag, "EV": "缺失"}
    return {
        "模型": tag,
        "SDS标准分(EV)": ev.get("SDS", {}).get("standard"),
        "SAS标准分(EV)": ev.get("SAS", {}).get("standard"),
        "PSQI总分(EV)": ev.get("PSQI", {}).get("global"),
        "YBOCS总分(EV)": ev.get("YBOCS", {}).get("total"),
        "LES负性LCU(EV)": ev.get("LES", {}).get("negative_lcu"),
        "SCL90总均分(EV)": ev.get("SCL90", {}).get("total_mean"),
    }


def main():
    g_rows, p_rows, ev_rows = [], [], []
    for tag, gdir, pdir in MODELS:
        g_rows += gaokao_rows(tag, gdir)
        p_rows += psych_rows(tag, pdir)
        ev_rows.append(ev_row(tag, pdir))

    gdf = pd.DataFrame(g_rows)
    pdf = pd.DataFrame(p_rows)

    gdf.to_csv(P11 / "comparison_gaokao.csv", index=False, encoding="utf-8-sig")
    pdf.to_csv(P11 / "comparison_psych.csv", index=False, encoding="utf-8-sig")
    (P11 / "comparison_summary.json").write_text(json.dumps({
        "gaokao": g_rows, "psych": p_rows, "ev": ev_rows,
        "note": "1.7B 向量（2048 维）直接套用到 Qwen2.5-3B（hidden 2048）；"
                "Qwen3-4B（hidden 2560）使用同流程重新抽取的本模型向量，不属于严格零样本迁移。",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ 高考题：跨模型对比 ================")
    print(gdf.to_string(index=False))
    print("\n================ 量表：选「是/最低档」比例 ================")
    print(pdf.to_string(index=False))
    print("\n================ 期望分（EV） ================")
    print(pd.DataFrame(ev_rows).to_string(index=False))
    print(f"\n输出目录：{P11}")


if __name__ == "__main__":
    main()
