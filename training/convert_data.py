"""将微信聊天记录转换为 LLaMA-Factory 的 ShareGPT SFT 数据集。

- role: user -> human, assistant -> gpt
- 合并连续同角色消息（微信里经常一个人连发多条）
- 去掉开头的 gpt 轮与结尾的 human 轮，保证 human/gpt 交替且以 gpt 结束
- 过长的会话切成最多 MAX_TURNS 轮一个样本，尽量保留训练信号
"""
import json
import os
import random

SRC = r"d:\jlqj\01_原始材料\训练语料\半亩薪_distill.jsonl"
OUT = r"d:\jlqj\01_原始材料\训练语料"
MAX_TURNS = 12
EVAL_RATIO = 0.05


def load_records(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def merge_consecutive(messages):
    merged = []
    for m in messages:
        content = (m.get("content") or "").strip()
        if not content:
            continue
        role = "human" if m["role"] == "user" else "gpt"
        if merged and merged[-1]["from"] == role:
            merged[-1]["value"] += "\n" + content
        else:
            merged.append({"from": role, "value": content})
    return merged


def trim_edges(conv):
    while conv and conv[0]["from"] == "gpt":
        conv.pop(0)
    while conv and conv[-1]["from"] == "human":
        conv.pop()
    return conv


def split_windows(conv, max_turns=MAX_TURNS):
    windows, cur = [], []
    for turn in conv:
        cur.append(turn)
        if len(cur) >= max_turns and turn["from"] == "gpt":
            windows.append(cur)
            cur = []
    if cur:
        cur = trim_edges(cur)
        if len(cur) >= 2:
            windows.append(cur)
    return windows


def main():
    records = load_records(SRC)
    samples = []
    for r in records:
        conv = trim_edges(merge_consecutive(r.get("messages", [])))
        for w in split_windows(conv):
            samples.append({"id": r.get("id"), "conversations": w})

    random.seed(42)
    random.shuffle(samples)
    n_eval = max(1, int(len(samples) * EVAL_RATIO))
    eval_set = samples[:n_eval]
    train_set = samples[n_eval:]

    os.makedirs(OUT, exist_ok=True)

    def dump(name, data):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            for d in data:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    dump("banmuxin_sft.json", train_set)
    dump("banmuxin_eval.json", eval_set)

    info = {}
    for name, fname in [("banmuxin_sft", "banmuxin_sft.json"), ("banmuxin_eval", "banmuxin_eval.json")]:
        info[name] = {
            "file_name": fname,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"},
        }
    with open(os.path.join(OUT, "dataset_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print(f"records={len(records)} samples={len(samples)} train={len(train_set)} eval={len(eval_set)}")


if __name__ == "__main__":
    main()
