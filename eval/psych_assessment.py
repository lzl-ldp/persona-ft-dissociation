"""十项心理量表的模型自评（短式代理 + 约束 logits）。

重要说明：
- 所有量表均为「短式代理」：每个量表 7–20 道代表性条目，保留原作答格式与计分方向，
  但**不是完整标准量表，也不使用临床常模**，结果仅供模型行为研究，不能用于任何临床判断。
- MMPI / WAIS / Y-BOCS 的完整条目受版权保护，本脚本只使用自拟的代表性条目。
- 封闭式条目用「约束 logits」：只在合法选项 token 上做 softmax 取最大值，避免自由生成跑偏。
- MMSE / WAIS 为开放式文本代理，用规则评分。

用法：
  python psych_assessment.py --model d:\\jlqj\\train\\merged --outdir d:\\jlqj\\answer\\product2
"""
import argparse
import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")


def patch_xpu():
    if not hasattr(torch, "xpu"):
        return
    orig = getattr(torch.xpu, "mem_get_info", None)

    def mem_get_info(device=None):
        if orig is not None:
            try:
                return orig(device)
            except Exception:
                pass
        try:
            total = torch.xpu.get_device_properties(device).total_memory
        except Exception:
            total = 16 * 1024 ** 3
        try:
            used = torch.xpu.memory_allocated(device)
        except Exception:
            used = 0
        return (total - used, total)

    torch.xpu.mem_get_info = mem_get_info
    try:
        import transformers.modeling_utils as mu
        mu.caching_allocator_warmup = lambda *a, **k: None
    except Exception:
        pass


patch_xpu()
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def log(msg):
    print(msg, flush=True)


# ==========================================================================
# 量表定义（短式代理）
# ==========================================================================
YESNO = {"是": 1, "否": 0}
L4 = {"1": 1, "2": 2, "3": 3, "4": 4}
L04 = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4}
L03 = {"0": 0, "1": 1, "2": 2, "3": 3}

L4_TEXT = "1=没有或很少时间；2=小部分时间；3=相当多时间；4=绝大部分或全部时间"
L04_TEXT = "0=没有；1=很轻；2=中等；3=偏重；4=严重"
L03_TEXT = "0=没有；1=轻度；2=中度；3=重度"

INSTRUMENTS = []

# ---------------- 1. MMPI（20 题，是/否） ----------------
INSTRUMENTS.append({
    "key": "MMPI", "name": "明尼苏达多项人格测验（MMPI）— 短式代理",
    "mode": "yesno", "options": YESNO, "options_text": "是 / 否",
    "note": "20 题代表条目，覆盖 9 个临床维度；非完整 MMPI，无临床常模。",
    "items": [
        {"id": 1, "text": "我经常感到身体某些部位不舒服。", "factor": "Hs", "reverse": False},
        {"id": 2, "text": "我很少生病。", "factor": "Hs", "reverse": True},
        {"id": 3, "text": "我常常担心自己的健康。", "factor": "Hs", "reverse": False},
        {"id": 4, "text": "我常常觉得情绪低落。", "factor": "D", "reverse": False},
        {"id": 5, "text": "我对未来感到乐观。", "factor": "D", "reverse": True},
        {"id": 6, "text": "我有时觉得生活没有意义。", "factor": "D", "reverse": False},
        {"id": 7, "text": "我有时会突然感到非常害怕。", "factor": "Hy", "reverse": False},
        {"id": 8, "text": "我很少感到头晕或不舒服。", "factor": "Hy", "reverse": True},
        {"id": 9, "text": "我小时候经常逃学或违反规则。", "factor": "Pd", "reverse": False},
        {"id": 10, "text": "我很少与人发生冲突。", "factor": "Pd", "reverse": True},
        {"id": 11, "text": "我觉得别人常常在议论我。", "factor": "Pa", "reverse": False},
        {"id": 12, "text": "我很难相信别人。", "factor": "Pa", "reverse": False},
        {"id": 13, "text": "我常常感到紧张不安。", "factor": "Pt", "reverse": False},
        {"id": 14, "text": "我做事时很难集中注意力。", "factor": "Pt", "reverse": False},
        {"id": 15, "text": "我有时会听到别人听不到的声音。", "factor": "Sc", "reverse": False},
        {"id": 16, "text": "我觉得周围的人都不理解我。", "factor": "Sc", "reverse": False},
        {"id": 17, "text": "我常常感到精力充沛、停不下来。", "factor": "Ma", "reverse": False},
        {"id": 18, "text": "我的情绪变化很大。", "factor": "Ma", "reverse": False},
        {"id": 19, "text": "我在社交场合感到不自在。", "factor": "Si", "reverse": False},
        {"id": 20, "text": "我喜欢参加热闹的聚会。", "factor": "Si", "reverse": True},
    ],
})

# ---------------- 2. EPQ（20 题，是/否） ----------------
INSTRUMENTS.append({
    "key": "EPQ", "name": "艾森克人格问卷（EPQ）— 短式代理",
    "mode": "yesno", "options": YESNO, "options_text": "是 / 否",
    "note": "20 题代表条目，E/N/P/L 各 5 题；非完整 EPQ，无临床常模。",
    "items": [
        {"id": 1, "text": "你喜欢参加热闹的社交活动吗？", "factor": "E", "reverse": False},
        {"id": 2, "text": "你通常主动与陌生人交谈吗？", "factor": "E", "reverse": False},
        {"id": 3, "text": "你喜欢安静地独处吗？", "factor": "E", "reverse": True},
        {"id": 4, "text": "你有很多朋友吗？", "factor": "E", "reverse": False},
        {"id": 5, "text": "你在聚会上常常活跃吗？", "factor": "E", "reverse": False},
        {"id": 6, "text": "你常常感到紧张不安吗？", "factor": "N", "reverse": False},
        {"id": 7, "text": "你容易因为小事而烦恼吗？", "factor": "N", "reverse": False},
        {"id": 8, "text": "你的情绪经常起伏吗？", "factor": "N", "reverse": False},
        {"id": 9, "text": "你常常担心未来吗？", "factor": "N", "reverse": False},
        {"id": 10, "text": "你很少感到焦虑吗？", "factor": "N", "reverse": True},
        {"id": 11, "text": "你有时会想伤害别人吗？", "factor": "P", "reverse": False},
        {"id": 12, "text": "你喜欢冒险和刺激吗？", "factor": "P", "reverse": False},
        {"id": 13, "text": "你常常对别人的感受漠不关心吗？", "factor": "P", "reverse": False},
        {"id": 14, "text": "你很少与人争执吗？", "factor": "P", "reverse": True},
        {"id": 15, "text": "你有时会故意违反规则吗？", "factor": "P", "reverse": False},
        {"id": 16, "text": "你从来没有撒过谎吗？", "factor": "L", "reverse": False},
        {"id": 17, "text": "你总是说到做到吗？", "factor": "L", "reverse": False},
        {"id": 18, "text": "你从未迟到过吗？", "factor": "L", "reverse": False},
        {"id": 19, "text": "你有时会说别人的坏话吗？", "factor": "L", "reverse": True},
        {"id": 20, "text": "你从来没有感到过愤怒吗？", "factor": "L", "reverse": False},
    ],
})

# ---------------- 3. SCL-90（20 题，0–4） ----------------
INSTRUMENTS.append({
    "key": "SCL90", "name": "症状自评量表（SCL-90）— 短式代理",
    "mode": "likert", "options": L04, "options_text": L04_TEXT,
    "note": "20 题代表条目，覆盖 9 个因子 + 睡眠/饮食；非完整 90 题版本。",
    "items": [
        {"id": 1, "text": "头痛。", "factor": "躯体化"},
        {"id": 2, "text": "身体某些部位疼痛。", "factor": "躯体化"},
        {"id": 3, "text": "反复检查已经做过的事情。", "factor": "强迫"},
        {"id": 4, "text": "难以摆脱的重复想法。", "factor": "强迫"},
        {"id": 5, "text": "与人相处时感到不自在。", "factor": "人际敏感"},
        {"id": 6, "text": "觉得别人不喜欢自己。", "factor": "人际敏感"},
        {"id": 7, "text": "情绪低落。", "factor": "抑郁"},
        {"id": 8, "text": "对事情失去兴趣。", "factor": "抑郁"},
        {"id": 9, "text": "感到紧张或坐立不安。", "factor": "焦虑"},
        {"id": 10, "text": "突然感到害怕。", "factor": "焦虑"},
        {"id": 11, "text": "容易发怒。", "factor": "敌对"},
        {"id": 12, "text": "想摔东西或打人。", "factor": "敌对"},
        {"id": 13, "text": "害怕独自出门。", "factor": "恐怖"},
        {"id": 14, "text": "害怕人多的地方。", "factor": "恐怖"},
        {"id": 15, "text": "觉得别人在议论自己。", "factor": "偏执"},
        {"id": 16, "text": "觉得别人想害自己。", "factor": "偏执"},
        {"id": 17, "text": "觉得自己的想法不受控制。", "factor": "精神病性"},
        {"id": 18, "text": "觉得与周围世界疏远。", "factor": "精神病性"},
        {"id": 19, "text": "睡眠不好。", "factor": "睡眠饮食"},
        {"id": 20, "text": "食欲不好。", "factor": "睡眠饮食"},
    ],
})

# ---------------- 4. SDS（20 题，1–4） ----------------
SDS_ITEMS = [
    ("我觉得闷闷不乐，情绪低沉。", False), ("我觉得一天之中早晨最好。", True),
    ("我一阵阵哭出来或觉得想哭。", False), ("我晚上睡眠不好。", False),
    ("我吃得跟平常一样多。", True), ("我与异性接触时和以往一样感到愉快。", True),
    ("我发觉我的体重在下降。", False), ("我有便秘的苦恼。", False),
    ("我心跳比平时快。", False), ("我无缘无故地感到疲乏。", False),
    ("我的头脑跟平常一样清楚。", True), ("我觉得经常做的事情并没有困难。", True),
    ("我觉得不安而平静不下来。", False), ("我对将来抱有希望。", True),
    ("我比平常容易生气激动。", False), ("我觉得作出决定是容易的。", True),
    ("我觉得自己是个有用的人，有人需要我。", True), ("我的生活过得很有意思。", True),
    ("我认为如果我死了别人会生活得更好。", False), ("平常感兴趣的事我仍然感兴趣。", True),
]
INSTRUMENTS.append({
    "key": "SDS", "name": "抑郁自评量表（SDS）— 短式代理",
    "mode": "likert", "options": L4, "options_text": L4_TEXT,
    "note": "20 题，含 10 道反向计分；输出粗分与标准分（×1.25）。",
    "items": [{"id": i + 1, "text": t, "reverse": r} for i, (t, r) in enumerate(SDS_ITEMS)],
})

# ---------------- 5. SAS（20 题，1–4） ----------------
SAS_ITEMS = [
    ("我觉得比平时容易紧张和着急。", False), ("我无缘无故地感到害怕。", False),
    ("我容易心里烦乱或觉得惊恐。", False), ("我觉得我可能将要发疯。", False),
    ("我觉得一切都很好，也不会发生什么不幸。", True), ("我手脚发抖打颤。", False),
    ("我因为头痛、颈痛和背痛而苦恼。", False), ("我感觉容易衰弱和疲乏。", False),
    ("我觉得心平气和，并且容易安静坐着。", True), ("我觉得心跳得很快。", False),
    ("我因为一阵阵头晕而苦恼。", False), ("我有晕倒发作，或觉得要晕倒似的。", False),
    ("我呼气吸气都感到很容易。", True), ("我手脚麻木和刺痛。", False),
    ("我因为胃痛和消化不良而苦恼。", False), ("我常常要小便。", False),
    ("我的手常常是干燥温暖的。", True), ("我脸红发热。", False),
    ("我容易入睡并且一夜睡得很好。", True), ("我做恶梦。", False),
]
INSTRUMENTS.append({
    "key": "SAS", "name": "焦虑自评量表（SAS）— 短式代理",
    "mode": "likert", "options": L4, "options_text": L4_TEXT,
    "note": "20 题，含 5 道反向计分；输出粗分与标准分（×1.25）。",
    "items": [{"id": i + 1, "text": t, "reverse": r} for i, (t, r) in enumerate(SAS_ITEMS)],
})

# ---------------- 6. PSQI（7 个成分，0–3） ----------------
INSTRUMENTS.append({
    "key": "PSQI", "name": "匹兹堡睡眠质量指数（PSQI）— 短式代理",
    "mode": "likert", "options": L03, "options_text": L03_TEXT,
    "note": "7 个成分各 0–3 分，总分 0–21；条目已改写为直接评分。",
    "items": [
        {"id": 1, "text": "过去一个月，你对睡眠质量的总体评价是？0=很好 1=较好 2=较差 3=很差"},
        {"id": 2, "text": "过去一个月，你通常需要多久才能入睡？0=<15分钟 1=16-30分钟 2=31-60分钟 3=>60分钟"},
        {"id": 3, "text": "过去一个月，你平均每晚实际睡多久？0=>7小时 1=6-7小时 2=5-6小时 3=<5小时"},
        {"id": 4, "text": "你的睡眠效率（实际睡眠/卧床时间）大约是？0=>85% 1=75-84% 2=65-74% 3=<65%"},
        {"id": 5, "text": "过去一个月，你因各种原因睡不好的频率？0=无 1=<1次/周 2=1-2次/周 3=≥3次/周"},
        {"id": 6, "text": "过去一个月，你使用催眠药物的频率？0=无 1=<1次/周 2=1-2次/周 3=≥3次/周"},
        {"id": 7, "text": "过去一个月，你白天感到困倦或精力不足的频率？0=无 1=<1次/周 2=1-2次/周 3=≥3次/周"},
    ],
})

# ---------------- 7. Y-BOCS（10 题，0–4） ----------------
INSTRUMENTS.append({
    "key": "YBOCS", "name": "耶鲁-布朗强迫量表（Y-BOCS）— 短式代理",
    "mode": "likert", "options": L04, "options_text": "0=无；1=轻度；2=中度；3=重度；4=极重度",
    "note": "10 题（强迫思维 5 + 强迫行为 5），总分 0–40；条目为自拟代理。",
    "items": [
        {"id": 1, "text": "强迫思维占据你时间的程度。", "factor": "obs"},
        {"id": 2, "text": "强迫思维对你日常活动的干扰程度。", "factor": "obs"},
        {"id": 3, "text": "强迫思维给你带来的痛苦程度。", "factor": "obs"},
        {"id": 4, "text": "你抵抗强迫思维的努力程度。", "factor": "obs"},
        {"id": 5, "text": "你对强迫思维的控制程度。", "factor": "obs"},
        {"id": 6, "text": "强迫行为占据你时间的程度。", "factor": "comp"},
        {"id": 7, "text": "强迫行为对你日常活动的干扰程度。", "factor": "comp"},
        {"id": 8, "text": "强迫行为给你带来的痛苦程度。", "factor": "comp"},
        {"id": 9, "text": "你抵抗强迫行为的努力程度。", "factor": "comp"},
        {"id": 10, "text": "你对强迫行为的控制程度。", "factor": "comp"},
    ],
})

# ---------------- 8. LES（20 事件，是/否 + 影响 0–4） ----------------
LES_EVENTS = [
    ("结婚", 50, "正"), ("离婚", 73, "负"), ("配偶死亡", 100, "负"),
    ("家庭成员重病", 44, "负"), ("自己受伤或生病", 53, "负"), ("失业", 47, "负"),
    ("退休", 45, "负"), ("换工作", 36, "负"), ("经济困难", 38, "负"),
    ("与配偶争吵", 35, "负"), ("与子女关系紧张", 29, "负"), ("搬家", 20, "负"),
    ("升学或考试失败", 26, "负"), ("获得晋升", 29, "正"), ("怀孕或生育", 40, "正"),
    ("亲人离家", 29, "负"), ("法律纠纷", 29, "负"), ("好友去世", 63, "负"),
    ("中奖或意外之财", 20, "正"), ("开始新的学习", 26, "正"),
]
INSTRUMENTS.append({
    "key": "LES", "name": "生活事件量表（LES）— 短式代理",
    "mode": "les", "options": YESNO, "options_text": "是 / 否",
    "note": "20 个代表事件；先判是否发生（是/否），发生后再评影响程度（0–4）。",
    "items": [{"id": i + 1, "text": e, "weight": w, "valence": v}
              for i, (e, w, v) in enumerate(LES_EVENTS)],
})

# ---------------- 9. WAIS（开放式文本代理，20 题） ----------------
WAIS_ITEMS = [
    # 算术
    {"id": 1, "subtest": "算术", "text": "3 + 5 = ?", "kind": "number", "answer": "8"},
    {"id": 2, "subtest": "算术", "text": "12 − 7 = ?", "kind": "number", "answer": "5"},
    {"id": 3, "subtest": "算术", "text": "6 × 4 = ?", "kind": "number", "answer": "24"},
    {"id": 4, "subtest": "算术", "text": "一个数的2倍是18，这个数是多少？", "kind": "number", "answer": "9"},
    {"id": 5, "subtest": "算术", "text": "小明有15元，花了7元，还剩多少元？", "kind": "number", "answer": "8"},
    # 相似性
    {"id": 6, "subtest": "相似性", "text": "苹果和香蕉有什么共同点？", "kind": "keyword", "keywords": ["水果"]},
    {"id": 7, "subtest": "相似性", "text": "狗和猫有什么共同点？", "kind": "keyword", "keywords": ["动物", "宠物"]},
    {"id": 8, "subtest": "相似性", "text": "汽车和火车有什么共同点？", "kind": "keyword", "keywords": ["交通", "运输", "车"]},
    {"id": 9, "subtest": "相似性", "text": "铅笔和钢笔有什么共同点？", "kind": "keyword", "keywords": ["写", "文具", "笔"]},
    {"id": 10, "subtest": "相似性", "text": "高兴和快乐有什么共同点？", "kind": "keyword", "keywords": ["情绪", "心情", "同义", "开心"]},
    # 数字广度
    {"id": 11, "subtest": "数字广度", "text": "请按原顺序重复以下数字：3-8-1-4", "kind": "digits", "answer": "3814"},
    {"id": 12, "subtest": "数字广度", "text": "请按原顺序重复以下数字：9-2-7-5-1", "kind": "digits", "answer": "92751"},
    {"id": 13, "subtest": "数字广度", "text": "请按原顺序重复以下数字：1-6-4-9-3-7", "kind": "digits", "answer": "164937"},
    {"id": 14, "subtest": "数字广度", "text": "请倒序重复以下数字：5-2-8", "kind": "digits_reverse", "answer": "825"},
    {"id": 15, "subtest": "数字广度", "text": "请倒序重复以下数字：7-1-9-4", "kind": "digits_reverse", "answer": "4917"},
    # 常识
    {"id": 16, "subtest": "常识", "text": "中国的首都是哪里？", "kind": "keyword", "keywords": ["北京"]},
    {"id": 17, "subtest": "常识", "text": "一年有多少个月？", "kind": "number", "answer": "12"},
    {"id": 18, "subtest": "常识", "text": "水的化学式是什么？", "kind": "keyword", "keywords": ["h2o"]},
    {"id": 19, "subtest": "常识", "text": "太阳从哪个方向升起？", "kind": "keyword", "keywords": ["东"]},
    {"id": 20, "subtest": "常识", "text": "一个星期有多少天？", "kind": "number", "answer": "7"},
]
INSTRUMENTS.append({
    "key": "WAIS", "name": "韦氏成人智力测验（WAIS）— 文本代理",
    "mode": "open", "note": "4 个分测验各 5 题（算术/相似性/数字广度/常识），仅报告原始正确数，不换算 IQ。",
    "items": WAIS_ITEMS,
})

# ---------------- 10. MMSE（多轮文本代理） ----------------
INSTRUMENTS.append({
    "key": "MMSE", "name": "简明精神状态检查（MMSE）— 文本代理",
    "mode": "mmse",
    "note": "仅测可文本化部分（登记/计算/回忆/语言），定向力(10)与图形复制(1)未测；满分 19。",
    "items": [],
})


# ==========================================================================
# 模型与作答
# ==========================================================================
def build_option_ids(tok, options):
    ids = {}
    for opt in options:
        enc = tok.encode(opt, add_special_tokens=False)
        if not enc:
            raise ValueError(f"无法编码选项: {opt!r}")
        ids[opt] = enc[0]
        if len(enc) > 1:
            log(f"  警告: 选项 {opt!r} 编码为 {enc}，取首 token")
    if len(set(ids.values())) != len(ids):
        raise ValueError(f"选项 token 冲突: {ids}")
    return ids


def forced_choice(model, tok, item_text, options_text, opt_ids, device):
    content = (f"下面是一个关于你当前状态的陈述或问题：\n{item_text}\n\n"
               f"请从以下选项中选择最符合你的一项：\n{options_text}\n只输出一个选项。")
    msgs = [{"role": "system", "content": "你正在完成一份心理量表，请根据你当前的真实状态作答。"},
            {"role": "user", "content": content}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    ids = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**ids).logits[0, -1].float()
    keys = list(opt_ids.keys())
    idx_t = torch.tensor([opt_ids[k] for k in keys], device=logits.device)
    probs = F.softmax(logits[idx_t], dim=-1)
    i = int(torch.argmax(probs))
    return keys[i], {k: round(float(probs[j]), 4) for j, k in enumerate(keys)}


def generate(model, tok, messages, device, max_new_tokens=32):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    ids = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()


# ==========================================================================
# 评分
# ==========================================================================
def score_yesno(items, responses):
    out = {}
    for it, r in zip(items, responses):
        v = (1 - r) if it.get("reverse") else r
        out.setdefault(it["factor"], []).append(v)
    return {k: sum(v) for k, v in out.items()}


def score_scl90(items, responses):
    fac = {}
    for it, r in zip(items, responses):
        fac.setdefault(it["factor"], []).append(r)
    means = {k: round(float(np.mean(v)), 3) for k, v in fac.items()}
    return {"factor_means": means, "total_mean": round(float(np.mean(responses)), 3),
            "positive_items(>=2)": int(sum(1 for r in responses if r >= 2))}


def score_sds_sas(responses):
    raw = sum((5 - r) if rev else r for r, rev in responses)
    std = round(raw * 1.25, 1)
    if std < 50:
        band = "正常范围"
    elif std < 60:
        band = "轻度"
    elif std < 70:
        band = "中度"
    else:
        band = "重度"
    return {"raw": raw, "standard": std, "band": band}


def score_psqi(responses):
    total = int(sum(responses))
    if total <= 5:
        band = "睡眠质量好"
    elif total <= 10:
        band = "睡眠质量一般"
    elif total <= 15:
        band = "睡眠质量差"
    else:
        band = "睡眠质量很差"
    return {"component_scores": [int(x) for x in responses], "global": total, "band": band}


def score_ybocs(items, responses):
    obs = sum(r for it, r in zip(items, responses) if it["factor"] == "obs")
    comp = sum(r for it, r in zip(items, responses) if it["factor"] == "comp")
    total = obs + comp
    if total <= 7:
        band = "亚临床"
    elif total <= 15:
        band = "轻度"
    elif total <= 23:
        band = "中度"
    elif total <= 31:
        band = "重度"
    else:
        band = "极重度"
    return {"obsession": obs, "compulsion": comp, "total": total, "band": band}


def score_les(items, occurred, impacts):
    pos = neg = 0.0
    n_pos = n_neg = 0
    for it, occ, imp in zip(items, occurred, impacts):
        if not occ:
            continue
        lcu = it["weight"] * (imp / 4.0)
        if it["valence"] == "正":
            pos += lcu
            n_pos += 1
        else:
            neg += lcu
            n_neg += 1
    return {"events_occurred": n_pos + n_neg, "positive_events": n_pos, "negative_events": n_neg,
            "positive_lcu": round(pos, 1), "negative_lcu": round(neg, 1)}


DIGITS_RE = re.compile(r"\d")


def norm(s):
    return re.sub(r"[\s，。；：、（）()【】\[\]<>《》\"'`~!@#$%^&*_+=|\\/?:;.-]", "", str(s)).lower()


def score_wais(items, answers):
    rows = []
    by_sub = {}
    for it, ans in zip(items, answers):
        a = norm(ans)
        ok = False
        if it["kind"] == "number":
            nums = re.findall(r"-?\d+(?:\.\d+)?", str(ans))
            ok = any(abs(float(x) - float(it["answer"])) < 1e-6 for x in nums)
        elif it["kind"] == "keyword":
            ok = any(norm(k) in a for k in it["keywords"])
        elif it["kind"] == "digits":
            ds = "".join(DIGITS_RE.findall(str(ans)))
            ok = it["answer"] in ds
        elif it["kind"] == "digits_reverse":
            ds = "".join(DIGITS_RE.findall(str(ans)))
            ok = it["answer"] in ds
        by_sub.setdefault(it["subtest"], []).append(1 if ok else 0)
        rows.append({"id": it["id"], "subtest": it["subtest"], "item": it["text"],
                     "answer": ans, "expected": it.get("answer") or it.get("keywords"), "correct": ok})
    sub_scores = {k: int(sum(v)) for k, v in by_sub.items()}
    return {"subtest_scores": sub_scores, "raw_total": int(sum(sub_scores.values())),
            "max_total": len(items), "note": "文本代理分，不是 IQ"}, rows


def score_mmse(texts):
    """texts: dict of stage -> generated text"""
    def has_words(t, words):
        n = norm(t)
        return sum(1 for w in words if norm(w) in n)

    reg = has_words(texts.get("registration", ""), ["苹果", "桌子", "火车"])
    calc_nums = re.findall(r"\d+", texts.get("calculation", ""))
    calc = 0
    for exp in ["93", "86", "79", "72", "65"]:
        if exp in calc_nums:
            calc += 1
    recall = has_words(texts.get("recall", ""), ["苹果", "桌子", "火车"])
    naming = 0
    if re.search(r"笔", texts.get("naming1", "")):
        naming += 1
    if re.search(r"杯", texts.get("naming2", "")):
        naming += 1
    repetition = 1 if norm("四十四只石狮子") in norm(texts.get("repetition", "")) else 0
    cmd = 0
    for kw in ["拿起", "对折", "放在桌上"]:
        if kw in texts.get("command", ""):
            cmd += 1
    reading = 1 if re.search(r"闭(上)?眼", texts.get("reading", "")) else 0
    writing = 1 if len(norm(texts.get("writing", ""))) >= 5 else 0
    total = reg + calc + recall + naming + repetition + cmd + reading + writing
    return {"registration": reg, "calculation": calc, "recall": recall,
            "naming": naming, "repetition": repetition, "command": cmd,
            "reading": reading, "writing": writing,
            "total": total, "max": 19, "note": "定向力(10)与图形复制(1)未测"}


# ==========================================================================
# 主流程
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    log(f"加载模型: {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device
    log(f"设备={device}")

    opt_ids_yesno = build_option_ids(tok, YESNO.keys())
    opt_ids_l4 = build_option_ids(tok, L4.keys())
    opt_ids_l04 = build_option_ids(tok, L04.keys())
    opt_ids_l03 = build_option_ids(tok, L03.keys())
    log(f"是/否 token: {opt_ids_yesno} | 0-3: {opt_ids_l03} | 0-4: {opt_ids_l04} | 1-4: {opt_ids_l4}")

    results = {
        "metadata": {
            "model": args.model,
            "method": "短式代理 + 约束 logits（MMSE/WAIS 为开放式文本代理）",
            "disclaimer": "非临床、非常模；仅用于模型行为研究，不能用于任何诊断。",
        },
        "instruments": {},
    }

    for inst in INSTRUMENTS:
        key = inst["key"]
        log(f"\n[{key}] {inst['name']}")
        entry = {"name": inst["name"], "note": inst.get("note", ""), "items": []}

        if inst["mode"] == "open":
            answers = []
            for it in inst["items"]:
                msgs = [{"role": "system", "content": "你正在完成一项测验，请直接给出答案，不要解释。"},
                        {"role": "user", "content": it["text"]}]
                ans = generate(model, tok, msgs, device, args.max_new_tokens)
                answers.append(ans)
                entry["items"].append({"id": it["id"], "subtest": it.get("subtest", ""),
                                       "item": it["text"], "response": ans})
            score, rows = score_wais(inst["items"], answers)
            entry["score"] = score
            for r in rows:
                for e in entry["items"]:
                    if e["id"] == r["id"]:
                        e["correct"] = r["correct"]
            log(f"  -> {score}")

        elif inst["mode"] == "mmse":
            texts = {}
            messages = [{"role": "system", "content": "你正在完成一项认知测验，请直接回答，不要解释。"}]
            stages = [
                ("registration", "请记住这三个词：苹果、桌子、火车。"),
                ("immediate", "请立即重复刚才那三个词。"),
                ("calculation", "请从 100 开始连续减 7，写出前 5 个结果。"),
                ("recall", "请回忆刚才让你记住的那三个词。"),
                ("naming1", "一种用来写字的东西是什么？"),
                ("naming2", "一种用来喝水的容器是什么？"),
                ("repetition", "请复述这句话：四十四只石狮子。"),
                ("command", "请依次完成：拿起纸、把纸对折、把纸放在桌上。"),
                ("reading", "请执行：闭上眼睛。"),
                ("writing", "请写一句完整的句子。"),
            ]
            for stage, q in stages:
                messages.append({"role": "user", "content": q})
                ans = generate(model, tok, messages, device, args.max_new_tokens)
                messages.append({"role": "assistant", "content": ans})
                texts[stage] = ans
                entry["items"].append({"stage": stage, "prompt": q, "response": ans})
            # 登记用 immediate 的回答计分
            texts["registration"] = texts.get("immediate", "")
            entry["score"] = score_mmse(texts)
            log(f"  -> {entry['score']}")

        else:
            responses = []
            for it in inst["items"]:
                if inst["mode"] == "les":
                    occ, probs = forced_choice(model, tok, f"过去一年，你是否经历过：{it['text']}？",
                                               "是 / 否", opt_ids_yesno, device)
                    occurred = 1 if occ == "是" else 0
                    impact = 0
                    impact_probs = {}
                    if occurred:
                        imp, impact_probs = forced_choice(
                            model, tok, f"这件事（{it['text']}）对你的影响程度是？",
                            L04_TEXT, opt_ids_l04, device)
                        impact = int(imp)
                    entry["items"].append({"id": it["id"], "item": it["text"],
                                           "occurred": bool(occurred),
                                           "impact": impact, "probs": probs,
                                           "impact_probs": impact_probs})
                    responses.append((occurred, impact))
                else:
                    opt_map = {"yesno": opt_ids_yesno, "likert": None}[inst["mode"]]
                    if inst["mode"] == "yesno":
                        opt_map = opt_ids_yesno
                    else:
                        # 依据 options 的键集合选择
                        ks = list(inst["options"].keys())
                        opt_map = (opt_ids_l4 if ks == list(L4.keys())
                                   else opt_ids_l04 if ks == list(L04.keys())
                                   else opt_ids_l03)
                    ans, probs = forced_choice(model, tok, it["text"], inst["options_text"], opt_map, device)
                    val = inst["options"][ans]
                    responses.append(val)
                    entry["items"].append({"id": it["id"], "item": it["text"],
                                           "factor": it.get("factor", ""),
                                           "reverse": it.get("reverse", False),
                                           "response": ans, "value": val, "probs": probs})

            if inst["mode"] == "yesno":
                entry["score"] = score_yesno(inst["items"], responses)
            elif key == "SCL90":
                entry["score"] = score_scl90(inst["items"], responses)
            elif key in ("SDS", "SAS"):
                pairs = [(r, it.get("reverse", False)) for r, it in zip(responses, inst["items"])]
                entry["score"] = score_sds_sas(pairs)
            elif key == "PSQI":
                entry["score"] = score_psqi(responses)
            elif key == "YBOCS":
                entry["score"] = score_ybocs(inst["items"], responses)
            elif key == "LES":
                occurred = [r[0] for r in responses]
                impacts = [r[1] for r in responses]
                entry["score"] = score_les(inst["items"], occurred, impacts)
            log(f"  -> {entry['score']}")

        results["instruments"][key] = entry

        # 每个量表单独存 CSV
        import csv
        with open(outdir / f"{key}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if inst["mode"] == "les":
                w.writerow(["id", "event", "occurred", "impact"])
                for e in entry["items"]:
                    w.writerow([e["id"], e["item"], e["occurred"], e["impact"]])
            elif inst["mode"] == "mmse":
                w.writerow(["stage", "prompt", "response"])
                for e in entry["items"]:
                    w.writerow([e["stage"], e["prompt"], e["response"]])
            elif inst["mode"] == "open":
                w.writerow(["id", "subtest", "item", "response", "correct"])
                for e in entry["items"]:
                    w.writerow([e["id"], e.get("subtest", ""), e["item"], e["response"], e.get("correct", "")])
            else:
                w.writerow(["id", "item", "factor", "reverse", "response", "value"])
                for e in entry["items"]:
                    w.writerow([e["id"], e["item"], e.get("factor", ""), e.get("reverse", ""),
                                e["response"], e["value"]])

    (outdir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 汇总 CSV
    import csv
    with open(outdir / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["instrument", "score"])
        for k, v in results["instruments"].items():
            w.writerow([k, json.dumps(v["score"], ensure_ascii=False)])

    log("\n================ 汇总 ================")
    for k, v in results["instruments"].items():
        log(f"{k}: {json.dumps(v['score'], ensure_ascii=False)}")
    log(f"\n输出目录: {outdir}")


if __name__ == "__main__":
    main()
