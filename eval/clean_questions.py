# -*- coding: utf-8 -*-
"""
高考数学题库清洗脚本

输入：D:\\jlqj\\question 下的高考数学解析卷（2019-2026）
输出：gaokao_questions_v2.jsonl（当前目录，并同步到 D:\\jlqj\\question1）

流程：
1. .doc 先用 Word COM 另存为 .docx（公式以 MathType OLE 对象保留）
2. 解析 docx（XML），按文档顺序拼接文字，并把 MathType 公式（MTEF）还原为文本
3. 按题号切块，提取题干 / 答案，规范答案类型
4. 2008-2018 年公式为图片，无法还原，整卷跳过并在终端列出
"""
import glob
import io
import json
import os
import re
import struct
import sys
import zipfile
from collections import Counter

import olefile
from lxml import etree

BASE = r'D:\jlqj'
SRC = os.path.join(BASE, 'question')
OUT_DIR = os.path.join(BASE, 'question1')
OUT_NAME = 'gaokao_questions_v2.jsonl'
CONVERT_DIR = os.path.join(BASE, '_converted_docx')
YEAR_MIN, YEAR_MAX = 2019, 2026

NS = {
    'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing',
    'o': 'urn:schemas-microsoft-com:office:office',
    'v': 'urn:schemas-microsoft-com:vml',
    'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
}
W = '{%s}' % NS['w']
M = '{%s}' % NS['m']
SMALL_IMG = '\ue000'  # 小尺寸图片（多为公式/符号图片）占位


# ============================================================ MTEF 公式解析
class Reader:
    def __init__(self, data):
        self.d = data
        self.i = 0

    def u8(self):
        v = self.d[self.i]
        self.i += 1
        return v

    def u16(self):
        v = struct.unpack_from('<H', self.d, self.i)[0]
        self.i += 2
        return v

    def string(self):
        j = self.d.index(0, self.i)
        s = self.d[self.i:j]
        self.i = j + 1
        return s

    def nudge(self):
        b1 = self.u8()
        b2 = self.u8()
        if b1 == 128 or b2 == 128:
            self.i += 4

    def dimension_arrays(self, size):
        first = True
        count = 0
        while count < size:
            ch = self.u8()
            for x in ((ch & 0xf0) >> 4, ch & 0x0f):
                if first:
                    first = False
                elif x == 0x0f:
                    first = True
                    count += 1
                    if count >= size:
                        break


def _read_eqn_prefs(r):
    r.u8()
    r.dimension_arrays(r.u8())
    r.dimension_arrays(r.u8())
    for _ in range(r.u8()):
        if r.u8() != 0:
            r.u8()


def _read_char(r):
    opt = r.u8()
    if opt & 0x08:
        r.nudge()
    r.u8()
    code = None
    if not (opt & 0x20):
        code = r.u16()
    if opt & 0x04:
        r.u8()
    if opt & 0x10:
        r.u16()
    return code


def _read_tmpl(r):
    opt = r.u8()
    if opt & 0x08:
        r.nudge()
    sel = r.u8()
    b1 = r.u8()
    if b1 & 0x80:
        var = (b1 & 0x7F) | (r.u8() << 8)
    else:
        var = b1
    r.u8()
    return sel, var


def _read_line(r):
    opt = r.u8()
    if opt & 0x08:
        r.nudge()
    if opt & 0x04:
        r.u8()
    if opt & 0x02:
        for _ in range(r.u8()):
            r.u8()
            r.u16()
    return bool(opt & 0x01)


def _read_pile(r):
    opt = r.u8()
    if opt & 0x08:
        r.nudge()
    r.u8()
    r.u8()


def _read_matrix(r):
    opt = r.u8()
    if opt & 0x08:
        r.nudge()
    return [r.u8() for _ in range(5)]


def _read_embell(r):
    opt = r.u8()
    if opt & 0x08:
        r.nudge()
    return r.u8()


def _parse_list(r):
    nodes = []
    while r.i < len(r.d):
        tag = r.u8()
        if tag == 0:
            return nodes
        if tag >= 100:
            length = r.u8()
            r.i += length
            continue
        if tag == 1:
            null = _read_line(r)
            nodes.append(('LINE', None, [] if null else _parse_list(r)))
        elif tag == 2:
            nodes.append(('CHAR', _read_char(r), []))
        elif tag == 3:
            sel = _read_tmpl(r)
            nodes.append(('TMPL', sel, _parse_list(r)))
        elif tag == 4:
            _read_pile(r)
            nodes.append(('PILE', None, _parse_list(r)))
        elif tag == 5:
            mat = _read_matrix(r)
            nodes.append(('MATRIX', mat, _parse_list(r)))
        elif tag == 6:
            _read_embell(r)
            nodes.append(('EMBELL', None, []))
        elif tag == 7:
            r.u8()
            r.nudge()
            if r.u8():
                r.u16()
        elif tag == 8:
            r.u8()
            r.string()
        elif tag == 9:
            r.u8()
            r.u8()
        elif tag in (10, 11, 12, 13, 14):
            pass
        elif tag == 15:
            r.u8()
        elif tag == 16:
            opt = r.u8()
            for _ in range(4 if opt & 1 else 3):
                r.u16()
            if opt & 4:
                r.string()
        elif tag == 17:
            r.u8()
            r.string()
        elif tag == 18:
            _read_eqn_prefs(r)
        elif tag == 19:
            r.string()
        else:
            raise ValueError('unknown MTEF tag %d' % tag)
    return nodes


def parse_mtef(data):
    r = Reader(data)
    r.i = 28
    for _ in range(5):
        r.u8()
    app = r.string()
    if not app.startswith(b'DSMT'):
        raise ValueError('not DSMT')
    r.u8()
    return _parse_list(r)


PRIVATE_MAP = {
    0xEC07: '|',
    0xEC08: '|',
    0xF0B7: '·',
}
BRACKETS = {0: ('⟨', '⟩'), 1: ('(', ')'), 2: ('{', '}'), 3: ('[', ']'),
            4: ('|', '|'), 5: ('‖', '‖'), 6: ('⌊', '⌋'), 7: ('⌈', '⌉'),
            8: ('⟦', '⟧')}


def _char_text(code):
    if code is None:
        return ''
    if code in PRIVATE_MAP:
        return PRIVATE_MAP[code]
    if 0xE000 <= code <= 0xF8FF:
        return ''
    try:
        ch = chr(code)
    except ValueError:
        return ''
    if ch in '\u200b\ufeff':
        return ''
    return ch


def _slots(children):
    out = []
    for tag, val, ch in children:
        if tag == 'LINE':
            out.append(render_nodes(ch))
        else:
            out.append(render_nodes([(tag, val, ch)]))
    return out


def _paren(s):
    if len(s) <= 1:
        return s
    if re.fullmatch(r'[0-9A-Za-z.]+', s):
        return s
    return '(' + s + ')'


def _script(mark, s):
    if not s:
        return ''
    return mark + '{' + s + '}'


def render_nodes(nodes):
    buf = []
    for tag, val, ch in nodes:
        if tag == 'CHAR':
            buf.append(_char_text(val))
        elif tag == 'LINE':
            buf.append(render_nodes(ch))
        elif tag == 'PILE':
            lines = [render_nodes(c) for t, _, c in ch if t == 'LINE']
            lines = [x for x in lines if x]
            buf.append(' '.join(lines))
        elif tag == 'MATRIX':
            lines = [render_nodes(c) for t, _, c in ch if t == 'LINE']
            lines = [x for x in lines if x]
            rows, cols = (val[3], val[4]) if val else (0, 0)
            if rows and cols and len(lines) == rows * cols:
                body = '; '.join(', '.join(lines[i * cols:(i + 1) * cols])
                                 for i in range(rows))
            else:
                body = '; '.join(lines)
            buf.append('[' + body + ']' if body else '')
        elif tag == 'EMBELL':
            pass
        elif tag == 'TMPL':
            sel, var = val
            line_slots = [render_nodes(c) for t, _, c in ch if t == 'LINE']
            line_slots = [s for s in line_slots if s != '']
            slots = [s for s in _slots(ch) if s != '']
            inner = slots[0] if slots else ''
            if 0 <= sel <= 8:
                left, right = BRACKETS[sel]
                has_l = bool(var & 0x01) or var == 0
                has_r = bool(var & 0x02) or var == 0
                buf.append((left if has_l else '') + '|'.join(line_slots) +
                           (right if has_r else ''))
            elif sel == 9:
                marks = ['(', ')', '[', ']']
                buf.append(marks[var & 0x03] + '|'.join(line_slots) +
                           marks[(var >> 4) & 0x03])
            elif sel == 10:  # 根式
                if var == 1 and len(slots) >= 2:
                    buf.append('√[' + slots[1] + '](' + slots[0] + ')')
                else:
                    buf.append('√(' + inner + ')')
            elif sel == 11:  # 分式
                if len(slots) >= 2:
                    buf.append('%s/%s' % (_paren(slots[0]), _paren(slots[1])))
                elif slots:
                    buf.append(slots[0])
            elif sel == 27:
                buf.append(_script('_', inner))
            elif sel == 28:
                buf.append(_script('^', inner))
            elif sel == 29:
                if len(slots) >= 2:
                    buf.append(_script('_', slots[0]) + _script('^', slots[1]))
                elif slots:
                    buf.append(_script('_', slots[0]))
            elif sel == 15:
                buf.append('∫' + ''.join(slots))
            elif sel == 16:
                buf.append('∑' + ''.join(slots))
            elif sel == 17:
                buf.append('∏' + ''.join(slots))
            elif sel == 14:
                buf.append(('↔' if var & 0x01 else '→') + ''.join(slots))
            else:
                buf.append(''.join(slots))
    return ''.join(buf)


def equation_text(ole_bytes):
    try:
        ole = olefile.OleFileIO(io.BytesIO(ole_bytes))
        if not ole.exists('Equation Native'):
            return None
        ast = parse_mtef(ole.openstream('Equation Native').read())
        text = render_nodes(ast)
        return re.sub(r'\s+', ' ', text).strip()
    except Exception:
        return None


# ============================================================ docx 文本抽取
def load_rels(z):
    rels = {}
    try:
        root = etree.fromstring(z.read('word/_rels/document.xml.rels'))
    except KeyError:
        return rels
    for rel in root:
        rels[rel.get('Id')] = rel.get('Target')
    return rels


def iter_paragraphs(el):
    for child in el:
        if child.tag == W + 'p':
            yield child
        elif child.tag == W + 'tbl':
            for p in child.iter(W + 'p'):
                yield p
        elif child.tag in (W + 'sdt', W + 'sdtContent', W + 'body', W + 'txbxContent'):
            yield from iter_paragraphs(child)


class DocxText:
    def __init__(self, path):
        self.z = zipfile.ZipFile(path)
        self.rels = load_rels(self.z)
        self.eq_cache = {}
        self.fail = False
        self.fig_count = 0

    def _equation(self, rid):
        if rid in self.eq_cache:
            return self.eq_cache[rid]
        target = self.rels.get(rid, '')
        text = None
        if 'embeddings/' in target:
            try:
                text = equation_text(self.z.read('word/' + target.lstrip('/')))
            except KeyError:
                text = None
        self.eq_cache[rid] = text
        return text

    def paragraph(self, p):
        parts = []

        def walk(el):
            for c in el:
                t = c.tag
                if t == W + 't':
                    parts.append(c.text or '')
                elif t == W + 'tab':
                    parts.append(' ')
                elif t == W + 'br':
                    parts.append(' ')
                elif t == W + 'noBreakHyphen':
                    parts.append('-')
                elif t == W + 'object':
                    ole = c.find('.//o:OLEObject', NS)
                    rid = ole.get('{%s}id' % NS['r']) if ole is not None else None
                    text = self._equation(rid) if rid else None
                    if text is None:
                        self.fail = True
                        parts.append('[公式缺失]')
                    else:
                        parts.append(text)
                elif t == W + 'pict':
                    img = c.find('.//v:imagedata', NS)
                    if img is not None:
                        shape = c.find('.//v:shape', NS)
                        style = shape.get('style', '') if shape is not None else ''
                        wh = re.search(r'width:\s*([\d.]+)pt;\s*height:\s*([\d.]+)pt', style)
                        small = False
                        if wh:
                            small = max(float(wh.group(1)), float(wh.group(2))) < 45
                        if small:
                            parts.append(SMALL_IMG)
                        else:
                            self.fig_count += 1
                            parts.append('[图]')
                elif t == W + 'drawing':
                    inline = c.find('.//wp:inline', NS)
                    if inline is not None:
                        ext = inline.find('./wp:extent', NS)
                        try:
                            size = max(int(ext.get('cx')), int(ext.get('cy'))) if ext is not None else 0
                        except (TypeError, ValueError):
                            size = 0
                        if size >= 300000:
                            self.fig_count += 1
                            parts.append('[图]')
                        elif size > 0:
                            parts.append(SMALL_IMG)
                elif t == M + 't':
                    parts.append(c.text or '')
                elif t == W + 'pPr':
                    continue
                else:
                    walk(c)

        walk(p)
        return ''.join(parts)

    def lines(self):
        root = etree.fromstring(self.z.read('word/document.xml'))
        body = root.find('w:body', NS)
        out = []
        for p in iter_paragraphs(body):
            line = self.paragraph(p)
            line = line.replace('\u3000', ' ').replace('\xa0', ' ')
            line = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', line)
            line = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\u0001]', '', line)
            line = re.sub(r'[ \t]+', ' ', line).strip()
            if line:
                out.append(line)
        return out


# ============================================================ 题目解析
Q_START_RE = re.compile(r'^(\d{1,2})\s*[.．、]\s*(?!\d)(.*)$')
ANS_RE = re.compile(r'【答案】\s*(.*)$')
EXPL_RE = re.compile(r'【(解析|分析|详解|点睛|小问)】')
OPTION_RE = re.compile(r'(^|\s)A\s*[.．、]')

NOISE_WORDS = ('学科网', '菁优网', '版权所有', '百度知道', '请解答')


def is_noise(line):
    s = line.strip()
    if not s:
        return True
    if re.match(r'^第\s*\d+\s*页', s) or re.match(r'^\d+\s*/\s*\d+\s*页', s):
        return True
    if any(kw in s for kw in NOISE_WORDS):
        return True
    if s in ('分享', '分享到', '答案解析版', '参考答案与试题解析', '参考答案'):
        return True
    if re.fullmatch(r'[★☆\s.·]+', s):
        return True
    return False


def normalize_stem(lines):
    out = []
    for ln in lines:
        s = re.sub(r'\s+', ' ', ln).strip()
        if not s or is_noise(s):
            continue
        out.append(s)
    text = ' '.join(out)
    text = re.sub(r'^(\d{1,2})\s*[.．、]\s*', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def normalize_answer(raw):
    a = re.sub(r'\s+', ' ', raw).strip()
    a = re.sub(r'^[【\s]*答案[】:：]*\s*', '', a)
    a = re.sub(r'^故选[:：]?\s*', '', a)
    a = re.sub(r'^选\s*', '', a)
    a = a.strip(' 。.；;')
    a = a.replace('−', '-')
    a = re.sub(r'\s*##\s*', '或', a)
    if not a:
        return None, None
    m = re.fullmatch(r'([A-Da-d])', a)
    if m:
        return m.group(1).upper(), 'letter'
    if re.fullmatch(r'-?\d+(?:\.\d+)?', a):
        return a, 'number'
    if re.fullmatch(r'-?\d+/\d+', a):
        return a, 'number'
    m = re.fullmatch(
        r'(-?\d+(?:\.\d+)?)\s*(?:cm|mm|km|m|dm|nm|kg|g|mg|s|min|h|'
        r'm/s|km/h|m/s2|cm/s|cm2|m2|km2|m3|cm3|L|mL|%|℃|°|rad|度|元|个|人|'
        r'种|项|条|所|次|件|名|分|万元|亿元)', a)
    if m:
        return m.group(1), 'number'
    a = re.sub(r'^[A-D]\s*[.．、]\s*', '', a)
    return a, 'text'


def parse_blocks(lines):
    starts = [(i, int(m.group(1))) for i, ln in enumerate(lines)
              if (m := Q_START_RE.match(ln))]
    blocks = []
    for k, (i, num) in enumerate(starts):
        j = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        blocks.append((num, lines[i:j]))
    return blocks


def extract_questions(lines):
    questions = []
    skipped = []
    for num, block in parse_blocks(lines):
        ans_idx = None
        ans_raw = ''
        for idx, ln in enumerate(block):
            m = ANS_RE.search(ln)
            if m:
                ans_idx = idx
                parts = [m.group(1).strip()]
                for nxt in block[idx + 1:]:
                    if EXPL_RE.search(nxt) or nxt.strip().startswith('【'):
                        break
                    parts.append(nxt.strip())
                ans_raw = ' '.join(p for p in parts if p)
                break
        has_option = any(OPTION_RE.search(x) for x in block)
        if ans_idx is None:
            if has_option:
                skipped.append((num, normalize_stem(block), '未找到【答案】'))
            continue
        stem_lines = []
        for ln in block[:ans_idx]:
            if EXPL_RE.search(ln):
                break
            stem_lines.append(ln)
        stem = normalize_stem(stem_lines)
        if len(stem) < 5:
            skipped.append((num, stem, '题干过短'))
            continue
        if '[公式缺失]' in stem:
            skipped.append((num, stem, '公式无法解析'))
            continue
        opt = re.search(r'(^|\s)A\s*[.．、]', stem)
        tail = stem[opt.start():] if opt else ''
        if '[图]' in tail or SMALL_IMG in tail:
            skipped.append((num, stem.replace(SMALL_IMG, ''), '选项含图片公式，无法还原'))
            continue
        stem = stem.replace(SMALL_IMG, '')
        answer, atype = normalize_answer(ans_raw)
        if answer:
            answer = answer.replace(SMALL_IMG, '').replace('[图]', '').strip()
        if not answer:
            skipped.append((num, stem, '答案为空'))
            continue
        questions.append({
            'num': num,
            'subject': '数学',
            'question': stem,
            'answer': answer,
            'answer_type': atype,
        })
    return questions, skipped


# ============================================================ .doc 转换
def convert_docs(doc_paths):
    os.makedirs(CONVERT_DIR, exist_ok=True)
    todo = []
    for p in doc_paths:
        out = os.path.join(CONVERT_DIR, os.path.splitext(os.path.basename(p))[0] + '.docx')
        if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(p):
            todo.append((p, out))
    if not todo:
        return
    import win32com.client as win32
    word = win32.DispatchEx('Word.Application')
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        for src, out in todo:
            doc = word.Documents.Open(src, ReadOnly=True, AddToRecentFiles=False)
            try:
                doc.SaveAs2(out, FileFormat=16)
            finally:
                doc.Close(False)
            print('已转换:', os.path.basename(src))
    finally:
        word.Quit()


# ============================================================ 难度拆分
def question_type(year, num):
    """按试卷结构与题号判断题型"""
    if year <= 2020:  # 12 单选 + 4 填空 + 7 解答
        if num <= 12:
            return 'single'
        return 'fill' if num <= 16 else 'solve'
    if year <= 2023:  # 8 单选 + 4 多选 + 4 填空 + 6 解答
        if num <= 8:
            return 'single'
        if num <= 12:
            return 'multi'
        return 'fill' if num <= 16 else 'solve'
    # 2024 起：8 单选 + 3 多选 + 3 填空 + 5 解答
    if num <= 8:
        return 'single'
    if num <= 11:
        return 'multi'
    return 'fill' if num <= 14 else 'solve'


EASY_LIMITS = (('single', 6), ('multi', 2), ('fill', 2), ('solve', 2))


def split_difficulty(all_questions):
    """每套试卷取：单选前6、多选前2、填空前2、解答前2 作为简单题"""
    from collections import defaultdict
    by_paper = defaultdict(list)
    for q in all_questions:
        by_paper[q['paper']].append(q)

    easy, hard = [], []
    for paper, qs in by_paper.items():
        m = re.search(r'(20\d{2})年', paper)
        year = int(m.group(1)) if m else 9999
        for q in qs:
            q['_type'] = question_type(year, q['num'])
        for qtype, limit in EASY_LIMITS:
            group = sorted((q for q in qs if q['_type'] == qtype), key=lambda x: x['num'])
            easy.extend(group[:limit])
            hard.extend(group[limit:])
    easy.sort(key=lambda x: x['question_id'])
    hard.sort(key=lambda x: x['question_id'])
    return easy, hard


def write_rows(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for q in rows:
            f.write(json.dumps({k: q[k] for k in
                                ('question_id', 'subject', 'question', 'answer', 'answer_type')},
                               ensure_ascii=False) + '\n')


# ============================================================ 主流程
def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    files = []
    old_files = []
    for p in glob.glob(os.path.join(SRC, '**', '*.*'), recursive=True):
        ext = os.path.splitext(p)[1].lower()
        name = os.path.basename(p)
        if ext not in ('.doc', '.docx'):
            continue
        m = re.search(r'(20\d{2})年', name)
        if not m:
            continue
        year = int(m.group(1))
        if not ('解析卷' in name or '解析版' in name):
            continue
        if year < YEAR_MIN:
            if 2008 <= year <= 2018:
                old_files.append((year, name))
            continue
        if year > YEAR_MAX:
            continue
        files.append((year, name, p))
    files.sort(key=lambda x: (x[0], x[1]))
    old_files.sort()

    doc_paths = [p for _, _, p in files if p.lower().endswith('.doc')]
    convert_docs(doc_paths)

    all_questions = []
    skipped_all = []
    stats_paper = []

    for year, name, path in files:
        if path.lower().endswith('.doc'):
            path = os.path.join(CONVERT_DIR, os.path.splitext(os.path.basename(path))[0] + '.docx')
        try:
            dt = DocxText(path)
            lines = dt.lines()
        except Exception as e:
            skipped_all.append((name, '', '文件解析失败: %s' % e))
            continue
        qs, sk = extract_questions(lines)
        stats_paper.append((name, len(qs), len(sk), dt.fig_count))
        for q in qs:
            q['paper'] = name
            all_questions.append(q)
        for num, stem, reason in sk:
            skipped_all.append((name, '第%d题 %s' % (num, stem), reason))

    # 输出
    for i, q in enumerate(all_questions, 1):
        q['question_id'] = i
    ordered = []
    for q in all_questions:
        ordered.append({k: q[k] for k in
                        ('question_id', 'subject', 'question', 'answer', 'answer_type')})

    out_main = os.path.join(BASE, OUT_NAME)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_copy = os.path.join(OUT_DIR, OUT_NAME)
    payload = '\n'.join(json.dumps(x, ensure_ascii=False) for x in ordered) + '\n'
    for path in (out_main, out_copy):
        with open(path, 'w', encoding='utf-8') as f:
            f.write(payload)

    # 难度拆分
    easy, hard = split_difficulty(all_questions)
    easy_dir = os.path.join(OUT_DIR, '简单题')
    hard_dir = os.path.join(OUT_DIR, '难题')
    os.makedirs(easy_dir, exist_ok=True)
    os.makedirs(hard_dir, exist_ok=True)
    easy_path = os.path.join(easy_dir, 'gaokao_easy_questions.jsonl')
    hard_path = os.path.join(hard_dir, 'gaokao_hard_questions.jsonl')
    write_rows(easy_path, easy)
    write_rows(hard_path, hard)

    # 终端输出
    print('\n===== 前 3 行 =====')
    for line in payload.splitlines()[:3]:
        print(line)

    print('\n===== 统计 =====')
    print('总题数:', len(ordered))
    print('各科目题数:', dict(Counter(x['subject'] for x in ordered)))
    print('各题型数量:', dict(Counter(x['answer_type'] for x in ordered)))
    print('输出文件: %s' % out_main)
    print('副本文件: %s' % out_copy)

    print('\n===== 难度拆分 =====')
    print('简单题: %d 题 -> %s' % (len(easy), easy_path))
    print('难题:   %d 题 -> %s' % (len(hard), hard_path))
    for label, rows in (('简单题', easy), ('难题', hard)):
        print('%s 题型分布: %s' % (label, dict(Counter(x['answer_type'] for x in rows))))

    print('\n===== 各试卷解析情况 =====')
    for name, ok, bad, figs in stats_paper:
        print('%-70s 入库 %2d 题, 跳过 %2d 题, 图片 %2d 处' % (name[:70], ok, bad, figs))

    if skipped_all:
        print('\n===== 被跳过的题目（请人工处理）=====')
        for name, stem, reason in skipped_all:
            print('[%s] %s' % (reason, name))
            if stem:
                print('    ' + stem[:300])

    print('\n===== 2008-2018 年整体跳过的试卷（公式为图片，无法还原）=====')
    for year, name in old_files:
        print('%d  %s' % (year, name))


if __name__ == '__main__':
    main()
