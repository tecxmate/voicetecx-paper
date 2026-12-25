"""The metrics of the paper: mixed error rate (MER), its Chinese and English parts, punctuation F1, and bootstrap
intervals. Standard library only (plus hant.py for the Simplified to Traditional conversion).

Error rates
  Both the reference and the output are converted to Traditional characters (hant.to_traditional) and folded the
  same way: 台 = 臺, full-width digits and Latin letters = half-width, ％ = %, and a run of Chinese numerals = digits
  (三 = 3, 十五 = 15, 一千二百三十五 = 1235; a run without 十, 百 or 千 is read digit by digit, 零九一二 = 0912; 萬 stays a
  character). Then the text is cut into tokens: a Latin word ([A-Za-z][A-Za-z0-9'’]*, lower case) is one English token;
  every other character that is not a space, a punctuation mark, a quote, bracket, dash or similar symbol is one
  Chinese-part token (Han characters, digits, %). Punctuation marks are not tokens.
  MER = edit distance over the token sequence / reference tokens, pooled over the clips of a set (summed errors over
  summed reference tokens). CER and WER are the same over the Chinese-part tokens alone and the English words alone.

Punctuation F1 (per clip, then the mean over the clips of a set)
  The marks ，。？！、：；,.?!:; are matched by position after the characters are aligned: both texts lose their marks
  and spaces and are lower-cased, the two strings are aligned (difflib.SequenceMatcher), and a mark of the output is
  correct when it follows the same reference character as the same reference mark. Full-width and half-width marks
  are the same mark, and 、 counts as ，. A clip whose reference and output both hold no mark scores 100. The reference
  is converted to Traditional characters first; the output is scored as written.
"""
import difflib
import random
import re

from hant import to_traditional

# ---- tokens for the error rates -------------------------------------------------------------------------------------
MARKS = '，。？！、：；,.?!:;'
HALF = {'，': ',', '。': '.', '？': '?', '！': '!', '、': ',', '：': ':', '；': ';'}
FOLD = str.maketrans({'台': '臺', '％': '%',
                      **{chr(0xFF10 + i): chr(0x30 + i) for i in range(10)},
                      **{chr(0xFF21 + i): chr(0x41 + i) for i in range(26)},
                      **{chr(0xFF41 + i): chr(0x61 + i) for i in range(26)}})
LATIN = re.compile(r"[A-Za-z][A-Za-z0-9'’]*")
# neither marks nor tokens: quotes, brackets, dashes, ellipses, slashes and symbols around words
OTHER = set('「」『』（）()[]【】《》〈〉""\'\'‘’“”…‥—–-~～/\\·•*#_|<>')
CN_DIGIT = {'零': 0, '〇': 0, '一': 1, '二': 2, '兩': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
CN_UNIT = {'十': 10, '百': 100, '千': 1000}
CN_RUN = re.compile('[零〇一二兩三四五六七八九十百千]+')


def cn_number(run):
    """A run of Chinese numerals as digits; a run that is not one clean number stays as it is (二三十)."""
    if not any(c in CN_UNIT for c in run):
        return ''.join(str(CN_DIGIT[c]) for c in run)
    total, cur = 0, None
    for c in run:
        if c in CN_DIGIT:
            if cur is not None:
                return run
            cur = CN_DIGIT[c]
        else:
            total += (1 if cur is None else cur) * CN_UNIT[c]
            cur = None
    return str(total + (cur or 0))


def fold(s):
    """台 = 臺, full-width = half-width, Chinese numerals = digits. Spaces go around the digits so that they never join
    a Latin word (call一下 becomes call 1 下, not the word call1)."""
    return CN_RUN.sub(lambda m: f' {cn_number(m.group(0))} ', s.translate(FOLD))


def _in_number(s, k):
    """A comma or point between two digits (35,000, 3.5) belongs to the number."""
    return 0 < k < len(s) - 1 and s[k] in ',.，。' and s[k - 1].isdigit() and s[k + 1].isdigit()


def segment(text):
    """The folded text as ('zh', character), ('en', word) and ('p', mark) tokens, in order."""
    s, out, k = fold(text), [], 0
    while k < len(s):
        c = s[k]
        m = LATIN.match(s, k)
        if m:
            out.append(('en', m.group(0).lower().replace('’', "'")))
            k = m.end()
            continue
        if c in MARKS and not _in_number(s, k):
            out.append(('p', HALF.get(c, c)))
        elif c in MARKS or c.isspace() or c in OTHER:
            pass
        else:
            out.append(('zh', c))
        k += 1
    return out


def edits(a, b):
    """Levenshtein distance between two sequences."""
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)]


def counts(ref, hyp):
    """Error and reference-token counts of one clip: all tokens (MER), Chinese part (CER), English words (WER)."""
    r = segment(to_traditional(ref))
    h = segment(to_traditional(hyp))
    pick = lambda seg, kinds: [t for k, t in seg if k in kinds]
    rt, ht = pick(r, ('zh', 'en')), pick(h, ('zh', 'en'))
    rz, hz = pick(r, ('zh',)), pick(h, ('zh',))
    re_, he = pick(r, ('en',)), pick(h, ('en',))
    return {'mer_err': edits(rt, ht), 'mer_n': len(rt), 'zh_err': edits(rz, hz), 'zh_n': len(rz),
            'en_err': edits(re_, he), 'en_n': len(re_)}


def pooled(rows):
    """Clip counts -> pooled MER, CER and WER in %, and the reference token totals."""
    t = {k: sum(r[k] for r in rows) for k in rows[0]}
    rate = lambda e, n: 100 * e / max(n, 1)
    return {'mer': rate(t['mer_err'], t['mer_n']), 'cer': rate(t['zh_err'], t['zh_n']),
            'wer': rate(t['en_err'], t['en_n']), 'n_tok': t['mer_n'], 'n_zh': t['zh_n'], 'n_en': t['en_n']}


def bootstrap_ci(rows, key='mer', n=1000, seed=7):
    """95 % interval of a pooled rate, resampling clips with replacement (1,000 times, seed 7)."""
    rnd, v = random.Random(seed), []
    for _ in range(n):
        v.append(pooled([rnd.choice(rows) for _ in rows])[key])
    v.sort()
    return v[int(0.025 * n)], v[int(0.975 * n) - 1]


# ---- punctuation ----------------------------------------------------------------------------------------------------
def plain(s):
    """The text without marks and spaces, lower case: the characters that the marks are aligned on."""
    return ''.join(c.lower() for c in s if c not in MARKS and not c.isspace())


def marks_at(s, keep_enumeration_comma=False):
    """{(number of plain characters before the mark, mark)}. Marks are half-width, 、 = , unless
    keep_enumeration_comma (then marks are full-width and 、 stays apart, for the per-mark table)."""
    full = {',': '，', '.': '。', '?': '？', '!': '！', ':': '：', ';': '；'}
    out, n = set(), 0
    for c in s:
        if c in MARKS:
            if n:
                out.add((n, full.get(c, c) if keep_enumeration_comma else HALF.get(c, c)))
        elif not c.isspace():
            n += 1
    return out


def aligned_marks(ref, hyp, keep_enumeration_comma=False):
    """(reference marks, output marks moved to reference positions)."""
    r, h = plain(ref), plain(hyp)
    to_ref = {}
    for a, b, size in difflib.SequenceMatcher(None, r, h, autojunk=False).get_matching_blocks():
        for k in range(size + 1):
            to_ref[b + k] = a + k
    want = marks_at(ref, keep_enumeration_comma)
    got = {(to_ref.get(i, -1), m) for i, m in marks_at(hyp, keep_enumeration_comma)}
    return want, got


def punc_f1(ref, hyp):
    """Punctuation F1 of one clip, 0-100."""
    want, got = aligned_marks(ref, hyp)
    if not want and not got:
        return 100.0
    tp = len(want & got)
    p, r = tp / max(len(got), 1), tp / max(len(want), 1)
    return 100 * (2 * p * r / (p + r) if p + r else 0)
