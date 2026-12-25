#!/usr/bin/env python3
"""Recompute the paper's public-set scores from the per-clip outputs in outputs/ and the clip lists in lists/.

  python3 score.py                     every set: fleurs fleursen cv16 cszs ml2021 cv1000
  python3 score.py fleurs cv16         some sets
  python3 score.py --fast              skip the paired bootstrap (10,000 resamples per comparison, about a minute)

For each set it prints one row per output file: clips scored, pooled MER with its 95 % bootstrap interval, the CER of
the Chinese part, the WER of the English words and, on the sets whose references carry punctuation (FLEURS Mandarin,
FLEURS English, CSZS), the mean punctuation F1. CV16 is printed twice: on the 495 clips used by Table 7 and Fig. 3
(five clips left out, see CV16_LEFT_OUT) and on all 500 clips, as in Fig. 5. Then the paired bootstrap tests of the
paper and, for FLEURS, the punctuation details of Section 6.2 and Table 4 and the robustness counts of Section 6.6.
The metrics are defined in metrics.py.
"""
import json
import pathlib
import random
import re
import statistics
import sys

import metrics as M
from hant import to_traditional

HERE = pathlib.Path(__file__).resolve().parent
LISTS, OUTPUTS = HERE / 'lists', HERE / 'outputs'
SETS = ['fleurs', 'fleursen', 'cv16', 'cszs', 'ml2021', 'cv1000']
PUNCTUATED = {'fleurs', 'fleursen', 'cszs'}
# Five CV16 clips whose sentences appear in files of the SkyTecx app that build its word lists. Table 7 and Fig. 3
# leave them out (495 clips); Fig. 5 and the open-model comparison score all 500.
CV16_LEFT_OUT = {'cv-17401504', 'cv-17405246', 'cv-17420419', 'cv-17423746', 'cv-17425459'}

SYSTEMS = {          # file label (without the prompt part) -> name in the paper
    'breeze': 'Breeze-ASR-25',
    'turbo': 'Whisper large-v3-turbo',
    'pair': 'Breeze-ASR-25 + Whisper large-v3-turbo',
    'run4e1': 'VoiceTecx-zh-TW (run 4, epoch 1, q8_0)',
    'run4e1q5': 'VoiceTecx-zh-TW, 5-bit (q5_k)',
    'run2': 'Run 2 (epoch 1)',
    'run3e1': 'Run 3, epoch 1',
    'run3e2': 'Run 3, epoch 2',
    'run4e2': 'Run 4, epoch 2',
    'apple-dictation': 'macOS dictation',
    'apple-speech': 'Apple SpeechAnalyzer',
    'lv3': 'Whisper large-v3 (q8_0)',
    'qwen06': 'Qwen3-ASR 0.6B',
    'qwen17': 'Qwen3-ASR 1.7B',
    'sensevoice': 'SenseVoice-Small',
    'paraformer': 'Paraformer-zh + CT-Transformer',
    'tea11m': 'TEA-ASR-1.1-mini',
    'tea11': 'TEA-ASR-1.1',
    'hl5': 'helioslm-asr-tw-v5 (q8_0)',
    'hl6m': 'helioslm-asr-tw-v6m (q8_0)',
}
OPEN_MODELS = ['lv3', 'qwen06', 'qwen17', 'sensevoice', 'paraformer', 'tea11m', 'tea11', 'hl5', 'hl6m']

N_PAIRED, SEED_PAIRED = 10_000, 11


# ---- loading --------------------------------------------------------------------------------------------------------
# ML2021: the lectures are under copyright, so the repository holds no transcripts of them, only each clip's error
# and token counts (outputs/ml2021-counts.jsonl, made by metrics.counts and robustness from the texts).
COUNTS_ONLY = {'ml2021'}


def load_refs(name):
    """id -> reference, in the order of lists/<name>-subset.tsv (None for a set in COUNTS_ONLY)."""
    refs = {}
    for line in (LISTS / f'{name}-subset.tsv').read_text(encoding='utf-8').splitlines()[1:]:
        sid, _source, *ref = line.split('\t')
        refs[sid] = ref[0] if ref else None
    return refs


def load_counts(name):
    """(system label, id) -> the counts of outputs/<name>-counts.jsonl; the reference token counts are 'reference'."""
    rows = (json.loads(line) for line in (OUTPUTS / f'{name}-counts.jsonl').read_text(encoding='utf-8').splitlines())
    return {(r.pop('system'), r.pop('id')): r for r in rows}


def clip_counts(name, refs, label):
    """The ids of refs that the output of label covers, and their clip counts (as metrics.counts)."""
    if name in COUNTS_ONLY:
        c = load_counts(name)
        keys = [k for k in refs if (label, k) in c]
        return keys, [{x: v for x, v in c[label, k].items() if x != 'flagged'} for k in keys]
    hyp = load_output(name, label)
    keys = [k for k in refs if k in hyp]
    return keys, [M.counts(refs[k], hyp[k]) for k in keys]


def load_output(name, label):
    """id -> output text of outputs/<name>-<label>.jsonl."""
    rows = (json.loads(line) for line in (OUTPUTS / f'{name}-{label}.jsonl').read_text(encoding='utf-8').splitlines())
    return {r['id']: r['text'] for r in rows}


def labels(name):
    """The output labels of a set ('breeze-none', 'run4e1-app', ...) in the order of SYSTEMS, prompt none first."""
    if name in COUNTS_ONLY:
        found = sorted({lab for lab, _ in load_counts(name)} - {'reference'})
    else:
        found = [p.name[len(name) + 1:-len('.jsonl')] for p in OUTPUTS.glob(f'{name}-*.jsonl')]
    order = list(SYSTEMS)
    key = lambda lab: (order.index(system_of(lab)), lab.rsplit('-', 1)[1] != 'none')
    return sorted(found, key=key)


def system_of(label):
    return label.rsplit('-', 1)[0]


MIN_ENGLISH_WORDS = 20      # below this the WER of the English words is not shown (CV16 references hold 2)


def fmt_wer(p, spec):
    return format(p['wer'], spec) if p['n_en'] >= MIN_ENGLISH_WORDS else '–'


def display(label):
    system, prompt = label.rsplit('-', 1)
    return SYSTEMS[system], prompt


# ---- per-set tables -------------------------------------------------------------------------------------------------
def score_set(name, refs, title):
    print(f'\n## {title}\n')
    punct = name in PUNCTUATED
    head = '| system | prompt | clips | MER | 95 % interval | CER, Chinese part | WER, English words |'
    head += ' 95 % interval (WER) | punct. F1 |' if name == 'fleursen' else (' punct. F1 |' if punct else '')
    print(head)
    print('|' + '---|' * (head.count('|') - 1))
    for label in labels(name):
        keys, rows = clip_counts(name, refs, label)
        p = M.pooled(rows)
        lo, hi = M.bootstrap_ci(rows)
        system, prompt = display(label)
        line = (f'| {system} | {prompt} | {len(keys)} | {p["mer"]:.2f} | {lo:.2f}–{hi:.2f} | {p["cer"]:.2f} | '
                f'{fmt_wer(p, ".2f")} |')
        if name == 'fleursen':
            wlo, whi = M.bootstrap_ci(rows, 'wer')
            line += f' {wlo:.2f}–{whi:.2f} |'
        if punct:
            hyp = load_output(name, label)
            f1 = statistics.mean(M.punc_f1(to_traditional(refs[k]), hyp[k]) for k in keys)
            line += f' {f1:.1f} |'
        print(line)
    if name in COUNTS_ONLY:
        c = load_counts(name)
        first = M.pooled([{**c['reference', k], 'mer_err': 0, 'zh_err': 0, 'en_err': 0} for k in refs])
    else:
        first = M.pooled([M.counts(refs[k], refs[k]) for k in refs])
    print(f'\nReference tokens: {first["n_tok"]} ({first["n_zh"]} in the Chinese part, {first["n_en"]} English words).')


# ---- paired bootstrap -----------------------------------------------------------------------------------------------
def _ci(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def _p(v):
    """Two-sided p: twice the share of resamples on the far side of 0."""
    lo = sum(x <= 0 for x in v) / len(v)
    hi = sum(x >= 0 for x in v) / len(v)
    return min(1.0, 2 * min(lo, hi))


def paired(err_a, n, err_b, f1_a=None, f1_b=None):
    """Resample clips with replacement, the same clips for both systems. Returns the difference b - a in the pooled
    error rate (and in mean punctuation F1), its 95 % interval and p."""
    rnd, idx = random.Random(SEED_PAIRED), range(len(n))
    rate = lambda e, ix: 100 * sum(e[i] for i in ix) / max(sum(n[i] for i in ix), 1)
    dr, df = [], []
    for _ in range(N_PAIRED):
        ix = [rnd.randrange(len(n)) for _ in idx]
        dr.append(rate(err_b, ix) - rate(err_a, ix))
        if f1_a:
            df.append(statistics.fmean(f1_b[i] for i in ix) - statistics.fmean(f1_a[i] for i in ix))
    res = {'a': rate(err_a, idx), 'b': rate(err_b, idx), 'd': rate(err_b, idx) - rate(err_a, idx),
           'ci': _ci(dr), 'p': _p(dr)}
    if f1_a:
        res.update(f1_a=statistics.fmean(f1_a), f1_b=statistics.fmean(f1_b),
                   df=statistics.fmean(f1_b) - statistics.fmean(f1_a), ci_f=_ci(df), p_f=_p(df))
    return res


def fmt_p(p):
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


def paired_counts(name, refs, label_a, label_b, with_f1):
    ka, ra = clip_counts(name, refs, label_a)
    kb, rb = clip_counts(name, refs, label_b)
    keys = [k for k in ka if k in set(kb)]
    da, db = dict(zip(ka, ra)), dict(zip(kb, rb))
    ca, cb = [da[k] for k in keys], [db[k] for k in keys]
    a, b = (load_output(name, label_a), load_output(name, label_b)) if with_f1 else (None, None)
    e, n = ('en_err', 'en_n') if name == 'fleursen' else ('mer_err', 'mer_n')   # FLEURS English: WER
    f1 = (lambda h: [M.punc_f1(to_traditional(refs[k]), h[k]) for k in keys]) if with_f1 else None
    return len(keys), paired([c[e] for c in ca], [c[n] for c in ca], [c[e] for c in cb],
                             f1(a) if f1 else None, f1(b) if f1 else None)


# (set, label of Breeze-ASR-25, label of VoiceTecx-zh-TW, punctuation F1 tested)
PAIRED_BREEZE = [('fleurs', 'breeze-none', 'run4e1-none', True), ('fleurs', 'breeze-app', 'run4e1-app', True),
                 ('cv16', 'breeze-none', 'run4e1-none', False), ('cszs', 'breeze-none', 'run4e1-none', True),
                 ('ml2021', 'breeze-app', 'run4e1-app', False), ('fleursen', 'breeze-none', 'run4e1-none', True)]


def paired_vs_breeze(sets):
    rows = [r for r in PAIRED_BREEZE if r[0] in sets]
    if not rows:
        return
    print('\n## Paired bootstrap: VoiceTecx-zh-TW against Breeze-ASR-25 (Section 6.1)\n')
    print('Error: pooled MER; FLEURS English: WER. Δ = VoiceTecx-zh-TW − Breeze-ASR-25. CV16: all 500 clips.\n')
    print('| set | prompt | clips | error Breeze | error VoiceTecx | Δ error [95 %] | p | F1 Breeze | F1 VoiceTecx | '
          'Δ F1 [95 %] | p |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for name, la, lb, with_f1 in rows:
        n, r = paired_counts(name, load_refs(name), la, lb, with_f1)
        line = (f"| {name} | {lb.rsplit('-', 1)[1]} | {n} | {r['a']:.2f} | {r['b']:.2f} | "
                f"{r['d']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {fmt_p(r['p'])} |")
        if with_f1:
            line += (f" {r['f1_a']:.1f} | {r['f1_b']:.1f} | {r['df']:+.1f} [{r['ci_f'][0]:+.1f}, {r['ci_f'][1]:+.1f}] | "
                     f"{fmt_p(r['p_f'])} |")
        else:
            line += ' – | – | – | – |'
        print(line)


def paired_open_models(name, vt_label):
    """Every other system on the set against VoiceTecx-zh-TW; Δ = system − VoiceTecx-zh-TW, so a positive Δ means
    that VoiceTecx-zh-TW made more errors (Section 6.7)."""
    refs = load_refs(name)
    others = [lab for lab in labels(name) if system_of(lab) in OPEN_MODELS or system_of(lab) == 'breeze']
    print(f'\n### {name}: VoiceTecx-zh-TW ({vt_label.rsplit("-", 1)[1]} prompt) against the other open models, '
          f'all {len(refs)} clips\n')
    print('Δ = VoiceTecx-zh-TW − system, in MER points: positive when the system made fewer errors.\n')
    print('| system | prompt | MER | VoiceTecx-zh-TW | Δ [95 %] | p | WER, English words |\n|---|---|---|---|---|---|---|')
    for lab in others:
        n, r = paired_counts(name, refs, lab, vt_label, False)
        wer = fmt_wer(M.pooled(clip_counts(name, refs, lab)[1]), '.1f')
        system, prompt = display(lab)
        print(f"| {system} | {prompt} | {r['a']:.2f} | {r['b']:.2f} | {r['d']:+.2f} [{r['ci'][0]:+.2f}, "
              f"{r['ci'][1]:+.2f}] | {fmt_p(r['p'])} | {wer} |")


# ---- punctuation details and robustness (FLEURS, Sections 6.2 and 6.6) -----------------------------------------------
def punct_detail(pairs):
    """Pooled precision, recall and F1 over all marks, and the F1 when any mark at the right place counts."""
    tp = ng = nw = tpp = ngp = nwp = 0
    for ref, hyp in pairs:
        want, got = M.aligned_marks(ref, hyp)
        tp, ng, nw = tp + len(want & got), ng + len(got), nw + len(want)
        wp, gp = {i for i, _ in want}, {i for i, _ in got}
        tpp, ngp, nwp = tpp + len(wp & gp), ngp + len(gp), nwp + len(wp)
    f = lambda t, g, w: 200 * t / max(g + w, 1)
    return 100 * tp / max(ng, 1), 100 * tp / max(nw, 1), f(tp, ng, nw), f(tpp, ngp, nwp)


def per_mark(pairs):
    """Table 4: per mark (、 kept apart from ，), marks in the references, precision and recall; and how often ， was
    written where the reference has 。."""
    stats, comma_for_stop = {}, 0
    for ref, hyp in pairs:
        want, got = M.aligned_marks(ref, hyp, keep_enumeration_comma=True)
        for _, m in want:
            stats.setdefault(m, [0, 0, 0])[0] += 1
        for _, m in got:
            stats.setdefault(m, [0, 0, 0])[1] += 1
        for _, m in want & got:
            stats[m][2] += 1
        stops = {i for i, m in want if m == '。'}
        comma_for_stop += sum(1 for i, m in got if m == '，' and i in stops)
    return stats, comma_for_stop


LOOP = re.compile(r'(.{2,10}?)\1{3,}')


def robustness(refs, hyp):
    """Clips whose output is empty, at most half as long as the reference, at least 1.5 times as long, or holds a
    piece of 2-10 characters repeated 4 or more times (not in the reference). Lengths without marks and spaces."""
    flagged = set()
    for k in refs:
        if k not in hyp:
            continue
        r, h = M.plain(to_traditional(refs[k])), M.plain(hyp[k])
        ratio = len(h) / max(len(r), 1)
        if not h or ratio <= 0.5 or ratio >= 1.5 or (LOOP.search(h) and not LOOP.search(r)):
            flagged.add(k)
    return len(flagged)


def details(sets):
    if 'fleurs' in sets:
        refs = load_refs('fleurs')
        trad = {k: to_traditional(v) for k, v in refs.items()}
        print('\n## FLEURS Mandarin: punctuation in detail (Section 6.2)\n')
        print('| system | prompt | precision | recall | F1, pooled | F1, any mark at the right place |\n|---|---|---|---|---|---|')
        for lab in ('breeze-none', 'turbo-none', 'run4e1-none', 'breeze-app', 'turbo-app', 'run4e1-app'):
            hyp = load_output('fleurs', lab)
            p, r, f, fp = punct_detail([(trad[k], hyp[k]) for k in refs if k in hyp])
            system, prompt = display(lab)
            print(f'| {system} | {prompt} | {p:.1f} | {r:.1f} | {f:.1f} | {fp:.1f} |')
        print('\n## Table 4: punctuation by mark on FLEURS, with the app prompt\n')
        res = {}
        for lab in ('pair-app', 'run4e1-app'):
            hyp = load_output('fleurs', lab)
            res[lab] = per_mark([(trad[k], hyp[k]) for k in refs if k in hyp])
        print('| mark | in references | B + W P | B + W R | VT P | VT R |\n|---|---|---|---|---|---|')
        for m in '，。、？！；：':
            cells = []
            for lab in ('pair-app', 'run4e1-app'):
                n_ref, n_hyp, hits = res[lab][0].get(m, [0, 0, 0])
                cells += ['–' if not n_hyp else f'{100 * hits / n_hyp:.1f}', f'{100 * hits / max(n_ref, 1):.1f}']
            print(f'| {m} | {res["run4e1-app"][0].get(m, [0])[0]} | ' + ' | '.join(cells) + ' |')
        print(f'\n， written where the reference has 。: Breeze-ASR-25 + Whisper large-v3-turbo {res["pair-app"][1]}, '
              f'VoiceTecx-zh-TW {res["run4e1-app"][1]}.')
    rob = [(s, labs) for s, labs in (
        ('fleurs', ['breeze-none', 'turbo-none', 'run4e1-none']), ('cv16', ['breeze-none', 'turbo-none', 'run4e1-none']),
        ('cszs', ['breeze-none', 'turbo-none', 'run4e1-none']), ('ml2021', ['breeze-app', 'turbo-app', 'run4e1-app']),
        ('fleursen', ['breeze-none', 'turbo-none', 'run4e1-none'])) if s in sets]
    if rob:
        print('\n## Robustness (Section 6.6): clips with an empty, much too short or too long output, or a loop\n')
        print('| set | Breeze-ASR-25 | Whisper large-v3-turbo | VoiceTecx-zh-TW | clips |\n|---|---|---|---|---|')
        for name, labs in rob:
            refs = load_refs(name)
            if name in COUNTS_ONLY:
                c = load_counts(name)
                n = [sum(c[l, k]['flagged'] for k in refs if (l, k) in c) for l in labs]
            else:
                n = [robustness(refs, load_output(name, l)) for l in labs]
            print(f'| {name} | ' + ' | '.join(map(str, n)) + f' | {len(refs)} |')


# ---- main -----------------------------------------------------------------------------------------------------------
def main(argv):
    fast = '--fast' in argv
    sets = [a for a in argv if not a.startswith('--')] or SETS
    unknown = [s for s in sets if s not in SETS]
    if unknown:
        sys.exit(f'unknown set {", ".join(unknown)}; sets: {" ".join(SETS)}')
    print('# Scores on the public test sets\n\nMER, CER and WER in %, pooled over the clips; punctuation F1 0–100, '
          'mean over the clips.')
    for name in sets:
        refs = load_refs(name)
        if name == 'cv16':
            score_set(name, {k: v for k, v in refs.items() if k not in CV16_LEFT_OUT},
                      'cv16: Common Voice 16 zh-TW, 495 clips (Table 7, Figs. 1 and 3)')
            score_set(name, refs, 'cv16: Common Voice 16 zh-TW, all 500 clips (Fig. 5, Section 6.7)')
        else:
            score_set(name, refs, f'{name}: {len(refs)} clips')
    if not fast:
        paired_vs_breeze(sets)
        if 'cv1000' in sets:
            n, r = paired_counts('cv1000', load_refs('cv1000'), 'run4e1-app', 'run4e1q5-app', False)
            print('\n## Paired bootstrap: 5-bit against 8-bit VoiceTecx-zh-TW on 1,000 CV16 clips (Section 6.1)\n')
            print(f"{n} clips, SkyTecx prompt: MER {r['a']:.2f} (8-bit) and {r['b']:.2f} (5-bit), "
                  f"Δ {r['d']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}], p = {fmt_p(r['p'])}")
        if 'cv16' in sets or 'ml2021' in sets:
            print('\n## Paired bootstrap: open models against VoiceTecx-zh-TW (Section 6.7, Fig. 5)')
        if 'cv16' in sets:
            paired_open_models('cv16', 'run4e1-none')
        if 'ml2021' in sets:
            paired_open_models('ml2021', 'run4e1-app')
    details(sets)


if __name__ == '__main__':
    main(sys.argv[1:])
