# Scoring script and per-clip outputs for the VoiceTecx-zh-TW paper

This repository accompanies the article "VoiceTecx: Fine-Tuning MediaTek Breeze-ASR-25 to Punctuate Taiwan Mandarin with
a Decoder-Only LoRA" (Hoang-Phuong Doan, TECXMATE Company Limited; preprint, https://doi.org/10.5281/zenodo.25640076). It holds the scoring script, the lists of the public
test clips with their references, and the output of every system on every clip of those sets, so that the error rates,
punctuation scores and paired tests that the article reports on public speech can be recomputed.

## What is here

| path | contents |
|---|---|
| `score.py` | Recomputes the article's numbers on the public test sets from the files below. |
| `metrics.py` | The metrics: mixed error rate (MER) with its Chinese and English parts, punctuation F1, bootstrap intervals. |
| `hant.py` | Simplified to Traditional Chinese with ICU's Hans-Hant transform, loaded through ctypes. |
| `lists/<set>-subset.tsv` | The clips of each test set: `id`, `source` (the clip's file name or path in the published dataset) and `reference` (the transcript as published). |
| `outputs/<set>-<system>-<prompt>.jsonl` | One line per clip: `id`, `prompt`, `text` (the system's raw output) and, for most files, `sec` (seconds the recognizer took on an Apple M5). |

## How to run

Python 3.9 or later and ICU are needed, nothing else. macOS ships ICU (libicucore); on Linux, install the ICU package
(for example `libicu-dev` or `libicu74` on Debian and Ubuntu).

```
python3 score.py                  # every set
python3 score.py fleurs cv16      # some sets: fleurs fleursen cv16 cszs ml2021 cv1000
python3 score.py --fast           # without the paired bootstrap tests (about a minute on a laptop with them)
```

The script prints Markdown tables. For each set and output file it gives the number of clips, the pooled MER with its
95 % bootstrap interval, the error rate of the Chinese part (CER), the error rate of the English words (WER) and, on
the sets whose references carry punctuation (FLEURS Mandarin, FLEURS English, CSZS), the mean punctuation F1. It then
prints the paired bootstrap tests of VoiceTecx-zh-TW against Breeze-ASR-25 (Section 6.1) and against the other open
models (Section 6.7), the punctuation details and the per-mark table on FLEURS (Section 6.2, Table 4), and the
robustness counts (Section 6.6).

ICU versions differ slightly in how they map rare characters. The article's numbers were computed with the ICU of
macOS 26; another ICU may move a score in the second decimal.

## Test sets

| set | file prefix | clips | article name | source |
|---|---|---|---|---|
| FLEURS Mandarin, test split | `fleurs` | 349 | FLEURS | FLEURS `cmn_hans_cn` test, one clip per sentence. References in Simplified characters, converted to Traditional before scoring. |
| FLEURS English, test split | `fleursen` | 350 | FLEURS English | FLEURS `en_us` test, one clip per sentence. |
| Common Voice 16 zh-TW | `cv16` | 500 | CV16 500 | Common Voice 16.0 zh-TW test split, 500 clips drawn with `random.Random(20261206).sample` from the test rows sorted by file name (the rows whose audio is in the first test archive of the Hugging Face mirror `fsicoli/common_voice_16_0`). |
| Common Voice 16 zh-TW, 1,000 clips | `cv1000` | 1,000 | 1,000 CV16 clips | 1,000 clips of the same test split, drawn with `random.Random(20261222).sample` from the 1,504 test rows whose audio is in the first test archive; used only for the 5-bit check of Section 6.1 (`run4e1-app` against `run4e1q5-app`). |
| CSZS zh-en | `cszs` | 500 | CSZS 500 | The `correct` utterances of the CSZS zh-en test split (Hugging Face `ky552/cszs_zh_en`), 500 drawn with `random.Random(20261206).sample` from the rows sorted by `correct_file`. The `source` column is the dataset's `correct_file` value from `zh_en/` on (the dataset gives a path on its authors' machine). |
| ML2021 lectures, test split | `ml2021` | 500 | ML2021 | The first test shard of `ky552/ML2021_ASR_ST`: 500 clips with 8 or more space-separated tokens, drawn with `random.Random(7).sample` and sorted by file name. The lectures are under copyright, so no text of them is included: the list holds the clip names only, and `outputs/ml2021-counts.jsonl` holds each system's error and token counts per clip, from which `score.py` computes the same scores. |

Audio is not included. The clip lists name the files, so the same clips can be downloaded from the publishers.

Five CV16 clips (`cv-17401504`, `cv-17405246`, `cv-17420419`, `cv-17423746`, `cv-17425459`) have sentences that also
appear in files of the SkyTecx app that build its word lists. Table 7, Fig. 1 and Fig. 3 of the article leave them out
and score 495 clips; Fig. 5 and the paired tests score all 500. `score.py` prints both.

## Systems and file names

File names are `<set>-<system>-<prompt>.jsonl` (ML2021: one file of counts, `ml2021-counts.jsonl`, whose `system` field holds `<system>-<prompt>`). The prompt is `none` (no prompt) or `app`, the decoding prompt of the
SkyTecx dictation app, which the article calls the SkyTecx prompt. The prompt text itself is not part of this release. In the `fleursen` files the `prompt` field reads `none-en`: no prompt, with
the language set to English.

| system in the file name | system in the article | sets |
|---|---|---|
| `run4e1` | VoiceTecx-zh-TW: run 4 after epoch 1, whisper.cpp q8_0 | all |
| `run4e1q5` | VoiceTecx-zh-TW, 5-bit quantized (whisper.cpp q5_k) | fleurs, cv1000 |
| `breeze` | Breeze-ASR-25, unmodified, whisper.cpp q8_0 | all |
| `turbo` | Whisper large-v3-turbo, unmodified, whisper.cpp q8_0 | all |
| `pair` | Breeze-ASR-25 + Whisper large-v3-turbo: the characters of `breeze` with the marks of `turbo`, aligned and merged by the app's merge step (without the TECXMATE Punctuation Model). `pair-app` merges `breeze-app` and `turbo-app`; `fleurs-pair-none` merges `breeze-none` and `turbo-none` (Fig. 1). | all but fleursen |
| `run2`, `run3e1`, `run3e2`, `run4e2` | Training runs of Table 7: run 2 (epoch 1), run 3 after epoch 1 and epoch 2, run 4 after epoch 2 | cv16, cszs |
| `apple-dictation` | macOS dictation (macOS 26, DictationTranscriber, on-device) | fleurs, cv16, cszs |
| `apple-speech` | Apple SpeechAnalyzer (macOS 26, SpeechTranscriber, on-device) | fleurs, cv16, cszs |
| `lv3` | Whisper large-v3, whisper.cpp q8_0 | cv16, ml2021 |
| `qwen06`, `qwen17` | Qwen3-ASR 0.6B and 1.7B | cv16, ml2021 |
| `sensevoice` | SenseVoice-Small (takes no prompt) | cv16, ml2021 |
| `paraformer` | Paraformer-zh followed by the CT-Transformer punctuation model, FunASR (takes no prompt) | cv16, ml2021 |
| `tea11`, `tea11m` | TEA-ASR-1.1 and TEA-ASR-1.1-mini | cv16, ml2021 |
| `hl5`, `hl6m` | helioslm-asr-tw-v5 and v6m, converted to whisper.cpp q8_0 | cv16, ml2021 |

`breeze-app` and `turbo-app` on CV16 and CSZS, and `turbo-app` on ML2021, are not reported in the article on their
own; they are included because the `pair-app` outputs are made from them. The Apple engines take no prompt.

All outputs are raw recognizer text, before any text processing of the app. Outputs in Simplified characters (some of
the open models, and Whisper large-v3-turbo in places) are converted to Traditional characters by the scorer, as the
article does.

## How the scores are computed

The definitions are in `metrics.py`; in short:

- **Mixed error rate (MER).** Reference and output are converted to Traditional characters and folded the same way
  (台 = 臺, full-width = half-width, Chinese numerals = digits). Each Chinese character, digit or symbol is one token and
  each English word is one token; punctuation, spaces, quotes and brackets are not tokens. MER is the edit distance
  divided by the number of reference tokens, pooled over the clips of a set. CER and WER are the same over the
  Chinese-part tokens and over the English words alone. FLEURS English is reported as WER.
- **Punctuation F1.** The marks ，。？！、：；,.?!:; are matched by position after the characters of reference and output
  are aligned; full-width and half-width marks are the same mark and 、 counts as ，. F1 is computed per clip (100 when
  neither text holds a mark) and averaged over the clips. Table 4 keeps 、 apart from ，.
- **Intervals.** The 95 % interval of a pooled rate resamples clips with replacement 1,000 times (seed 7). The paired
  bootstrap resamples the same clips for both systems 10,000 times (seed 11) and gives the 95 % interval of the
  difference and a two-sided p-value.

## What is not included

- The model weights. They are not publicly released; they are available from the author for research on request
  (research@tecxmate.com), and the model can be used in the SkyTecx dictation system.
- The training code, the training data lists and the training sentences.
- The SkyTecx app and its text layer (number style, name and term correction, user vocabulary, word packs) and the
  app's merge code, which produced the `pair` outputs. Only the merged outputs are here.
- The app's decoding prompt text.
- The author's voice recordings and everything derived from them (the author's-voice scores of the article).
- The CV 300 set of Fig. 1 (scored at the end of training) and the TECXMATE Punctuation Model outputs (Fig. 1, FLEURS
  punctuation F1 86); their outputs are not part of this release, so those numbers cannot be recomputed from it.
- Audio. Download it from the publishers listed below.

## Data sources and licences

| data | licence | reference |
|---|---|---|
| Mozilla Common Voice 16.0, zh-TW | CC0 1.0 (public domain) | R. Ardila et al., Common Voice: A massively-multilingual speech corpus, LREC 2020. |
| FLEURS (`cmn_hans_cn`, `en_us`) | CC BY 4.0 | A. Conneau et al., FLEURS: Few-shot learning evaluation of universal representations of speech, IEEE SLT 2022 (2023), https://doi.org/10.1109/SLT54892.2023.10023141. |
| CSZS zh-en (`ky552/cszs_zh_en`) | CC BY 4.0 | K.-P. Huang et al., Zero resource code-switched speech benchmark using speech utterance pairs for multiple spoken languages, ICASSP 2024, https://doi.org/10.1109/ICASSP48485.2024.10446737. |
| ML2021_ASR_ST (`ky552/ML2021_ASR_ST`) | MIT (declared in the dataset card) | C.-K. Yang et al., Investigating zero-shot generalizability on Mandarin-English code-switched ASR and speech-to-text translation of recent foundation models with self-supervision and weak supervision, ICASSPW 2024, https://doi.org/10.1109/ICASSPW62465.2024.10626762. |

The references in `lists/` are copied from these datasets and remain under their licences (ML2021: no references, see above). The code in this
repository is released under the Apache License 2.0 (see `LICENSE`).

## How to cite

```
@misc{doan2026voicetecx,
  author       = {Doan, Hoang-Phuong},
  title        = {{VoiceTecx}: Fine-Tuning {MediaTek} {Breeze-ASR-25} to Punctuate {Taiwan} {Mandarin} with a Decoder-Only {LoRA}},
  year         = {2026},
  publisher    = {Zenodo},
  howpublished = {Preprint},
  doi          = {10.5281/zenodo.25640076},
  url          = {https://doi.org/10.5281/zenodo.25640076}
}
```

The article: https://doi.org/10.5281/zenodo.25640076

Questions: research@tecxmate.com
