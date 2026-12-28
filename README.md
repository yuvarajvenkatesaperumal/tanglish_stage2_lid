# Tanglish Language Identification (LID) Pipeline – Stage 2

A two-tier hybrid token-level Language Identification (LID) pipeline for code-mixed Tamil–English (Tanglish) text.

## Labeling Schema (4 Classes)
| Label | Description | Examples |
| :--- | :--- | :--- |
| `EN` | Pure English words | `project`, `review`, `work`, `bro` |
| `TA-ROM` | Romanized Tamil words | `dei`, `iniku`, `iruku`, `kudu`, `varuvaan` |
| `MIXED` | English or name roots with Tamil suffixes | `meeting-la`, `late-aa`, `officela`, `franklin-oda` |
| `NE/SYM` | Known names, numbers, URLs, punctuation/symbols | `franklin`, `2026`, `10`, `!`, `.` |

## Architecture
- **Tier 1 (`tier1_lid.py`):** Fast rule, regex, and dictionary-based classifier for high-confidence tokens (numbers/symbols, hyphenated and glued mixed tokens, `KNOWN_NAMES`, `KNOWN_TAMIL_ROM`, and NLTK English words). Resolves collisions like `kudu` by checking Tanglish words before English words.
- **Tier 2 (`tier2_lid_model/`):** Fine-tuned `distilbert-base-multilingual-cased` token classification model (trained on Google Colab T4 GPU, **99.0% validation Macro F1** on `lid_dataset.jsonl`). Only called when Tier 1 returns `UNKNOWN`, keeping inference fast while handling unseen words from sentence context.

## Repository Files
- `predict_lid.py` – Runs the full two-tier hybrid LID pipeline
- `tier1_lid.py` – Tier 1 regex, rules, and custom word lists
- `prelabel.py` & `resolve_unknowns.py` – Dataset preparation utilities
- `lid_dataset.jsonl`, `raw_sentences.txt`, `word_labels.json` – Dataset and label files
- `.gitignore` – Excludes large model weights (`tier2_lid_model/`, `*.zip`, `*.safetensors`) and cache files

## Setup & Usage
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yuvarajvenkatesaperumal/tanglish_stage2_lid.git](https://github.com/yuvarajvenkatesaperumal/tanglish_stage2_lid.git)
   cd tanglish_stage2_lid
