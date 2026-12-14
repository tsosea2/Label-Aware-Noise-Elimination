# LANE: Learning with Noisy Labels Using Label-Aware Margins (ICLR 2026)

Official PyTorch implementation of **LANE (Label-Aware Noise Elimination)** from the ICLR 2026 paper:

> **LANE: Learning with Noisy Labels Using Label-Aware Margins**  
> Tiberiu Sosea and Cornelia Caragea  
> Computer Science, University of Illinois Chicago

---

## Installation

Python 3.10+ and a CUDA-enabled PyTorch installation are recommended.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download NLTK WordNet resources (needed for synonym replacement)
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

## Data Preparation

LANE is dataset-agnostic and works with any text classification dataset (including all benchmarks evaluated in the paper: Empathetic Dialogues, GoEmotions, ISEAR, CancerEMO, RCV1, SciHTC, SST-5, Amazon Review, Yelp Review, and Yahoo Answers).

Place your dataset splits in a directory using CSV, TSV, JSON, or JSONL format:

```text
data/<dataset_name>/
├── train.jsonl        # or train.csv / train.tsv / train.json
├── val.jsonl          # or dev.* / validation.* (optional; auto-split 10% from train if omitted)
├── test.jsonl         # or test.csv / test.tsv / test.json
└── classes.json       # optional list of class names when labels are integer IDs
```

Each file needs a text field (`text`) and a label field (`label`)—configurable via `--text-col` and `--label-col`. Labels can be **strings** or **integers**.

**CSV (`train.csv`):**
```csv
text,label
"a stirring, funny and finally transporting re-imagining of beauty and the beast",very positive
"apparently reassembled from the cutting-room floor of any given daytime soap.",very negative
```

**JSONL (`train.jsonl`):**
```json
{"text": "a stirring, funny and finally transporting re-imagining of beauty and the beast", "label": 4}
{"text": "apparently reassembled from the cutting-room floor of any given daytime soap.", "label": 0}
```

**Optional `classes.json`** (only needed when using integer labels together with `--use-class-priors`):
```json
["very negative", "negative", "neutral", "positive", "very positive"]
```

---

## Step 1: Pre-Generate Augmentations

Augmentations are generated once before training and cached under `data/augmented/<dataset_name>/` so training runs stay fast and reproducible. Choose any subset of methods via `--methods`:

| Method Name | Description |
| :--- | :--- |
| `synonym` | WordNet synonym replacement |
| `switchout` | Corpus-vocabulary token substitution |
| `backtranslation` | OPUS-MT `en -> de -> en` backtranslation |
| `eda` | Random word swap + random deletion |
| `contextual_mlm` | DistilBERT masked language model contextual substitution |
| `simcse` | In-batch independent Transformer dropout view *(no pre-generation needed)* |
| `llm_intensity` | Label-free LLM intensity-locked paraphrase |
| `llm_persona` | Label-free LLM persona/register style transfer |
| `llm_pragmatic` | Label-free LLM pragmatic subtext clarification |
| `llm_counterfactual` | Label-free minimal counterfactual edit *(used as a hard negative in $\mathcal{L}_{LSCL}$)* |

Examples:

```bash
# Synonym Replacement + SwitchOut + OPUS-MT Backtranslation
python prepare_augmentations.py \
  --data-dir data/sst5 \
  --methods synonym,switchout,backtranslation

# Open-source LLM prompt augmentations + zero-shot class descriptions (~6 GB VRAM in 4-bit NF4 for 7B)
python prepare_augmentations.py \
  --data-dir data/sst5 \
  --methods llm_intensity,llm_persona,llm_counterfactual \
  --class-descriptions \
  --llm-model Qwen/Qwen2.5-7B-Instruct \
  --llm-batch-size 128
```

---

## Step 2: Train and Evaluate LANE

Launch training with any HuggingFace encoder backbone (`--model`: e.g., `bert-base-uncased`, `roberta-base`, `microsoft/deberta-v3-base`, `distilbert-base-uncased`), any augmentation list (`--augmentations`), any weighting function (`--weighting`: `gmm` or `gaussian`), and any $\Pi$ training strategy (`--pi-strategy`).

### Examples

```bash
# BERT-base with Synonym + SwitchOut + Backtranslation and single-Gaussian weighting (20% uniform noise)
python train.py \
  --data-dir data/sst5 \
  --model bert-base-uncased \
  --augmentations synonym,switchout,backtranslation \
  --weighting gaussian \
  --pi-strategy mutual \
  --noise-rate 0.20

# RoBERTa-base with 40% uniform noise on GoEmotions
python train.py \
  --data-dir data/goemotions \
  --model roberta-base \
  --augmentations synonym,switchout,backtranslation \
  --weighting gmm \
  --pi-strategy mutual \
  --noise-rate 0.40 \
  --epochs 5 \
  --contrastive-weight 0.1

# DeBERTa-v3-base with LLM intensity paraphrases, counterfactual hard negatives, and class priors
# (DeBERTa-v3 automatically runs in FP32/TF32 with gradient checkpointing for multi-view batches)
python train.py \
  --data-dir data/sst5 \
  --model microsoft/deberta-v3-base \
  --lr 2e-5 \
  --augmentations llm_intensity,llm_counterfactual \
  --use-class-priors \
  --llm-model Qwen/Qwen2.5-7B-Instruct \
  --weighting gmm \
  --pi-strategy mutual \
  --noise-rate 0.30

# DistilBERT with no augmentations and semantic-aware noise (Appendix F)
python train.py \
  --data-dir data/sst5 \
  --model distilbert-base-uncased \
  --lr 3e-5 \
  --augmentations none \
  --weighting gaussian \
  --pi-strategy mutual \
  --noise-rate 0.20 \
  --noise-type semantic
```

---

## Citation

If you find this code useful in your research, please cite our ICLR 2026 paper:

```bibtex
@inproceedings{sosea2026lane,
  title={LANE: Learning with Noisy Labels Using Label-Aware Margins},
  author={Sosea, Tiberiu and Caragea, Cornelia},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```
