"""Modular pre-training text augmentation library with disk caching.

Lexical, masked-LM, and translation augmentations:
  - `synonym`            : WordNet synonym replacement
  - `switchout`          : SwitchOut corpus-vocabulary word substitution
  - `backtranslation`    : OPUS-MT EN -> DE -> EN backtranslation
  - `eda`                : Random swap + random deletion
  - `contextual_mlm`     : DistilBERT masked language model contextual substitution
  - `simcse`             : In-batch independent Transformer dropout view (no disk cache needed)

Open-source LLM prompt augmentations:
  - `llm_intensity`      : Label-free LLM intensity-locked paraphrase
  - `llm_persona`        : Label-free LLM persona/register transfer
  - `llm_pragmatic`      : Label-free LLM pragmatic subtext clarification
  - `llm_counterfactual` : Label-free minimal counterfactual hard negative for L_LSCL

Also provides `get_or_create_class_descriptions()` for zero-shot semantic class prototypes.
"""

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tqdm import tqdm


CLASSIC_AUGMENTATIONS = ("synonym", "switchout", "eda", "contextual_mlm", "backtranslation")

LLM_PROMPT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "llm_intensity": {
        "cache_key": "intensity_paraphrase",
        "system": (
            "You are a precise text rewriter. Rewrite the user's text using different vocabulary "
            "and sentence structure while preserving the EXACT emotional intensity, polarity, and "
            "subtle tone. Do NOT soften strong emotions or exaggerate mild ones. Preserve slang "
            "meaning naturally. Output ONLY the rewritten text, with no quotes or explanation."
        ),
        "user": "Rewrite while keeping the exact same emotional intensity:\n{text}",
    },
    "llm_persona": {
        "cache_key": "persona_transfer",
        "system": (
            "You are a creative text stylist. Rewrite the user's text as if written by a different "
            "person with a contrasting speaking style (e.g., convert formal review prose into natural "
            "conversational speech, or casual online slang into clear everyday wording) while keeping "
            "the exact same underlying feeling and stance. Output ONLY the rewritten text, nothing else."
        ),
        "user": "Rewrite in a different speaker's voice while keeping the same feeling:\n{text}",
    },
    "llm_pragmatic": {
        "cache_key": "pragmatic_expand",
        "system": (
            "You clarify subtle emotional subtext in short texts. Rewrite the user's text into one "
            "natural, fluent sentence that keeps the exact same meaning and makes its implied emotional "
            "tone or sentiment slightly clearer, WITHOUT explicitly naming emotion labels like "
            "'anger' or 'joy'. Output ONLY the single rewritten sentence."
        ),
        "user": "Make the implied tone slightly clearer in one natural sentence:\n{text}",
    },
    "llm_counterfactual": {
        "cache_key": "counterfactual_neg",
        "system": (
            "You generate minimal counterfactual edits. Make the SMALLEST possible word edits to the "
            "user's text so that its emotional tone or sentiment clearly flips to an opposite or "
            "contrasting feeling, while keeping the topic, entities, and sentence structure as "
            "identical as possible. Output ONLY the edited text, with no quotes or explanation."
        ),
        "user": "Make the smallest edit to flip the sentiment/emotion while keeping the topic:\n{text}",
    },
}

LLM_AUGMENTATIONS = tuple(LLM_PROMPT_TEMPLATES.keys())
ALL_AUGMENTATIONS = CLASSIC_AUGMENTATIONS + LLM_AUGMENTATIONS


# ---------------------------------------------------------------------------
# Classic lexical, MLM, and backtranslation augmentations
# ---------------------------------------------------------------------------

def augment_synonym_replacement(
    texts: Sequence[str], replace_prob: float = 0.20, max_replacements: int = 4, seed: int = 42
) -> List[str]:
    """Replace non-stopword alphabetic tokens with WordNet synonyms."""
    from nltk.corpus import wordnet as wn

    rng = random.Random(seed)
    syn_cache: Dict[str, List[str]] = {}

    def _get_synonyms(word: str) -> List[str]:
        low = word.lower()
        if low in syn_cache:
            return syn_cache[low]
        syns = set()
        for syn in wn.synsets(low):
            for lemma in syn.lemmas():
                cand = lemma.name().replace("_", " ").lower()
                if cand != low and cand.isalpha():
                    syns.add(cand)
        res = sorted(syns)
        syn_cache[low] = res
        return res

    augmented: List[str] = []
    for text in texts:
        words = text.split()
        eligible = [
            i for i, w in enumerate(words)
            if w.isalpha() and w.lower() not in ENGLISH_STOP_WORDS and len(w) > 2
        ]
        if not eligible:
            augmented.append(text)
            continue

        n_rep = min(max_replacements, max(1, int(round(len(eligible) * replace_prob))))
        rng.shuffle(eligible)
        new_words = list(words)
        replaced = 0
        for idx in eligible:
            syns = _get_synonyms(words[idx])
            if syns:
                choice = rng.choice(syns)
                if words[idx][0].isupper():
                    choice = choice.capitalize()
                new_words[idx] = choice
                replaced += 1
                if replaced >= n_rep:
                    break
        augmented.append(" ".join(new_words))
    return augmented


def augment_switchout(texts: Sequence[str], replace_prob: float = 0.15, seed: int = 42) -> List[str]:
    """SwitchOut (Wang et al., 2018): substitute random tokens with corpus vocabulary words."""
    rng = random.Random(seed)
    vocab_set = set()
    for text in texts:
        for w in text.split():
            clean = re.sub(r"[^a-zA-Z]", "", w).lower()
            if len(clean) > 2 and clean not in ENGLISH_STOP_WORDS:
                vocab_set.add(clean)
    vocab = sorted(vocab_set) if vocab_set else ["good", "bad", "thing", "feeling"]

    augmented: List[str] = []
    for text in texts:
        words = text.split()
        if len(words) <= 2:
            augmented.append(text)
            continue
        new_words = list(words)
        n_rep = max(1, int(round(len(words) * replace_prob)))
        for pos in rng.sample(range(len(words)), k=min(n_rep, len(words))):
            if words[pos].lower() in ENGLISH_STOP_WORDS:
                continue
            new_words[pos] = rng.choice(vocab)
        augmented.append(" ".join(new_words))
    return augmented


def augment_eda(
    texts: Sequence[str], swap_prob: float = 0.10, del_prob: float = 0.10, seed: int = 42
) -> List[str]:
    """Random nearby word swaps and random deletion."""
    rng = random.Random(seed)
    augmented: List[str] = []
    for text in texts:
        words = text.split()
        if len(words) <= 3:
            augmented.append(text)
            continue
        kept = [w for w in words if rng.random() > del_prob]
        if len(kept) < 2:
            kept = list(words)
        n_swaps = max(1, int(round(len(kept) * swap_prob)))
        for _ in range(n_swaps):
            i = rng.randrange(len(kept) - 1)
            j = min(len(kept) - 1, i + rng.randint(1, 2))
            kept[i], kept[j] = kept[j], kept[i]
        augmented.append(" ".join(kept))
    return augmented


@torch.no_grad()
def augment_contextual_mlm(
    texts: Sequence[str],
    model_name: str = "distilbert-base-uncased",
    mask_prob: float = 0.18,
    top_k: int = 5,
    batch_size: int = 128,
    max_len: int = 80,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    seed: int = 42,
) -> List[str]:
    """GPU-batched contextual token substitution using a Masked Language Model."""
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    torch.manual_seed(seed)
    dev = torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(dev)
    model.eval()

    mask_id = tokenizer.mask_token_id
    special_ids = set(tokenizer.all_special_ids)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    augmented: List[str] = []

    for start in tqdm(range(0, len(texts), batch_size), desc="Contextual MLM", leave=False):
        batch_texts = list(texts[start : start + batch_size])
        enc = tokenizer(
            batch_texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt"
        ).to(dev)
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]
        orig_ids = input_ids.clone()

        special_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for sid in special_ids:
            special_mask |= input_ids == sid

        mask_pos = (torch.rand_like(input_ids.float()) < mask_prob) & (~special_mask) & (attn_mask == 1)
        for row in range(input_ids.size(0)):
            if not mask_pos[row].any():
                valid_idx = torch.where((~special_mask[row]) & (attn_mask[row] == 1))[0]
                if valid_idx.numel() > 0:
                    mask_pos[row, valid_idx[torch.randint(valid_idx.numel(), (1,)).item()]] = True

        masked_ids = input_ids.clone()
        masked_ids[mask_pos] = mask_id

        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids=masked_ids, attention_mask=attn_mask).logits

        out_ids = orig_ids.clone()
        rows, cols = torch.where(mask_pos)
        if rows.numel() > 0:
            sel = logits[rows, cols].float()
            sel[:, list(special_ids)] = float("-inf")
            sel[torch.arange(rows.numel(), device=dev), orig_ids[rows, cols]] -= 5.0
            topk_vals, topk_idx = sel.topk(top_k, dim=-1)
            sampled = torch.multinomial(torch.softmax(topk_vals, dim=-1), num_samples=1).squeeze(-1)
            out_ids[rows, cols] = topk_idx[torch.arange(rows.numel(), device=dev), sampled]

        augmented.extend(tokenizer.batch_decode(out_ids, skip_special_tokens=True))

    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return augmented


@torch.no_grad()
def augment_backtranslation(
    texts: Sequence[str],
    src_to_mid: str = "Helsinki-NLP/opus-mt-en-de",
    mid_to_src: str = "Helsinki-NLP/opus-mt-de-en",
    batch_size: int = 128,
    max_len: int = 96,
    temperature: float = 0.9,
    top_k: int = 50,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    seed: int = 42,
) -> List[str]:
    """GPU-batched OPUS-MT backtranslation (EN -> DE -> EN)."""
    from transformers import MarianMTModel, MarianTokenizer

    torch.manual_seed(seed)
    dev = torch.device(device)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    def _translate(in_texts: Sequence[str], model_name: str, desc: str) -> List[str]:
        tok = MarianTokenizer.from_pretrained(model_name)
        mdl = MarianMTModel.from_pretrained(model_name).to(dev)
        mdl.eval()
        mdl.generation_config.max_length = None
        out: List[str] = []
        for start in tqdm(range(0, len(in_texts), batch_size), desc=desc, leave=False):
            chunk = list(in_texts[start : start + batch_size])
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                gen = mdl.generate(
                    **enc,
                    max_new_tokens=max_len,
                    do_sample=True,
                    top_k=top_k,
                    temperature=temperature,
                    num_beams=1,
                )
            out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        del mdl
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return out

    mid = _translate(texts, src_to_mid, desc="Backtrans EN->DE")
    return _translate(mid, mid_to_src, desc="Backtrans DE->EN")


# ---------------------------------------------------------------------------
# Open-source LLM prompt augmentations & zero-shot class descriptions
# ---------------------------------------------------------------------------

def _clean_llm_output(text: str, fallback: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return fallback
    s = re.sub(r"^(Rewritten|Edited|Output|Paraphrase)\s*:\s*", "", lines[0], flags=re.IGNORECASE).strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s if len(s) >= 2 else fallback


def _model_slug(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", model_name.split("/")[-1]).strip("_").lower()


class LocalLLMAugmenter:
    """Batched local HuggingFace Instruct LLM generator with length-bucketing."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        load_in_4bit: bool = True,
        device: str = "cuda",
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_name = model_name
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        load_kwargs = {"device_map": "auto", "use_kernels": False}
        if load_in_4bit and self.device.type == "cuda":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        else:
            load_kwargs["dtype"] = dtype

        print(f"[LLM] Loading {model_name} (4bit={load_in_4bit}, compute_dtype={dtype})...")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        self.model.eval()

    @torch.no_grad()
    def generate_batch(
        self,
        texts: Sequence[str],
        system_prompt: str,
        user_template: str,
        batch_size: int = 128,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
        desc: str = "LLM aug",
    ) -> List[str]:
        formatted: List[str] = []
        for t in texts:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_template.format(text=t)},
            ]
            try:
                s = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                s = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            formatted.append(s)

        order = sorted(range(len(formatted)), key=lambda i: len(formatted[i]))
        outputs: List[str] = [""] * len(formatted)

        for start in tqdm(range(0, len(order), batch_size), desc=desc, leave=False):
            chunk_idx = order[start : start + batch_size]
            chunk_prompts = [formatted[i] for i in chunk_idx]
            chunk_orig = [texts[i] for i in chunk_idx]
            enc = self.tokenizer(
                chunk_prompts, return_tensors="pt", padding=True, truncation=True, max_length=256
            ).to(self.model.device)
            prompt_len = enc["input_ids"].size(1)

            gen = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            decoded = self.tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
            for orig_i, raw, orig in zip(chunk_idx, decoded, chunk_orig):
                outputs[orig_i] = _clean_llm_output(raw, fallback=orig)

        return outputs

    def close(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Unified disk-cached augmentation loader / generator
# ---------------------------------------------------------------------------

def get_or_create_augmentations(
    dataset_name: str,
    texts: Sequence[str],
    methods: Sequence[str],
    cache_dir: str = "data/augmented",
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct",
    load_in_4bit: bool = True,
    llm_batch_size: int = 128,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    force: bool = False,
) -> Dict[str, List[str]]:
    """Load cached pre-training augmentations from disk, or generate and cache missing ones."""
    base_dir = Path(cache_dir) / dataset_name
    base_dir.mkdir(parents=True, exist_ok=True)
    slug = _model_slug(llm_model)

    results: Dict[str, List[str]] = {}
    missing_classic: List[str] = []
    missing_llm: List[str] = []

    for m in methods:
        if m == "simcse":
            continue
        if m in CLASSIC_AUGMENTATIONS:
            path = base_dir / f"{m}_n{len(texts)}_s{seed}.json"
            if path.exists() and not force:
                with open(path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if len(cached) == len(texts):
                    results[m] = cached
                    continue
            missing_classic.append(m)
        elif m in LLM_PROMPT_TEMPLATES:
            ckey = LLM_PROMPT_TEMPLATES[m]["cache_key"]
            path = base_dir / f"llm_{slug}_{ckey}_n{len(texts)}_s{seed}.json"
            if path.exists() and not force:
                with open(path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if len(cached) == len(texts):
                    results[m] = cached
                    continue
            missing_llm.append(m)
        else:
            raise ValueError(f"Unknown augmentation '{m}'. Supported: {ALL_AUGMENTATIONS + ('simcse',)}")

    for m in missing_classic:
        print(f"[Augment] Generating '{m}' for {dataset_name} ({len(texts)} samples)...")
        if m == "synonym":
            aug = augment_synonym_replacement(texts, seed=seed)
        elif m == "switchout":
            aug = augment_switchout(texts, seed=seed)
        elif m == "eda":
            aug = augment_eda(texts, seed=seed)
        elif m == "contextual_mlm":
            aug = augment_contextual_mlm(texts, device=device, seed=seed)
        elif m == "backtranslation":
            aug = augment_backtranslation(texts, device=device, seed=seed)
        else:
            raise ValueError(m)
        path = base_dir / f"{m}_n{len(texts)}_s{seed}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(aug, f, ensure_ascii=False)
        print(f"[Augment] Saved -> {path}")
        results[m] = aug

    if missing_llm:
        llm = LocalLLMAugmenter(model_name=llm_model, load_in_4bit=load_in_4bit, device=device)
        try:
            for m in missing_llm:
                torch.manual_seed(seed)
                tpl = LLM_PROMPT_TEMPLATES[m]
                temp = 0.6 if m in ("llm_intensity", "llm_counterfactual") else 0.8
                print(f"[Augment] Generating '{m}' for {dataset_name} ({len(texts)} samples) with {llm_model}...")
                aug = llm.generate_batch(
                    texts=texts,
                    system_prompt=tpl["system"],
                    user_template=tpl["user"],
                    batch_size=llm_batch_size,
                    temperature=temp,
                    desc=f"{dataset_name}:{m}",
                )
                path = base_dir / f"llm_{slug}_{tpl['cache_key']}_n{len(texts)}_s{seed}.json"
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(aug, f, ensure_ascii=False)
                print(f"[Augment] Saved -> {path}")
                results[m] = aug
        finally:
            llm.close()

    return results


def get_or_create_class_descriptions(
    dataset_name: str,
    class_names: Sequence[str],
    task_context: str = "text classification",
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct",
    load_in_4bit: bool = True,
    cache_dir: str = "data/augmented",
) -> List[str]:
    """Generate and cache one-sentence semantic descriptions for each class."""
    slug = _model_slug(llm_model)
    base_dir = Path(cache_dir) / dataset_name
    base_dir.mkdir(parents=True, exist_ok=True)
    path = base_dir / f"llm_{slug}_class_descriptions.json"

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached) == len(class_names):
            return cached

    llm = LocalLLMAugmenter(model_name=llm_model, load_in_4bit=load_in_4bit)
    try:
        sys_prompt = (
            "Write a vivid, concise 1-sentence description of how a person expresses the given "
            f"{task_context} label in text, including typical tone and example cues. Output ONLY the sentence."
        )
        descs = llm.generate_batch(
            texts=list(class_names),
            system_prompt=sys_prompt,
            user_template="Describe texts expressing the class '{text}':",
            batch_size=len(class_names),
            max_new_tokens=48,
            temperature=0.3,
            desc=f"{dataset_name}:class_priors",
        )
    finally:
        llm.close()

    with open(path, "w", encoding="utf-8") as f:
        json.dump(descs, f, ensure_ascii=False, indent=2)
    print(f"[Augment] Saved {len(descs)} class descriptions -> {path}")
    return descs
