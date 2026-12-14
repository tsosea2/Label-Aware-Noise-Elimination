"""Generalized dataset loading, label-noise injection, and multi-view tokenization for LANE.

Expected directory layout for any dataset (CSV, TSV, JSON, or JSONL):

    data/<dataset_name>/
    ├── train.{csv,tsv,json,jsonl}
    ├── val.{csv,tsv,json,jsonl}   (or dev.*; if omitted, a stratified split is created from train)
    ├── test.{csv,tsv,json,jsonl}
    └── classes.json               (optional list of class names for integer-labeled datasets)

Each row must contain a text column (`text`) and a label column (`label`), configurable via
`text_col` and `label_col`. Labels may be strings or integers.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


SUPPORTED_EXTENSIONS = (".jsonl", ".json", ".csv", ".tsv")


@dataclass
class TextClassificationSplits:
    train_texts: List[str]
    train_labels: np.ndarray
    val_texts: List[str]
    val_labels: np.ndarray
    test_texts: List[str]
    test_labels: np.ndarray
    class_names: List[str]


def _find_split_file(directory: Path, stems: Sequence[str]) -> Optional[Path]:
    for stem in stems:
        for ext in SUPPORTED_EXTENSIONS:
            candidate = directory / f"{stem}{ext}"
            if candidate.exists():
                return candidate
    return None


def _read_split_file(path: Path, text_col: str = "text", label_col: str = "label") -> Tuple[List[str], List]:
    texts: List[str] = []
    labels: List = []
    ext = path.suffix.lower()
    if ext in (".jsonl", ".json"):
        with open(path, "r", encoding="utf-8") as f:
            first_char = f.read(1)
            f.seek(0)
            if first_char == "[":
                rows = json.load(f)
            else:
                rows = [json.loads(line) for line in f if line.strip()]
        for row in rows:
            texts.append(str(row[text_col]))
            labels.append(row[label_col])
    elif ext in (".csv", ".tsv"):
        delimiter = "\t" if ext == ".tsv" else ","
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                texts.append(str(row[text_col]))
                labels.append(row[label_col])
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Use one of {SUPPORTED_EXTENSIONS}.")
    return texts, labels


def _encode_labels(
    tr_raw: List,
    va_raw: List,
    te_raw: List,
    classes_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    all_raw = tr_raw + va_raw + te_raw
    is_int_like = all(
        isinstance(v, (int, np.integer)) or (isinstance(v, str) and v.strip().isdigit())
        for v in all_raw
    )

    if is_int_like:
        uniq = sorted({int(v) for v in all_raw})
        mapping = {v: i for i, v in enumerate(uniq)}
        tr_y = np.array([mapping[int(v)] for v in tr_raw], dtype=np.int64)
        va_y = np.array([mapping[int(v)] for v in va_raw], dtype=np.int64)
        te_y = np.array([mapping[int(v)] for v in te_raw], dtype=np.int64)
        class_names = [str(v) for v in uniq]
    else:
        class_names = sorted({str(v).strip() for v in all_raw})
        mapping = {c: i for i, c in enumerate(class_names)}
        tr_y = np.array([mapping[str(v).strip()] for v in tr_raw], dtype=np.int64)
        va_y = np.array([mapping[str(v).strip()] for v in va_raw], dtype=np.int64)
        te_y = np.array([mapping[str(v).strip()] for v in te_raw], dtype=np.int64)

    if classes_path is not None and classes_path.exists():
        with open(classes_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, list) and len(loaded) == len(class_names):
            class_names = [str(c) for c in loaded]
        elif isinstance(loaded, dict) and len(loaded) == len(class_names):
            class_names = [str(loaded[str(i)]) for i in range(len(class_names))]

    return tr_y, va_y, te_y, class_names


def load_dataset_files(
    train_file: str,
    test_file: str,
    val_file: Optional[str] = None,
    classes_file: Optional[str] = None,
    text_col: str = "text",
    label_col: str = "label",
    val_ratio: float = 0.1,
    max_train: int = 0,
    seed: int = 42,
) -> TextClassificationSplits:
    """Load train, validation, and test splits from explicit CSV/TSV/JSON/JSONL paths."""
    tr_x, tr_raw = _read_split_file(Path(train_file), text_col=text_col, label_col=label_col)
    te_x, te_raw = _read_split_file(Path(test_file), text_col=text_col, label_col=label_col)

    if val_file is not None:
        va_x, va_raw = _read_split_file(Path(val_file), text_col=text_col, label_col=label_col)
    else:
        indices = np.arange(len(tr_x))
        try:
            tr_idx, va_idx = train_test_split(
                indices, test_size=val_ratio, random_state=seed, stratify=tr_raw
            )
        except ValueError:
            tr_idx, va_idx = train_test_split(indices, test_size=val_ratio, random_state=seed)
        va_x = [tr_x[i] for i in va_idx]
        va_raw = [tr_raw[i] for i in va_idx]
        tr_x = [tr_x[i] for i in tr_idx]
        tr_raw = [tr_raw[i] for i in tr_idx]

    c_path = Path(classes_file) if classes_file else None
    tr_y, va_y, te_y, class_names = _encode_labels(tr_raw, va_raw, te_raw, classes_path=c_path)

    if max_train > 0 and max_train < len(tr_x):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(tr_x))[:max_train]
        tr_x = [tr_x[i] for i in perm]
        tr_y = tr_y[perm]

    return TextClassificationSplits(
        train_texts=tr_x,
        train_labels=tr_y,
        val_texts=va_x,
        val_labels=va_y,
        test_texts=te_x,
        test_labels=te_y,
        class_names=class_names,
    )


def load_dataset_dir(
    data_dir: str,
    text_col: str = "text",
    label_col: str = "label",
    val_ratio: float = 0.1,
    max_train: int = 0,
    seed: int = 42,
) -> TextClassificationSplits:
    """Load any dataset formatted in the standard directory layout:
        <data_dir>/train.{csv,tsv,json,jsonl}
        <data_dir>/val.{csv,tsv,json,jsonl}   (or dev.*, optional)
        <data_dir>/test.{csv,tsv,json,jsonl}
        <data_dir>/classes.json               (optional)
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory '{root}' does not exist. See README.md for dataset format and download instructions."
        )

    train_path = _find_split_file(root, ("train",))
    val_path = _find_split_file(root, ("val", "dev", "validation"))
    test_path = _find_split_file(root, ("test",))
    classes_path = root / "classes.json"

    if train_path is None or test_path is None:
        raise FileNotFoundError(
            f"Expected train and test files (one of {SUPPORTED_EXTENSIONS}) inside '{root}'."
        )

    return load_dataset_files(
        train_file=str(train_path),
        val_file=str(val_path) if val_path is not None else None,
        test_file=str(test_path),
        classes_file=str(classes_path) if classes_path.exists() else None,
        text_col=text_col,
        label_col=label_col,
        val_ratio=val_ratio,
        max_train=max_train,
        seed=seed,
    )


def inject_label_noise(
    labels: np.ndarray,
    num_classes: int,
    noise_rate: float,
    noise_type: str = "uniform",
    gamma: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject synthetic uniform or ordinal semantic-aware label noise.

    Returns:
        noisy_labels: corrupted label array of shape (N,)
        is_clean: boolean mask indicating uncorrupted entries
    """
    rng = np.random.default_rng(seed)
    noisy = labels.copy()
    if noise_rate <= 0.0:
        return noisy, np.ones(len(labels), dtype=bool)

    flip = rng.random(len(labels)) < noise_rate
    for i in np.where(flip)[0]:
        y = int(labels[i])
        candidates = [c for c in range(num_classes) if c != y]
        if noise_type == "uniform":
            probs = np.ones(len(candidates), dtype=float) / len(candidates)
        elif noise_type == "semantic":
            dists = np.array([abs(y - c) for c in candidates], dtype=float)
            weights = np.exp(-gamma * dists)
            probs = weights / weights.sum()
        else:
            raise ValueError(f"Unknown noise_type '{noise_type}'. Choose 'uniform' or 'semantic'.")
        noisy[i] = rng.choice(candidates, p=probs)

    return noisy, noisy == labels


class MultiViewTextDataset(Dataset):
    """Tokenized dataset yielding original text, optional pre-augmented positive views,
    and an optional counterfactual hard-negative view.
    """

    def __init__(
        self,
        orig_encodings: Dict[str, torch.Tensor],
        labels: np.ndarray,
        pos_encodings_list: Optional[Sequence[Dict[str, torch.Tensor]]] = None,
        cf_encodings: Optional[Dict[str, torch.Tensor]] = None,
    ):
        self.orig_ids = orig_encodings["input_ids"]
        self.orig_mask = orig_encodings["attention_mask"]
        self.labels = torch.from_numpy(labels).long()

        if pos_encodings_list and len(pos_encodings_list) > 0:
            self.aug_ids = torch.stack([e["input_ids"] for e in pos_encodings_list], dim=1)
            self.aug_mask = torch.stack([e["attention_mask"] for e in pos_encodings_list], dim=1)
        else:
            self.aug_ids = None
            self.aug_mask = None

        self.cf_ids = cf_encodings["input_ids"] if cf_encodings is not None else None
        self.cf_mask = cf_encodings["attention_mask"] if cf_encodings is not None else None

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item: Dict[str, torch.Tensor] = {
            "sample_idx": torch.tensor(idx, dtype=torch.long),
            "input_ids": self.orig_ids[idx],
            "attention_mask": self.orig_mask[idx],
            "labels": self.labels[idx],
        }
        if self.aug_ids is not None:
            item["aug_input_ids"] = self.aug_ids[idx]
            item["aug_attention_mask"] = self.aug_mask[idx]
        if self.cf_ids is not None:
            item["cf_input_ids"] = self.cf_ids[idx]
            item["cf_attention_mask"] = self.cf_mask[idx]
        return item
