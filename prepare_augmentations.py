"""Pre-generate and cache text augmentations to disk prior to LANE training.

Examples:
    # Synonym Replacement, SwitchOut, and OPUS-MT Backtranslation
    python prepare_augmentations.py --data-dir data/sst5 --methods synonym,switchout,backtranslation

    # Open-source LLM prompt augmentations + zero-shot class descriptions
    python prepare_augmentations.py --data-dir data/sst5 \
        --methods llm_intensity,llm_persona,llm_counterfactual \
        --class-descriptions --llm-model Qwen/Qwen2.5-7B-Instruct
"""

import argparse
from pathlib import Path
from typing import List

import torch

from lane import (
    ALL_AUGMENTATIONS,
    get_or_create_augmentations,
    get_or_create_class_descriptions,
    load_dataset_dir,
    load_dataset_files,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Pre-generate and cache text augmentations for LANE.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing train/val/test files.")
    parser.add_argument("--dataset-name", type=str, default=None, help="Cache folder name (defaults to data-dir basename).")
    parser.add_argument("--train-file", type=str, default=None, help="Optional explicit train CSV/TSV/JSON/JSONL path.")
    parser.add_argument("--val-file", type=str, default=None, help="Optional explicit validation file path.")
    parser.add_argument("--test-file", type=str, default=None, help="Optional explicit test file path.")
    parser.add_argument("--classes-file", type=str, default=None, help="Optional classes.json path.")
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--task-context", type=str, default="text classification", help="Brief domain hint for class descriptions.")
    parser.add_argument("--max-train", type=int, default=0, help="Optional cap on training samples (0 = full split).")

    parser.add_argument(
        "--methods",
        type=str,
        default="synonym,switchout,backtranslation",
        help=f"Comma-separated augmentation methods. Available: {', '.join(ALL_AUGMENTATIONS)}",
    )
    parser.add_argument("--class-descriptions", action="store_true", help="Also generate zero-shot class descriptions.")
    parser.add_argument("--llm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--no-4bit", action="store_true", help="Load LLM in bf16 instead of 4-bit NF4.")
    parser.add_argument("--llm-batch-size", type=int, default=128)
    parser.add_argument("--cache-dir", type=str, default="data/augmented")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Regenerate even if cache files already exist.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.data_dir:
        splits = load_dataset_dir(
            args.data_dir,
            text_col=args.text_col,
            label_col=args.label_col,
            max_train=args.max_train,
            seed=args.seed,
        )
        ds_name = args.dataset_name or Path(args.data_dir).name
    elif args.train_file and args.test_file:
        splits = load_dataset_files(
            train_file=args.train_file,
            val_file=args.val_file,
            test_file=args.test_file,
            classes_file=args.classes_file,
            text_col=args.text_col,
            label_col=args.label_col,
            max_train=args.max_train,
            seed=args.seed,
        )
        ds_name = args.dataset_name or Path(args.train_file).parent.name
    else:
        raise ValueError("Provide either --data-dir <dir> or --train-file and --test-file.")

    methods: List[str] = [m.strip() for m in args.methods.split(",") if m.strip()]

    print(f"Preparing augmentations {methods} for '{ds_name}' ({len(splits.train_texts)} train samples)...")
    augs = get_or_create_augmentations(
        dataset_name=ds_name,
        texts=splits.train_texts,
        methods=methods,
        cache_dir=args.cache_dir,
        llm_model=args.llm_model,
        load_in_4bit=not args.no_4bit,
        llm_batch_size=args.llm_batch_size,
        seed=args.seed,
        device=args.device,
        force=args.force,
    )

    print("\n[Sample Augmented Outputs]")
    for i in range(min(3, len(splits.train_texts))):
        print(f"  ORIG [{i}]: {splits.train_texts[i]}")
        for m, lst in augs.items():
            print(f"    {m:<18}: {lst[i]}")

    if args.class_descriptions:
        descs = get_or_create_class_descriptions(
            dataset_name=ds_name,
            class_names=splits.class_names,
            task_context=args.task_context,
            llm_model=args.llm_model,
            load_in_4bit=not args.no_4bit,
            cache_dir=args.cache_dir,
        )
        print("\n[Sample Class Descriptions]")
        for cname, desc in list(zip(splits.class_names, descs))[:5]:
            print(f"  {cname:<16}: {desc}")


if __name__ == "__main__":
    main()
