"""Main training and evaluation entrypoint for LANE (ICLR 2026).

Works with any text classification dataset formatted in a directory:
    data/<dataset_name>/
    ├── train.{csv,tsv,json,jsonl}
    ├── val.{csv,tsv,json,jsonl}   (optional; auto-split from train if omitted)
    ├── test.{csv,tsv,json,jsonl}
    └── classes.json               (optional class names for integer labels)

Examples:
    # BERT-base with Synonym Replacement, SwitchOut, Backtranslation, and Gaussian weighting
    python train.py --data-dir data/sst5 --model bert-base-uncased \
        --augmentations synonym,switchout,backtranslation \
        --weighting gaussian --pi-strategy mutual --noise-rate 0.20

    # DeBERTa-v3-base with LLM paraphrases + counterfactual hard negatives and GMM weighting
    python train.py --data-dir data/sst5 --model microsoft/deberta-v3-base --lr 2e-5 \
        --augmentations llm_intensity,llm_counterfactual --use-class-priors \
        --weighting gmm --pi-strategy mutual --noise-rate 0.30
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from lane import (
    LANEConfig,
    LANEDualNetwork,
    LANETrainer,
    MultiViewTextDataset,
    TransformerEncoder,
    get_or_create_augmentations,
    get_or_create_class_descriptions,
    inject_label_noise,
    load_dataset_dir,
    load_dataset_files,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate LANE for learning with noisy labels.")

    # Generalized dataset options
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing train/val/test files.")
    parser.add_argument("--dataset-name", type=str, default=None, help="Name used for augmentation cache & logs.")
    parser.add_argument("--train-file", type=str, default=None, help="Optional explicit train CSV/TSV/JSON/JSONL path.")
    parser.add_argument("--val-file", type=str, default=None, help="Optional explicit validation file path.")
    parser.add_argument("--test-file", type=str, default=None, help="Optional explicit test file path.")
    parser.add_argument("--classes-file", type=str, default=None, help="Optional classes.json path.")
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio if no val/dev file exists.")
    parser.add_argument("--task-context", type=str, default="text classification")
    parser.add_argument("--max-train", type=int, default=0, help="Optional cap on training samples (0 = full split).")

    # Synthetic noise injection
    parser.add_argument("--noise-rate", type=float, default=0.0, help="Fraction of training labels to corrupt (e.g., 0.0, 0.2, 0.4).")
    parser.add_argument("--noise-type", type=str, default="uniform", choices=["uniform", "semantic"])

    # Model & optimization
    parser.add_argument(
        "--model",
        type=str,
        default="bert-base-uncased",
        help="HuggingFace encoder backbone (e.g., bert-base-uncased, roberta-base, microsoft/deberta-v3-base, distilbert-base-uncased).",
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-checkpointing", action="store_true")

    # LANE configuration
    parser.add_argument(
        "--pi-strategy",
        type=str,
        default="mutual",
        choices=["mutual", "cross_weight", "unweighted", "ema"],
        help="Training strategy for auxiliary network Pi.",
    )
    parser.add_argument(
        "--weighting",
        type=str,
        default="gaussian",
        choices=["gaussian", "gmm"],
        help="ALM sample weighting function.",
    )
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--penalty-beta", type=float, default=1.5)
    parser.add_argument("--proto-blend", type=float, default=0.5)
    parser.add_argument("--contrastive-weight", type=float, default=0.35)
    parser.add_argument("--contrastive-temp", type=float, default=0.1)
    parser.add_argument("--pi-temperature", type=float, default=1.5)
    parser.add_argument("--pi-label-smoothing", type=float, default=0.05)
    parser.add_argument("--ce-on-all-views", action="store_true", help="Compute CE on augmented views in addition to original texts.")

    # Augmentations (pre-generated & cached)
    parser.add_argument(
        "--augmentations",
        type=str,
        default="synonym,switchout,backtranslation",
        help="Comma-separated augmentation names (or 'none'). Include 'llm_counterfactual' for hard negatives.",
    )
    parser.add_argument("--use-class-priors", action="store_true", help="Initialize class prototypes from LLM class descriptions.")
    parser.add_argument("--llm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--cache-dir", type=str, default="data/augmented")

    # Outputs
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to save run metrics as JSON.")
    parser.add_argument("--save-model", type=str, default=None, help="Optional path to save trained theta state_dict.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 1. Load dataset
    if args.data_dir:
        splits = load_dataset_dir(
            args.data_dir,
            text_col=args.text_col,
            label_col=args.label_col,
            val_ratio=args.val_ratio,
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
            val_ratio=args.val_ratio,
            max_train=args.max_train,
            seed=args.seed,
        )
        ds_name = args.dataset_name or Path(args.train_file).parent.name
    else:
        raise ValueError("Provide either --data-dir <dir> or --train-file and --test-file.")

    num_classes = len(splits.class_names)
    y_train_noisy, is_clean = inject_label_noise(
        splits.train_labels,
        num_classes=num_classes,
        noise_rate=args.noise_rate,
        noise_type=args.noise_type,
        seed=args.seed,
    )

    print(
        f"Dataset: {ds_name} ({num_classes} classes) | "
        f"train={len(splits.train_texts)}, val={len(splits.val_texts)}, test={len(splits.test_texts)} | "
        f"noise={args.noise_rate:.0%} ({args.noise_type}) | model={args.model} | pi={args.pi_strategy}"
    )

    # 2. Load or pre-generate cached augmentations before training
    aug_names = [] if args.augmentations.strip().lower() in ("", "none") else [
        a.strip() for a in args.augmentations.split(",") if a.strip()
    ]
    cached_augs: Dict[str, List[str]] = {}
    if aug_names:
        cached_augs = get_or_create_augmentations(
            dataset_name=ds_name,
            texts=splits.train_texts,
            methods=aug_names,
            cache_dir=args.cache_dir,
            llm_model=args.llm_model,
            seed=args.seed,
            device=args.device,
        )

    class_descs = None
    if args.use_class_priors:
        class_descs = get_or_create_class_descriptions(
            dataset_name=ds_name,
            class_names=splits.class_names,
            task_context=args.task_context,
            llm_model=args.llm_model,
            cache_dir=args.cache_dir,
        )

    # 3. Tokenize splits and build DataLoaders
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tr_enc = tokenizer(splits.train_texts, truncation=True, padding="max_length", max_length=args.max_len, return_tensors="pt")
    va_enc = tokenizer(splits.val_texts, truncation=True, padding="max_length", max_length=args.max_len, return_tensors="pt")
    te_enc = tokenizer(splits.test_texts, truncation=True, padding="max_length", max_length=args.max_len, return_tensors="pt")

    pos_encs = []
    cf_enc = None
    for name in aug_names:
        if name == "simcse":
            pos_encs.append(tr_enc)
        elif name == "llm_counterfactual":
            cf_enc = tokenizer(cached_augs[name], truncation=True, padding="max_length", max_length=args.max_len, return_tensors="pt")
        else:
            pos_encs.append(tokenizer(cached_augs[name], truncation=True, padding="max_length", max_length=args.max_len, return_tensors="pt"))

    train_ds = MultiViewTextDataset(tr_enc, y_train_noisy, pos_encodings_list=pos_encs, cf_encodings=cf_enc)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=(args.device == "cuda"))
    val_loader = DataLoader(MultiViewTextDataset(va_enc, splits.val_labels), batch_size=128, shuffle=False)
    test_loader = DataLoader(MultiViewTextDataset(te_enc, splits.test_labels), batch_size=128, shuffle=False)

    # 4. Initialize dual-network LANE model (theta and Pi)
    use_gc = args.gradient_checkpointing or ("deberta" in args.model.lower() and (len(pos_encs) + int(cf_enc is not None) >= 2))
    theta = TransformerEncoder(args.model, num_classes=num_classes, gradient_checkpointing=use_gc)

    use_ema_pi = args.pi_strategy == "ema"
    if use_ema_pi:
        pi = None
    else:
        torch.manual_seed(args.seed + 999)
        pi = TransformerEncoder(args.model, num_classes=num_classes, gradient_checkpointing=use_gc)
        torch.manual_seed(args.seed)

    model = LANEDualNetwork(theta=theta, pi=pi, use_ema_pi=use_ema_pi)

    cfg = LANEConfig(
        num_classes=num_classes,
        penalty_beta=args.penalty_beta,
        proto_blend=args.proto_blend,
        weighting=args.weighting,
        warmup_epochs=args.warmup_epochs,
        pi_strategy=args.pi_strategy,
        pi_temperature=args.pi_temperature,
        pi_label_smoothing=args.pi_label_smoothing,
        contrastive_weight=args.contrastive_weight,
        contrastive_temp=args.contrastive_temp,
        ce_on_orig_only=not args.ce_on_all_views,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    trainer = LANETrainer(
        model=model,
        config=cfg,
        num_train_samples=len(train_ds),
        optimizer=optimizer,
        scheduler=scheduler,
        device=args.device,
    )

    if class_descs is not None:
        desc_enc = tokenizer(class_descs, truncation=True, padding="max_length", max_length=48, return_tensors="pt")
        trainer.init_class_priors(desc_enc)

    # 5. Train & evaluate
    t0 = time.time()
    best_val_f1 = -1.0
    best_test = {}
    last_test = {}

    for epoch in range(1, args.epochs + 1):
        tr_stats = trainer.train_epoch(train_loader, epoch=epoch)
        val_m = trainer.evaluate(val_loader)
        test_m = trainer.evaluate(test_loader)
        last_test = test_m
        if val_m["weighted_f1"] > best_val_f1:
            best_val_f1 = val_m["weighted_f1"]
            best_test = test_m
            if args.save_model:
                Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.theta.state_dict(), args.save_model)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={tr_stats['loss_total']:.4f} "
            f"(wCE={tr_stats['loss_wce']:.4f}, con={tr_stats['loss_con']:.4f}) | "
            f"val_wF1={val_m['weighted_f1']*100:.2f}% | "
            f"test_wF1={test_m['weighted_f1']*100:.2f}% | test_Acc={test_m['accuracy']*100:.2f}%",
            flush=True,
        )

    auroc = trainer.noise_detection_auroc(is_clean)
    elapsed = time.time() - t0
    summary = {
        "dataset": ds_name,
        "model": args.model,
        "noise_rate": args.noise_rate,
        "noise_type": args.noise_type,
        "pi_strategy": args.pi_strategy,
        "augmentations": aug_names,
        "final_test_wf1": last_test["weighted_f1"] * 100.0,
        "final_test_mf1": last_test["macro_f1"] * 100.0,
        "final_test_acc": last_test["accuracy"] * 100.0,
        "best_val_selected_test_wf1": best_test["weighted_f1"] * 100.0,
        "best_val_selected_test_acc": best_test["accuracy"] * 100.0,
        "noise_detection_auroc": auroc * 100.0 if not np.isnan(auroc) else None,
        "elapsed_seconds": elapsed,
    }

    print("\n=== Final Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved metrics -> {args.output_json}")


if __name__ == "__main__":
    main()
