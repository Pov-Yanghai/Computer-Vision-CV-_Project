
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import LineDataset, collate_lines
from src.data.manifest import combine
from src.data.preprocessing import normalize_text
from src.models.sar import SAR
from src.models.sar.tokenizer import Tokenizer
from src.training.engine import (
    run_epoch,
    save_checkpoint,
    seed_everything,
    validate,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--resume", default=None)
    ap.add_argument(
        "--experiment",
        choices=["A", "B", "C"],
        help="Override config experiment",
    )
    args = ap.parse_args()

    # Load configuration
    cfg = yaml.safe_load(
        Path(args.config).read_text(encoding="utf-8")
    )

    if args.experiment:
        cfg["data"]["experiment"] = args.experiment

    # Reproducibility
    seed_everything(cfg["seed"])

    # Device selection
    if cfg["device"] == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(cfg["device"])

    print(f"Training device: {device}")

    # Paths
    root = Path(cfg["data"]["manifest_dir"])
    out = Path(cfg["training"]["output_dir"])

    # IMPORTANT: Create output directory for every experiment
    out.mkdir(parents=True, exist_ok=True)

    train_csv = root / "cadt_train.csv"
    val_csv = root / "cadt_val.csv"

    if not train_csv.exists():
        raise FileNotFoundError(f"Training manifest not found: {train_csv}")

    if not val_csv.exists():
        raise FileNotFoundError(f"Validation manifest not found: {val_csv}")

    # Combine external data for experiments B and C
    if cfg["data"]["experiment"] != "A":
        external_csv = Path(cfg["data"]["external_manifest"])

        if not external_csv.exists():
            raise FileNotFoundError(
                f"External manifest not found: {external_csv}"
            )

        combined = combine(
            cfg["data"]["experiment"],
            train_csv,
            external_csv,
        )

        train_csv = out / (
            f"experiment_{cfg['data']['experiment']}_train.csv"
        )

        combined.to_csv(
            train_csv,
            index=False,
            encoding="utf-8-sig",
        )

        print(
            f"Experiment {cfg['data']['experiment']} "
            f"train rows: {len(combined)}; "
            f"duplicate images removed: "
            f"{combined.attrs.get('duplicate_image_hashes_removed', 0)}"
        )

    # Load training data
    train_df = pd.read_csv(train_csv, keep_default_na=False)

    if train_df.empty:
        raise ValueError("Training manifest contains no records.")

    if "text" not in train_df.columns:
        raise ValueError("Training manifest is missing the text column.")

    train_df["text"] = train_df["text"].map(normalize_text)

    if train_df["text"].str.strip().eq("").any():
        raise ValueError("Training manifest contains empty text labels.")

    # Build tokenizer from training labels only
    tokenizer = Tokenizer.build(train_df["text"])

    tokenizer.save(out / "vocabulary.json")

    print(f"Vocabulary size: {len(tokenizer.tokens)}")
    print(f"Training samples: {len(train_df)}")

    # Dataset configuration
    common = {
        "tokenizer": tokenizer,
        "height": cfg["data"]["image_height"],
        "max_width": cfg["data"]["max_width"],
    }

    tr = LineDataset(
        train_csv,
        augment=cfg["data"]["augment"],
        **common,
    )

    va = LineDataset(
        val_csv,
        augment=False,
        **common,
    )

    if len(tr) == 0 or len(va) == 0:
        raise ValueError("Training or validation dataset is empty.")

    print(f"Training dataset: {len(tr)}")
    print(f"Validation dataset: {len(va)}")

    # Data loaders
    train_loader = DataLoader(
        tr,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        collate_fn=collate_lines,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        va,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        collate_fn=collate_lines,
        pin_memory=(device.type == "cuda"),
    )

    # SAR model
    model = SAR(
        len(tokenizer.tokens),
        **cfg["model"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=3,
    )

    start = 0
    best = float("inf")
    stale = 0
    history = []

    # Resume training
    if args.resume:
        ckpt = torch.load(
            args.resume,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])

        start = ckpt["epoch"] + 1
        best = ckpt["best_cer"]

        history_path = out / "history.json"
        if history_path.exists():
            history = json.loads(
                history_path.read_text(encoding="utf-8")
            )

        print(f"Resuming from epoch {start + 1}")

    print("\nStarting SAR baseline training...\n")

    # Training loop
    for epoch in range(start, cfg["training"]["epochs"]):

        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            teacher_forcing=cfg["training"]["teacher_forcing_ratio"],
            clip=cfg["training"]["gradient_clip"],
        )

        metrics = validate(
            model,
            val_loader,
            tokenizer,
            device,
        )

        scheduler.step(metrics["cer"])

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{
                f"val_{k}": v
                for k, v in metrics.items()
            },
        }

        history.append(record)

        print(json.dumps(record, ensure_ascii=False))

        # Save latest checkpoint
        save_checkpoint(
            out / "latest.pt",
            model,
            optimizer,
            epoch,
            best,
            cfg,
            tokenizer,
        )

        # Save best model
        if metrics["cer"] < best:
            best = metrics["cer"]
            stale = 0

            save_checkpoint(
                out / "best.pt",
                model,
                optimizer,
                epoch,
                best,
                cfg,
                tokenizer,
            )
        else:
            stale += 1

        # Save training history
        (out / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(
            f"Epoch {epoch + 1}: "
            f"Best CER = {best:.4f}, "
            f"Early stopping counter = {stale}"
        )

        if stale >= cfg["training"]["patience"]:
            print("Early stopping triggered.")
            break

    print("\nTraining finished.")
    print(f"Best validation CER: {best:.4f}")
    print(f"Model outputs: {out.resolve()}")


if __name__ == "__main__":
    main()
