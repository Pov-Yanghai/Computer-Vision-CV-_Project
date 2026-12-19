"""Train / validate / test loops and checkpointing."""
import os

import pandas as pd
import torch
from tqdm.auto import tqdm

from src.evaluation.finetuned_khmer_ocr_metrics import calculate_cer, calculate_wer, exact_match_accuracy
from src.models.finetuned_khmer_ocr.decoder import greedy_ctc_decode


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=5.0, desc=""):
    model.train()
    running = 0.0
    bar = tqdm(loader, desc=desc)
    for images, targets, input_lengths, target_lengths, _ in bar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        log_probs = model(images)  # (T, B, C)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)

        if not torch.isfinite(loss):
            raise RuntimeError("Training loss is NaN or infinite. Inspect data/model.")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        running += loss.item()
        bar.set_postfix(loss=f"{loss.item():.4f}")
    return running / max(1, len(loader))


@torch.no_grad()
def evaluate(model, loader, criterion, device, tokenizer) -> dict:
    """Used for BOTH validation and test."""
    model.eval()
    total_loss, refs, preds = 0.0, [], []
    for images, targets, input_lengths, target_lengths, labels in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        log_probs = model(images)
        total_loss += criterion(log_probs, targets, input_lengths, target_lengths).item()

        for i, label in enumerate(labels):
            sample = log_probs[: input_lengths[i], i, :].cpu()
            preds.append(greedy_ctc_decode(sample, tokenizer))
            refs.append(label)

    return {
        "loss": total_loss / max(1, len(loader)),
        "cer": calculate_cer(refs, preds),
        "wer": calculate_wer(refs, preds),
        "exact_match": exact_match_accuracy(refs, preds),
        "references": refs,
        "predictions": preds,
    }


def save_checkpoint(path, model, optimizer, epoch, val_cer, tokenizer):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_cer": val_cer,
        "charset": tokenizer.charset,
        "blank_index": tokenizer.blank_index,
    }, path)


def load_checkpoint(path, model, tokenizer, device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # older PyTorch
        ckpt = torch.load(path, map_location=device)
    if ckpt["charset"] != tokenizer.charset:
        raise ValueError("Checkpoint charset does not match the current charset.")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return ckpt


def fit(model, train_loader, val_loader, criterion, optimizer, device, tokenizer, cfg):
    """Fine-tune; best checkpoint is selected by VALIDATION CER only."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    best_path = os.path.join(cfg.output_dir, "best_khmer_ocr_model.pth")
    history_path = os.path.join(cfg.output_dir, "training_history.csv")

    best_cer, history = float("inf"), []
    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            cfg.grad_clip, desc=f"Epoch {epoch}/{cfg.epochs}",
        )
        val = evaluate(model, val_loader, criterion, device, tokenizer)

        print(f"\nEpoch {epoch}/{cfg.epochs} | train_loss {train_loss:.4f} | "
              f"val_loss {val['loss']:.4f} | val_CER {val['cer'] * 100:.2f}%")

        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val["loss"], "val_cer": val["cer"]})

        if val["cer"] < best_cer:
            best_cer = val["cer"]
            save_checkpoint(best_path, model, optimizer, epoch, best_cer, tokenizer)
            print("Saved new best model checkpoint.")

        pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8-sig")

    return pd.DataFrame(history), best_path
