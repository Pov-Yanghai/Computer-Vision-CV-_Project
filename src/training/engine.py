from __future__ import annotations

import random
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm

from src.evaluation.metrics import cer, wer
from src.models.sar.tokenizer import Tokenizer


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, optimizer, device, pad_id=0, teacher_forcing=1.0, clip=5.0, train=True):
    model.train(train)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=pad_id)
    loss_sum, count = 0.0, 0
    context = torch.enable_grad() if train else torch.inference_mode()
    with context:
        for images, _, targets, _ in tqdm(loader, leave=False):
            images, targets = images.to(device), targets.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            if train:
                logits, _ = model(images, targets=targets, teacher_forcing_ratio=teacher_forcing)
                # scheduled teacher forcing training; validation teacher-forced loss is stable/comparable
                if logits.shape[1] != targets.shape[1]-1:
                    logits = logits[:, :targets.shape[1]-1]
                loss = criterion(logits.reshape(-1, logits.shape[-1]), targets[:, 1:1+logits.shape[1]].reshape(-1))
                loss.backward()
                clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            else:
                logits, _ = model(images, targets=targets, teacher_forcing_ratio=1.0)
                loss = criterion(logits.reshape(-1, logits.shape[-1]), targets[:, 1:].reshape(-1))
            loss_sum += loss.item() * images.size(0)
            count += images.size(0)
    return loss_sum / max(1, count)


def validate(model, loader, tokenizer: Tokenizer, device):
    model.eval(); loss = run_epoch(model, loader, None, device, train=False)
    refs, hyps = [], []
    with torch.inference_mode():
        for images, _, targets, _ in loader:
            ids, _ = model.predict(images.to(device))
            refs.extend(tokenizer.decode(x.tolist()) for x in targets)
            hyps.extend(tokenizer.decode(x.tolist()) for x in ids)
    # Corpus-level edit counts avoid biasing the metric toward short lines.
    from src.evaluation.metrics import edit_distance
    chars_ref = [list(a) for a in refs]; chars_hyp = [list(b) for b in hyps]
    words_ref = [a.split() for a in refs]; words_hyp = [b.split() for b in hyps]
    c_err = sum(edit_distance(a, b) for a,b in zip(chars_ref, chars_hyp))
    c_len = sum(map(len, chars_ref))
    w_err = sum(edit_distance(a, b) for a,b in zip(words_ref, words_hyp))
    w_len = sum(map(len, words_ref))
    return {"loss": loss, "cer": c_err / max(1,c_len), "wer": w_err / max(1,w_len)}


def save_checkpoint(path, model, optimizer, epoch, best_cer, config, tokenizer):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(path.parent / "vocabulary.json")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "best_cer": best_cer, "config": config}, path)

