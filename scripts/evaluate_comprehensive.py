"""Reproducible, autoregressive evaluation and error analysis for SAR checkpoints."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib import font_manager
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from src.data.dataset import LineDataset, collate_lines
from src.data.preprocessing import normalize_text
from src.evaluation.metrics import edit_distance
from src.models.sar import SAR
from src.models.sar.tokenizer import EOS, PAD, SOS, UNK, Tokenizer, tokenize


SEED = 42
REPLACEMENT_CHARACTER = "\uFFFD"


def aligned_edits(reference: list[str], hypothesis: list[str]) -> tuple[int, int, list[tuple[str, str, str]]]:
    """Return Levenshtein distance, aligned exact matches, and a deterministic edit path."""
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    costs = [[0] * columns for _ in range(rows)]
    back = [[""] * columns for _ in range(rows)]
    for i in range(1, rows):
        costs[i][0], back[i][0] = i, "deletion"
    for j in range(1, columns):
        costs[0][j], back[0][j] = j, "insertion"

    for i in range(1, rows):
        for j in range(1, columns):
            if reference[i - 1] == hypothesis[j - 1]:
                costs[i][j], back[i][j] = costs[i - 1][j - 1], "match"
                continue
            options = (
                (costs[i - 1][j - 1] + 1, "substitution"),
                (costs[i - 1][j] + 1, "deletion"),
                (costs[i][j - 1] + 1, "insertion"),
            )
            costs[i][j], back[i][j] = min(options, key=lambda item: item[0])

    edits: list[tuple[str, str, str]] = []
    i, j = len(reference), len(hypothesis)
    while i or j:
        operation = back[i][j]
        if operation in {"match", "substitution"}:
            edits.append((operation, reference[i - 1], hypothesis[j - 1]))
            i -= 1
            j -= 1
        elif operation == "deletion":
            edits.append((operation, reference[i - 1], ""))
            i -= 1
        else:
            edits.append((operation, "", hypothesis[j - 1]))
            j -= 1
    edits.reverse()
    matches = sum(operation == "match" for operation, _, _ in edits)
    return costs[-1][-1], matches, edits


def sequence_metrics(reference: str, hypothesis: str) -> dict[str, Any]:
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)
    char_distance, char_matches, char_edits = aligned_edits(
        list(reference), list(hypothesis)
    )
    reference_words, hypothesis_words = reference.split(), hypothesis.split()
    word_distance = edit_distance(reference_words, hypothesis_words)
    return {
        "cer": char_distance / max(1, len(reference)),
        "wer": word_distance / max(1, len(reference_words)),
        "char_edits": char_distance,
        "word_edits": word_distance,
        "reference_characters": len(reference),
        "reference_words": len(reference_words),
        "aligned_character_matches": char_matches,
        "exact": reference == hypothesis,
        "alignment": char_edits,
    }


def decode_prediction(ids: list[int], tokenizer: Tokenizer) -> tuple[str, int]:
    """Decode generated IDs, marking predicted unknown tokens as one replacement char."""
    output: list[str] = []
    unknown_count = 0
    for token_id in ids:
        if token_id < 0 or token_id >= len(tokenizer.tokens):
            continue
        token = tokenizer.tokens[token_id]
        if token == EOS:
            break
        if token in {PAD, SOS}:
            continue
        if token == UNK:
            output.append(REPLACEMENT_CHARACTER)
            unknown_count += 1
        else:
            output.append(token)
    return "".join(output), unknown_count


def codepoint(value: str) -> str:
    return f"U+{ord(value):04X}" if value else ""


def format_differences(edits: list[tuple[str, str, str]]) -> str:
    descriptions = []
    for operation, reference, hypothesis in edits:
        if operation == "match":
            continue
        descriptions.append(
            f"{operation}: ref={reference!r} ({codepoint(reference) or '-'}) "
            f"pred={hypothesis!r} ({codepoint(hypothesis) or '-'})"
        )
    return "; ".join(descriptions)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[SAR, Tokenizer, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    tokenizer_path = checkpoint_path.parent / "vocabulary.json"
    tokenizer = Tokenizer.load(tokenizer_path)
    model_config = dict(checkpoint["config"]["model"])
    # The checkpoint contains the complete encoder state, so evaluation must not fetch
    # ImageNet weights again just to overwrite them immediately.
    model_config["pretrained"] = False
    model = SAR(len(tokenizer.tokens), **model_config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    state_dict_size_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in checkpoint["model"].values()
        if torch.is_tensor(tensor)
    )
    return model, tokenizer, {
        "checkpoint": str(checkpoint_path),
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "checkpoint_size_mib": checkpoint_path.stat().st_size / (1024**2),
        "state_dict_size_bytes": state_dict_size_bytes,
        "state_dict_size_mib": state_dict_size_bytes / (1024**2),
        "parameter_count": parameter_count,
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "best_validation_cer_at_save": float(checkpoint["best_cer"]),
        "model_config": checkpoint["config"]["model"],
        "vocabulary_size": len(tokenizer.tokens),
        "image_height": int(checkpoint["config"]["data"]["image_height"]),
        "max_width": int(checkpoint["config"]["data"]["max_width"]),
    }


def evaluate_manifest(
    model: SAR,
    tokenizer: Tokenizer,
    manifest_path: Path,
    image_height: int,
    max_width: int,
    device: torch.device,
    warmup: int = 3,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset = LineDataset(
        manifest_path,
        tokenizer,
        height=image_height,
        max_width=max_width,
        augment=False,
    )
    if not len(dataset):
        raise ValueError(f"Evaluation manifest is empty: {manifest_path}")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_lines)

    with torch.inference_mode():
        for index in range(min(warmup, len(dataset))):
            images, _, _, _ = collate_lines([dataset[index]])
            model.predict(images.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    with torch.inference_mode():
        for images, _, targets, metadata in loader:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            generated_ids, _ = model.predict(images.to(device))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            latencies.append(elapsed)

            row = metadata[0]
            reference = normalize_text(row["text"])
            generated_token_ids = generated_ids[0].tolist()
            prediction, predicted_unknown_count = decode_prediction(
                generated_token_ids, tokenizer
            )
            eos_id = tokenizer.stoi[EOS]
            eos_position = (
                generated_token_ids.index(eos_id)
                if eos_id in generated_token_ids
                else None
            )
            terminated_by_eos = eos_position is not None
            generated_token_count = (
                eos_position + 1 if eos_position is not None else len(generated_token_ids)
            )
            metrics = sequence_metrics(reference, prediction)
            records.append(
                {
                    "file_name": row.get("file_name", Path(row["image_path"]).name),
                    "image_path": str(row["image_path"]),
                    "ground_truth": reference,
                    "prediction": prediction,
                    "CER": metrics["cer"],
                    "WER": metrics["wer"],
                    "exact_match": metrics["exact"],
                    "character_errors": metrics["char_edits"],
                    "word_errors": metrics["word_edits"],
                    "reference_characters": metrics["reference_characters"],
                    "reference_words": metrics["reference_words"],
                    "aligned_character_matches": metrics["aligned_character_matches"],
                    "predicted_unknown_tokens": predicted_unknown_count,
                    "generated_token_count": generated_token_count,
                    "terminated_by_eos": terminated_by_eos,
                    "reached_max_decode_length": (
                        not terminated_by_eos
                        and generated_token_count >= model.max_decode_length
                    ),
                    "character_differences": format_differences(metrics["alignment"]),
                    "script": row.get("script", "unknown"),
                    "source": row.get("source", "unknown"),
                    "writer_id": row.get("writer_id", ""),
                    "page_id": row.get("page_id", ""),
                    "legibility": row.get("legibility", ""),
                    "inference_time_seconds": elapsed,
                    "_inference_time": elapsed,
                    "_alignment": metrics["alignment"],
                }
            )

    total_reference_chars = sum(row["reference_characters"] for row in records)
    total_reference_words = sum(row["reference_words"] for row in records)
    total_char_errors = sum(row["character_errors"] for row in records)
    total_word_errors = sum(row["word_errors"] for row in records)
    count = len(records)
    summary: dict[str, Any] = {
        "sample_count": count,
        "cer": total_char_errors / max(1, total_reference_chars),
        "wer": total_word_errors / max(1, total_reference_words),
        "character_accuracy": sum(row["aligned_character_matches"] for row in records)
        / max(1, total_reference_chars),
        "exact_sequence_accuracy": sum(row["exact_match"] for row in records) / count,
        "macro_cer": statistics.fmean(row["CER"] for row in records),
        "macro_wer": statistics.fmean(row["WER"] for row in records),
        "character_errors": total_char_errors,
        "reference_characters": total_reference_chars,
        "word_errors": total_word_errors,
        "reference_words": total_reference_words,
        "predicted_unknown_tokens": sum(row["predicted_unknown_tokens"] for row in records),
        "max_decode_length": model.max_decode_length,
        "eos_terminated_samples": sum(row["terminated_by_eos"] for row in records),
        "eos_termination_rate": sum(row["terminated_by_eos"] for row in records) / count,
        "max_decode_length_reached_samples": sum(
            row["reached_max_decode_length"] for row in records
        ),
        "max_decode_length_reached_rate": sum(
            row["reached_max_decode_length"] for row in records
        )
        / count,
        "average_inference_time_seconds": statistics.fmean(latencies),
        "median_inference_time_seconds": statistics.median(latencies),
        "p95_inference_time_seconds": float(np.percentile(latencies, 95)),
        "throughput_images_per_second": count / sum(latencies),
        "peak_gpu_memory_mib": (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.type == "cuda"
            else None
        ),
        "_latencies": latencies,
    }
    return summary, records


def evaluate_manifest_metrics(
    model: SAR,
    tokenizer: Tokenizer,
    manifest_path: Path,
    image_height: int,
    max_width: int,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    dataset = LineDataset(
        manifest_path,
        tokenizer,
        height=image_height,
        max_width=max_width,
        augment=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_lines,
    )
    char_errors = word_errors = reference_characters = reference_words = exact = count = 0
    aligned_matches = 0
    with torch.inference_mode():
        for images, _, _, metadata in loader:
            generated_ids, _ = model.predict(images.to(device))
            for ids, row in zip(generated_ids, metadata):
                reference = normalize_text(row["text"])
                prediction, _ = decode_prediction(ids.tolist(), tokenizer)
                metrics = sequence_metrics(reference, prediction)
                char_errors += metrics["char_edits"]
                word_errors += metrics["word_edits"]
                reference_characters += metrics["reference_characters"]
                reference_words += metrics["reference_words"]
                aligned_matches += metrics["aligned_character_matches"]
                exact += int(metrics["exact"])
                count += 1
    return {
        "batch_size": batch_size,
        "sample_count": count,
        "cer": char_errors / max(1, reference_characters),
        "wer": word_errors / max(1, reference_words),
        "character_accuracy": aligned_matches / max(1, reference_characters),
        "exact_sequence_accuracy": exact / max(1, count),
    }


def check_split_integrity(manifest_dir: Path) -> dict[str, Any]:
    dataframes = {
        split: pd.read_csv(manifest_dir / f"cadt_{split}.csv", keep_default_na=False)
        for split in ("train", "val", "test")
    }
    overlaps: dict[str, dict[str, list[str]]] = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlaps[f"{left}_vs_{right}"] = {}
        for column in ("writer_id", "page_id", "file_name"):
            if column in dataframes[left] and column in dataframes[right]:
                values = sorted(
                    set(dataframes[left][column]) & set(dataframes[right][column])
                )
                overlaps[f"{left}_vs_{right}"][column] = values
    return {
        "split_counts": {split: len(frame) for split, frame in dataframes.items()},
        "overlaps": overlaps,
        "leakage_free_by_writer_page_and_file": not any(
            values
            for comparisons in overlaps.values()
            for values in comparisons.values()
        ),
    }


def vocabulary_coverage(manifest_path: Path, tokenizer: Tokenizer) -> dict[str, Any]:
    frame = pd.read_csv(manifest_path, keep_default_na=False)
    units = [
        unit
        for text in frame["text"].map(normalize_text)
        for unit in tokenize(text)
    ]
    unknown = sum(unit not in tokenizer.stoi for unit in units)
    return {
        "samples": len(frame),
        "token_units": len(units),
        "unknown_units": unknown,
        "unknown_rate": unknown / max(1, len(units)),
        "vocabulary_size": len(tokenizer.tokens),
    }


def find_khmer_font() -> str | None:
    required = {0x1780, 0x17B6, 0x17D2}
    try:
        from fontTools.ttLib import TTFont, TTLibError
    except ImportError:
        return None
    font_paths = font_manager.findSystemFonts()
    preferred = {
        "khmer os system.ttf",
        "khmer sbbic system.ttf",
        "noto sans khmer.ttf",
        "notosanskhmerui-regular.ttf",
    }
    font_paths.sort(
        key=lambda path: (
            0 if Path(path).name.lower() in preferred else 1,
            Path(path).name.lower(),
        )
    )
    for font_path in font_paths:
        try:
            font = TTFont(font_path, lazy=True)
            supported = set()
            for table in font["cmap"].tables:
                supported.update(table.cmap)
            if required.issubset(supported):
                return font_path
        except (OSError, KeyError, ValueError, TTLibError):
            continue
    return None


def configure_plot_font(font_path: str | None) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )
    plt.rcParams["font.family"] = "DejaVu Sans"


def save_line_plot(history: list[dict[str, Any]], output_dir: Path, fields: list[tuple[str, str]], title: str, filename: str) -> None:
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for field, label in fields:
        usable = [(row.get("epoch"), row.get(field)) for row in history if row.get(field) is not None]
        if usable:
            axis.plot(
                [item[0] for item in usable],
                [item[1] for item in usable],
                marker="o",
                linewidth=2,
                markersize=4,
                label=label,
            )
    axis.set(title=title, xlabel="Epoch", ylabel="Loss")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / filename, bbox_inches="tight")
    plt.close(fig)


def save_history_plots(history_path: Path, output_dir: Path) -> list[str]:
    if not history_path.exists():
        return []
    history = json.loads(history_path.read_text(encoding="utf-8"))
    figures = [
        ("train_loss", "Training loss by epoch", "training_loss_by_epoch.png"),
        ("val_loss", "Validation loss by epoch", "validation_loss_by_epoch.png"),
        ("val_cer", "Validation CER by epoch", "validation_cer_by_epoch.png"),
        ("val_wer", "Validation WER by epoch", "validation_wer_by_epoch.png"),
    ]
    outputs = []
    for field, title, filename in figures:
        if any(row.get(field) is not None for row in history):
            fig, axis = plt.subplots(figsize=(8, 4.5))
            values = [(row["epoch"], row[field]) for row in history if row.get(field) is not None]
            axis.plot(
                [x for x, _ in values],
                [y for _, y in values],
                color="#2563eb",
                marker="o",
                linewidth=2,
                markersize=4,
            )
            axis.set(title=title, xlabel="Epoch", ylabel=field.replace("_", " ").title())
            fig.tight_layout()
            fig.savefig(output_dir / filename, bbox_inches="tight")
            plt.close(fig)
            outputs.append(filename)
    if any(row.get("train_loss") is not None and row.get("val_loss") is not None for row in history):
        save_line_plot(
            history,
            output_dir,
            [("train_loss", "Train"), ("val_loss", "Validation")],
            "Training and validation loss",
            "training_vs_validation_loss.png",
        )
        outputs.append("training_vs_validation_loss.png")
    return outputs


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(value).stem)[:80] or "sample"


def select_examples(records: list[dict[str, Any]], count: int = 5) -> list[dict[str, Any]]:
    ordered = sorted(records, key=lambda row: (row["CER"], row["file_name"]))
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record, reason in [
        *((row, "highest_cer") for row in reversed(ordered[-count:])),
        *((row, "lowest_cer") for row in ordered[:count]),
    ]:
        if record["file_name"] not in seen:
            clone = dict(record)
            clone["selection_reason"] = reason
            chosen.append(clone)
            seen.add(record["file_name"])
    remaining = [row for row in records if row["file_name"] not in seen]
    random.Random(SEED).shuffle(remaining)
    for row in remaining[:10]:
        clone = dict(row)
        clone["selection_reason"] = "fixed_seed_random"
        chosen.append(clone)
    return chosen


def save_examples(records: list[dict[str, Any]], output_dir: Path) -> list[dict[str, Any]]:
    examples_dir = output_dir / "examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    selected = select_examples(records)
    highest = sorted(records, key=lambda row: row["CER"], reverse=True)[:5]
    lowest = sorted(records, key=lambda row: row["CER"])[:5]
    image_rows = {row["file_name"]: ("worst", index + 1) for index, row in enumerate(highest)}
    for index, row in enumerate(lowest):
        image_rows.setdefault(row["file_name"], ("best", index + 1))

    copied: dict[str, str] = {}
    for row in selected:
        metadata = image_rows.get(row["file_name"])
        if metadata:
            prefix, index = metadata
            filename = f"{prefix}_{index:02d}_{safe_filename(row['file_name'])}.png"
            source = Path(row["image_path"])
            image = ImageOps.grayscale(Image.open(source))
            image.thumbnail((1800, 320), Image.Resampling.LANCZOS)
            image.save(examples_dir / filename)
            copied[row["file_name"]] = f"examples/{filename}"
        row["image_preview"] = copied.get(row["file_name"], "")
    return selected


def save_test_plots(
    records: list[dict[str, Any]],
    summaries: dict[str, dict[str, Any]],
    model_details: dict[str, dict[str, Any]],
    output_dir: Path,
    font_path: str | None,
) -> list[str]:
    configure_plot_font(font_path)
    files: list[str] = []

    for metric, label in (("CER", "Character Error Rate"), ("WER", "Word Error Rate")):
        values = [row[metric] for row in records]
        fig, axis = plt.subplots(figsize=(7.5, 4.5))
        axis.hist(values, bins=min(30, max(8, int(math.sqrt(len(values))))), color="#2563eb", alpha=0.82)
        axis.axvline(statistics.fmean(values), color="#dc2626", linestyle="--", label=f"Macro mean = {statistics.fmean(values):.3f}")
        axis.set(title=f"Test {label} distribution", xlabel=f"Per-sample {metric}", ylabel="Number of samples")
        axis.legend(frameon=False)
        fig.tight_layout()
        filename = f"test_{metric.lower()}_distribution.png"
        fig.savefig(output_dir / filename, bbox_inches="tight")
        plt.close(fig)
        files.append(filename)

    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    labels = list(summaries)
    exact_values = [summaries[name]["exact_sequence_accuracy"] for name in labels]
    axis.bar(labels, exact_values, color=["#2563eb", "#64748b"][: len(labels)])
    axis.set_ylim(0, 1)
    axis.set(title="Exact sequence accuracy on test set", ylabel="Exact sequences / samples")
    for index, value in enumerate(exact_values):
        axis.text(index, value + 0.015, f"{value:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(output_dir / "exact_sequence_accuracy.png", bbox_inches="tight")
    plt.close(fig)
    files.append("exact_sequence_accuracy.png")

    ordered = sorted(records, key=lambda row: row["CER"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis, subset, title, color in (
        (axes[0], ordered[-10:][::-1], "Highest sample CER", "#dc2626"),
        (axes[1], ordered[:10], "Lowest sample CER", "#059669"),
    ):
        axis.barh([row["file_name"] for row in subset], [row["CER"] for row in subset], color=color, alpha=0.85)
        axis.invert_yaxis()
        axis.set(title=title, xlabel="Per-sample CER")
    fig.tight_layout()
    fig.savefig(output_dir / "highest_and_lowest_cer_samples.png", bbox_inches="tight")
    plt.close(fig)
    files.append("highest_and_lowest_cer_samples.png")

    hardest = sorted(records, key=lambda row: row["CER"], reverse=True)[:8]
    fig, axis = plt.subplots(figsize=(13, max(4.5, 1.0 * len(hardest))))
    axis.axis("off")
    khmer_font = font_manager.FontProperties(fname=font_path) if font_path else None
    y = 0.98
    for row in hardest:
        axis.text(
            0.01,
            y,
            f"{row['file_name']}  |  CER {row['CER']:.3f}",
            va="top",
            fontsize=9,
            fontfamily="DejaVu Sans",
        )
        axis.text(0.01, y - 0.025, "GT:", va="top", fontsize=9)
        axis.text(
            0.06,
            y - 0.025,
            row["ground_truth"][:90],
            va="top",
            fontsize=9,
            fontproperties=khmer_font,
        )
        axis.text(0.01, y - 0.05, "Pred:", va="top", fontsize=9)
        axis.text(
            0.06,
            y - 0.05,
            row["prediction"][:90],
            va="top",
            fontsize=9,
            fontproperties=khmer_font,
        )
        y -= 0.98 / max(1, len(hardest))
    axis.set_title("Ground-truth and autoregressive predictions (hardest test samples)", pad=14)
    fig.tight_layout()
    fig.savefig(output_dir / "ground_truth_vs_prediction.png", bbox_inches="tight")
    plt.close(fig)
    files.append("ground_truth_vs_prediction.png")

    error_counts: Counter[tuple[str, str]] = Counter()
    for row in records:
        for operation, reference, hypothesis in row["_alignment"]:
            if operation == "match":
                continue
            char = reference if operation in {"substitution", "deletion"} else hypothesis
            error_counts[(operation, char)] += 1
    common = error_counts.most_common(18)
    fig, axis = plt.subplots(figsize=(10, 6))
    labels = [f"{operation[:3].upper()} {codepoint(char)}" for (operation, char), _ in common]
    counts = [count for _, count in common]
    axis.barh(labels[::-1], counts[::-1], color="#7c3aed")
    axis.set(title="Most frequent character-level error symbols", xlabel="Aligned edit count", ylabel="Operation and Unicode code point")
    fig.tight_layout()
    fig.savefig(output_dir / "character_error_distribution.png", bbox_inches="tight")
    plt.close(fig)
    files.append("character_error_distribution.png")

    length_groups = [
        ("1-20", lambda length: 1 <= length <= 20),
        ("21-40", lambda length: 21 <= length <= 40),
        ("41-60", lambda length: 41 <= length <= 60),
        ("61+", lambda length: length >= 61),
    ]
    group_values = []
    for label, predicate in length_groups:
        samples = [row for row in records if predicate(row["reference_characters"])]
        if samples:
            reference_length = sum(row["reference_characters"] for row in samples)
            group_values.append(
                (label, len(samples), sum(row["character_errors"] for row in samples) / max(1, reference_length))
            )
    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.bar([value[0] for value in group_values], [value[2] for value in group_values], color="#0891b2")
    axis.set(title="Corpus CER by ground-truth text length", xlabel="Reference length (Unicode code points)", ylabel="Corpus CER")
    for index, (_, number, value) in enumerate(group_values):
        axis.text(index, value + 0.01, f"n={number}", ha="center")
    fig.tight_layout()
    fig.savefig(output_dir / "recognition_by_text_length.png", bbox_inches="tight")
    plt.close(fig)
    files.append("recognition_by_text_length.png")

    test_latencies = summaries["ResNet-18 + SAR"]["_latencies"]
    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.hist(test_latencies, bins=min(30, max(8, int(math.sqrt(len(test_latencies))))), color="#0f766e", alpha=0.85)
    axis.set(title="Inference time distribution (test, batch size 1)", xlabel="Seconds per image", ylabel="Number of samples")
    fig.tight_layout()
    fig.savefig(output_dir / "inference_time_distribution.png", bbox_inches="tight")
    plt.close(fig)
    files.append("inference_time_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    model_names = list(model_details)
    colors = ["#2563eb", "#64748b"][: len(model_names)]
    axes[0].bar(model_names, [model_details[name]["parameter_count"] / 1e6 for name in model_names], color=colors)
    axes[0].set(title="Trainable parameters", ylabel="Millions")
    axes[1].bar(model_names, [model_details[name]["checkpoint_size_mib"] for name in model_names], color=colors)
    axes[1].set(title="Checkpoint file size", ylabel="MiB")
    for axis in axes:
        axis.tick_params(axis="x", rotation=10)
    fig.tight_layout()
    fig.savefig(output_dir / "model_parameters_and_size.png", bbox_inches="tight")
    plt.close(fig)
    files.append("model_parameters_and_size.png")

    compared_names = [name for name in model_names if name in summaries]
    if len(compared_names) > 1:
        fig, axis = plt.subplots(figsize=(8, 4.5))
        throughput = [summaries[name]["throughput_images_per_second"] for name in compared_names]
        axis.bar(compared_names, throughput, color=colors[: len(compared_names)])
        axis.set(title="Throughput comparison on the same test images", ylabel="Images / second")
        for index, value in enumerate(throughput):
            axis.text(index, value, f"{value:.2f}", ha="center", va="bottom")
        fig.tight_layout()
        fig.savefig(output_dir / "throughput_comparison.png", bbox_inches="tight")
        plt.close(fig)
        files.append("throughput_comparison.png")

    return files


def write_error_csv(records: list[dict[str, Any]], destination: Path) -> None:
    rows = []
    for sample in records:
        for operation, reference, hypothesis in sample["_alignment"]:
            if operation != "match":
                rows.append(
                    {
                        "operation": operation,
                        "file_name": sample["file_name"],
                        "reference_character": reference,
                        "predicted_character": hypothesis,
                        "reference_codepoint": codepoint(reference),
                        "predicted_codepoint": codepoint(hypothesis),
                    }
                )
    pd.DataFrame(
        rows,
        columns=[
            "operation",
            "file_name",
            "reference_character",
            "predicted_character",
            "reference_codepoint",
            "predicted_codepoint",
        ],
    ).to_csv(destination, index=False, encoding="utf-8-sig")


def public_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if not key.startswith("_")}


def write_report(
    destination: Path,
    results: dict[str, Any],
    integrity: dict[str, Any],
    coverages: dict[str, Any],
    examples: list[dict[str, Any]],
    history_path: Path,
    font_path: str | None,
    error_counts: Counter[tuple[str, str]],
) -> None:
    resnet_summary = results["test"]["ResNet-18 + SAR"]
    original_summary = results["test"].get("Original SAR")
    original_detail = results["models"].get("Original SAR", {})
    model_config = results["models"]["ResNet-18 + SAR"]["model_config"]
    encoder_label = (
        "ImageNet-pretrained ResNet-18"
        if model_config.get("pretrained")
        else "ResNet-18"
    )
    architecture_description = (
        f"{encoder_label} spatial encoder with {model_config['encoder_channels']}-channel "
        f"projection; SAR 2D additive attention and LSTM decoder "
        f"(embedding={model_config['embedding_dim']}, hidden={model_config['hidden_dim']}, "
        f"vocabulary={results['models']['ResNet-18 + SAR']['vocabulary_size']}, "
        f"max decode length={model_config['max_decode_length']})."
    )

    def metric_value(key: str, formatter: Any) -> str:
        return formatter(original_summary[key]) if original_summary else "Not evaluated"

    original_rows = [
        metric_value("cer", lambda value: f"{value:.4f}"),
        metric_value("wer", lambda value: f"{value:.4f}"),
        metric_value("exact_sequence_accuracy", lambda value: f"{value:.4f}"),
        metric_value("average_inference_time_seconds", lambda value: f"{value * 1000:.2f} ms"),
        f"{original_detail['state_dict_size_mib']:.2f} MiB" if original_detail else "Unavailable",
        f"{original_detail['parameter_count']:,}" if original_detail else "Unavailable",
    ]
    original_checkpoint_size = (
        f"{original_detail['checkpoint_size_mib']:.2f} MiB"
        if original_detail
        else "unavailable"
    )
    resnet_rows = [
        f"{resnet_summary['cer']:.4f}",
        f"{resnet_summary['wer']:.4f}",
        f"{resnet_summary['exact_sequence_accuracy']:.4f}",
        f"{resnet_summary['average_inference_time_seconds'] * 1000:.2f} ms",
        f"{results['models']['ResNet-18 + SAR']['state_dict_size_mib']:.2f} MiB",
        f"{results['models']['ResNet-18 + SAR']['parameter_count']:,}",
    ]
    val_summary = results["validation"]
    train_summary = results.get("train")
    train_note = (
        f"- Train evaluation: {train_summary['sample_count']:,} examples, "
        f"CER {train_summary['cer']:.4f}, WER {train_summary['wer']:.4f}, "
        f"exact accuracy {train_summary['exact_sequence_accuracy']:.4f}.\n"
        if train_summary
        else "- Training-set inference was skipped.\n"
    )
    error_summary = ", ".join(
        f"{operation} {codepoint(char)} ({count})"
        for (operation, char), count in error_counts.most_common(8)
    ) or "No character errors were observed."
    example_lines = []
    for row in examples:
        image_line = f"![{row['file_name']}]({row['image_preview']})  \n" if row.get("image_preview") else ""
        differences = row["character_differences"].split("; ") if row["character_differences"] else []
        difference_text = "; ".join(differences[:8]) or "None"
        if len(differences) > 8:
            difference_text += f"; ... ({len(differences) - 8} more edits; full alignment in CSV)"
        prediction_preview = row["prediction"][:100]
        if len(row["prediction"]) > 100:
            prediction_preview += "..."
        example_lines.append(
            f"#### {row['file_name']} — {row['selection_reason']}\n\n"
            f"{image_line}- Ground truth: `{row['ground_truth']}`\n"
            f"- Prediction: `{prediction_preview}`\n"
            f"- CER: {row['CER']:.4f}; WER: {row['WER']:.4f}\n"
            f"- Differences: {difference_text}\n"
        )
    dataset_table = "\n".join(
        f"| {split} | {integrity['split_counts'][split]} |"
        for split in ("train", "val", "test")
    )
    history_text = (
        f"- Training history: `{history_path}` ({'available' if history_path.exists() else 'not found'}).\n"
    )
    report = f"""# Khmer SAR Evaluation Report

## Summary

This report evaluates the saved checkpoints using greedy autoregressive decoding, the project’s grayscale/aspect-preserving preprocessing, and NFC-normalized text. Test metrics use the independent test manifest and are not substituted with validation metrics.

**Assessment:** {'The model is not yet reliable for Khmer handwriting recognition.' if resnet_summary['cer'] >= 0.20 or resnet_summary['exact_sequence_accuracy'] < 0.50 else 'The model shows promising recognition results on this test set; external validation is still required.'} Test corpus CER is {resnet_summary['cer']:.4f}, WER is {resnet_summary['wer']:.4f}, and exact sequence accuracy is {resnet_summary['exact_sequence_accuracy']:.4f}.

## Model and dataset

- Architecture: {architecture_description}
- ResNet checkpoint: `{results['models']['ResNet-18 + SAR']['checkpoint']}`, saved at epoch {results['models']['ResNet-18 + SAR']['checkpoint_epoch']}; its recorded best validation CER is {results['models']['ResNet-18 + SAR']['best_validation_cer_at_save']:.4f}.
- Test manifest: `{results['manifests']['test']}`; {resnet_summary['sample_count']} labeled line images.
- Original SAR comparison: {results.get('comparison_status', {}).get('message', 'not requested')}
- Manifest counts:

| Split | Samples |
|---|---:|
{dataset_table}

- Split integrity: writer/page/file overlap is {'none' if integrity['leakage_free_by_writer_page_and_file'] else 'present; inspect the overlap details in evaluation_results.json'}.
- Vocabulary coverage (unknown grapheme units): validation {coverages['val']['unknown_units']}/{coverages['val']['token_units']} ({coverages['val']['unknown_rate']:.2%}); test {coverages['test']['unknown_units']}/{coverages['test']['token_units']} ({coverages['test']['unknown_rate']:.2%}).

## Methodology and metric definitions

- Predictions come from `model.predict()` (greedy autoregressive inference), not teacher forcing. Batch size is 1, augmentation is disabled, and input height/max width match the checkpoint config. Inference timing includes host-to-device transfer and model prediction, excludes image file loading, and excludes warm-up iterations.
- Ground truth comes directly from manifest text and is normalized with the same NFC, zero-width-space removal, and whitespace normalization used during training. It is not reconstructed from encoded token IDs. Generated EOS terminates the prediction; PAD/SOS are omitted; generated UNK is represented by one U+FFFD replacement character.
- CER = total Levenshtein edits over Unicode code points / total reference code points. WER = total Levenshtein edits over whitespace-delimited words / total reference words. These are corpus-level micro averages. Per-sample distributions and macro averages are reported separately. Both error rates can exceed 1 when insertions exceed reference length.
- Character accuracy = exact code-point matches in a deterministic minimum-edit alignment / total reference code points. It is not `1 - CER` because insertions can make CER exceed 1.
- Exact sequence accuracy = exactly normalized prediction/ground-truth matches / number of samples.

## Quantitative test results

| Metric | Original SAR | ResNet-18 + SAR |
|---|---:|---:|
| CER | {original_rows[0]} | {resnet_rows[0]} |
| WER | {original_rows[1]} | {resnet_rows[1]} |
| Exact Accuracy | {original_rows[2]} | {resnet_rows[2]} |
| Inference Time / image | {original_rows[3]} | {resnet_rows[3]} |
| Model Size | {original_rows[4]} | {resnet_rows[4]} |
| Parameters | {original_rows[5]} | {resnet_rows[5]} |

Model Size is the serialized state-dict tensor bytes (parameters and buffers). Full checkpoint files, which also contain optimizer state, are {original_checkpoint_size} for Original SAR and {results['models']['ResNet-18 + SAR']['checkpoint_size_mib']:.2f} MiB for ResNet-18 + SAR.

Test throughput for ResNet-18 + SAR: {resnet_summary['throughput_images_per_second']:.3f} images/s. Peak allocated GPU memory: {resnet_summary['peak_gpu_memory_mib'] if resnet_summary['peak_gpu_memory_mib'] is not None else 'unavailable'} MiB.
Autoregressive stopping on test: EOS terminated {resnet_summary.get('eos_terminated_samples', 'not recorded')}/{resnet_summary['sample_count']} samples; {resnet_summary.get('max_decode_length_reached_samples', 'not recorded')} reached the configured maximum of {resnet_summary.get('max_decode_length', 'unknown')} tokens without EOS.

Validation results (not test): {val_summary['sample_count']} samples, CER {val_summary['cer']:.4f}, WER {val_summary['wer']:.4f}, exact accuracy {val_summary['exact_sequence_accuracy']:.4f}.
{train_note}{history_text}

## Recognition examples

{''.join(example_lines)}

## Error analysis

- Most frequent aligned character errors: {error_summary}.
- Per-sample CER/WER, edit operations, scripts, writer/page IDs, and predicted-UNK counts are in `test_predictions.csv`.
- Full character-level edit events are in `character_errors.csv`.
- Current validation-history metrics had been computed by decoding encoded targets; labels containing unseen grapheme units therefore appear as `<UNK>` in that earlier metric path. This evaluator uses the original manifest labels and reports the measured OOV counts above.
- Padding sensitivity was measured directly on validation: batch size 1 gives CER {results['validation']['cer']:.4f}/WER {results['validation']['wer']:.4f}; batch size 8 gives CER {results['validation_batch_size_8_diagnostic']['cer']:.4f}/WER {results['validation_batch_size_8_diagnostic']['wer']:.4f}. The batch-8 CER reproduces the saved epoch-2 validation CER ({results['models']['ResNet-18 + SAR']['best_validation_cer_at_save']:.4f}) closely. The encoder-attention path has no width mask for right-padded feature maps, so outputs depend strongly on which widths share a batch; use batch-independent evaluation or fix the mask before interpreting validation trends.
- The existing training optimizer is constructed with one global learning rate from `learning_rate`; the saved ResNet config also lists `encoder_learning_rate`, but the current training loop does not apply it as a separate parameter group. Thus the encoder is optimized at the global rate, not the configured encoder rate.
- The 2D attention softmax normalizes over the entire feature map and does not receive image-width masks. Training and validation batch collation right-pads variable-width samples, so attention can include padded spatial regions. This can make batched validation differ from the batch-size-1 inference used here.
- The ResNet checkpoint records `pretrained: true`; inference loads its complete state dict directly and does not fetch external weights. The project input uses grayscale values in [-1, 1], which differs from the original ImageNet RGB normalization and should be considered when fine-tuning.
- The source metadata marks some lines as partly unclear. This may impose a label-noise ceiling; inspect the example images and `legibility` column before treating every discrepancy as a model-only error.

## Visualization and text-rendering note

Plots: {', '.join(f'`{name}`' for name in results['plots'])}.
{'A local Khmer-capable font was found and used for plotted Khmer examples.' if font_path else 'No local font covering Khmer code points was found; charts use Unicode code-point labels where needed. Khmer text remains available in the UTF-8 CSV files and this report.'}

## Recommendations

1. Use the measured test CER/WER and sample images as the baseline; do not select checkpoints from test performance. Continue selecting on validation only.
2. Verify unseen grapheme clusters against training vocabulary. Consider compositional character/code-point tokenization or a documented UNK strategy if the OOV labels are legitimate.
3. Add width-aware masking to the attention over right-padded feature maps and compare batch-size-1 versus batched inference.
4. Apply the configured separate encoder/decoder learning rates with optimizer parameter groups; validate this change on validation before another independent test.
5. Audit partly unclear labels and confirm line-image/label alignment. Keep writer-disjoint splits.
6. Consider preserving aspect ratio (already done), increasing height/line resolution if small marks are illegible, and comparing ImageNet-compatible input normalization with the current grayscale scaling.
7. Train beyond the early best checkpoint with stronger validation-driven monitoring; compare CER/WER trends and exact sequence accuracy, not loss alone.
"""
    destination.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/sar_resnet18/best.pt")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--output-dir", default="outputs/sar_resnet18/evaluation")
    parser.add_argument("--comparison-checkpoint", default="outputs/sar/best.pt")
    parser.add_argument("--skip-train", action="store_true", help="Skip full training-set inference.")
    args = parser.parse_args()

    seed_everything(SEED)
    checkpoint_path = Path(args.checkpoint)
    manifest_dir = Path(args.manifest_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    integrity = check_split_integrity(manifest_dir)
    if not integrity["leakage_free_by_writer_page_and_file"]:
        raise ValueError(f"Manifest split overlap detected: {integrity['overlaps']}")

    model, tokenizer, model_detail = load_model(checkpoint_path, device)
    model_details = {"ResNet-18 + SAR": model_detail}
    summaries: dict[str, dict[str, Any]] = {}
    records_by_split: dict[str, list[dict[str, Any]]] = {}
    split_names = ["val", "test"] if args.skip_train else ["train", "val", "test"]
    for split in split_names:
        manifest = manifest_dir / f"cadt_{split}.csv"
        summary, records = evaluate_manifest(
            model,
            tokenizer,
            manifest,
            model_detail["image_height"],
            model_detail["max_width"],
            device,
        )
        summaries[split] = summary
        records_by_split[split] = records
    validation_batch_diagnostic = evaluate_manifest_metrics(
        model,
        tokenizer,
        manifest_dir / "cadt_val.csv",
        model_detail["image_height"],
        model_detail["max_width"],
        device,
        batch_size=8,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    test_manifest = manifest_dir / "cadt_test.csv"
    comparison_path = Path(args.comparison_checkpoint)
    comparison_status: dict[str, Any] = {
        "evaluated": False,
        "message": "No comparison checkpoint was supplied or found.",
    }
    if comparison_path.exists() and comparison_path.resolve() != checkpoint_path.resolve():
        original_checkpoint = torch.load(
            comparison_path, map_location="cpu", weights_only=True
        )
        original_state = original_checkpoint["model"]
        if any(key.startswith("encoder.features.") for key in original_state):
            original_model, original_tokenizer, original_detail = load_model(
                comparison_path, device
            )
            original_summary, original_records = evaluate_manifest(
                original_model,
                original_tokenizer,
                test_manifest,
                original_detail["image_height"],
                original_detail["max_width"],
                device,
            )
            model_details["Original SAR"] = original_detail
            summaries["Original SAR"] = original_summary
            comparison_status = {
                "evaluated": True,
                "message": "Evaluated on the same test manifest and inference methodology.",
            }
            del original_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            original_parameters = sum(
                tensor.numel()
                for key, tensor in original_state.items()
                if torch.is_tensor(tensor)
                and not key.endswith(
                    ("running_mean", "running_var", "num_batches_tracked")
                )
            )
            model_details["Original SAR"] = {
                "checkpoint": str(comparison_path),
                "checkpoint_size_bytes": comparison_path.stat().st_size,
                "checkpoint_size_mib": comparison_path.stat().st_size / (1024**2),
                "state_dict_size_bytes": sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in original_state.values()
                    if torch.is_tensor(tensor)
                ),
                "state_dict_size_mib": sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in original_state.values()
                    if torch.is_tensor(tensor)
                )
                / (1024**2),
                "parameter_count": original_parameters,
                "checkpoint_epoch": int(original_checkpoint["epoch"]) + 1,
                "best_validation_cer_at_save": float(
                    original_checkpoint["best_cer"]
                ),
                "model_config": original_checkpoint["config"]["model"],
                "architecture_status": "legacy encoder implementation unavailable",
            }
            comparison_status = {
                "evaluated": False,
                "message": (
                    "Checkpoint exists, but its encoder keys are encoder.net.* while "
                    "the available implementation defines encoder.features.*. The "
                    "legacy encoder module types are absent, so a faithful comparison "
                    "cannot be reconstructed from the state dict alone."
                ),
            }

    test_records = records_by_split["test"]

    coverages = {
        split: vocabulary_coverage(manifest_dir / f"cadt_{split}.csv", tokenizer)
        for split in ("train", "val", "test")
    }
    font_path = find_khmer_font()
    history_dir = checkpoint_path.parent
    plot_files = save_history_plots(history_dir / "history.json", output_dir)
    comparison_summaries = {
        "ResNet-18 + SAR": summaries["test"],
        **({"Original SAR": summaries["Original SAR"]} if "Original SAR" in summaries else {}),
    }
    plot_files += save_test_plots(
        test_records,
        comparison_summaries,
        model_details,
        output_dir,
        font_path,
    )
    selected_examples = save_examples(test_records, output_dir)

    test_csv_rows = [public_record(row) for row in test_records]
    pd.DataFrame(test_csv_rows).to_csv(
        output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([public_record(row) for row in selected_examples]).to_csv(
        output_dir / "sample_predictions.csv", index=False, encoding="utf-8-sig"
    )
    write_error_csv(test_records, output_dir / "character_errors.csv")

    error_counts: Counter[tuple[str, str]] = Counter()
    for row in test_records:
        for operation, reference, hypothesis in row["_alignment"]:
            if operation == "match":
                continue
            char = reference if operation in {"substitution", "deletion"} else hypothesis
            error_counts[(operation, char)] += 1

    output_summaries = {
        "train": summaries.get("train"),
        "validation": summaries["val"],
        "test": comparison_summaries,
    }
    results = {
        "seed": SEED,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "software": {"pytorch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "methodology": {
            "decoding": "greedy autoregressive model.predict; no teacher forcing",
            "batch_size": 1,
            "normalization": "NFC; remove U+200B; collapse whitespace",
            "cer": "corpus edit distance over Unicode code points divided by reference code points",
            "wer": "corpus edit distance over whitespace-delimited words divided by reference words",
            "character_accuracy": "aligned exact codepoint matches divided by reference codepoints",
            "inference_time": "per-image prediction plus host-to-device transfer; file loading excluded; warm-up excluded",
            "augmentation": False,
            "train_evaluation": "full dataset" if not args.skip_train else "skipped by --skip-train",
        },
        "manifests": {
            "train": str(manifest_dir / "cadt_train.csv"),
            "validation": str(manifest_dir / "cadt_val.csv"),
            "test": str(test_manifest),
        },
        "split_integrity": integrity,
        "vocabulary_coverage": coverages,
        "models": model_details,
        "comparison_status": comparison_status,
        "validation_batch_size_8_diagnostic": validation_batch_diagnostic,
        "train": output_summaries["train"],
        "validation": output_summaries["validation"],
        "test": output_summaries["test"],
        "khmer_font": {"available": bool(font_path), "path": font_path},
        "plots": plot_files,
    }
    # Latencies are already summarized; per-sample timings are not needed in JSON.
    for split_summary in (results["train"], results["validation"]):
        if isinstance(split_summary, dict):
            split_summary.pop("_latencies", None)
    for model_summary in results["test"].values():
        model_summary.pop("_latencies", None)
    (output_dir / "evaluation_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(
        output_dir / "evaluation_report.md",
        {
            "train": results["train"],
            "validation": results["validation"],
            "test": results["test"],
            "models": model_details,
            "manifests": results["manifests"],
            "comparison_status": comparison_status,
            "validation_batch_size_8_diagnostic": validation_batch_diagnostic,
            "plots": plot_files,
        },
        integrity,
        coverages,
        selected_examples,
        history_dir / "history.json",
        font_path,
        error_counts,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
