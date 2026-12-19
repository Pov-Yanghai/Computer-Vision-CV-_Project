from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from netra_ocr_baseline.config import (
    EXPECTED_TEST_LINES,
    OUTPUT_DIR,
    TEST_MANIFEST,
)
from netra_ocr_baseline.evaluation.compare import generate_comparison
from netra_ocr_baseline.evaluation.metrics import (
    corpus_metrics,
    normalize_text,
    script_category,
    script_cer,
    sequence_metrics,
)
from netra_ocr_baseline.inference.netra_model import load_netra_model


def _read_test_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Official CADT test manifest not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EXPECTED_TEST_LINES:
        raise ValueError(
            f"Expected {EXPECTED_TEST_LINES} official CADT test rows, got {len(rows)}."
        )
    if len({row.get("file_name") for row in rows}) != EXPECTED_TEST_LINES:
        raise ValueError("The test manifest contains missing or duplicate image IDs.")
    for row in rows:
        if row.get("original_split") != "test":
            raise ValueError(
                f"Refusing non-test data for {row.get('file_name')}: "
                f"original_split={row.get('original_split')!r}."
            )
        image_path = Path(row["image_path"])
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Test image for {row['file_name']} does not exist: {image_path}"
            )
        row["text"] = normalize_text(row["text"])
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    test_rows = _read_test_manifest(manifest_path)
    model, model_info = load_netra_model()

    warmup_count = min(3, len(test_rows))
    for row in test_rows[:warmup_count]:
        model(row["image_path"])

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    for row in test_rows:
        started = time.perf_counter()
        result = model(row["image_path"])
        elapsed = time.perf_counter() - started
        prediction = normalize_text(result.text)
        metrics = sequence_metrics(row["text"], prediction)
        script = script_category(row["text"])
        records.append(
            {
                "file_name": row["file_name"],
                "image_path": row["image_path"],
                "ground_truth": row["text"],
                "prediction": prediction,
                "script": row.get("script", ""),
                "script_category": script or "other",
                "source": row.get("source", ""),
                "original_split": row["original_split"],
                "writer_id": row.get("writer_id", ""),
                "page_id": row.get("page_id", ""),
                "CER": metrics["char_errors"] / max(1, metrics["reference_characters"]),
                "WER": metrics["word_errors"] / max(1, metrics["reference_words"]),
                "exact_match": metrics["exact"],
                "character_errors": metrics["char_errors"],
                "word_errors": metrics["word_errors"],
                "reference_characters": metrics["reference_characters"],
                "reference_words": metrics["reference_words"],
                "inference_time_seconds": elapsed,
                **metrics,
            }
        )
        latencies.append(elapsed)

    if {row["file_name"] for row in records} != {
        row["file_name"] for row in test_rows
    }:
        raise RuntimeError("The Netra predictions do not preserve all original test IDs.")

    summary = corpus_metrics(records)
    summary.update(script_cer(records))
    summary.update(
        {
            "model": "Netra-OCR (zero-shot)",
            "zero_shot": True,
            "training_or_fine_tuning_performed": False,
            "test_manifest": str(manifest_path.resolve()),
            "test_manifest_sha256": _sha256(manifest_path),
            "test_split": "CADT official test",
            "normalization": "Unicode NFC; remove U+200B; collapse whitespace",
            "cer_method": "corpus edit distance over Unicode code points / reference code points",
            "wer_method": "corpus edit distance over whitespace-delimited words / reference words",
            "exact_accuracy_method": "identical normalized sequences / evaluated lines",
            "script_cer_method": "corpus CER grouped by reference script presence",
            "inference_time_method": (
                "per-line path-based Netra recognizer call; includes official image preprocessing; "
                "warm-up excluded"
            ),
            "mean_inference_time_seconds": statistics.fmean(latencies),
            "median_inference_time_seconds": statistics.median(latencies),
            "p95_inference_time_seconds": float(np.percentile(latencies, 95)),
            "netra_model": model_info,
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "test_predictions.csv"
    with predictions_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metrics_path = output_dir / "test_metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    generate_comparison(test_rows, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the official pretrained Netra-OCR checkpoint zero-shot."
    )
    parser.add_argument("--manifest", type=Path, default=TEST_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    results = evaluate(args.manifest, args.output_dir)
    print(
        "Netra-OCR zero-shot evaluation: "
        f"{results['total_evaluated_lines']} lines | "
        f"CER {results['overall_cer']:.4f} | "
        f"WER {results['overall_wer']:.4f} | "
        f"exact {results['exact_sequence_accuracy']:.2%}"
    )
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

