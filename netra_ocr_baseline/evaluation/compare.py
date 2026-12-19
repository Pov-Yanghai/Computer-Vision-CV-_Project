from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from netra_ocr_baseline.config import (
    COMPARISON_DIR,
    EXPECTED_TEST_LINES,
    OUTPUT_DIR,
    SAR_PREDICTIONS,
)
from netra_ocr_baseline.evaluation.metrics import (
    corpus_metrics,
    normalize_text,
    script_category,
    script_cer,
    sequence_metrics,
)

MODELS = [
    ("SAR (ResNet-18 + attention + LSTM)", "existing SAR experiment"),
    ("TrOCR", "existing model; no matching test result found"),
    ("CNN + CTC", "existing model; no matching test result found"),
    ("PARSeq", "existing model; no matching test result found"),
    ("Fine-tuned Khmer OCR", "existing model; no matching test result found"),
    ("Netra-OCR (zero-shot)", "new official pretrained baseline"),
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _rows_metrics(rows: list[dict[str, str]]) -> tuple[dict[str, Any], dict[str, Any]]:
    normalized_rows: list[dict[str, Any]] = []
    for row in rows:
        reference = normalize_text(row["ground_truth"])
        prediction = normalize_text(row["prediction"])
        metrics = sequence_metrics(reference, prediction)
        normalized_rows.append(
            {
                **metrics,
                "script_category": script_category(reference),
                "inference_time_seconds": (
                    float(row["inference_time_seconds"])
                    if row.get("inference_time_seconds")
                    else None
                ),
            }
        )
    summary = corpus_metrics(normalized_rows)
    summary.update(script_cer(normalized_rows))
    times = [
        row["inference_time_seconds"]
        for row in normalized_rows
        if row["inference_time_seconds"] is not None
    ]
    summary["mean_inference_time_ms"] = (
        statistics.fmean(times) * 1000 if times else None
    )
    return summary, normalized_rows


def _load_sar_result(expected_ids: set[str], test_by_id: dict[str, dict[str, str]]):
    if not SAR_PREDICTIONS.is_file():
        return None, "missing: existing SAR test predictions not found"

    rows = _read_csv(SAR_PREDICTIONS)
    if len(rows) != EXPECTED_TEST_LINES or {row["file_name"] for row in rows} != expected_ids:
        return None, "missing: existing SAR predictions do not match all 217 test IDs"
    for row in rows:
        manifest_row = test_by_id[row["file_name"]]
        if normalize_text(row["ground_truth"]) != normalize_text(manifest_row["text"]):
            return None, "missing: SAR references differ from the official test manifest"
    summary, _ = _rows_metrics(rows)
    return summary, "evaluated from existing test predictions"


def _metric_text(value: Any, percent: bool = False) -> str:
    if value is None:
        return "NA"
    return f"{100 * value:.2f}%" if percent else f"{value:.4f}"


def _write_comparison_csv(rows: list[dict[str, Any]]) -> None:
    path = COMPARISON_DIR / "model_comparison.csv"
    fields = [
        "model",
        "test_split",
        "total_evaluated_lines",
        "overall_cer",
        "overall_wer",
        "exact_sequence_accuracy",
        "khmer_cer",
        "latin_cer",
        "mixed_cer",
        "mean_inference_time_ms",
        "evaluation_status",
        "training_status",
        "notes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {
                key: "NA" if value is None else value
                for key, value in row.items()
            }
            for row in rows
        )


def _write_markdown(rows: list[dict[str, Any]]) -> None:
    columns = [
        ("Model", "model"),
        ("Lines", "total_evaluated_lines"),
        ("CER", "overall_cer"),
        ("WER", "overall_wer"),
        ("Exact", "exact_sequence_accuracy"),
        ("Khmer CER", "khmer_cer"),
        ("Latin CER", "latin_cer"),
        ("Mixed CER", "mixed_cer"),
        ("Mean ms/line", "mean_inference_time_ms"),
        ("Status", "evaluation_status"),
    ]
    content = [
        "# Model comparison",
        "",
        "Only measured results are reported. `NA` means no comparable result is present; it is not a zero score.",
        "CER/WER are corpus edit counts divided by corpus reference character/word counts after NFC normalization,",
        "U+200B removal, and whitespace collapse. The metrics and predictions are in `output/`.",
        "",
        "| " + " | ".join(label for label, _ in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = []
        for _, key in columns:
            value = row[key]
            if key in {"overall_cer", "overall_wer", "khmer_cer", "latin_cer", "mixed_cer"}:
                values.append(_metric_text(value, percent=True))
            elif key == "exact_sequence_accuracy":
                values.append(_metric_text(value, percent=True))
            elif key == "mean_inference_time_ms":
                values.append("NA" if value is None else f"{value:.2f}")
            elif value is None:
                values.append("NA")
            else:
                values.append(str(value))
        content.append("| " + " | ".join(values) + " |")
    content.extend(
        [
            "",
            "Netra-OCR was evaluated zero-shot using the official published checkpoint; no CADT training or",
            "validation data was used for adaptation. The existing SAR row is the saved ResNet-18 + SAR test",
            "run. The original legacy SAR checkpoint is not included because its architecture is unavailable.",
            "Latency is not directly apples-to-apples: SAR timing excludes file decode/preprocessing while Netra",
            "timing covers the official path-based recognizer call.",
            "",
        ]
    )
    (COMPARISON_DIR / "model_comparison.md").write_text(
        "\n".join(content), encoding="utf-8"
    )


def _save_bar_chart(
    filename: str,
    title: str,
    field: str,
    percent: bool = False,
    xlabel: str | None = None,
) -> None:
    names = [row["model"] for row in _active_rows if row[field] is not None]
    values = [
        _active_rows[index][field]
        for index in range(len(_active_rows))
        if _active_rows[index][field] is not None
    ]
    missing = [row["model"] for row in _active_rows if row[field] is None]
    figure, axis = plt.subplots(figsize=(11, 5.5))
    if names:
        scaled = [value * 100 if percent else value for value in values]
        bars = axis.bar(names, scaled, color="#277da1")
        for bar, value in zip(bars, scaled):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.2f}{'%' if percent else ''}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    else:
        axis.text(0.5, 0.56, "No measured results", ha="center", va="center")
    axis.set_title(title)
    axis.set_ylabel(xlabel or ("Percent (%)" if percent else field))
    axis.tick_params(axis="x", labelrotation=25)
    for label in axis.get_xticklabels():
        label.set_ha("right")
    if missing:
        axis.text(
            0.01,
            0.98,
            "Not evaluated: " + ", ".join(missing),
            transform=axis.transAxes,
            va="top",
            fontsize=8,
            color="#555555",
        )
    figure.tight_layout()
    figure.savefig(COMPARISON_DIR / "figures" / filename, dpi=160)
    plt.close(figure)


def _write_script_chart() -> None:
    scripts = ("khmer", "latin", "mixed")
    model_rows = [row for row in _active_rows if any(row[f"{s}_cer"] is not None for s in scripts)]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    x_positions = list(range(len(scripts)))
    width = 0.8 / max(1, len(model_rows))
    for index, row in enumerate(model_rows):
        values = [row[f"{script}_cer"] for script in scripts]
        plotted = [float("nan") if value is None else value * 100 for value in values]
        offset = (index - (len(model_rows) - 1) / 2) * width
        bars = axis.bar(
            [position + offset for position in x_positions],
            plotted,
            width,
            label=row["model"],
        )
        for bar, value in zip(bars, values):
            if value is not None:
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{100 * value:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    axis.set_xticks(x_positions, scripts)
    axis.set_ylabel("Corpus CER (%)")
    axis.set_title("CER by reference script")
    if model_rows:
        axis.legend(fontsize=8)
    axis.text(
        0.01,
        0.98,
        "Not evaluated: TrOCR, CNN + CTC, PARSeq, Fine-tuned Khmer OCR. "
        "Latin-only: no lines (NA); mixed uses 2 lines.",
        transform=axis.transAxes,
        va="top",
        fontsize=8,
        color="#555555",
    )
    figure.tight_layout()
    figure.savefig(COMPARISON_DIR / "figures" / "script_cer_comparison.png", dpi=160)
    plt.close(figure)


def _write_summary_figure() -> None:
    fields = [
        ("overall_cer", "CER", True),
        ("overall_wer", "WER", True),
        ("exact_sequence_accuracy", "Exact accuracy", True),
        ("mean_inference_time_ms", "Mean inference ms/line", False),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    for axis, (field, title, percent) in zip(axes.flat, fields):
        active = [row for row in _active_rows if row[field] is not None]
        if active:
            values = [
                row[field] * 100 if percent else row[field] for row in active
            ]
            axis.bar(
                [row["model"] for row in active],
                values,
                color="#277da1",
            )
            axis.tick_params(axis="x", labelrotation=20)
            for label in axis.get_xticklabels():
                label.set_ha("right")
        else:
            axis.text(0.5, 0.5, "No measured results", ha="center")
        axis.set_title(title + (" (%)" if percent else ""))
    figure.suptitle("Available CADT test results (217-line split)")
    figure.text(
        0.5,
        0.01,
        "Only measured models shown; TrOCR, CNN + CTC, PARSeq, and Fine-tuned Khmer OCR are NA.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout()
    figure.savefig(COMPARISON_DIR / "figures" / "overall_summary.png", dpi=160)
    plt.close(figure)


_active_rows: list[dict[str, Any]] = []


def generate_comparison(
    test_rows: list[dict[str, str]], netra_summary: dict[str, Any]
) -> None:
    global _active_rows
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    (COMPARISON_DIR / "figures").mkdir(parents=True, exist_ok=True)

    expected_ids = {row["file_name"] for row in test_rows}
    test_by_id = {row["file_name"]: row for row in test_rows}
    sar_summary, sar_status = _load_sar_result(expected_ids, test_by_id)
    if sar_summary is None:
        sar_row = None
    else:
        sar_row = sar_summary

    netra_summary = dict(netra_summary)
    netra_summary["evaluation_status"] = "evaluated"
    netra_summary["mean_inference_time_ms"] = (
        netra_summary["mean_inference_time_seconds"] * 1000
    )

    values_by_model: dict[str, dict[str, Any] | None] = {
        MODELS[0][0]: sar_row,
        MODELS[1][0]: None,
        MODELS[2][0]: None,
        MODELS[3][0]: None,
        MODELS[4][0]: None,
        MODELS[5][0]: netra_summary,
    }
    comparison_rows: list[dict[str, Any]] = []
    _active_rows = []
    for model_name, notes in MODELS:
        measured = values_by_model[model_name]
        status = (
            sar_status
            if model_name == MODELS[0][0]
            else ("evaluated; zero-shot official pretrained model" if model_name == MODELS[5][0] else "not evaluated")
        )
        row: dict[str, Any] = {
            "model": model_name,
            "test_split": "CADT official test",
            "total_evaluated_lines": (
                measured.get("total_evaluated_lines") if measured else None
            ),
            "overall_cer": measured.get("overall_cer") if measured else None,
            "overall_wer": measured.get("overall_wer") if measured else None,
            "exact_sequence_accuracy": measured.get("exact_sequence_accuracy") if measured else None,
            "khmer_cer": measured.get("khmer_cer") if measured else None,
            "latin_cer": measured.get("latin_cer") if measured else None,
            "mixed_cer": measured.get("mixed_cer") if measured else None,
            "mean_inference_time_ms": measured.get("mean_inference_time_ms") if measured else None,
            "evaluation_status": status,
            "training_status": (
                "official pretrained weights; no CADT training or adaptation"
                if model_name == MODELS[5][0]
                else (
                    "existing trained checkpoint"
                    if model_name == MODELS[0][0] and measured
                    else "existing model; result not available"
                )
            ),
            "notes": notes,
        }
        comparison_rows.append(row)
        _active_rows.append(row)

    _write_comparison_csv(comparison_rows)
    _write_markdown(comparison_rows)
    _save_bar_chart("cer_comparison.png", "Overall corpus CER", "overall_cer", percent=True)
    _save_bar_chart("wer_comparison.png", "Overall corpus WER", "overall_wer", percent=True)
    _write_script_chart()
    _save_bar_chart(
        "exact_accuracy_comparison.png",
        "Exact-sequence accuracy",
        "exact_sequence_accuracy",
        percent=True,
    )
    _save_bar_chart(
        "inference_time_comparison.png",
        "Mean inference time per line",
        "mean_inference_time_ms",
        xlabel="Milliseconds / line (measurement boundaries differ; see report)",
    )
    _write_summary_figure()

    analysis = [
        "# Comparative analysis",
        "",
        "## Scope",
        "",
        f"Netra-OCR and the existing ResNet-18 + SAR result were evaluated/reused on the same "
        f"{EXPECTED_TEST_LINES}-line official CADT test split. Predictions were keyed by the original "
        "file IDs and checked against the test manifest. Ground truth and predictions were NFC-normalized, "
        "U+200B was removed, and whitespace was collapsed.",
        "",
        "CER is total character edit distance divided by total reference code points; WER is total word "
        "edit distance divided by total whitespace-delimited reference words. Exact accuracy is the "
        "fraction of lines with identical normalized sequences. Script CER is corpus CER within the "
        "corresponding reference-script line group.",
        "",
        "## Results available",
        "",
    ]
    for row in comparison_rows:
        if row["overall_cer"] is not None:
            analysis.append(
                f"- **{row['model']}**: CER {_metric_text(row['overall_cer'], True)}, "
                f"WER {_metric_text(row['overall_wer'], True)}, exact "
                f"{_metric_text(row['exact_sequence_accuracy'], True)}; "
                f"{row['total_evaluated_lines']} lines."
            )
        else:
            analysis.append(f"- **{row['model']}**: not evaluated; metrics are NA.")
    analysis.extend(
        [
            "",
            "The test set contains 215 Khmer-only lines, 2 mixed Khmer/Latin lines, and no Latin-only lines. "
            "Accordingly, Latin-only CER is NA (not zero); the mixed-script estimate uses only two lines.",
            "",
            "## Comparability and limitations",
            "",
            "The ResNet-18 + SAR figures are read from its pre-existing test predictions and were recomputed "
            "using the same aggregation and normalization rules. The original legacy SAR checkpoint cannot "
            "be included faithfully because its encoder implementation is unavailable. The project docs name "
            "TrOCR, CNN + CTC, PARSeq, and Fine-tuned Khmer OCR, but this workspace has no matching 217-line "
            "test predictions for them, so they remain explicitly unscored. Thus not all six models are ready "
            "for a complete comparison.",
            "",
            "Latency values are descriptive, not strictly apples-to-apples: the recorded SAR inference timer "
            "excludes image decode/preprocessing, while the path-based Netra call includes its official "
            "preprocessing. No result was tuned against test labels, and Netra-OCR was not trained or "
            "fine-tuned on CADT.",
            "",
        ]
    )
    (COMPARISON_DIR / "comparative_analysis.md").write_text(
        "\n".join(analysis), encoding="utf-8"
    )

