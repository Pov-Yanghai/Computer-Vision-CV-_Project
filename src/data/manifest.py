"""Read-only source inspection and manifest creation; never moves source data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from .preprocessing import normalize_text


def inspect_cadt(root: Path, output_dir: Path):
    rows, report = [], {"sources": {}, "rejected": {}, "duplicates": 0}
    seen = set()
    for split in ("train", "val", "test"):
        csv_path = root / split / "metadata.csv"
        frame = pd.read_csv(csv_path, keep_default_na=False)
        report["sources"][f"CADT:{split}"] = {"original": len(frame), "accepted": 0}
        for row in frame.to_dict("records"):
            name, text = row["file_name"], normalize_text(row.get("text", ""))
            image_path = root / split / name
            reason = None
            if not text:
                reason = "empty_transcription"
            elif not image_path.is_file():
                reason = "missing_image"
            else:
                try:
                    with Image.open(image_path) as im:
                        im.verify()
                    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                    if split == "train" and digest in seen:
                        reason = "duplicate_image_hash"
                        report["duplicates"] += 1
                    if split == "train":
                        seen.add(digest)
                except Exception:
                    reason = "corrupt_image"
            if reason:
                report["rejected"][reason] = report["rejected"].get(reason, 0) + 1
                continue
            out = {"file_name": name, "image_path": str(image_path.resolve()), "text": text,
                   "script": row.get("script", "other"), "source": "CADT", "original_split": split}
            for col in ("page_id", "writer_id", "legibility"):
                if col in row:
                    out[col] = row[col]
            rows.append(out)
            report["sources"][f"CADT:{split}"]["accepted"] += 1
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame[frame.original_split == "train"].to_csv(output_dir / "cadt_train.csv", index=False, encoding="utf-8-sig")
    frame[frame.original_split == "val"].to_csv(output_dir / "cadt_val.csv", index=False, encoding="utf-8-sig")
    frame[frame.original_split == "test"].to_csv(output_dir / "cadt_test.csv", index=False, encoding="utf-8-sig")
    train_rows = frame[frame.original_split == "train"]
    vocab = sorted({ch for text in train_rows.text for ch in text})
    report["accepted_total"] = len(frame)
    report["rejected_total"] = sum(report["rejected"].values())
    report["training_analysis"] = {
        "count": len(train_rows),
        "script_distribution": train_rows.script.value_counts().to_dict(),
        "character_vocabulary_size": len(vocab),
        "label_length_codepoints": train_rows.text.map(len).describe().to_dict() if len(train_rows) else {},
        "vocabulary": vocab,
    }
    (output_dir / "cadt_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def combine(experiment: str, cadt_train: Path, external_reviewed: Path | None = None) -> pd.DataFrame:
    base = pd.read_csv(cadt_train, keep_default_na=False)
    if experiment == "A":
        return base
    if experiment not in {"B", "C"}:
        raise ValueError("Real-data experiments are A, B, or C; synthetic pretraining is a separate pipeline")
    if external_reviewed is None or not external_reviewed.exists():
        raise FileNotFoundError("External training requires a manually reviewed external_reviewed.csv")
    ext = pd.read_csv(external_reviewed, keep_default_na=False)
    required = {"image_path", "text", "source", "original_split", "approved", "line_review"}
    missing = required - set(ext.columns)
    if missing:
        raise ValueError(f"External manifest missing required columns: {sorted(missing)}")
    ext = ext[(ext["approved"] == "yes") & (ext["line_review"] == "complete_line") &
              (ext["original_split"] == "train")]
    allowed = {"Thareah"} if experiment == "B" else {"Thareah", "SoyVitou", "LaySopanha"}
    ext = ext[ext.source.isin(allowed)]
    if ext.empty and experiment == "B":
        raise ValueError("Experiment B needs explicitly approved complete-line Thareah training rows")
    if "image_path" in ext:
        missing_images = [p for p in ext.image_path if not Path(p).is_file()]
        if missing_images:
            raise FileNotFoundError(f"Approved external manifest has missing images (first: {missing_images[0]})")
    if "text" in ext:
        ext["text"] = ext.text.map(normalize_text)
        ext = ext[ext.text.str.len() > 0]
    if experiment == "B":
        ext = ext[ext.source == "Thareah"]
    if ext.empty:
        raise ValueError(f"Experiment {experiment} has no approved external training rows")
    combined = pd.concat([base, ext.drop(columns=["approved", "line_review", "review_notes"], errors="ignore")], ignore_index=True)
    # Exact SHA-256 duplicates are safely removed within the training pool only.
    hashes, keep, duplicates = set(), [], 0
    for row in combined.to_dict("records"):
        image_path = Path(row["image_path"])
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if digest in hashes:
            duplicates += 1
            continue
        hashes.add(digest); keep.append(row)
    combined = pd.DataFrame(keep)
    combined.attrs["duplicate_image_hashes_removed"] = duplicates
    return combined

