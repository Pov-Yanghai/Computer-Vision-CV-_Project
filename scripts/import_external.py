"""Create review manifests from dataset copies already present on disk.

No network access or dataset download is performed. Every imported record starts
unapproved and must be checked for complete handwritten-line content.
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from src.data.preprocessing import normalize_text


OUT_COLUMNS = ["file_name", "image_path", "text", "script", "source", "original_split",
               "page_id", "writer_id", "legibility", "approved", "line_review", "review_notes"]


def add_record(records, source, split, file_name, image_path, text, **metadata):
    path = Path(image_path)
    label = normalize_text(text)
    status = "pending"
    notes = ""
    if not label:
        status, notes = "rejected", "empty transcription"
    elif not path.is_file():
        status, notes = "rejected", "image file missing"
    else:
        try:
            with Image.open(path) as im:
                im.verify()
        except Exception as exc:
            status, notes = "rejected", f"invalid image: {type(exc).__name__}"
    records.append({"file_name": str(file_name), "image_path": str(path.resolve()), "text": label,
                    "script": metadata.get("script", ""), "source": source,
                    "original_split": split, "page_id": metadata.get("page_id", ""),
                    "writer_id": metadata.get("writer_id", ""), "legibility": metadata.get("legibility", ""),
                    "approved": "no", "line_review": "pending" if status == "pending" else "rejected",
                    "review_notes": notes})


def import_imagefolder(root, source, records):
    root = Path(root)
    found = False
    for split in ("train", "training", "val", "validation", "test"):
        folder = root / split
        csv_path = folder / "metadata.csv"
        if not csv_path.exists():
            continue
        found = True
        frame = pd.read_csv(csv_path, keep_default_na=False)
        if not {"file_name", "text"}.issubset(frame.columns):
            raise ValueError(f"{csv_path} needs file_name,text columns")
        split_name = {"training": "train", "validation": "val"}.get(split, split)
        for row in frame.to_dict("records"):
            add_record(records, source, split_name, row["file_name"], folder / row["file_name"], row["text"],
                       script=row.get("script", ""), page_id=row.get("page_id", ""),
                       writer_id=row.get("writer_id", ""), legibility=row.get("legibility", ""))
    if not found:
        raise FileNotFoundError(f"No split/metadata.csv ImageFolder layout found under {root}")


def import_lay(root, records):
    root = Path(root)
    labels = root / "labels.csv"
    if not labels.exists():
        raise FileNotFoundError(f"Missing {labels}")
    frame = pd.read_csv(labels, keep_default_na=False)
    if not {"file_name", "text"}.issubset(frame.columns):
        raise ValueError("LaySopanha labels.csv needs file_name,text columns")
    for row in frame.to_dict("records"):
        # Source does not define train/val/test. Never silently treat it as training.
        add_record(records, "LaySopanha", "unassigned", row["file_name"], root / "crops" / row["file_name"], row["text"])


def import_parquet(root, source, records, extract_root):
    """Import local image/text parquet shards (e.g. the SoyVitou repository)."""
    from datasets import load_dataset
    root = Path(root)
    names = {"train": ("trainset.parquet", "train.parquet"),
             "val": ("validset.parquet", "validation.parquet", "val.parquet"),
             "test": ("testset.parquet", "test.parquet")}
    data_files = {}
    for split, candidates in names.items():
        match = next((root / n for n in candidates if (root / n).is_file()), None)
        if match:
            data_files[split] = str(match)
    if not data_files:
        raise FileNotFoundError(f"No recognized local parquet splits under {root}")
    loaded = load_dataset("parquet", data_files=data_files)
    for split, dataset in loaded.items():
        for index, row in enumerate(dataset):
            value = row.get("image")
            if value is None or not row.get("text"):
                image_path = extract_root / source / split / f"{index:07d}.png"
                add_record(records, source, split, image_path.name, image_path, row.get("text", ""))
                continue
            image_path = extract_root / source / split / f"{index:07d}.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if hasattr(value, "save"):
                value.convert("RGB").save(image_path)
            elif isinstance(value, dict) and value.get("bytes"):
                import io
                from PIL import Image
                Image.open(io.BytesIO(value["bytes"])).convert("RGB").save(image_path)
            elif isinstance(value, dict) and value.get("path"):
                from PIL import Image
                Image.open(value["path"]).convert("RGB").save(image_path)
            else:
                raise ValueError(f"Unsupported parquet image value at {source}/{split}/{index}")
            add_record(records, source, split, image_path.name, image_path, row["text"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--thareah-root", help="Local extracted imagefolder copy; no download")
    ap.add_argument("--soyvitou-root", help="Local extracted imagefolder copy; no download")
    ap.add_argument("--lay-root", help="Local clone/extract containing labels.csv and crops/")
    ap.add_argument("--output", default="data/manifests/external_reviewed.csv")
    ap.add_argument("--extract-root", default="data/processed/external")
    args = ap.parse_args()
    records = []
    for root, source in ((args.thareah_root, "Thareah"), (args.soyvitou_root, "SoyVitou")):
        if root:
            if list(Path(root).glob("*.parquet")):
                import_parquet(root, source, records, Path(args.extract_root))
            else:
                import_imagefolder(root, source, records)
    if args.lay_root:
        import_lay(args.lay_root, records)
    if not records:
        ap.error("Provide at least one local dataset root")
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records, columns=OUT_COLUMNS).to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(records)} unapproved candidates to {output}")
    print("Review images and labels. Set approved=yes and line_review=complete_line only for verified handwritten text lines.")
    print("LaySopanha rows remain original_split=unassigned until you document and apply a leakage-aware split.")


if __name__ == "__main__":
    main()

