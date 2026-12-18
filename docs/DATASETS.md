# Dataset inspection and admission policy

## CADT course dataset

Local source: `khmer_hw_ocr_v1.0_gold/khmer_hw_ocr_v1.0_gold`. The supplied README and `stats.json` report 1,606/194/217 train/val/test line images and writer-independent splits. Metadata columns are `file_name,text,script,legibility,page_id,writer_id`; the actual files contain no `tier`. Treat CADT as private course data. Do not publish images or labels. Preparation preserves the originals and the validation/test membership.

## External source inspection (2026-12-16)

| Source | Observed structure and license | Admission decision |
|---|---|---|
| [Thareah/khmer-handwriting](https://huggingface.co/datasets/Thareah/khmer-handwriting) | Hugging Face imagefolder, image/text, three splits, 2.31k train rows, Khmer, MIT. Viewer widths 83–3,740 px and labels length 1–102. | Candidate for B only after per-image line/granularity and image integrity review; train split only. |
| [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | Parquet train/validation/test; 4,202 rows, 88.5 MB, MIT. Examples and labels include short word-like snippets and mixed Khmer/English. | C candidate only after manual/automated full-line verification; use original train split only. |
| [LaySopanha/Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | `crops/*.jpg` + `labels.csv`, about 3.9k snippets, no predefined split; README describes lines or individual words; CC BY 4.0. | C candidate only after full-line verification. Must establish a deterministic writer/page leakage-aware split before any training; no samples auto-admitted. |
| [Chanrith123333/khmer_english_ocr_image_line](https://huggingface.co/datasets/Chanrith123333/khmer_english_ocr_image_line) | Image/text Parquet, 12,138,214 synthetic rows, 40.2 GB, CC BY 4.0, Khmer/English/mixed. | Not real handwriting. Separate synthetic pretraining only; no download or training prepared by default. |

Current source inspection is metadata/card-level; external image samples were not downloaded or visually inspected. Thus no external files are admitted automatically. `external_reviewed.csv` is an explicit human-reviewed gate. Deduplicate training sources by image hash during a future expansion; near-duplicates should be reported for review rather than silently discarded.

`scripts/import_external.py` reads local extracted copies only. Thareah imagefolder and SoyVitou local train/valid/test Parquet files are supported, plus LaySopanha's `labels.csv` and `crops/`. Candidates are marked pending/unapproved. To admit a row, a reviewer must confirm a complete handwritten line and set `approved=yes`, `line_review=complete_line`, and `original_split=train`. LaySopanha has no original split; assign it only after creating and documenting a leakage-aware split. The experiment merger enforces these fields and source allowlists, verifies files, normalizes labels, and removes exact duplicate hashes from the training pool. It does not detect near-duplicates or decide line granularity automatically.

