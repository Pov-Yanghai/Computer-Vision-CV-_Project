from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = BASELINE_ROOT / "output"
COMPARISON_DIR = BASELINE_ROOT / "comparison_results"

TEST_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "cadt_test.csv"
SAR_PREDICTIONS = (
    PROJECT_ROOT
    / "outputs"
    / "sar_resnet18"
    / "evaluation"
    / "test_predictions.csv"
)

MODEL_REPO = "Netra-Lab/Netra-OCR"
MODEL_REVISION = "04cb751b95c3f26417bfd0220f822ea828b6e5cd"
MODEL_VARIANT = "recognition-blockwise"
MODEL_PACKAGE = "netra-ocr"
MODEL_PACKAGE_VERSION = "1.4.0"
MODEL_CONFIG_PATH = f"{MODEL_VARIANT}/netra-model.json"
EXPECTED_TEST_LINES = 217

EXPECTED_PREPROCESS = {
    "type": "line-chunker",
    "height": 48,
    "chunk_width": 100,
    "chunk_overlap": 16,
    "min_width": 50,
    "pad_value": 1.0,
    "mean": 0.5,
    "std": 0.5,
}
EXPECTED_DECODER = {
    "type": "blockwise-kv",
    "layers": 2,
    "heads": 8,
    "head_dim": 48,
    "max_len": 512,
    "block_size": 4,
}
EXPECTED_SOURCE_CHECKPOINT = "khmerocr_cluster_blockwise.pth"

