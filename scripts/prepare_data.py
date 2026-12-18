import argparse
import json
from pathlib import Path

from src.data.manifest import inspect_cadt


def main():
    parser = argparse.ArgumentParser(description="Inspect CADT in place and generate private local manifests")
    parser.add_argument("--cadt-root", default="khmer_hw_ocr_v1.0_gold/khmer_hw_ocr_v1.0_gold")
    parser.add_argument("--output", default="data/manifests")
    args = parser.parse_args()
    report = inspect_cadt(Path(args.cadt_root), Path(args.output))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

