from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from netra_ocr_baseline.config import (
    EXPECTED_DECODER,
    EXPECTED_PREPROCESS,
    EXPECTED_SOURCE_CHECKPOINT,
    MODEL_PACKAGE,
    MODEL_PACKAGE_VERSION,
    MODEL_REPO,
    MODEL_REVISION,
    MODEL_VARIANT,
)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_published_model() -> dict[str, Any]:
    try:
        installed_version = importlib.metadata.version(MODEL_PACKAGE)
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "Netra-OCR is not installed in the Python environment running this app. "
            "From the project root, install and launch it with the same interpreter:\n"
            '& "$env:TEMP\\cv-project-netra-ui\\Scripts\\python.exe" -m pip install '
            "-r netra_ocr_baseline/requirements-ui.txt\n"
            '& "$env:TEMP\\cv-project-netra-ui\\Scripts\\python.exe" -m streamlit run '
            "demo/netra_ocr_app.py"
        ) from error
    if installed_version != MODEL_PACKAGE_VERSION:
        raise RuntimeError(
            f"Expected {MODEL_PACKAGE}=={MODEL_PACKAGE_VERSION}, found "
            f"{installed_version}; install netra_ocr_baseline/requirements-ui.txt."
        )

    import netra_ocr.models as netra_models

    if (
        netra_models.MODEL_REPO != f"hf://{MODEL_REPO}"
        or netra_models.MODEL_REVISION != MODEL_REVISION
        or netra_models.BUNDLES.get("blockwise") != MODEL_VARIANT
    ):
        raise RuntimeError(
            "The installed Netra-OCR package does not match the configured "
            "official model repository, revision, or decoder variant."
        )

    config_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=f"{MODEL_VARIANT}/netra-model.json",
        revision=MODEL_REVISION,
    )
    with open(config_path, encoding="utf-8") as stream:
        model_config = json.load(stream)

    components = model_config.get("components", {})
    metadata = model_config.get("metadata", {})
    if (
        model_config.get("format") != "netra-bundle"
        or model_config.get("format_version") != 1
        or model_config.get("name") != "netra-ocr-recognition-blockwise"
        or model_config.get("task") != "text-recognition"
        or components.get("preprocess") != EXPECTED_PREPROCESS
        or components.get("decoder") != EXPECTED_DECODER
        or metadata.get("source_checkpoint") != EXPECTED_SOURCE_CHECKPOINT
    ):
        raise RuntimeError(
            "Official Netra-OCR bundle metadata did not match the expected "
            "architecture, preprocessing, decoder, and source checkpoint."
        )

    artifact_hashes = model_config.get("files", {})
    expected_artifacts = {"encoder.onnx", "decoder_step.onnx", "vocab.json"}
    if set(artifact_hashes) != expected_artifacts:
        raise RuntimeError(
            f"Unexpected Netra-OCR bundle files: {sorted(artifact_hashes)}"
        )

    verified_hashes: dict[str, str] = {}
    for filename, expected_hash in artifact_hashes.items():
        local_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=f"{MODEL_VARIANT}/{filename}",
            revision=MODEL_REVISION,
        )
        actual_hash = _sha256(local_path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Netra-OCR artifact checksum mismatch for {filename}: "
                f"expected {expected_hash}, got {actual_hash}."
            )
        verified_hashes[filename] = actual_hash

    return {
        "repo_id": MODEL_REPO,
        "revision": MODEL_REVISION,
        "variant": MODEL_VARIANT,
        "package": MODEL_PACKAGE,
        "package_version": installed_version,
        "bundle_config": model_config,
        "artifact_sha256": verified_hashes,
    }


def load_netra_model():
    verification = _verify_published_model()
    os.environ.setdefault("NETRA_DEVICE", "cpu")

    import netra_ocr.models as netra_models

    model = netra_models.load("blockwise")
    if (
        model.name != "netra-ocr-recognition-blockwise 1.0.0"
        or model.decoder.__class__.__name__ != "BlockwiseDecoder"
        or model.chunking != EXPECTED_PREPROCESS
    ):
        raise RuntimeError(
            "The loaded Netra-OCR recognizer does not match the verified "
            "published bundle architecture."
        )

    verification["device"] = netra_models.device()
    verification["loaded_model"] = model.name
    verification["decoder"] = model.decoder.__class__.__name__
    return model, verification

