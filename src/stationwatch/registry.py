import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib

from stationwatch.card import write_model_card


def file_hash(file_path):
    return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def next_version(registry_root):
    root = Path(registry_root)
    root.mkdir(parents=True, exist_ok=True)

    versions = [
        int(folder.name[1:])
        for folder in root.iterdir()
        if folder.is_dir() and folder.name.startswith("v") and folder.name[1:].isdigit()
    ]

    number = max(versions, default=0) + 1

    return f"v{number:04d}"


def save_model(model, metadata, registry_root):
    root = Path(registry_root)

    model_version = next_version(root)

    version_dir = root / model_version
    version_dir.mkdir(parents=True, exist_ok=False)

    model_path = version_dir / "model.joblib"

    joblib.dump(model, model_path)

    metadata = {
        **metadata,
        "version": model_version,
        "model_hash": file_hash(model_path),
        "library_versions": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit-learn": version("scikit-learn"),
            "joblib": version("joblib"),
            "PyYAML": version("PyYAML"),
            "gradio": version("gradio"),
        },
    }

    metadata_path = version_dir / "metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)
    if "config" in metadata:
        write_model_card(version_dir, metadata)
    return version_dir


def available_versions(registry_root):
    root = Path(registry_root)

    if not root.exists():
        return []

    return sorted(
        [
            folder.name
            for folder in root.iterdir()
            if folder.is_dir()
            and folder.name.startswith("v")
            and folder.name[1:].isdigit()
        ],
        key=lambda name: int(name[1:]),
    )


def load_model(registry_root, model_version="latest"):
    root = Path(registry_root)

    versions = available_versions(root)

    if model_version == "latest" and versions:
        model_version = versions[-1]

    if model_version not in versions:
        raise ValueError(
            f"Model version {model_version} not found. "
            f"Available versions: {', '.join(versions) or 'none'}"
        )

    version_dir = root / model_version

    model_path = version_dir / "model.joblib"
    metadata_path = version_dir / "metadata.json"

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    if file_hash(model_path) != metadata["model_hash"]:
        raise ValueError(f"Model integrity check failed for {model_version}")

    model = joblib.load(model_path)

    return model, metadata
