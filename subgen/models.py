"""Locating Whisper models on disk. Nothing here touches the network."""

from __future__ import annotations

import os
from pathlib import Path

# Standard faster-whisper model names and the Hugging Face repos they come from.
# Only tools/download_model.py uses the repo ids; the app itself never downloads.
MODEL_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "base": "Systran/faster-whisper-base",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "small.en": "Systran/faster-whisper-small.en",
    "medium": "Systran/faster-whisper-medium",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v3": "Systran/faster-whisper-large-v3",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

# Plain-language advice shown by `subgen --help` and in the GUI, in the order
# offered to users. Other installed models are listed after these.
MODEL_NOTES = {
    "turbo": (
        "Most accurate. Catches more lines in noisy scenes, accents and names. "
        "About 2.5x faster than real time on an 8-core CPU, so a 2-hour film "
        "takes around 45-50 minutes. Needs about 3.5 GB of RAM for a film."
    ),
    "small": (
        "About twice as fast as turbo and needs about 2 GB of RAM, but misses "
        "more lines. Pick it for clear dialogue (a stand-up special, a sitcom, "
        "an interview, a lecture), for a quick draft, or on an older or low-memory computer. "
        "Also better than turbo when translating."
    ),
}
DEFAULT_MODEL = "turbo"

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ModelNotFoundError(FileNotFoundError):
    pass


def model_search_dirs() -> list[Path]:
    """Directories searched for models, in priority order."""
    dirs: list[Path] = []
    env = os.environ.get("SUBGEN_MODELS_DIR")
    if env:
        dirs.append(Path(env).expanduser())
    dirs.append(PROJECT_ROOT / "models")
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    dirs.append(data_home / "subgen" / "models")
    # Flatpak bundles models under /app.
    dirs.append(Path("/app/share/subgen/models"))
    return dirs


def _is_model_dir(path: Path) -> bool:
    return (path / "model.bin").is_file() and (path / "config.json").is_file()


def resolve_model(name_or_path: str) -> Path:
    """Turn a model name (e.g. 'small') or a directory path into a local model dir."""
    candidate = Path(name_or_path).expanduser()
    if candidate.is_dir():
        if _is_model_dir(candidate):
            return candidate
        raise ModelNotFoundError(f"{candidate} is not a faster-whisper model directory")

    searched = model_search_dirs()
    for base in searched:
        path = base / name_or_path
        if _is_model_dir(path):
            return path

    where = "\n  ".join(str(d) for d in searched)
    if name_or_path in MODEL_REPOS:
        hint = f"Download it once with: python tools/download_model.py {name_or_path}"
    else:
        hint = f"Known model names: {', '.join(MODEL_REPOS)}"
    raise ModelNotFoundError(
        f"Model '{name_or_path}' not found. Looked in:\n  {where}\n{hint}"
    )


def available_models() -> list[str]:
    found: list[str] = []
    for base in model_search_dirs():
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if _is_model_dir(child) and child.name not in found:
                    found.append(child.name)
    return found
