#!/usr/bin/env python3
"""Download a faster-whisper model into ./models (needs internet; run once at dev/build time).

Usage: python tools/download_model.py small [--dest models]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from subgen.models import MODEL_REPOS, PROJECT_ROOT  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", choices=sorted(MODEL_REPOS))
    p.add_argument("--dest", type=Path, default=PROJECT_ROOT / "models")
    args = p.parse_args()

    from huggingface_hub import snapshot_download

    target = args.dest / args.name
    print(f"Downloading {MODEL_REPOS[args.name]} to {target}")
    snapshot_download(
        MODEL_REPOS[args.name],
        local_dir=target,
        allow_patterns=["config.json", "model.bin", "tokenizer.json",
                        "vocabulary.*", "preprocessor_config.json"],
    )
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
