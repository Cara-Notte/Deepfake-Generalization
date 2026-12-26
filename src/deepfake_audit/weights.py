"""Download the published model files when they are not already present."""

import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

from .config import ROOT

MANIFEST = ROOT / "configs" / "weights.json"


def fetch_checkpoints(directory, manifest=MANIFEST, timeout=60):
    """Download missing files and return {name: error} for any that failed.

    Files already in the folder are left alone. A download is kept only when its
    SHA-256 matches the manifest.
    """
    manifest, directory = json.loads(Path(manifest).read_text()), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    errors = {}
    for name, expected in manifest["files"].items():
        if (directory / name).exists():
            continue
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as file:
                temporary = Path(file.name)
                with urllib.request.urlopen(manifest["base_url"] + name, timeout=timeout) as response:
                    shutil.copyfileobj(response, file)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                raise ValueError("the downloaded file does not match its checksum")
            temporary.replace(directory / name)
        except (OSError, ValueError) as error:
            errors[name] = str(error)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
    return errors
