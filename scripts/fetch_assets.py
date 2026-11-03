"""Download explicit official resources without silently substituting older versions.

Official source may be unavailable or have changed its format. In that case this
command fails; obtain the same release manually and record its checksum.
"""

import argparse
import urllib.request
import zipfile
from pathlib import Path
from nexus.util import sha256, write_json

p = argparse.ArgumentParser()
p.add_argument("asset", choices=["senticvec"])
p.add_argument("--output", default="data/resources/senticvec")
a = p.parse_args()
root = Path(a.output)
root.mkdir(parents=True, exist_ok=True)
url = "https://sentic.net/senticvec.zip"
path = root / "senticvec.zip"
with urllib.request.urlopen(url, timeout=180) as src:
    path.write_bytes(src.read())
with zipfile.ZipFile(path) as z:
    # Extract JSON only, forbid path traversal and unexpectedly large expansion.
    members = [
        x
        for x in z.infolist()
        if x.filename.endswith(".json") and not x.filename.startswith("__MACOSX/")
    ]
    if not members:
        raise ValueError("No JSON resource in archive")
    for entry in members:
        if entry.file_size > 2_000_000_000:
            raise ValueError("Unexpected resource size")
        target = root / Path(entry.filename).name
        if target.exists():
            raise FileExistsError(target)
        target.write_bytes(z.read(entry))
write_json(
    root / "download.json",
    dict(
        url=url,
        archive_sha256=sha256(path),
        files={
            p.name: sha256(p) for p in root.glob("*.json") if p.name != "download.json"
        },
    ),
)
print(
    "Downloaded resource JSONs to",
    root,
    "; choose the English general+POS resource for senticvec-prepare.",
)
