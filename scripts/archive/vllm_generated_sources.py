"""Collect readable generated code and its original cache paths for a vLLM run."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


def collect(cache, archive):
    seen = {}
    manifest = []
    with tarfile.open(archive, "w:gz", compresslevel=3) as bundle:
        for path in sorted(cache.rglob("*")):
            if path.suffix not in (".py", ".ttir", ".ttgir", ".json") or not path.is_file():
                continue
            body = path.read_bytes()
            digest = hashlib.sha256(body).hexdigest()
            if digest not in seen:
                name = f"sources/{digest[:16]}-{path.name}"
                info = tarfile.TarInfo(name)
                info.size = len(body)
                bundle.addfile(info, io.BytesIO(body))
                seen[digest] = name
            manifest.append({"path": str(path.relative_to(cache)), "source": seen[digest], "sha256": digest})
        index = json.dumps(manifest, indent=2).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(index)
        bundle.addfile(info, io.BytesIO(index))
    print(f"{len(manifest)} original paths, {len(seen)} distinct files, {archive.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    collect(args.cache, args.archive)
