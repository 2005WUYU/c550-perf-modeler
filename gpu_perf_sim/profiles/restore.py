"""Restore the small offline profiles without replacing local measurements."""
import gzip
from hashlib import sha256
from pathlib import Path

BASE = Path(__file__).resolve().parent


def restore() -> None:
    source = BASE / "snapshots"
    output = BASE / "metax"
    output.mkdir(exist_ok=True)
    for line in (source / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError(f"Unexpected profile name {name!r}")
        raw = gzip.decompress((source / (name + ".gz")).read_bytes())
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Snapshot checksum mismatch for {name}")
        path = output / name
        if path.exists():
            if path.read_bytes() != raw:
                raise FileExistsError(f"Local profile differs, preserved {path}")
            continue
        with path.open("xb") as stream:
            stream.write(raw)
        print(f"Restored {path.name}")


if __name__ == "__main__":
    restore()
