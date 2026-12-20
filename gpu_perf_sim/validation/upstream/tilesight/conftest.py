"""Keep the unmodified upstream suite out of ordinary project collection."""
from pathlib import Path

HERE = Path(__file__).resolve().parent

if Path.cwd().resolve() != HERE:
    collect_ignore = ["tests"]
else:
    from tilesight.modeling._pipeline import periodic_schedule

    if not Path(periodic_schedule.__file__).resolve().is_relative_to(HERE):
        raise ImportError("A different TileSight installation is shadowing the local snapshot")
