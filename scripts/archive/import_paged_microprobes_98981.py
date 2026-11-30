"""Import Step 2 independent synthetic microprobes into profiles/c550_operator_profile.json."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from perf_modeler.schemas.profile_schema import HardwareProfile

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "profiles/c550_operator_profile.json"
LONG_PATH = ROOT / "build/operator_evidence/paged-orthogonal-service-98981-long-trains.json.gz"
FOLD_PATH = ROOT / "build/operator_evidence/paged-orthogonal-service-98981-fold-channels.json.gz"


def build_chain_table(long_bytes: bytes) -> dict:
    payload = json.loads(gzip.decompress(long_bytes))
    by_gw = {(row["grid"], row["waves"]): row["device_samples_us"] for row in payload["cases"]}
    grids = sorted({row["grid"] for row in payload["cases"]})
    waves = sorted({row["waves"] for row in payload["cases"]})
    first_reads = [0, 2, 8, 24, 48, 96, 192]
    second_reads = [0, 2, 6, 16, 32]

    def table_for(kinds):
        arr = []
        for g in grids:
            wg = []
            for w in waves:
                samples = by_gw[(g, w)]
                base = median(samples["0,0,linear"])
                ag = []
                for a in first_reads:
                    bg = []
                    for b in second_reads:
                        val = min(median(samples[f"{a},{b},{k}"]) for k in kinds)
                        bg.append(round(max(0.0, val - base), 6))
                    ag.append(bg)
                wg.append(ag)
            arr.append(wg)
        return arr

    return {
        "source": str(LONG_PATH.relative_to(ROOT)),
        "sha256": hashlib.sha256(long_bytes).hexdigest(),
        "lane_bytes": 16,
        "grid": grids,
        "waves": waves,
        "first_reads": first_reads,
        "second_reads": second_reads,
        "compile_time_block_geometry": True,
        "scope": (
            "One sparse wave output. Extended [0..192] x [0..32] hot 16B BF16 dependent stream "
            "microprobe covering both SMEM-cached (incremental_us) and direct global page-table "
            "lookup (linked_incremental_us) variants, minus same-grid zero-work linear baseline."
        ),
        "incremental_us": table_for(("linked", "preloaded", "cached", "cached_preloaded")),
        "linked_incremental_us": table_for(("linked", "preloaded")),
    }


def build_fold_table(fold_bytes: bytes) -> dict:
    payload = json.loads(gzip.decompress(fold_bytes))
    rows = payload["cases"]
    grids = sorted({row["grid"] for row in rows})
    lanes = sorted({row["lanes"] for row in rows})
    waves = sorted({row["waves"] for row in rows})
    items = sorted({row["items"] for row in rows})
    channels = sorted({row["channels"] for row in rows})
    lookup = {
        (row["grid"], row["lanes"], row["waves"], row["items"], row["channels"], row["exchange"]): row["us"]
        for row in rows
    }

    def grid_5d(exchange: bool):
        return [
            [
                [
                    [
                        [
                            round(max(0.0, lookup[(g, l, w, it, ch, exchange)]), 6)
                            for ch in channels
                        ]
                        for it in items
                    ]
                    for w in waves
                ]
                for l in lanes
            ]
            for g in grids
        ]

    return {
        "source": str(FOLD_PATH.relative_to(ROOT)),
        "sha256": hashlib.sha256(fold_bytes).hexdigest(),
        "grid": grids,
        "lanes": lanes,
        "waves": waves,
        "items": items,
        "channels": channels,
        "scope": (
            "Independent two-axis FP32 orthogonal reduction and CTA shared-memory collective "
            "microprobe (exchange_us with warp/CTA exchange vs local_us without exchange)."
        ),
        "exchange_us": grid_5d(True),
        "local_us": grid_5d(False),
    }


def main():
    long_bytes = LONG_PATH.read_bytes()
    fold_bytes = FOLD_PATH.read_bytes()
    profile = json.loads(PROFILE_PATH.read_text())
    ml = profile["compute"]["matrix_load_issue"]
    ml["short_indexed_operand_chain"] = build_chain_table(long_bytes)
    ml["orthogonal_fold"] = build_fold_table(fold_bytes)
    PROFILE_PATH.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n")
    loaded = HardwareProfile.load_json(str(PROFILE_PATH))
    print("Updated", PROFILE_PATH, "profile_id=", loaded.profile_id)
    print("chain sha256:", ml["short_indexed_operand_chain"]["sha256"])
    print("fold sha256:", ml["orthogonal_fold"]["sha256"])


if __name__ == "__main__":
    main()
