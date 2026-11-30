"""Fit cache-line issue from two pitches of an independent BSM panel microprobe."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "build/operator_evidence/gemm-pipeline-residual-98955-stride-probe.json.gz"
PROFILE = ROOT / "profiles/c550_operator_profile.json"


def slope(row):
    t = row["timings"]
    return (t["96"]["median_us"] - t["8"]["median_us"]) * 1000 / (96 - 8)


def calibration(rows, source):
    # In this anchor, each 128-byte row initially occupies one cache line.
    # Advancing row starts in 16-byte increments splits 7/8 of the 48 rows.
    by_waves = {}
    for threads in (256, 512):
        paired = {r["row_pitch_extra_vectors"]: r for r in rows
                  if r["width"] == 64 and r["threads"] == threads and r["groups"] == [8,13] and r["period"]==2}
        extra = 48 * (1 - 16/128)
        by_waves[str(threads//64)] = (slope(paired[1]) - slope(paired[0])) / extra
    return dict(source=str(source.relative_to(ROOT)), sha256=sha256(source.read_bytes()).hexdigest(),
                grid_ctas=104, wave_size=64, line_bytes=128, bytes_per_lane=16,
                ns_per_extra_line_by_cta_waves=by_waves,
                calibration="Two resident panel slots; group depth and wait cadence recorded with the trace. "
                            "32 and 16 rows, each 128B. "
                            "Use periods of two panels with either aligned rows or 16B extra pitch. "
                            "Two endpoint depths 8/96. Other pitches, widths, topologies and depth 40 are held out.")


if __name__=="__main__":
    data = json.loads(PROFILE.read_bytes())
    curves = {}
    for group, source in ((2, EVIDENCE), (1, EVIDENCE.with_name(EVIDENCE.name.replace("stride-probe","rolling-probe")))):
        with gzip.open(source) as stream:
            curves[str(group)] = calibration(json.load(stream)["records"], source)
    data["compute"]["matrix_load_issue"]["bsm_panel_line_service"] = curves
    PROFILE.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
