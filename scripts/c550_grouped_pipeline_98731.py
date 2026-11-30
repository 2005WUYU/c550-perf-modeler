"""Use a real group of pending K panels per producer wait in a two-bank shared-memory ring."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from c550_pipeline_98731 import EVIDENCE, ROUND, capture, native_config, render

TAG = ROUND + "-grouped"


def panel_variant(config, *, accumulation=None, wait_between=None, padded_k=None, packed_k=None):
    """Set optional grouped-panel template arguments, preserving other chosen policies."""
    values = list(config)
    for index, override in enumerate((accumulation, wait_between, padded_k, packed_k), start=23):
        if override is not None:
            values.extend([0] * (index + 1 - len(values)))
            values[index] = int(override)
    return values


def render_grouped(source):
    text = render(source)
    text = text.replace(
        "bool FenceAfterPrefetch = false>",
        "bool FenceAfterPrefetch = false, int PanelGroup = 1, int OwnerRows = 0, "
        "bool StaticEdge = false, int AccumulationMode = MatrixCarry, bool WaitBetweenPanelLoads = false, "
        "bool ConsumePaddedK = false, bool PackedK = false>"
    )
    text = text.replace("constexpr int owner_rows = 0;", "constexpr int owner_rows = OwnerRows;")
    text = text.replace("constexpr bool specialize_edge = false;", "constexpr bool specialize_edge = StaticEdge;")
    text = text.replace("constexpr int accumulation_mode = MatrixCarry;", "constexpr int accumulation_mode = AccumulationMode;")
    scalar = "            if constexpr (owner_rows > 0) {"
    packed = """            if constexpr (PackedK) {
                constexpr int period = owner_rows ? local_columns : cn / gcd_positive(cn, waves);
                consume_packed_fragments<TK, Xor, cn, period, accumulation_mode>(
                    a, b, lane, panel_depth, fragment_index, needs_mma, accum, rounding_errors);
            } else if constexpr (owner_rows > 0) {"""
    text = text.replace(scalar, packed)
    start = text.index("        for (int preload")
    body = text.index("            const Word* a = panels +", start)
    stop = text.index("            if constexpr (PingPong && Stages > 1)", body)
    after = text.index("\n    }\n    // End of the K reduction", stop)
    # Reuse the same operand indexing, MMA order and accumulators as the rolling control.
    # While bank B fills, the MMA reads bank A. The CTA rendezvous at the next group
    # boundary lets all owners finish consuming A before its slots are reused.
    branch = """        if constexpr (PanelGroup > 1) {
            static_assert((Stages == PanelGroup || Stages == 2 * PanelGroup)
                          && !PingPong && !FenceAfterPrefetch);
            constexpr bool two_banks = Stages == 2 * PanelGroup;
            if constexpr (two_banks) {
                for (int part = 0; part < PanelGroup && part < trips; ++part) load(part);
            }
            for (int first = 0; first < trips; first += PanelGroup) {
                if constexpr (!two_banks) {
                    // All consumers must retire the old fragments before any wave overwrites them.
                    if (first != 0) __syncthreads();
                    #pragma unroll
                    for (int part = 0; part < PanelGroup; ++part) {
                        if (first + part < trips) load(first + part);
                        // The matched control drains earlier global requests but keeps
                        // the same CTA rendezvous and source/destination addresses.
                        if constexpr (WaitBetweenPanelLoads) {
                            if (part + 1 < PanelGroup && first + part + 1 < trips)
                                __builtin_mxc_arrive(64);
                        }
                    }
                }
                __builtin_mxc_arrive(64);
                __syncthreads();
                if constexpr (two_banks) {
                    #pragma unroll
                    for (int part = 0; part < PanelGroup; ++part) {
                        int future = first + PanelGroup + part;
                        if (future < trips) load(future);
                    }
                }
                #pragma unroll
                for (int part = 0; part < PanelGroup; ++part) {
                    const int trip = first + part;
                    if (trip >= trips) break;
"""
    return (
        text[:start]
        + branch
        + text[body:stop]
        + """
                }
            }
        } else {
"""
        + text[start:after]
        + "\n        }"
        + text[after:]
    )


def plans():
    original = json.loads((EVIDENCE / f"{ROUND}-plans.json").read_bytes())
    signed = EVIDENCE / f"{ROUND}-grouped.json"
    forecast = json.loads(signed.read_bytes())
    for case, selected in zip(original["cases"], forecast["cases"], strict=True):
        m, n, k = case["dims"]
        large = case["programs"]["large_four"]
        initial = case["programs"]["initial_selection"]
        strategy = selected["report"]["selected"]["strategy"]
        chosen = native_config(strategy, (1, m, n, k)) + [
            1,
            strategy["pipeline_stages"] - 1,
            0,
            strategy.get("panel_group_size") or 1,
        ]
        programs = {"four_rolling": [*large, 1], "four_grouped": [*large, 2]}
        if chosen != [*initial, 1]:
            programs.update(initial_selection=[*initial, 1], reselected=chosen)
        case["programs"] = programs
        case["reselected_body_us"] = selected["report"]["device_body_us"]
    original.update(
        created_at=datetime.now(timezone.utc).isoformat(),
        public_sha256=sha256(signed.read_bytes()).hexdigest(),
    )
    return original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "capture"))
    parser.add_argument("--plan", type=Path, default=EVIDENCE / f"{TAG}-plans.json")
    parser.add_argument("--out", type=Path, default=Path(f"{TAG}-raw.json.gz"))
    args = parser.parse_args()
    if args.action == "plan":
        args.plan.write_text(json.dumps(plans(), indent=2) + "\n")
    else:
        capture(args.plan, args.out, emit_source=render_grouped, tag=TAG)
