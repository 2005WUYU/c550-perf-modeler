"""Verify the frozen six-case CPU/GPU archive without launching kernels.

PYTHONPATH=src OPENBLAS_NUM_THREADS=4 python validation/plan_check/check_round3.py ARCHIVE
ARCHIVE contains live/ and precision/. Pass --output NEW_DIR to write a fresh
summary. Without it the two checked-in summaries must reproduce byte for byte.
"""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from gpu_perf_sim.validation.plan_check.diagnose import unpack
from gpu_perf_sim.validation.plan_check.evidence import check_report
from gpu_perf_sim.validation.plan_check.experiment import bf16_bits, inputs
from gpu_perf_sim.validation.plan_check.freeze import CASES, PROFILE, digest, encode, write_new
from mma_precision import atom_inputs, pack


DATA = Path(__file__).resolve().parent / "r3"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def check_probe(root, name):
    path = root / "precision" / (name + ".json")
    require(path.read_bytes() == (DATA / "precision" / path.name).read_bytes(), "probe archive changed")
    p = read(path)
    require(p["isa"]["source_verified"] and p["isa"]["verified"], "unverified probe")
    for run in p.get("runs", {"atom": p.get("run")}).values():
        require(run["device_sha256"] == p["isa"]["device_sha256"], "probe image mismatch")
    return p


def atom_check(root):
    p = check_probe(root, "atom")
    samples, a, b, c = atom_inputs()
    rows = p["rows"]
    require(p["repeat_identical"] and p["counts"]["mma"] == 1 and not p["counts"]["spill_ops"],
            "invalid atom evidence")
    require([tuple(r[:4]) for r in rows] == samples, "missing atom combinations")
    expected = a.astype("d") @ b.astype("d").swapaxes(1, 2) + c
    require(np.all(expected == np.array([r[4] for r in rows])[:, None, None]), "atom oracle")
    y = np.broadcast_to(np.array([r[5] for r in rows], dtype="f")[:, None, None], c.shape)
    require(digest(bf16_bits(a).tobytes()) == p["run"]["a_sha256"]
            and digest(bf16_bits(b).tobytes() + c.tobytes()) == p["run"]["b_sha256"]
            and digest(y.tobytes()) == p["run"]["output_sha256"], "atom SHA mismatch")
    residual = y[:240, 0, 0]
    require(np.all(np.abs(residual) == 2.0 ** -26), "unit cancellation residual")
    return dict(rows=len(rows), ordered_pairs=len(residual), positive=int(sum(residual > 0)),
                negative=int(sum(residual < 0)), abs_residual=2.0 ** -26,
                mismatches=sum(r[4] != r[5] for r in rows), pci=p["run"]["pci_bus_id"])


def precision_check(root, case):
    p = check_probe(root, case)
    d = CASES[case]
    m, n, k = d["m"], d["n"], d["k"]
    a, b, ref = inputs(case)
    x, w = unpack(a).reshape(m, k), unpack(b).reshape(n, k)
    require(k * 31**2 < 2**24 and digest(ref.tobytes()) == p["reference_sha256"], "reference")
    for key in ("signed", "consecutive"):
        run = p["runs"][key]
        for arr, operand in ((x, "a"), (w, "b")):
            require(run[operand + "_sha256"] == digest(pack(arr, interleave=key == "signed")),
                    "incorrect load order")
    # Each term is an integer multiple of 1/256. The sum of magnitudes
    # fits a 24-bit significand. Validate all four padded outputs separately.
    combined = np.zeros((m, n), dtype=np.float32)
    for i, j in [(1, 1), (-1, -1), (1, -1), (-1, 1)]:
        run = p["runs"][f"parts_{i}_{j}"]
        left, right = np.maximum(i * x, 0), np.maximum(j * w, 0)
        piece = left @ right.T
        padded = np.pad(piece, ((0, -m % 16), (0, -n % 16)))
        require(digest(pack(left)) == run["a_sha256"] and digest(pack(right)) == run["b_sha256"]
                and digest(padded.tobytes()) == run["output_sha256"], "sign component changed")
        combined += (i * j) * piece
    separate = p["separate_signs"]
    require(digest(combined.tobytes()) == separate["fp32_sha256"] == digest((x @ w.T).tobytes())
            and digest(bf16_bits(combined).tobytes()) == separate["bf16_sha256"] == p["reference_sha256"]
            and separate["fp32_mismatches"] == separate["bf16"]["mismatches"] == 0, "recomposition")
    return p


def rank(rows, scope):
    # No library substitution. A failed preflight never yields a timed plan.
    valid = [r for r in rows[:3] if r["status"] == "numeric_pass"]
    best = min(valid, key=lambda r: r[scope]["median_us"]) if valid else None
    pick = rows[0].get(scope, {}).get("median_us")
    winner = best[scope]["median_us"] if best else None
    return dict(pick_us=pick, fastest_slot=best["slot"] if best else None, fastest_us=winner,
                diagnostic_regret_pct=100 * (pick / winner - 1) if pick and winner else None,
                library_us=rows[3].get(scope, {}).get("median_us") if len(rows) == 4 else None)


def check_binary(folder, binary):
    require(read(folder / "compile.json") == binary, "compile metadata mismatch")
    for name, key in [("kernel.cuh", "source"), ("host.cu", "wrapper"), ("device.elf", "device"),
                      ("plan", "host")]:
        if key == "device" and not binary["device_sha256"]:
            continue
        if key == "host" and not (folder / name).exists():
            continue  # Public bundles may omit host executables.
        require(digest((folder / name).read_bytes()) == binary[key + "_sha256"], f"changed {name}")


def inspect(root, case, probe, csv_rows):
    folder = root / "live" / case
    raw = gzip.decompress((DATA / (case + ".json.gz")).read_bytes())
    pred = json.loads(raw)
    require(pred["args"] == CASES[case] and pred["profile_hash"] == digest(PROFILE.read_bytes()),
            "forecast environment")
    for rec in pred["records"]:
        require(digest(encode(rec["evaluated"]["plan"])) == rec["plan_hash"], "changed plan")
    report = read(folder / "report.json")
    sha = digest(raw)
    result = dict(forecast_sha256=sha, report_sha256=digest((folder / "report.json").read_bytes()))
    if probe:
        capture = read(folder / "capture.json")
        require(capture["forecast_sha256"] == sha and capture["original_device_sha256"]
                == report["rows"][0]["binary"]["device_sha256"], "trace provenance")
        require(capture["trace_device_sha256"] == digest((folder / "capture/device.elf").read_bytes()),
                "trace image")
        result["capture_sha256"] = digest((folder / "capture.json").read_bytes())
    for absolute in ([False, True] if probe else [False]):
        tag = "absolute_diagnostic" if absolute else "primary"
        current = read(folder / "absolute.json") if absolute else report
        pci, = check_report(current, pred, sha, absolute=absolute)
        if absolute:
            require(current["signed_report_sha256"] == result["report_sha256"]
                    and current["input_transform"] == "abs_both", "unpaired diagnostic")
            result["absolute_sha256"] = digest((folder / "absolute.json").read_bytes())
        rows = current["rows"]
        result[tag] = dict(pci=pci, **{scope: rank(rows, scope) for scope in ("rotate_all", "reuse")})
        if probe:
            trace = capture["observed"]["absolute" if absolute else "signed"]
            require(trace["output_sha256"] == rows[0]["preflight"]["output_sha256"]
                    and trace["different_after_rounding_capture"] == 0, "trace BF16")
            if not absolute:
                direct = probe["direct"]
                require(trace["captured_sha256"] == direct["fp32_sha256"]
                        and trace["fp32_mismatches"] == direct["fp32_mismatches"]
                        and trace["output_sha256"] == direct["bf16_sha256"]
                        and current["reference_sha256"] == probe["reference_sha256"], "FP32 replay")
                # diagnose counts raw BF16 bit differences, check_output compares values.
                # Finite BF16 encodings can agree numerically but differ in the sign of zero.
                result["bf16_bit_mismatches"] = trace["bf16_mismatches"]
                result["bf16_numeric_mismatches"] = direct["bf16"]["mismatches"]
                result["matched_signed_trace_sha256"] = trace["captured_sha256"]
        for i, row in enumerate(rows):
            binary = row["binary"]
            if absolute:
                require(binary == report["rows"][i]["binary"], "changed diagnostic binary")
            else:
                check_binary(folder / row["slot"], binary)
            pre = row["preflight"]
            out = pre["output_sha256"]
            ok = row["status"] == "numeric_pass"
            require(ok == (out == current["reference_sha256"])
                    and all(run["output_sha256"] == out for run in row["runs"]), "output SHA mismatch")
            match = None
            if probe and not absolute:
                matches = [k for k in ("direct", "consecutive") if probe[k]["bf16_sha256"] == out]
                match = ",".join(matches) or "neither"
                if i < 3:
                    require(match == "direct" and pre["numeric"] == probe["direct"]["bf16"], "BF16 replay")
            csv_rows.append(dict(case=case, scope=tag, role=row["role"], slot=row["slot"],
                status=row["status"], mismatches=pre["numeric"]["mismatches"],
                elements=pre["numeric"]["elements"], predicted_stream_us=row.get("predicted_us"),
                rotate_all_us=row.get("rotate_all", {}).get("median_us"),
                reuse_us=row.get("reuse", {}).get("median_us"), probe_match=match,
                plan_sha256=row.get("plan_hash"), device_sha256=binary["device_sha256"],
                host_sha256=binary["host_sha256"], output_sha256=out, reference_sha256=current["reference_sha256"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.archive
    probes = {n: precision_check(root, n + "_nt") for n in ("tail", "square")}
    rows, cases = [], {}
    for case in sorted(CASES):
        cases[case] = inspect(root, case, probes.get(case.split("_")[0]), rows)
    counts = {}
    for scope in ("primary", "absolute_diagnostic"):
        counts[scope] = {}
        for library in (False, True):
            subset = [r for r in rows if r["scope"] == scope and (r["role"] == "library") == library]
            counts[scope]["library" if library else "native"] = dict(
                passed=sum(r["status"] == "numeric_pass" for r in subset), total=len(subset))
    result = dict(cases=cases, counts=counts, atom=atom_check(root),
                  direct_native_bf16_matches=sum(r["probe_match"] == "direct" and r["role"] != "library" for r in rows),
                  direct_fp32_trace_matches=sum("matched_signed_trace_sha256" in c for c in cases.values()),
                  verified_padded_sign_products=4 * len(probes),
                  scope="SHA comparisons of recorded outputs. Timed ranks are diagnostic only. "
                        "Recombined sign products are a separate computation.")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for name, data in (("validation.json", encode(result)), ("measurements.csv", buf.getvalue().encode())):
        if args.output:
            args.output.mkdir(exist_ok=True, parents=True)
            write_new(args.output / name, data)
        else:
            require((DATA / name).read_bytes() == data, f"changed {name}")
    print(counts)


if __name__ == "__main__":
    main()
