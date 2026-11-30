"""Compare per-contract forecasts against the same reference in both rounds."""

from collections import defaultdict
from statistics import median


def under_limit(predicted, reference):
    return predicted is not None and reference is not None and reference > 0 and abs(predicted - reference) / reference * 100 <= 15


def compare_pools(previous_rows, current_rows):
    previous = {row["id"]: row for row in previous_rows}
    if previous.keys() != {row["id"] for row in current_rows}:
        raise ValueError("Pool comparison requires the same contract IDs")
    groups = defaultdict(list)
    for row in current_rows:
        groups[row["op"]].append(row)

    def scores(rows, ref_key):
        before = after = entered = exited = changed_ref = missing = 0
        errors = []
        for row in rows:
            old = previous[row["id"]]
            reference = row[ref_key]
            changed_ref += old[ref_key] != reference
            old_hit = under_limit(old["current_us"], reference)
            new_hit = under_limit(row["current_us"], reference)
            before += old_hit
            after += new_hit
            entered += new_hit and not old_hit
            exited += old_hit and not new_hit
            missing += row["current_us"] is None
            if reference is not None and reference > 0 and row["current_us"] is not None:
                errors.append(abs(row["current_us"] - reference))
        return dict(total=len(rows), calls=sum(r["calls"] for r in rows), previous=before, current=after,
                    entered=entered, exited=exited, retained=before-exited, unpriced=missing,
                    changed_references=changed_ref, median_abs_us=median(errors) if errors else None)

    return {key: dict(overall=scores(current_rows, ref), operators={op:scores(group,ref) for op,group in sorted(groups.items())})
            for key,ref in (("native","native_us"),("fixed","fixed_reference_us"))}
