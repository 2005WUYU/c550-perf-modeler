"""Resolve decode graph bodies from a compile-enabled, graph-disabled instrumented run."""

from collections import defaultdict
from functools import lru_cache


def geometry(event):
    a = event["args"]
    return event["name"], tuple(a["grid"]), tuple(a["block"]), a["shared memory"]


def step_sequences(events, calls, launch_owners):
    calls_by_launch, _ = launch_owners(events, calls)
    # Include untagged generated kernels between the observed ATen operations.
    labels = {}
    decorated = []
    for event in events:
        if event.get("cat") == "user_annotation" and event["name"].startswith("execute_"):
            label = "step/" + str(event["ts"])
            labels[label] = event["name"]
            decorated.append(dict(event, name=label))
        else:
            decorated.append(event)
    steps_by_launch, _ = launch_owners(decorated, labels)
    steps = defaultdict(list)
    for e in sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]):
        cid = e["args"].get("correlation")
        step = steps_by_launch.get(cid)
        if step is not None:
            steps[step].append((geometry(e), calls_by_launch.get(cid)))
    return list(steps.values())


def match_decode_graphs(native, templates, calls, launch_owners):
    """Require every symbol in order and every attributed launch geometry to agree."""
    _, graph = launch_owners(native, {})
    groups = defaultdict(list)
    for e in native:
        if e.get("cat") == "kernel" and e["args"].get("correlation") in graph:
            groups[e["args"]["correlation"]].append(e)
    for group in groups.values():
        group.sort(key=lambda e: e["ts"])

    @lru_cache(maxsize=None)
    def match(keys):
        variants = {}
        for sequence in templates:
            slots = len(sequence) - len(keys) + 1
            for index in range(slots):
                if (
                    sequence[index][0][0] != keys[0][0]
                    or sequence[index + len(keys) - 1][0][0] != keys[-1][0]
                ):
                    continue
                part = sequence[index : index + len(keys)]
                if all(
                    key[0] == geom[0] and (not marker or key == geom)
                    for key, (geom, marker) in zip(keys, part)
                ):
                    markers = [m for _, m in part]
                    identity = tuple(calls[m][0] if m else None for m in markers)
                    variants[identity] = markers
        if not variants:
            return []
        # The shape alone cannot identify a varying paged cache contract.
        cases = list(variants.values())
        return [
            col[0] if len({calls[m][0] if m else None for m in col}) == 1 else None for col in zip(*cases)
        ]

    assigned, synthetic = {}, {}
    matches = 0
    for launch, group in groups.items():
        found = match(tuple(geometry(e) for e in group))
        if not found:
            continue
        matches += 1

        # One diagnostic marker is a template; instantiate a separate invocation for
        # each graph launch, including its parent chain, so its price is charged once.
        def instantiate(marker):
            while marker:
                alias = f"graph/{launch}/{marker}"
                if alias in synthetic:
                    break
                key, op, parent = calls[marker]
                synthetic[alias] = (key, op, f"graph/{launch}/{parent}" if parent else None)
                marker = parent

        for e, m in zip(group, found):
            if m:
                instantiate(m)
                assigned[id(e)] = f"graph/{launch}/{m}"
    return (
        assigned,
        synthetic,
        {
            "graph_launches": len(groups),
            "matched_complete_graphs": matches,
            "graph_kernels_with_contract": len(assigned),
            "template_lengths": sorted({len(t) for t in templates}),
        },
    )
