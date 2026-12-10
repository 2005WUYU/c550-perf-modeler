"""Build paired index distributions strictly after source forecasts have been saved."""


def inputs(torch, contract, seed, distribution):
    data = {}
    ordinary = torch.Generator().manual_seed(seed)
    for name, signature in contract["inputs"].items():
        if signature["dtype"] != "int64":
            data[name] = torch.randn(signature["shape"], generator=ordinary)
            continue
        second = name == "position_ids"
        table = "position_table" if second else "table"
        limit = contract["inputs"][table]["shape"][0]
        count, = signature["shape"]
        generator = torch.Generator().manual_seed(seed + 1 + int(second))
        candidates = torch.randperm(limit, generator=generator)
        if distribution == "permuted":
            ids = candidates[torch.arange(count) % limit]
        elif distribution == "hot8":
            ids = candidates[torch.randint(min(8, limit), (count,), generator=generator)]
        elif distribution == "run":
            ids = (torch.arange(count) + candidates[0]) % limit
        else:
            raise ValueError(f"Unrecognized address distribution {distribution}")
        data[name] = ids
    return data


def observed_ids(data):
    counts = {}
    for name, values in data.items():
        if name in ("ids", "position_ids"):
            keys, frequency = values.unique(return_counts=True)
            counts[name] = {"lookups": values.numel(), "distinct": keys.numel(), "max_frequency": int(frequency.max())}
    return counts
