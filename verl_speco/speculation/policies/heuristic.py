# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
def dynamic_k_schedule(requests: int, capacity: int, k: int) -> list[list[int]]:
    """Cover engine capacity with contiguous ranges, merging equal budgets."""
    if min(requests, capacity, k) < 1:
        raise ValueError("requests, capacity and K must be positive")
    reference = min(requests, capacity)
    tiers = (
        (max(1, reference // 10), k),
        (max(1, reference * 2 // 5), (3 * k + 3) // 4),
        (capacity, (k + 1) // 2),
    )
    rows: list[list[int]] = []
    start = 1
    for end, budget in tiers:
        if end < start:
            continue
        if rows and rows[-1][2] == budget:
            rows[-1][1] = end
        else:
            rows.append([start, end, budget])
        start = end + 1
    return rows
