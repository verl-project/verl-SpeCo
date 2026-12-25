# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
def dynamic_k_schedule(requests: int, capacity: int, k: int) -> list[list[int]]:
    """Start every batch at maximum K until measured trials justify a change."""
    if min(requests, capacity, k) < 1:
        raise ValueError("requests, capacity and K must be positive")
    return [[1, capacity, k]]
