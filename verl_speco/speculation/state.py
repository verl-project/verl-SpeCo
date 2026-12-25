# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from dataclasses import dataclass, field


@dataclass
class FeedbackState:
    # Per worker incarnation. A restarted engine can start its sequence at zero.
    cursors: dict[str, int] = field(default_factory=dict)
    latest: dict = field(default_factory=dict)
