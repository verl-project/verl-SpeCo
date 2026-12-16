# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Data-pipeline robustness fixtures from the Phase 1 data batch."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from verl_speco.data.preprocessing import (  # noqa: E402
    _parse_tool_column,
    build_eagle3_dataset,
    preprocess_conversations,
)
from verl_speco.data.template import TEMPLATE_REGISTRY  # noqa: E402


class _ChatTokenizer:
    pad_token_id = None
    unk_token_id = 0
    bos_token = ""
    chat_template = "dummy"
    truncation_side = "right"

    def __init__(self) -> None:
        self.template_kwargs: dict = {}

    def encode(self, text, add_special_tokens=False, truncation=True, max_length=None):
        ids = [ord(char) % 251 for char in text]
        return ids[:max_length] if truncation and max_length is not None else ids

    def __call__(
        self,
        text,
        max_length=None,
        truncation=True,
        return_tensors=None,
        add_special_tokens=False,
        **kwargs,
    ):
        return types.SimpleNamespace(
            input_ids=torch.tensor(
                [self.encode(text, max_length=max_length)], dtype=torch.long
            )
        )

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
        tools=None,
        add_special_tokens=True,
        **kwargs,
    ):
        self.template_kwargs = dict(kwargs)
        parts = []
        for message in messages:
            role = message["role"]
            content = message.get("content", "")
            if role in ("system", "developer"):
                parts.append(content)
            elif role == "user":
                parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
            elif role == "assistant":
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        return "".join(parts)


def test_parse_tool_column_accepts_native_lists_and_json_strings() -> None:
    native = [{"type": "function", "function": {"name": "lookup"}}]
    parsed = _parse_tool_column(
        [native, '[{"type": "function", "function": {"name": "search"}}]', None],
        3,
    )

    assert parsed[0] == native
    assert parsed[1][0]["function"]["name"] == "search"
    assert parsed[2] == []


def test_parse_tool_column_handles_invalid_json_and_unexpected_types() -> None:
    with pytest.warns(UserWarning):
        parsed = _parse_tool_column(
            ['{"not": "a list"}', "not json", 123, ("tuple",)],
            4,
        )
    assert parsed == [[], [], [], []]


def test_none_template_kwargs_are_filtered() -> None:
    tokenizer = _ChatTokenizer()
    template = TEMPLATE_REGISTRY.get("qwen")
    results = preprocess_conversations(
        tokenizer,
        [
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
        ],
        template,
        max_length=128,
        extra_column=[1],
        null_column=[None],
    )

    assert len(results["input_ids"]) == 1
    assert tokenizer.template_kwargs["extra_column"] == 1
    assert "null_column" not in tokenizer.template_kwargs


def test_left_truncation_is_rejected() -> None:
    tokenizer = _ChatTokenizer()
    tokenizer.truncation_side = "left"
    with pytest.raises(ValueError, match="truncation_side='right'"):
        preprocess_conversations(
            tokenizer,
            [[{"role": "user", "content": "hi"}]],
            TEMPLATE_REGISTRY.get("qwen"),
            max_length=128,
        )


def test_empty_conversations_are_skipped() -> None:
    tokenizer = _ChatTokenizer()
    results = preprocess_conversations(
        tokenizer,
        [None, []],
        TEMPLATE_REGISTRY.get("qwen"),
        max_length=128,
    )
    assert results["input_ids"] == []


def test_default_tools_processes_all_conversations() -> None:
    tokenizer = _ChatTokenizer()
    results = preprocess_conversations(
        tokenizer,
        [
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
            [
                {"role": "user", "content": "bye"},
                {"role": "assistant", "content": "goodbye"},
            ],
        ],
        TEMPLATE_REGISTRY.get("qwen"),
        max_length=128,
    )

    assert len(results["input_ids"]) == 2
    assert len(results["loss_mask"]) == 2
    assert len(results["attention_mask"]) == 2


@pytest.mark.parametrize("tools", [[[]], [[], [], []]])
def test_explicit_tools_length_mismatch_is_rejected(tools) -> None:
    tokenizer = _ChatTokenizer()
    conversations = [
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        [
            {"role": "user", "content": "bye"},
            {"role": "assistant", "content": "goodbye"},
        ],
    ]
    with pytest.raises(ValueError, match="tools length"):
        preprocess_conversations(
            tokenizer,
            conversations,
            TEMPLATE_REGISTRY.get("qwen"),
            max_length=128,
            tools=tools,
        )


@pytest.mark.parametrize(
    "conversation,tool",
    [
        (
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
            [{"type": "function", "function": {"name": "lookup"}}],
        ),
        (
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "calling",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                },
            ],
            None,
        ),
        (
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "calling"},
                {"role": "tool", "content": "tool result"},
            ],
            None,
        ),
    ],
)
def test_fallback_rendering_skips_tool_semantics(conversation, tool) -> None:
    from verl_speco.data.parse import GeneralParser

    tokenizer = _ChatTokenizer()
    tokenizer.chat_template = None
    parser = GeneralParser(tokenizer, TEMPLATE_REGISTRY.get("qwen"))

    with pytest.warns(UserWarning, match="tool"):
        parsed = parser.parse(
            conversation,
            max_length=256,
            tool=tool or [],
        )
    assert parsed is None


def test_fallback_rendering_skips_reasoning_content() -> None:
    from verl_speco.data.parse import ThinkingParser

    tokenizer = _ChatTokenizer()
    tokenizer.chat_template = None
    parser = ThinkingParser(tokenizer, TEMPLATE_REGISTRY.get("qwen3-thinking"))

    with pytest.warns(UserWarning, match="reasoning_content"):
        parsed = parser.parse(
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "reasoning_content": "hidden reasoning",
                    "content": "hello",
                },
            ],
            max_length=256,
        )
    assert parsed is None


def test_fallback_rendering_skips_reasoning_content_for_general_parser() -> None:
    from verl_speco.data.parse import GeneralParser

    tokenizer = _ChatTokenizer()
    tokenizer.chat_template = None
    parser = GeneralParser(tokenizer, TEMPLATE_REGISTRY.get("qwen"))

    with pytest.warns(UserWarning, match="reasoning_content"):
        parsed = parser.parse(
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "reasoning_content": "hidden reasoning",
                    "content": "hello",
                },
            ],
            max_length=256,
        )
    assert parsed is None


def test_fallback_rendering_ignores_dropped_reasoning_turn() -> None:
    from verl_speco.data.parse import GeneralParser

    tokenizer = _ChatTokenizer()
    tokenizer.chat_template = None
    parser = GeneralParser(tokenizer, TEMPLATE_REGISTRY.get("qwen"))

    with pytest.warns(UserWarning, match="fallback rendering"):
        parsed = parser.parse(
            [
                {
                    "role": "assistant",
                    "reasoning_content": "dropped reasoning",
                    "content": "preemptive answer",
                },
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
            max_length=256,
        )
    assert parsed is not None
    _, loss_mask = parsed
    assert int(loss_mask.sum().item()) > 0


def test_fallback_rendering_still_handles_plain_conversations() -> None:
    from verl_speco.data.parse import GeneralParser

    tokenizer = _ChatTokenizer()
    tokenizer.chat_template = None
    parser = GeneralParser(tokenizer, TEMPLATE_REGISTRY.get("qwen"))

    with pytest.warns(UserWarning, match="fallback rendering"):
        parsed = parser.parse(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
            max_length=256,
        )
    assert parsed is not None
    input_ids, loss_mask = parsed
    assert len(input_ids) > 0
    assert int(loss_mask.sum().item()) > 0


def test_preformatted_dataset_ignores_native_tools_column() -> None:
    from datasets import Dataset

    tokenizer = _ChatTokenizer()
    text = "<|im_start|>assistant\nhello<|im_end|>"
    processed = build_eagle3_dataset(
        Dataset.from_dict(
            {
                "text": [text],
                "tools": [[{"type": "function", "function": {"name": "lookup"}}]],
            }
        ),
        tokenizer,
        chat_template="qwen",
        max_length=64,
        num_proc=1,
        is_preformatted=True,
    )
    plain = build_eagle3_dataset(
        Dataset.from_dict({"text": [text]}),
        tokenizer,
        chat_template="qwen",
        max_length=64,
        num_proc=1,
        is_preformatted=True,
    )

    assert len(processed) == 1
    assert torch.equal(processed[0]["input_ids"], plain[0]["input_ids"])
    assert torch.equal(processed[0]["loss_mask"], plain[0]["loss_mask"])


def test_preformatted_dataset_ignores_reserved_metadata_columns() -> None:
    from datasets import Dataset

    tokenizer = _ChatTokenizer()
    dataset = Dataset.from_dict(
        {
            "text": ["<|im_start|>assistant\nhello<|im_end|>"],
            "conversations": ["unused legacy column"],
            "id": ["metadata"],
            "max_length": [16],
            "chat_template": ["metadata"],
            "tokenizer": ["metadata"],
            "preformatted": [False],
            "tool": ["metadata"],
            "add_special_tokens": [False],
        }
    )

    processed = build_eagle3_dataset(
        dataset,
        tokenizer,
        chat_template="qwen",
        max_length=64,
        num_proc=1,
        is_preformatted=True,
    )

    assert len(processed) == 1
    assert len(processed[0]["input_ids"]) > 0


def test_conversation_dataset_filters_reserved_metadata_columns() -> None:
    from datasets import Dataset

    tokenizer = _ChatTokenizer()
    dataset = Dataset.from_dict(
        {
            "conversations": [
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]
            ],
            "max_length": [16],
            "chat_template": ["metadata"],
            "tokenizer": ["metadata"],
            "preformatted": [False],
            "tool": ["metadata"],
            "add_special_tokens": [True],
            "extra_column": [7],
        }
    )

    processed = build_eagle3_dataset(
        dataset,
        tokenizer,
        chat_template="qwen3-thinking",
        max_length=128,
        num_proc=None,
        is_preformatted=False,
    )

    assert len(processed) == 1
    assert tokenizer.template_kwargs["extra_column"] == 7
    for reserved in (
        "max_length",
        "chat_template",
        "tokenizer",
        "preformatted",
        "tool",
        "add_special_tokens",
    ):
        assert reserved not in tokenizer.template_kwargs


class _OffsetTokenizer:
    pad_token_id = None
    unk_token_id = 0

    def __call__(
        self,
        text,
        return_offsets_mapping=False,
        max_length=None,
        truncation=True,
        return_tensors=None,
        add_special_tokens=False,
        **kwargs,
    ):
        chars = list(text)
        if truncation and max_length is not None:
            chars = chars[:max_length]
        ids = [ord(char) % 251 for char in chars]
        return types.SimpleNamespace(
            input_ids=torch.tensor([ids], dtype=torch.long),
            offset_mapping=[[(i, i + 1) for i in range(len(chars))]],
        )


def test_harmony_parser_skips_conversation_without_user_turn() -> None:
    from verl_speco.data.parse import HarmonyParser

    parser = HarmonyParser(_OffsetTokenizer(), TEMPLATE_REGISTRY.get("gpt-oss"))
    assert (
        parser.parse(
            [
                {"role": "system", "content": "policy"},
                {"role": "assistant_final", "content": "answer"},
            ],
            max_length=512,
        )
        is None
    )

    parsed = parser.parse(
        [
            {"role": "user", "content": "question"},
            {"role": "assistant_final", "content": "answer"},
        ],
        max_length=512,
    )
    assert parsed is not None
    _, loss_mask = parsed
    assert int(loss_mask.sum().item()) > 0
