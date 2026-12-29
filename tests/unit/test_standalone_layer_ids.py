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

import pytest

from verl_speco.standalone_layer_ids import (
    normalize_standalone_layer_ids,
    resolve_checkpoint_layer_ids,
)


@pytest.mark.parametrize(
    "algorithm", ["DSPARK", "DFLASH", "DFLASH2", "DOMINO", "LILICORR"]
)
def test_dflash_family_maps_decoder_ids_to_vllm_output_ids(algorithm) -> None:
    assert normalize_standalone_layer_ids(algorithm, [0, 8, 16], None) == (
        (0, 8, 16),
        (1, 9, 17),
    )
    assert normalize_standalone_layer_ids(algorithm, None, [1, 9, 17]) == (
        (0, 8, 16),
        (1, 9, 17),
    )


def test_eagle3_keeps_training_and_vllm_ids_identical() -> None:
    assert normalize_standalone_layer_ids("EAGLE3", [1, 9, 17], None) == (
        (1, 9, 17),
        (1, 9, 17),
    )
    assert normalize_standalone_layer_ids("EAGLE3", None, [1, 9, 17]) == (
        (1, 9, 17),
        (1, 9, 17),
    )


def test_layer_id_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="algorithm convention"):
        normalize_standalone_layer_ids("DSPARK", [0, 8], [1, 10])


def test_duplicate_layer_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        normalize_standalone_layer_ids("DSPARK", [0, 8, 8], None)
    with pytest.raises(ValueError, match="duplicate"):
        normalize_standalone_layer_ids("DSPARK", None, [1, 9, 9])


def test_negative_layer_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        normalize_standalone_layer_ids("DSPARK", [0, -1], None)
    with pytest.raises(ValueError, match="positive"):
        normalize_standalone_layer_ids("DSPARK", None, [0, 9])


def test_target_layer_id_upper_bound_uses_decoder_ids() -> None:
    assert normalize_standalone_layer_ids(
        "DFLASH", [0, 35], None, num_hidden_layers=36
    ) == ((0, 35), (1, 36))
    assert normalize_standalone_layer_ids(
        "DFLASH", None, [1, 36], num_hidden_layers=36
    ) == ((0, 35), (1, 36))
    with pytest.raises(ValueError, match="<= 35"):
        normalize_standalone_layer_ids(
            "DFLASH", [0, 36], None, num_hidden_layers=36
        )
    with pytest.raises(ValueError, match="<= 35"):
        normalize_standalone_layer_ids(
            "DFLASH", None, [1, 37], num_hidden_layers=36
        )


def test_eagle3_keeps_target_vllm_output_ids_at_the_final_layer() -> None:
    assert normalize_standalone_layer_ids(
        "EAGLE3", [1, 36], None, num_hidden_layers=36
    ) == ((1, 36), (1, 36))
    with pytest.raises(ValueError, match="<= 36"):
        normalize_standalone_layer_ids(
            "EAGLE3", [1, 37], None, num_hidden_layers=36
        )


@pytest.mark.parametrize(
    "field", ("aux_hidden_state_layer_ids", "eagle_aux_hidden_state_layer_ids")
)
def test_checkpoint_output_aliases_convert_to_decoder_ids(field) -> None:
    resolved = resolve_checkpoint_layer_ids(
        {field: [2, 6]}, num_hidden_layers=8
    )

    assert resolved is not None
    assert resolved.decoder_ids == (1, 5)
    assert resolved.output_indexed is True


def test_checkpoint_decoder_field_migrates_legacy_output_indices() -> None:
    resolved = resolve_checkpoint_layer_ids(
        {"target_layer_ids": [6, 8]}, num_hidden_layers=8
    )

    assert resolved is not None
    assert resolved.decoder_ids == (5, 7)
    assert resolved.legacy_migrated is True


def test_checkpoint_nested_child_and_output_alias_precedence() -> None:
    resolved = resolve_checkpoint_layer_ids(
        {
            "target_layer_ids": [1, 5],
            "aux_hidden_state_layer_ids": [2, 6],
            "dsv4_dspark_config": {"target_layer_ids": [1, 5]},
        },
        num_hidden_layers=8,
    )

    assert resolved is not None
    assert resolved.decoder_ids == (1, 5)
    assert resolved.output_indexed is True


def test_checkpoint_top_level_layer_id_conflict_is_rejected() -> None:
    with pytest.raises(ValueError, match="conflicting checkpoint layer IDs"):
        resolve_checkpoint_layer_ids(
            {
                "target_layer_ids": [1, 5],
                "eagle_aux_hidden_state_layer_ids": [3, 7],
            },
            num_hidden_layers=8,
        )


def test_checkpoint_nested_layer_id_conflict_is_rejected() -> None:
    with pytest.raises(ValueError, match="conflicting checkpoint layer IDs"):
        resolve_checkpoint_layer_ids(
            {
                "target_layer_ids": [1, 5],
                "dsv4_dspark_config": {"target_layer_ids": [2, 6]},
            },
            num_hidden_layers=8,
        )
