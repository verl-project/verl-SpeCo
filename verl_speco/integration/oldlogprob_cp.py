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
"""Map Actor hidden windows onto the engine's packed CP/TP layout."""


def packed_row_map(
    padded_offsets, layout, cp_size, cp_rank, tp_size, tp_rank, requests
):
    # Match verl.models.mcore.util.preprocess_thd_engine: CP packs first,
    # then the embedding scatters that local sequence across the TP group.
    if layout not in ("zigzag", "contiguous"):
        raise RuntimeError(
            f"Unsupported packed CP layout for SPECO hidden capture: {layout}"
        )
    alignment = cp_size * tp_size * (2 if layout == "zigzag" else 1)
    lengths = [end - start for start, end in zip(padded_offsets, padded_offsets[1:])]
    if (
        not lengths
        or padded_offsets[0] != 0
        or any(n <= 0 or n % alignment for n in lengths)
    ):
        raise RuntimeError(
            "SPECO hidden capture received invalid CP packed sequence offsets"
        )

    cp_rows = padded_offsets[-1] // cp_size
    tp_rows = cp_rows // tp_size
    tp_start = tp_rank * tp_rows
    tp_end = tp_start + tp_rows
    local_positions, batch_indices, row_indices = [], [], []
    for batch, row, position in requests:
        start = padded_offsets[batch]
        if layout == "contiguous":
            cp_local = start + position - cp_rank * cp_rows
            if not 0 <= cp_local < cp_rows:
                continue
        else:
            length = lengths[batch]
            chunk = length // (2 * cp_size)
            first = cp_rank * chunk
            second = length - (cp_rank + 1) * chunk
            if first <= position < first + chunk:
                cp_local = start // cp_size + position - first
            elif second <= position < second + chunk:
                cp_local = start // cp_size + chunk + position - second
            else:
                continue
        if tp_start <= cp_local < tp_end:
            local_positions.append(cp_local - tp_start)
            batch_indices.append(batch)
            row_indices.append(row)
    return tp_rows, local_positions, batch_indices, row_indices


def install_packed_mapping(model, context, micro_batch, mpu):
    cp_size = mpu.get_context_parallel_world_size()
    if cp_size <= 1:
        return
    if context["pp_size"] != 1 or not context["sparse_sp_merge"]:
        raise RuntimeError(
            "SPECO CP capture requires PP=1, TP sequence parallelism and ObjectRefs"
        )

    cp_rank = mpu.get_context_parallel_rank()
    context.update(
        cp_size=cp_size, cp_rank=cp_rank, cp_group=mpu.get_context_parallel_group()
    )
    lengths = micro_batch["input_ids"].offsets().diff().cpu().tolist()
    requests = context.pop("cp_requests")
    if any(not 0 <= position < lengths[batch] for batch, _, position in requests):
        raise RuntimeError(
            "SPECO CP hidden plan contains a position outside its sequence"
        )
    context["cp_expected_rows"] = [
        batch * context["hidden_rows"] + row for batch, row, _ in requests
    ]

    def assign_packed_rows(kwargs):
        packed = kwargs.get("packed_seq_params")
        if (
            packed is None
            or packed.qkv_format != "thd"
            or getattr(packed, "local_cp_size", None) is not None
        ):
            raise RuntimeError(
                "SPECO CP hidden capture requires static THD model inputs"
            )
        offsets = getattr(packed, "cu_seqlens_q_padded", None)
        if offsets is None:
            offsets = packed.cu_seqlens_q
        offsets = offsets.detach().cpu().tolist()
        if len(offsets) != len(lengths) + 1 or any(
            offsets[i + 1] - offsets[i] < length for i, length in enumerate(lengths)
        ):
            raise RuntimeError(
                "SPECO CP packed sequence lengths do not match the hidden plan"
            )
        local_rows, local, batches, rows = packed_row_map(
            offsets,
            getattr(packed, "cp_partition_mode", None) or "zigzag",
            cp_size,
            cp_rank,
            context["sp_size"],
            context["sp_rank"],
            requests,
        )
        context.update(
            cp_local_hidden_rows=local_rows,
            local_positions=local,
            local_batch_indices=batches,
            local_row_indices=rows,
            max_local_position=max(local, default=-1),
        )

    def capture_layout(_module, _args, kwargs):
        try:
            assign_packed_rows(kwargs)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            context["cp_capture_error"] = str(exc)

    context["handles"].append(
        model.register_forward_pre_hook(capture_layout, with_kwargs=True)
    )


def check_cp_capture_errors(context, required_keys):
    """Agree on capture failures across TP and CP before gathering rows."""
    import torch
    import torch.distributed as dist

    missing = [key for key in required_keys if key not in context["captures"]]
    error = context.get("cp_capture_error")
    is_gloo = dist.get_backend(context["sp_group"]) == "gloo"
    device = torch.device("cpu") if is_gloo else context.get("cp_capture_device")
    if device is None:
        device = next(
            (value["rows"].device for value in context["captures"].values()), None
        )
    if device is None or (not is_gloo and device.type == "cpu"):
        from verl.utils.device import get_device_id, get_device_name

        device = torch.device(get_device_name(), get_device_id())
    failed = torch.tensor([bool(error or missing)], dtype=torch.int32, device=device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=context["sp_group"])
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=context["cp_group"])
    if failed.item():
        detail = error or (
            f"missing captures: {missing}" if missing else "another rank failed"
        )
        raise RuntimeError(f"SPECO CP hidden capture failed: {detail}")


def merge_cp_rows(context, gathered, device, gather_to_source):
    """Join sparse TP results across CP and agree on coverage before returning."""
    import torch
    import torch.distributed as dist

    failed = torch.zeros(1, dtype=torch.int32, device=device)
    result = None
    merge_error = None
    if context["sp_rank"] == 0:
        rows, batches, positions = gathered
        cp_group = context["cp_group"]
        cp = {
            "sp_group": cp_group,
            "sp_size": context["cp_size"],
            "sp_rank": context["cp_rank"],
        }
        try:
            merged = gather_to_source(
                cp, {"rows": rows, "batch_indices": batches, "row_indices": positions}
            )
            if context["cp_rank"] == 0:
                rows, batches, positions = merged
                keys = batches * context["hidden_rows"] + positions
                sorted_keys, order = keys.sort()
                expected = torch.tensor(
                    sorted(context["cp_expected_rows"]), dtype=torch.long, device=device
                )
                if torch.equal(sorted_keys, expected):
                    result = {
                        "rows": rows.index_select(0, order),
                        "batch_indices": batches[order],
                        "row_indices": positions[order],
                    }
                else:
                    failed.fill_(1)
        except Exception as exc:  # noqa: BLE001
            # This coordinates local Python errors once the gather has returned.
            # An interrupted backend collective remains subject to its timeout.
            failed.fill_(1)
            merge_error = exc
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=cp_group)
    tp_group = context["sp_group"]
    dist.broadcast(failed, src=dist.get_global_rank(tp_group, 0), group=tp_group)
    if int(failed.item()):
        raise RuntimeError(
            "SPECO CP hidden window merge failed: rows missing, duplicated or misaligned"
        ) from merge_error
    return result
