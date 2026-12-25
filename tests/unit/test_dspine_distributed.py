# Copyright 2026 The verl-SpeCo contributors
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
"""Compare DDP and FSDP optimizer windows to serial DSpine gradients."""

import pytest

torch = pytest.importorskip("torch")

from test_dspine_model import _ragged_inputs, _training_wrapper, make_tiny_draft


def _distributed_window_worker(rank, port, results):
    import asyncio
    from contextlib import nullcontext
    from copy import deepcopy
    from itertools import product
    from types import SimpleNamespace
    from unittest.mock import patch

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.nn.parallel import DistributedDataParallel
    from standalone_test_utils import gloo_process_group, make_cpu_trainer
    from verl_speco.backends.dspine_trainer_backend import DSpineTrainerBackend
    from verl_speco.trainer.draft_training_loop import _train_dspine_file_window

    torch.set_num_threads(1)
    with (
        gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=45),
        patch("verl_speco.trainer.base_trainer.device_name", "cpu"),
    ):
        # Rank 1 can hold scored examples of different difficulty, a padding row, or a
        # real sequence with no scored pair in the first accumulated microbatch.
        cases = ((1, "scored"), (1, "padding"), (2, "unscored"))
        for sharded, (gas, first_batch) in product((False, True), cases):
            wrapper = _training_wrapper(make_tiny_draft())
            reference = deepcopy(wrapper)
            head = torch.randn(24, 12, generator=torch.Generator().manual_seed(44))
            parallel = (
                FSDP(wrapper, use_orig_params=True, device_id=torch.device("cpu"))
                if sharded
                else DistributedDataParallel(
                    wrapper, find_unused_parameters=True, broadcast_buffers=False
                )
            )
            trainer = make_cpu_trainer(parallel, lr=0.0, distributed=True)
            trainer.backend = DSpineTrainerBackend(None, None)
            trainer.backend.target_lm_head = SimpleNamespace(
                fc=SimpleNamespace(weight=head)
            )
            trainer.backend.enable_standalone_training_metrics = True
            trainer.prepare_training_batch_from_samples = lambda batch, step: batch
            trainer._is_ep_active = lambda: False
            trainer.combine_standalone_metrics = True
            trainer.rank = rank
            actual = {}

            def collect(*_):
                with (
                    FSDP.summon_full_params(parallel, writeback=False, with_grads=True)
                    if sharded
                    else nullcontext()
                ):
                    actual.update(
                        {
                            k: p.grad.clone()
                            for k, p in wrapper.named_parameters()
                            if p.requires_grad
                        }
                    )

            trainer.optimizer.register_step_pre_hook(collect)
            torch.manual_seed(604 + rank)

            def make_batch(owner, micro):
                rows = 2 if owner == 0 or first_batch == "scored" else 1
                batch = _ragged_inputs(
                    owner, micro, rows=rows, empty_first=first_batch != "scored"
                )
                if owner == 1 and micro == 0 and first_batch == "padding":
                    rows = 0
                batch["_speco_sample_count"] = rows
                batch["_speco_sample_ids"] = tuple(
                    (owner, micro, row) for row in range(rows)
                )
                return batch

            local = [make_batch(rank, i) for i in range(gas)]
            if gas == 1:
                assert asyncio.run(
                    trainer.training_step_from_batch(local[0], 0, raise_on_error=True)
                )
            else:
                assert asyncio.run(_train_dspine_file_window(trainer, local, 0))
            assert trainer.optimizer_steps_total == 1
            parts = []
            for r in range(2):
                rng = torch.Generator().manual_seed(604 + r)
                for i in range(gas):
                    seed = (
                        int(torch.randint(2**32, (), dtype=torch.int64, generator=rng))
                        if gas > 1
                        else None
                    )
                    parts.append((make_batch(r, i), seed, r))

            def evaluate(part, window=None):
                batch, seed, r = part
                torch.manual_seed(604 + r)
                return trainer.backend.compute_loss(
                    reference,
                    {**batch, "optimizer_step": 0},
                    0,
                    sample_seed=seed,
                    window_ce_stats=window,
                )

            with torch.autocast("cpu", dtype=torch.bfloat16):
                with torch.no_grad():
                    ratios = [evaluate(part)["diagnostics"] for part in parts]
                    if first_batch == "scored":
                        means = [
                            d["ce_loss_sum"] / d["ce_weighted_token_count"]
                            for d in ratios
                        ]
                        assert abs((means[0] - means[1]).item()) > 1e-3
                    window = sum(
                        torch.stack((d["ce_loss_sum"], d["ce_weighted_token_count"]))
                        for d in ratios
                    )
            sequences = sum(batch["_speco_sample_count"] for batch, _, _ in parts)
            # Use a fresh autocast cache per microbatch, as in the trainer.
            # Scaling the loss before BF16 backward is not equivalent to
            # normalizing the accumulated FP32 gradients after backward.
            expected = torch.zeros(())
            for part in parts:
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    value = evaluate(part, window)["total_local_ploss"]
                expected += value.detach()
                (value if gas > 1 else value / sequences).backward()
            expected /= sequences
            for name, param in reference.named_parameters():
                if param.requires_grad:
                    if gas > 1:
                        param.grad.div_(sequences)
                    torch.testing.assert_close(
                        actual[name],
                        param.grad,
                        atol=0.004,
                        rtol=0.012,
                        msg=lambda msg: f"{name} / GAS={gas}: {msg}",
                    )
            assert trainer._last_optimizer_valid_tokens == sequences
            metrics = trainer.get_training_metrics()
            draws = sum(batch["_speco_sample_count"] for batch in local)
            assert (
                metrics["drafter/train_sample_draws"]
                == metrics["drafter/train_unique_samples"]
                == draws
            )
            assert metrics["dspine/loss"] == pytest.approx(expected.item(), rel=2e-5)
            assert sum(
                metrics[f"dspine/{term}_loss"]
                for term in ("base", "alignment", "refinement")
            ) == pytest.approx(expected.item(), rel=2e-5)
    results.put((rank, True))


def _report_window_worker(rank, port, results):
    # Propagate the actual rank error instead of leaving the parent blocked
    # on a queue until the test times out.
    import traceback

    try:
        _distributed_window_worker(rank, port, results)
    except Exception:
        results.put((rank, traceback.format_exc()))


def test_two_rank_window_matches_serial_gradients_and_logged_objective():
    pytest.importorskip("verl")
    from standalone_test_utils import collect_gloo_workers

    rows = collect_gloo_workers(
        _report_window_worker, lambda rank, port, q: (rank, port, q), timeout=75
    )
    assert [rank for rank, _ in rows] == [0, 1]
    for rank, outcome in rows:
        assert outcome is True, f"rank {rank}: {outcome}"
