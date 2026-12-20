# SPDX-License-Identifier: Apache-2.0
"""Parser checks independent of torch and matplotlib."""

import importlib.util
import math
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "plot_attention_training_logs", Path(__file__).resolve().parents[2] / "tools/plot_attention_training_logs.py"
)
plot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot)


class LogParserTest(unittest.TestCase):
    def test_merge_and_units(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.log"
            path.write_text(
                "unrelated step=999 avg_loss=100\n"
                "[standalone drafter metrics] step=1 avg_acc=0.1234 step_time=1.500s\n"
                "step:1 - train/acc_0:0.3 - train/avg_acc:0.123456 - perf/step_time:1.5\n"
                "[standalone drafter metrics] step=1 avg_acc=0.1111\n"
                "\x1b[32mstep:2 - train/avg_acc:nan - perf/step_time:2e-3\x1b[0m\n",
                encoding="utf-8",
            )
            rows = plot.parse_log(path)
        self.assertEqual(list(rows), [1, 2])
        self.assertEqual(rows[1]["train/avg_acc"], 0.123456)
        self.assertEqual(rows[1]["train/acc_0"], 0.3)
        self.assertEqual(rows[1]["perf/step_time"], 1.5)
        self.assertEqual(rows[2]["perf/step_time"], 0.002)
        self.assertTrue(math.isnan(rows[2]["train/avg_acc"]))

    def test_smoothing(self):
        self.assertEqual(plot.smooth([1, 3, 5], 2), [1, 2, 4])

    def test_logical_cache_estimates_use_same_length_and_mixed_state_dtype(self):
        base = dict(num_hidden_layers=5, num_attention_heads=32, num_key_value_heads=8,
                    hidden_size=4096, head_dim=128)
        gqa = plot.estimate_cache(base, 8192, dtype_bytes=2, tp_size=1)
        self.assertEqual(gqa["estimated_bytes"], 5 * 8192 * 2 * 8 * 128 * 2)
        mla = plot.estimate_cache(dict(base, draft_attn="mla", kv_lora_rank=512,
                                      qk_rope_head_dim=64), 8192, dtype_bytes=2, tp_size=1)
        self.assertEqual(mla["estimated_bytes"], 5 * 8192 * (512 + 64) * 2)
        cfg = dict(base, draft_attn="mamba2_block", mamba_inner_size=4096,
                   mamba_state_size=64, mamba_conv_width=4, mamba_state_dtype="float32")
        mamba = plot.estimate_cache(cfg, 8192, dtype_bytes=2, tp_size=1)
        self.assertEqual(mamba["estimated_bytes"], 5 * (4 * 4096 * 64 + 2 * 3 * (4096 + 64)))
        self.assertEqual(mamba, plot.estimate_cache(cfg, 32768, dtype_bytes=2, tp_size=1))
        self.assertFalse(mamba["serving_supported"])
        with self.assertRaises(ValueError):
            plot.estimate_cache(cfg, 8192, dtype_bytes=2, tp_size=4)

    def test_find_cache_config_prefers_latest_complete_training_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            for step, complete in [(5, True), (10, True), (20, False)]:
                checkpoint = root / "gqa" / f"draft_step_{step}"
                checkpoint.mkdir(parents=True)
                (checkpoint / "metadata.json").write_text('{"complete":' + str(complete).lower() + '}')
                (checkpoint / "config.json").write_text('{}')
                (checkpoint / "speco_training_config.json").write_text('{}')
            found = plot.find_draft_config(root / "logs" / "train_baseline.log")
            self.assertEqual(found.parent.name, "draft_step_10")
            self.assertEqual(found.name, "speco_training_config.json")

    def test_sampled_memory_peak_uses_simultaneous_sum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sample_id", "elapsed_s", "timestamp_utc", "gpu_index", "gpu_uuid",
                                 "memory_used_mib", "memory_total_mib", "expected_gpu_count"])
                for sample, used in enumerate([(100, 300), (400, 100)]):
                    for gpu, value in enumerate(used):
                        writer.writerow([sample, sample, "now", gpu, f"GPU-{gpu}", value, 80000, 2])
                # Missing one GPU: retain per-GPU sample, exclude incomplete total.
                writer.writerow([2, 2, "now", 0, "GPU-0", 200, 80000, 2])
                writer.writerow([3, 3, "now", 0, "GPU-0", "N/A", 80000, 2])
            data = plot.parse_memory(path)
        stats = plot.memory_statistics(data)
        self.assertEqual(stats["all_gpus"]["peak_mib"], 500)
        self.assertEqual(stats["all_gpus"]["mean_mib"], 450)
        self.assertEqual(stats["gpu_0"]["mean_mib"], 700 / 3)
        self.assertEqual(data["incomplete_samples"], 1)
        self.assertEqual(data["invalid_rows"], 1)

    def test_embedded_sampler_separates_teacher_and_training(self):
        launcher = Path(__file__).resolve().parents[2] / "examples/attention_comparison/run_qwen3_8b_4plus4.sh"
        code = launcher.read_text().split("<<'PY_MEMORY' &\n", 1)[1].split("\nPY_MEMORY", 1)[0]
        namespace = {"__name__": "sampler_test"}
        exec(compile(code, str(launcher), "exec"), namespace)
        class Stop:
            stopped = False
            def is_set(self):
                return self.stopped
            def wait(self, seconds):
                self.stopped = True
        with tempfile.TemporaryDirectory() as directory:
            response = SimpleNamespace(stdout="0, GPU-A, 1024, 80000\n4, GPU-B, 2048, 80000\n")
            with patch("subprocess.run", return_value=response) as query:
                namespace["collect_memory"](directory, "baseline", "0", "4", 1, Stop())
            self.assertIn("--id=0,4", query.call_args[0][0])
            teacher = plot.parse_memory(Path(directory) / "memory_baseline_teacher.csv")
            training = plot.parse_memory(Path(directory) / "memory_baseline_training.csv")
        self.assertEqual(plot.memory_statistics(teacher)["all_gpus"]["peak_mib"], 1024)
        self.assertEqual(plot.memory_statistics(training)["all_gpus"]["mean_mib"], 2048)
        self.assertNotIn("gpu_4", teacher["series"])
        self.assertNotIn("gpu_0", training["series"])


if __name__ == "__main__":
    unittest.main()
