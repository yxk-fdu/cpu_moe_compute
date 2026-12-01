"""Regression coverage for native poll captures and historical CPU logs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CPU_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CPU_DIR))
from merge_cpu_compute_trace import merge, render_report
from tools.benchmark.moe_stats import cpu_statistics


def marker(name, tag, raw):
    return dict(marker_name="CPU_MOE_CLOCK_ANCHOR_" + name, pid=7, tag=tag,
                before_raw_ns=raw, after_enter_raw_ns=raw)


class MergeTest(unittest.TestCase):
    def setUp(self):
        self.anchors = [marker("a", "start", 0), marker("b", "stop", 10000),
                        marker("c", "start", 100000), marker("d", "stop", 200000)]
        self.events = [dict(ph="X", pid=7, tid=1, name=r["marker_name"],
                            ts=r["before_raw_ns"] // 1000, dur=1) for r in self.anchors[2:]]
        self.events += [dict(ph="M", pid=2, tid=1, name="process_name", args=dict(name="Ascend Hardware")),
                        dict(ph="X", pid=2, tid=27, name="op", ts=111, dur=2, args={"Task Type": "AI_CORE"})]
        self.records = [dict(event="cpu_moe.compute", pid=7, part=0, layer=i % 2, task_id=i + 1,
                             tokens=1, expert_count=1, expert_route_count=1, transfer_count=0,
                             mono_raw_ns=110000 + 10000*i, wall_ns=110000 + 10000*i, duration_ns=4000)
                        for i in range(6)]
        # Decisions can appear after the compute record. IDs are scoped by PID.
        self.records += [dict(event="cpu_moe.lifecycle", pid=7, task_id=1, phase="demand_transfers_0"),
                         dict(event="cpu_moe.lifecycle", pid=7, task_id=2, phase="demand_transfers_2"),
                         dict(event="cpu_moe.native_dma_submit", pid=7, task_id=2, prefetch=0, experts=2),
                         dict(event="cpu_moe.native_dma_submit", pid=7, task_id=3, prefetch=1, experts=9),
                         dict(event="cpu_moe.lifecycle", pid=8, task_id=3, phase="demand_transfers_5")]

    def test_poll_capture(self):
        events, stats = merge(self.events, self.records, clock_alignment=self.anchors)
        spans = [e for e in events if e.get("cat") == "cpu_moe_actual_compute"]
        self.assertEqual(len(spans), 6)
        self.assertEqual([e["name"].split("_")[-1] for e in spans[:3]], ["T0", "T2", "Tunknown"])
        self.assertEqual(stats["matched_roundtrip_spans"], 0)
        self.assertEqual(stats["layers"]["0"]["samples"], 3)
        self.assertIsNone(stats["layers"]["0"]["mean_roundtrip_us"])
        self.assertEqual([row["masked_pct"] for row in stats["steps"]], [25, 0, 0])
        self.assertIn("steady steps     : 2", render_report(stats))
        self.assertEqual(float(stats["export_window"]["start_us"]), 110)
        self.assertEqual(float(stats["export_window"]["end_us"]), 164)
        order = {e["tid"]: e["args"]["sort_index"] for e in events
                 if e.get("name") == "thread_sort_index" and e["pid"] == 2}
        self.assertLess(order[spans[0]["tid"]], order[27])

    def test_conflicting_dma_count(self):
        self.records[-3]["experts"] = 3
        with self.assertRaisesRegex(ValueError, "Conflicting demand"):
            merge(self.events, self.records, clock_alignment=self.anchors)

    def test_incomplete_and_cross_capture_pairs(self):
        for start, stop in [(0, 3), (2, 2)]:
            events = [dict(ph="X", pid=7, tid=1, name=self.anchors[i]["marker_name"], ts=i*100)
                      for i in {start, stop}]
            with self.assertRaisesRegex(ValueError, "start/stop"):
                merge(events, self.records, clock_alignment=self.anchors)

    def test_legacy_uncalibrated(self):
        self.records[0]["transfer_count"] = 4
        events, stats = merge(self.events, self.records[:6])
        self.assertTrue(any(e["name"].endswith("_T4") for e in events))
        self.assertFalse(stats["npu_overlap_available"])
        self.assertIsNone(stats["steps"][0]["masked_pct"])

    def test_cli_and_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            def jsonl(name, records):
                path = d / name
                path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
                return path
            log = jsonl("cpu.jsonl", self.records)
            trace = d / "trace.json"
            trace.write_text(json.dumps({"traceEvents": self.events}), encoding="utf8")
            cmd = [sys.executable, str(CPU_DIR / "merge_cpu_compute_trace.py"), str(trace), str(log),
                   "--out", str(d / "out.json"), "--stats", str(d / "stats.json"),
                   "--report", str(d / "report.txt"), "--actual-compute-only"]
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertFalse((d / "out.json").exists())
            jsonl("cpu_clock_anchors_7.jsonl", self.anchors)
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(json.loads((d / "stats.json").read_text())["cpu_spans"], 6)
            self.assertIn("Per layer", (d / "report.txt").read_text())
            self.assertEqual(cpu_statistics([str(log)], None, 110000, 130000)["selected_transfer_experts"], 2)
            self.assertIsNone(cpu_statistics([str(log)], None, None, None)["selected_transfer_experts"])


if __name__ == "__main__":
    unittest.main()
