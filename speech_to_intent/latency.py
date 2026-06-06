from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path


class LatencyLogger:
    def __init__(self, log_file: str):
        self.log_file = Path(log_file).expanduser()
        self.samples_ms: dict[str, list[float]] = defaultdict(list)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def record_ns(self, name: str, start_ns: int, end_ns: int | None = None, **fields) -> float:
        end = end_ns or time.monotonic_ns()
        value_ms = (end - start_ns) / 1_000_000
        self.samples_ms[name].append(value_ms)
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "timestamp_ns": end,
                        "metric": name,
                        "latency_ms": value_ms,
                        **fields,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
        return value_ms

    def summary(self) -> dict[str, dict[str, float]]:
        output: dict[str, dict[str, float]] = {}
        for name, values in self.samples_ms.items():
            if not values:
                continue
            sorted_values = sorted(values)
            p95_index = max(0, min(len(sorted_values) - 1, int(len(sorted_values) * 0.95) - 1))
            output[name] = {
                "count": float(len(values)),
                "p50_ms": statistics.median(values),
                "p95_ms": sorted_values[p95_index],
                "max_ms": max(values),
            }
        return output

    def print_summary(self) -> None:
        summary = self.summary()
        if not summary:
            print("No latency samples recorded.")
            return
        print("\nLatency summary")
        for name, stats in summary.items():
            print(
                f"- {name}: count={int(stats['count'])} "
                f"p50={stats['p50_ms']:.1f}ms p95={stats['p95_ms']:.1f}ms "
                f"max={stats['max_ms']:.1f}ms"
            )
