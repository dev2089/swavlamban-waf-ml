# Live Verified Red-Team & Steady-State Performance Benchmark

Generated automatically by `scripts/generate_live_benchmark_report.py` after a 10-request warmup pass.

| Metric | Verified Result |
| --- | --- |
| Inbound Multi-Vector Attacks Blocked | **20/20 (100.0%)** |
| Benign Irregular Traffic False Positives | **0/6 (0.0%)** |
| Outbound DLP / Exfiltration Accuracy | **6/6 (100.0%)** |
| Steady-State Latency (n=200) | **p50=4.273 ms, p95=8.724 ms, p99=12.613 ms** |
| Steady-State Throughput | **204.0 req/s** |
| Bounded Memory (5,000 Unique IPs) | **4096 active sources (cap: 4096)** |
