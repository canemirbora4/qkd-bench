"""Benchmark v1: detectors trained once, tested under changed conditions.

    python -m qkd_bench.benchmark generate --out data/bench_v1 --jobs 8
    python -m qkd_bench.benchmark generate --sets S4b S4c --out data/bench_v1_s4 --jobs 8
    python -m qkd_bench.benchmark evaluate --data data/bench_v1 data/bench_v1_s4 --out benchmark_results
"""
