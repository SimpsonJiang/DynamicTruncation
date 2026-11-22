"""Bounded one-thread CPU probes; results do not estimate CUDA training time."""

import json
import cProfile
import io
import os
from pathlib import Path
import signal
import statistics
import sys
import time
from types import SimpleNamespace
import pstats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
allowed = os.sched_getaffinity(0)
os.sched_setaffinity(0, {122 if 122 in allowed else max(allowed)})
os.nice(10)
signal.alarm(30)

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from reconstruction.controller import Candidate, CandidatePool


def timed(function, repeats=4):
    function()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        values.append(time.perf_counter() - start)
    return {"seconds": values, "median_seconds": statistics.median(values)}


def main():
    signal.alarm(30)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(42)
    config = OmegaConf.create(dict(capacity=1024, top_k=32, ttl_updates=128, refresh_every_updates=8,
                                  max_insert=64, deter_cosine_threshold=0.98, action_rms_threshold=0.1))
    features = rng.standard_normal((2048, 2560), dtype=np.float32)
    actions = rng.standard_normal((2048, 16, 2), dtype=np.float32)
    records = [Candidate(float(j + 1), 0, (j, 0), features[j], actions[j], {}, np.zeros(8), 8) for j in range(2048)]
    results = {"device": "cpu", "torch_threads": torch.get_num_threads(),
               "affinity": sorted(os.sched_getaffinity(0)), "nice": os.nice(0), "candidate_insert": {}}
    for count in [64, 1024]:
        def insert():
            pool = CandidatePool(config)
            pool.items = records[:1024].copy()
            pool.insert(records[1024:1024 + count], 0, np.zeros(2048), np.ones(2048), 512)
        results["candidate_insert"][str(count)] = timed(insert)
    cached_config = SimpleNamespace(**OmegaConf.to_container(config, resolve=True))

    def cached_insert():
        pool = CandidatePool(cached_config)
        pool.items = records[:1024].copy()
        pool.insert(records[1024:], 0, np.zeros(2048), np.ones(2048), 512)

    results["candidate_cached_scalar_config_1024"] = timed(cached_insert)
    regular_pool, cached_pool = CandidatePool(config), CandidatePool(cached_config)
    regular_pool.items, cached_pool.items = records[:1024].copy(), records[:1024].copy()
    results["expire_omegaconf_1024"] = timed(lambda: regular_pool.expire(1))
    results["expire_cached_scalar_1024"] = timed(lambda: cached_pool.expire(1))
    profiler = cProfile.Profile()
    profiler.enable()
    insert()
    profiler.disable()
    profile_text = io.StringIO()
    pstats.Stats(profiler, stream=profile_text).sort_stats("cumulative").print_stats(15)
    results["candidate_cprofile_top"] = profile_text.getvalue()

    # Mirror the current update() indexing order using real TensorDict tensors.
    storage = TensorDict({"is_branch": torch.zeros(128, 16, 1, dtype=torch.bool),
                          "image": torch.zeros(128, 16, 64, 64, 3, dtype=torch.uint8),
                          "stoch": torch.zeros(128, 16, 32, 16),
                          "deter": torch.zeros(128, 16, 2048)}, batch_size=(128, 16))
    index = (torch.randint(128, (1024,)), torch.randint(16, (1024,)))
    actual = lambda: storage[index]["is_branch"]
    field_first = lambda: storage["is_branch"][index]
    assert torch.equal(actual(), field_first())
    results["full_row_then_field"] = timed(actual, 8)
    results["field_then_index"] = timed(field_first, 8)
    results["warning"] = "Synthetic current-source CPU measurements under shared host load, not end-to-end or CUDA speedups."
    (OUT / "cpu_probes.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    signal.alarm(0)


if __name__ == "__main__":
    main()
