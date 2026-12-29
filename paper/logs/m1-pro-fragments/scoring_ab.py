"""Isolate operand layout on M1 Pro. From the checkout: PYTHONPATH=. python path/to/scoring_ab.py"""
import itertools
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import sys

import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix

sys.path.insert(0, str(Path(ix.__file__).resolve().parents[2]/"experiments"))
from unpack_frontier_captures import DEFAULT, unpack  # noqa: E402


def run(path):
    with np.load(path, allow_pickle=False) as d:
        q, w, keys = [mx.array(d[name]).view(mx.bfloat16) for name in ("q", "w", "keys")]
    n = len(keys) // ix.SLC_KEY_TILE * ix.SLC_KEY_TILE
    keys = keys[:n]
    vis = mx.full((len(q),), n, mx.int32)
    mx.eval(q, w, keys, vis)
    cases = {
        "dense32": lambda: ix._dense32_scores(q, w, keys, vis),
        "packed_q": lambda: ix._dense32_scores(q, w, keys, vis, packed_q=True),
        "fragments": lambda: ix._m1_pro_fragment_scores(q, w, keys),
    }
    # Keep comparison, CPU conversion and peak tracking out of the timed interval.
    samples = {k: [] for k in cases}
    expected = cases["dense32"]()
    mx.eval(expected)
    orders = list(itertools.permutations(cases))
    for i, order in enumerate([orders[0], orders[-1]] + orders * 2):
        for tag in order:
            mx.synchronize()
            start = perf_counter_ns()
            scores = cases[tag]()
            mx.eval(scores)
            us = (perf_counter_ns()-start)/1000
            assert mx.array_equal(scores.view(mx.uint16), expected.view(mx.uint16)).item(), (path, tag)
            del scores
            if i >= 2:
                samples[tag].append(us)
    print(json.dumps(dict(capture=path.name, rows=len(q), full_keys=n, mlx=mx.__version__,
                          device=mx.device_info()["device_name"], exact=True, trials_us=samples,
                          median_us={k: median(v) for k, v in samples.items()})), flush=True)
    mx.clear_cache()


if __name__ == "__main__":
    if (mx.default_device() != mx.gpu or mx.device_info()["device_name"] != "Apple M1 Pro"
            or any(k.startswith("DEEPINFER_") for k in os.environ)):
        raise SystemExit("Use M1 Pro Metal and unset DEEPINFER_*")
    mx.set_cache_limit(128 << 20)
    with TemporaryDirectory() as tmp:
        unpack(DEFAULT, Path(tmp))
        for model in ("m3-layer2-32768", "m4-layer2-262144", "m4-layer2-393216", "m4-layer2-524288"):
            run(Path(tmp) / (model + ".npz"))
