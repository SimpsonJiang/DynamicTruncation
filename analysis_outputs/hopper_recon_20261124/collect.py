"""Collect frozen behavior trajectories, with the physical measurements at both DMC repeats."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parent / "hopper_diagnosis_20261123"
sys.path.insert(0, str(PRIOR))
import probe
from weight_function import SOURCE
from weight_transfer import OTHER

SOURCES = {"cc_good": SOURCE, "cq_good": OTHER, "cc_low": Path(str(SOURCE).replace("_s42_", "_s1_"))}
KEYS = ("position", "velocity", "touch")


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    for name, run in SOURCES.items():
        agent, cfg = probe.load_policy(run)
        history, records = [], []
        original = probe.monitor

        def monitor(raw, samples):
            records.append(samples)
            original(raw, samples)

        with patch.object(probe, "monitor", monitor):
            episodes = list(probe.rollout(agent, cfg, False, history))
        # Time first, environment second. Index 0 contains the reset observation.
        arrays = {k: np.stack([x[0][k].numpy() for x in history]) for k in (*KEYS, "is_first")}
        arrays["action"] = np.stack([np.zeros((probe.N,4),np.float32)] + [x[1].numpy() for x in history[1:]])
        arrays["reward"] = np.stack([x[2] for x in history[1:]])
        substeps = np.asarray(records).reshape(probe.N,500,2,3).transpose(1,0,2,3)
        arrays["last_hvr"] = substeps[:,:,-1,:]  # height, speed, reward at the second control step
        np.testing.assert_allclose(substeps[:,:,:,2].sum(2), arrays["reward"], atol=1e-6)
        np.testing.assert_allclose(arrays["reward"].sum(0), [ep["score"] for ep in episodes], atol=1e-4)
        np.savez_compressed(OUT/f"trajectory_{name}.npz", **arrays)
        print(name, "avg return", arrays["reward"].sum(0).mean(),"high steps",int((arrays["reward"]>=1).sum()),flush=True)
        del agent


if __name__=="__main__":
    main()
