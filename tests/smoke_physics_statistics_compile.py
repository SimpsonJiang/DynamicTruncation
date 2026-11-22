"""Bounded CUDA checks for eager physics statistics and compiled joint training.

Uses real DMC schemas with synthetic tensors and untrained models. Does not
start environments, restore states, or launch a training benchmark.
"""

import argparse
import copy
import json
import time
from pathlib import Path
from unittest import mock

import torch
from dm_control import suite
from omegaconf import OmegaConf
from test_value_ensemble import ValueEnsembleTest

from dreamer import Dreamer
from reconstruction.decoder import Float64Adam, OnlinePhysicsDecoder


def schema_for(task):
    domain, name = task.split("_", 1)
    env = suite.load(domain, name, task_kwargs={"random": 17})
    try:
        model = env.physics.model
        return dict(
            nq=int(model.nq),
            nv=int(model.nv),
            na=int(model.na),
            joint_types=model.jnt_type.tolist(),
            joint_addresses=model.jnt_qposadr.tolist(),
            joint_limited=model.jnt_limited.tolist(),
            task=task,
        )
    finally:
        env.physics.free()


def decoder_check(schema, device):
    config = OmegaConf.create(dict(schema=schema, hidden=256, norm_decay=0.99, norm_eps=1e-3))
    head = OnlinePhysicsDecoder(2560, config).to(device)
    reference = copy.deepcopy(head)
    optimizer = Float64Adam(head.parameters(), lr=1e-3)
    ref_optimizer = Float64Adam(reference.parameters(), lr=1e-3)
    compiled = torch.compile(lambda x, y, mask: head.training_loss(x, y, mask, validate=False), mode="reduce-overhead")
    before = next(head.parameters()).detach().clone()
    records = []
    for update in range(3):
        torch.compiler.cudagraph_mark_step_begin()
        optimizer.zero_grad(set_to_none=True)
        ref_optimizer.zero_grad(set_to_none=True)
        x = torch.randn(1024, 2560, device=device, requires_grad=True)
        ref_x = x.detach().clone().requires_grad_(True)
        core = torch.randn(1024, head.codec.core_dim, device=device, dtype=torch.float64)
        valid = torch.arange(1024, device=device) >= update
        actual = compiled(x, core, valid)
        expected = reference.training_loss(ref_x, core, valid)
        torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(x.grad, ref_x.grad, rtol=1e-6, atol=1e-8)
        for parameter, ref_parameter in zip(head.parameters(), reference.parameters()):
            assert torch.isfinite(parameter.grad).all()
            torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=1e-6, atol=1e-8)
        assert x.grad.abs().sum() > 0
        for name in ("input_mean", "input_second", "input_scale", "target_mean", "target_second", "target_scale"):
            torch.testing.assert_close(getattr(head, name), getattr(reference, name), rtol=0, atol=0)
        assert int(head.norm_updates) == update + 1
        optimizer.step()
        ref_optimizer.step()
        records.append(
            dict(update=update + 1, loss=float(actual.detach()), input_gradient_l1=float(x.grad.abs().sum()))
        )
    assert not torch.equal(before, next(head.parameters()))
    assert all(parameter.dtype == torch.float64 for parameter in head.parameters())
    return dict(batch=1024, features=2560, hidden=256, encoded_dim=head.codec.dim, updates=records)


def joint_check(schema, device):
    fixture = ValueEnsembleTest()
    config = OmegaConf.create(fixture.config)

    def configure_device(node):
        for key, value in node.items():
            if key == "device":
                node[key] = device
            elif OmegaConf.is_dict(value):
                configure_device(value)

    # The reused fixture resolves every nested device to CPU; .to() alone
    # does not change RSSM's configured device for initial-state allocation.
    configure_device(config)
    config.compile = True
    config.value_ensemble_type = "categorical_quantile"
    config.distance_space = "symlog"
    config.dynamic_trunc.enabled = True
    config.dynamic_trunc.min_horizon = 1
    config.dynamic_trunc.warmup_steps = 0
    config.dynamic_trunc.advantage.mode = "positive_only"
    config.physics_decoder.enabled = True
    config.physics_decoder.grad_to_wm = True
    config.physics_decoder.schema = schema
    config.physics_decoder.hidden = 16
    agent = Dreamer(config, fixture.obs_space, fixture.act_space).to(device)
    # Exercise AMP and both optimizers with a bounded scale for this tiny fixture.
    agent._scaler = torch.amp.GradScaler("cuda", init_scale=1.0)
    # Isolate physics supervision so RSSM/encoder updates cannot come from another loss.
    agent._loss_scales = {name: 0.0 for name in agent._loss_scales}
    agent.configure_reconstruction(OmegaConf.create(dict(candidates=dict(capacity=8, refresh_every_updates=1))))
    data, initial = fixture.make_batch(agent)
    data = data.to(device)
    data["physics", "core"] = torch.randn(2, 4, agent.physics_head.codec.core_dim, device=device, dtype=torch.float64)
    data["physics", "context"] = torch.zeros(2, 4, 5, device=device, dtype=torch.float64)
    data["origin"] = torch.zeros(2, 4, 2, device=device, dtype=torch.int64)
    data["is_recon"] = torch.zeros(2, 4, 1, device=device, dtype=torch.bool)
    data["is_branch"] = torch.zeros(2, 4, 1, device=device, dtype=torch.bool)
    data["branch_stoch"] = initial[0][:, None].expand(2, 4, *initial[0].shape[1:]).clone()
    data["branch_deter"] = initial[1][:, None].expand(2, 4, *initial[1].shape[1:]).clone()
    before = [parameter.detach().clone() for parameter in agent.rssm.parameters()]
    observations = []
    original_clip = agent._agc

    def record_gradients(parameters):
        gradients = dict(
            rssm=fixture.grad_norm(agent.rssm),
            encoder=fixture.grad_norm(agent.encoder),
            physics=fixture.grad_norm(agent.physics_head),
        )
        assert all(value > 0 and torch.isfinite(torch.tensor(value)) for value in gradients.values()), gradients
        observations.append(gradients)
        original_clip(parameters)

    agent._agc = record_gradients
    replay = mock.Mock()
    losses = []
    for update in range(3):
        if update == 2:
            data["is_branch"][0, 1] = True
        replay.sample.return_value = (data.clone(), None, tuple(value.clone() for value in initial))
        metrics = agent.update(replay, env_step=100)
        assert torch.isfinite(metrics["loss/physics"])
        assert int(agent.physics_head.norm_updates) == update + 1
        assert agent.reconstruction_candidates is not None
        losses.append(float(metrics["loss/physics"]))
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before, agent.rssm.parameters()))
    return dict(
        batch=2,
        length=4,
        imagination=3,
        critic="categorical_quantile",
        amp_initial_scale=1.0,
        other_loss_weights=0,
        loss=losses,
        gradients=observations,
        branch_root_on_last_update=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    ValueEnsembleTest.setUpClass()
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for task in ("finger_spin", "hopper_hop", "quadruped_run"):
        started = time.perf_counter()
        schema = schema_for(task)
        print(f"START {task}: production-sized decoder", flush=True)
        decoder = decoder_check(schema, args.device)
        record = dict(task=task, decoder=decoder)
        results.append(record)
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"PASS {task}: decoder values, gradients, EMA and optimizer", flush=True)
        joint = joint_check(schema, args.device)
        record.update(joint=joint, seconds=time.perf_counter() - started)
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"PASS {task}: compiled AMP joint updates and RSSM gradients", flush=True)
        torch._dynamo.reset()
        torch.cuda.empty_cache()
    print("PASS all CUDA physics-statistics checks", flush=True)


if __name__ == "__main__":
    main()
