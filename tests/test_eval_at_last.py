"""Deferred evaluation creation, completion statistics, and periodic-mode parity."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from omegaconf import OmegaConf
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensordict import TensorDict

import envs
import tools
import train
from trainer import OnlineTrainer


def trainer_config():
    return OmegaConf.create(
        dict(
            steps=3,
            pretrain=0,
            eval_every=1,
            eval_at_last=False,
            eval_episode_num=3,
            video_pred_log=False,
            params_hist_log=False,
            batch_length=16,
            batch_size=1,
            train_ratio=1,
            update_log_every=100,
            action_repeat=1,
        )
    )


def policy():
    agent = mock.Mock(device=torch.device("cpu"))
    agent.get_initial_state.side_effect = lambda count: TensorDict(
        dict(prev_action=torch.zeros(count, 1), stoch=torch.zeros(count, 1, 2), deter=torch.zeros(count, 2)),
        [count],
    )
    agent.act.side_effect = lambda trans, state, **kwargs: (state["prev_action"], state)
    return agent


class EvaluationEnvironmentTest(unittest.TestCase):
    def config(self, episodes=3):
        return OmegaConf.create(dict(task="dmc_finger_spin", env_num=2, eval_episode_num=episodes, device="cpu"))

    def test_training_creation_is_deferred_only_when_requested(self):
        for flag in (False, True):
            with self.subTest(flag=flag), mock.patch("envs.parallel.ParallelEnv") as parallel:
                _, evaluation, _, _ = envs.make_envs(self.config(), eval_at_last=flag)
                self.assertEqual(parallel.call_count, 1 if flag else 2)
                self.assertEqual(parallel.call_args_list[0].args[1], 2)
                if flag:
                    self.assertIsNone(evaluation)
                else:
                    self.assertIs(evaluation, parallel.return_value)
                    self.assertEqual(parallel.call_args.args[1], 3)

    def test_default_disabled_evaluation_stays_disabled(self):
        with mock.patch("envs.parallel.ParallelEnv") as parallel:
            _, evaluation, _, _ = envs.make_envs(self.config(episodes=0))
        self.assertIsNone(evaluation)
        self.assertEqual(parallel.call_count, 1)

    def test_final_count_overrides_configured_zero_or_other_count(self):
        for count in (0, 3, 20):
            config = self.config(count)
            with self.subTest(count=count), mock.patch("envs.parallel.ParallelEnv") as parallel:
                envs.make_eval_envs(config, episodes=10)
                self.assertEqual(parallel.call_args.args[1], 10)
            self.assertEqual(config.eval_episode_num, count)

    def test_unsupported_backend_rejected_before_creating_workers(self):
        config = self.config()
        config.task = "isaaclab_test"
        with mock.patch("envs.parallel.ParallelEnv") as parallel:
            with self.assertRaisesRegex(ValueError, "IsaacLab"):
                envs.make_envs(config, eval_at_last=True)
        parallel.assert_not_called()


class EvaluationStatisticsTest(unittest.TestCase):
    def test_ten_first_episodes_mean_variance_and_logs(self):
        class StaggeredEpisodes:
            env_num = 10
            tick = 0

            def step(self, action, done):
                self.tick += 1
                elapsed = self.tick - 1
                lengths = torch.arange(1, 11)
                # Finished slots must not contribute their subsequent rewards.
                reward = torch.where(elapsed <= lengths, 1.0, 9999.0) if elapsed else torch.zeros(10)
                return TensorDict(dict(reward=reward[:, None]), [10]), elapsed >= lengths

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            logdir = Path(directory)
            logger = tools.Logger(logdir)
            console = tools.setup_console_log(logdir)
            try:
                agent = policy()
                trainer = OnlineTrainer(trainer_config(), None, logger, logdir, None, StaggeredEpisodes())
                trainer.eval(agent, 100, final=True)
            finally:
                console.close()
                logger._writer.close()
            rows = [json.loads(line) for line in (logdir / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["episode/eval_score"], 5.5)
            self.assertEqual(rows[0]["episode/eval_score_variance"], 8.25)
            self.assertEqual(rows[0]["episode/eval_episodes"], 10)
            self.assertEqual(rows[0]["step"], 100)
            self.assertIn("10 episodes", (logdir / "console.log").read_text())
            self.assertIn("mean=5.500000, variance=8.250000", (logdir / "console.log").read_text())
            events = EventAccumulator(str(logdir)).Reload()
            self.assertEqual(events.Scalars("episode/eval_score_variance")[0].value, 8.25)
            self.assertTrue(all(call.kwargs["eval"] for call in agent.act.call_args_list))

    def test_periodic_mode_uses_existing_schedule_and_final_mode_skips_it(self):
        for flag in (False, True):
            with self.subTest(flag=flag):
                config = trainer_config()
                config.eval_at_last = flag
                collection = mock.Mock(env_num=1)
                collection.step.side_effect = lambda action, done: (
                    TensorDict(dict(reward=torch.zeros(1, 1)), [1]),
                    torch.zeros(1, dtype=torch.bool),
                )
                replay = mock.Mock()
                replay.count.return_value = 0
                trainer = OnlineTrainer(config, replay, mock.Mock(), None, collection, mock.Mock())
                with mock.patch.object(trainer, "eval") as evaluate:
                    trainer.begin(policy())
                if flag:
                    evaluate.assert_not_called()
                else:
                    self.assertGreater(evaluate.call_count, 0)
                    self.assertTrue(all(call.args[1] < 3 for call in evaluate.call_args_list))


class FinalEvaluationLifecycleTest(unittest.TestCase):
    def run_training(self, directory, flag, *, fail_eval=False):
        config = OmegaConf.create(
            dict(
                seed=1,
                deterministic_run=False,
                device="cpu",
                logdir=directory,
                model=dict(physics_decoder=dict(enabled=False)),
                buffer={},
                env=dict(task="dmc_finger_spin", eval_episode_num=0),
                trainer=dict(eval_at_last=flag),
            )
        )
        agent = policy()
        agent.to.return_value = agent
        agent.state_dict.return_value = {}
        collection, evaluation = mock.Mock(), mock.Mock(env_num=10)
        trainer = mock.Mock(steps=42)
        events = []
        trainer.begin.side_effect = lambda model: events.append("train")
        collection.close.side_effect = lambda: events.append("close_train")
        evaluation.close.side_effect = lambda: events.append("close_eval")

        def create_final(*args, **kwargs):
            self.assertTrue((Path(directory) / "latest.pt").exists())
            self.assertEqual(events, ["train", "close_train"])
            events.append("create_eval")
            return evaluation

        def evaluate(*args, **kwargs):
            self.assertIs(trainer.eval_envs, evaluation)
            self.assertEqual(args, (agent, 42))
            self.assertEqual(kwargs, dict(final=True))
            events.append("eval")
            if fail_eval:
                raise RuntimeError("evaluation fixture failed")

        trainer.eval.side_effect = evaluate
        with (
            mock.patch.object(train.tools, "setup_console_log"),
            mock.patch.object(train.atexit, "register"),
            mock.patch.object(train.tools, "set_seed_everywhere"),
            mock.patch.object(train.tools, "Logger"),
            mock.patch.object(train.tools, "recursively_collect_optim_state_dict", return_value={}),
            mock.patch.object(train, "Buffer"),
            mock.patch.object(train, "Dreamer", return_value=agent),
            mock.patch.object(train, "OnlineTrainer", return_value=trainer),
            mock.patch.object(train, "make_envs", return_value=(collection, None, None, None)) as create_training,
            mock.patch.object(train, "make_eval_envs", side_effect=create_final) as create_evaluation,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            if fail_eval:
                with self.assertRaisesRegex(RuntimeError, "evaluation fixture failed"):
                    train.main.__wrapped__(config)
            else:
                train.main.__wrapped__(config)
            self.assertEqual(create_training.call_args.kwargs, dict(physics=False, eval_at_last=flag))
            if flag:
                create_evaluation.assert_called_once_with(config.env, episodes=10)
                self.assertEqual(events, ["train", "close_train", "create_eval", "eval", "close_eval"])
                self.assertIsNone(trainer.eval_envs)
            else:
                create_evaluation.assert_not_called()
                trainer.eval.assert_not_called()
                collection.close.assert_not_called()

    def test_final_workers_created_only_after_training_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_training(directory, True)

    def test_default_mode_has_no_extra_final_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_training(directory, False)

    def test_final_evaluation_failure_still_closes_workers_and_keeps_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_training(directory, True, fail_eval=True)
            self.assertTrue((Path(directory) / "latest.pt").exists())


if __name__ == "__main__":
    unittest.main()
