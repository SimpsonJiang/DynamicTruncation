import atexit
import contextlib
import enum
import os
import sys
import time
import traceback
from functools import partial as bind

import numpy as np
import torch
from tensordict import TensorDict

import tools
from reconstruction.protocol import EnvStepResult


class ParallelEnv:
    def __init__(self, constructor, env_num, device, *, physics=False):
        self.envs = [Parallel(constructor(i), "process") for i in range(env_num)]
        self.device = device
        self.physics_enabled = physics

    @property
    def observation_space(self):
        return self.envs[0].observation_space

    @property
    def action_space(self):
        return self.envs[0].action_space

    @property
    def env_num(self):
        return len(self.envs)

    def close(self):
        for env in self.envs:
            env.close()

    def lift_dim(self, td):
        for key in td.keys(include_nested=True, leaves_only=True):
            if td[key].ndim == 1:
                td[key] = td[key].unsqueeze(-1)
        return td

    def step(self, action, done):
        """Step all environments.

        Notes
        -----
        This implementation intentionally steps the environment processes on CPU.
        The returned TensorDict is pinned in CPU memory so that the caller can
        transfer it to GPU asynchronously (H2D with non_blocking=True).

        ``action`` and ``done`` may arrive on any device (CPU or CUDA).
        They are moved to CPU internally before dispatching to workers.
        """
        # Ensure inputs are on CPU for worker processes.
        action_np = tools.to_np(action)  # handles any device via .detach().cpu().numpy()
        done = done.cpu() if done.is_cuda else done
        if self.physics_enabled:
            return self.online_step(action_np, done)
        promise = [e.reset() if d else e.step(a) for e, a, d in zip(self.envs, action_np, done)]
        rows = []
        for result, reset in zip(promise, done):
            if reset:
                rows.append(EnvStepResult(result(), 0.0, False))
            else:
                obs, reward, finished, _ = result()
                rows.append(EnvStepResult(obs, reward, finished))
        return self._pack_steps(rows)

    def _pack_steps(self, rows):
        """One dtype/device/shape boundary for ordinary, labelled and restored steps."""
        obs = {
            key: torch.as_tensor(np.stack([row.observation[key] for row in rows]), device="cpu")
            for key in rows[0].observation
        }
        obs["reward"] = torch.tensor([row.reward for row in rows], dtype=torch.float32, device="cpu")
        if rows[0].core is not None:
            obs["physics"] = {"core": torch.as_tensor(np.stack([row.core for row in rows]), device="cpu")}
            if rows[0].context_vector is not None:
                obs["physics"]["context"] = torch.as_tensor(
                    np.stack([row.context_vector for row in rows]), device="cpu"
                )
        td = TensorDict(obs, batch_size=(self.env_num,), device="cpu")
        if torch.device(self.device).type == "cuda":
            td = td.pin_memory()
        return self.lift_dim(td), torch.tensor([row.done for row in rows], dtype=torch.bool, device="cpu")

    def physics_schema(self):
        return self.envs[0].physics_schema()()

    def render_reconstructions(self, slots, cores, actions, depths, size):
        promises = [
            self.envs[slot].render_reconstructions(core, action, depths, size)
            for slot, core, action in zip(slots, cores, actions)
        ]
        return [promise() for promise in promises]

    def online_step(self, action_np, done):
        promises = [e.online_step(a, bool(d)) for e, a, d in zip(self.envs, action_np, done)]
        return self._pack_steps([p() for p in promises])

    def setup_reconstruction(self):
        profiles = [p() for p in [e.setup_guard() for e in self.envs]]
        signatures = {p.get("signature") for p in profiles}
        failure = next((p["failure"] for p in profiles if p.get("failure")), None)
        if len(signatures) != 1:
            failure = "slot_geometry_mismatch"
        profile = profiles[0]
        if failure:
            profile["failure"] = failure
        return profile

    def reconstruction_step(self, actions, done, requests, phase, thresholds=None):
        promises = [
            e.reconstruction_step(a, bool(d), r, phase, thresholds)
            for e, a, d, r in zip(self.envs, tools.to_np(actions), done.cpu(), requests)
        ]
        rows = [p() for p in promises]
        trans, done = self._pack_steps(rows)
        return trans, done, [row.report for row in rows], [row.context for row in rows]


class Parallel:
    def __init__(self, constructor, strategy):
        self.worker = Worker(bind(self._respond, constructor), strategy, state=True)
        self.callables = {}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            if name not in self.callables:
                self.callables[name] = self.worker(PMessage.CALLABLE, name)()
            if self.callables[name]:
                return bind(self.worker, PMessage.CALL, name)
            return self.worker(PMessage.READ, name)()
        except AttributeError:
            raise ValueError(name)

    def __len__(self):
        return self.worker(PMessage.CALL, "__len__")()

    def close(self):
        self.worker.close()

    @staticmethod
    def _respond(constructor, state, message, name, *args, **kwargs):
        state = state or constructor()  # Instantiate at first time
        if message == PMessage.CALLABLE:
            assert not args and not kwargs, (args, kwargs)
            result = callable(getattr(state, name))
        elif message == PMessage.CALL:
            result = getattr(state, name)(*args, **kwargs)
        elif message == PMessage.READ:
            assert not args and not kwargs, (args, kwargs)
            result = getattr(state, name)
        return state, result


class PMessage(enum.Enum):
    CALLABLE = 2
    CALL = 3
    READ = 4


class Worker:
    initializers = []

    def __init__(self, fn, strategy="thread", state=False):
        if not state:

            def fn_wrapper(s, *args, **kwargs):
                return (s, fn(*args, **kwargs))

            fn = fn_wrapper
        inits = self.initializers
        self.impl = {
            "process": bind(ProcessPipeWorker, initializers=inits),
            "daemon": bind(ProcessPipeWorker, initializers=inits, daemon=True),
        }[strategy](fn)
        self.promise = None

    def __call__(self, *args, **kwargs):
        self.promise and self.promise()  # Raise previous exception if any.
        self.promise = self.impl(*args, **kwargs)
        return self.promise

    def wait(self):
        return self.impl.wait()

    def close(self):
        self.impl.close()


class ProcessPipeWorker:
    def __init__(self, fn, initializers=(), daemon=False):
        import multiprocessing

        import cloudpickle

        self._context = multiprocessing.get_context("spawn")
        self._pipe, pipe = self._context.Pipe()
        fn = cloudpickle.dumps(fn)
        initializers = cloudpickle.dumps(initializers)
        self._process = self._context.Process(target=self._loop, args=(pipe, fn, initializers), daemon=daemon)
        self._process.start()
        self._nextid = 0
        self._results = {}
        assert self._submit(Message.OK)()
        atexit.register(self.close)

    def __call__(self, *args, **kwargs):
        return self._submit(Message.RUN, (args, kwargs))

    def wait(self):
        pass

    def close(self):
        try:
            self._pipe.send((Message.STOP, self._nextid, None))
            self._pipe.close()
        except (AttributeError, OSError):
            pass  # The connection was already closed.
        try:
            self._process.join(0.1)
            if self._process.exitcode is None:
                try:
                    os.kill(self._process.pid, 9)
                    time.sleep(0.1)
                except Exception:
                    pass
        except (AttributeError, AssertionError):
            pass

    def _submit(self, message, payload=None):
        callid = self._nextid
        self._nextid += 1
        self._pipe.send((message, callid, payload))
        return Future(self._receive, callid)

    def _receive(self, callid):
        while callid not in self._results:
            try:
                message, received_callid, payload = self._pipe.recv()
            except (OSError, EOFError):
                raise RuntimeError("Lost connection to worker.")
            if message == Message.ERROR:
                raise Exception(payload)
            if message == Message.RESULT:
                self._results[received_callid] = payload
            else:
                raise RuntimeError(f"Unexpected message: {message}")
        return self._results.pop(callid)

    @staticmethod
    def _loop(pipe, function, initializers):
        try:
            callid = None
            state = None
            import cloudpickle

            initializers = cloudpickle.loads(initializers)
            function = cloudpickle.loads(function)
            [fn() for fn in initializers]
            while True:
                if not pipe.poll(0.1):
                    continue  # Wake up for keyboard interrupts.
                message, callid, payload = pipe.recv()
                if message == Message.STOP:
                    return
                if message == Message.OK:
                    pipe.send((Message.RESULT, callid, True))
                elif message == Message.RUN:
                    args, kwargs = payload
                    state, result = function(state, *args, **kwargs)
                    pipe.send((Message.RESULT, callid, result))
                else:
                    raise KeyError(f"Invalid message: {message}")
        except (EOFError, KeyboardInterrupt):
            pass
        except Exception:
            stacktrace = "".join(traceback.format_exception(*sys.exc_info()))
            print(f"Error inside process worker: {stacktrace}.", flush=True)
            pipe.send((Message.ERROR, callid, stacktrace))
        finally:
            with contextlib.suppress(Exception):
                pipe.close()


class Message(enum.Enum):
    OK = 1
    RUN = 2
    RESULT = 3
    STOP = 4
    ERROR = 5


class Future:
    def __init__(self, receive, callid):
        self._receive = receive
        self._callid = callid
        self._result = None
        self._complete = False

    def __call__(self):
        if not self._complete:
            self._result = self._receive(self._callid)
            self._complete = True
        return self._result
