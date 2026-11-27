import copy
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tensordict import TensorDict
from torch import nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR

import networks
import rssm
import tools
from networks import Projector
from optim import LaProp, clip_grad_agc_
from reward_bank import RewardBankConfig, discount_reward_prefix
from tools import to_f32
from truncation import (
    AdvantageScaleEMA,
    ThresholdEMA,
    advantage_drop_fractions,
    advantage_truncation_score,
    apply_trajectory_bypass,
    build_truncation_mask,
    cal_ens_uncertainty,
    mask_to_last,
    normalized_mask,
)


class Dreamer(nn.Module):
    def __init__(self, config, obs_space, act_space):
        super().__init__()
        self.device = torch.device(config.device)
        self.act_entropy = float(config.act_entropy)  #SAC中熵正则项的系数，0.0003
        self.kl_free = float(config.kl_free)          #KL散度不更新的最小值，1
        self.imag_horizon = int(config.imag_horizon)
        self.horizon = int(config.horizon)            #视野，也是/gamma
        self.lamb = float(config.lamb)
        self.return_ema = networks.ReturnEMA(device=self.device)  #计算return（batch内）5%和95%分位数的EMA，其差值就是S,Advantage的scale
        self.act_dim = act_space.n if hasattr(act_space, "n") else sum(act_space.shape)
        self.rep_loss = str(config.rep_loss)
        self.value_ensemble_type = str(config.get("value_ensemble_type", "categorical"))
        if self.value_ensemble_type not in ("categorical", "categorical_quantile"):
            raise ValueError("model.value_ensemble_type must be 'categorical' or 'categorical_quantile'")
        self.mixed_value_ensemble = self.value_ensemble_type == "categorical_quantile"
        self.value_ensemble_size = 2 if self.mixed_value_ensemble else config.value_ensemble_size
        if (
            isinstance(self.value_ensemble_size, bool)
            or not isinstance(self.value_ensemble_size, int)
            or self.value_ensemble_size < 1
        ):
            raise ValueError("model.value_ensemble_size must be a positive integer")
        self.uncer_metric = str(config.get("uncer_metric", "wasser"))
        if self.uncer_metric not in ("wasser", "ucb", "sigma", "cramer", "sqrt_cramer"):
            raise ValueError("model.uncer_metric must be 'wasser', 'ucb', 'sigma', 'cramer' or 'sqrt_cramer'")
        self.quantile_repval_grad = True
        if self.mixed_value_ensemble:
            if self.uncer_metric != "wasser":
                raise ValueError("categorical_quantile requires model.uncer_metric=wasser")
            if str(config.critic.dist.name) != "symexp_twohot":
                raise ValueError("categorical_quantile requires a symexp_twohot categorical critic")
            quantile_config = config.get("quantile", {})
            self.num_quantiles = quantile_config.get("num_quantiles", 255)
            if (
                isinstance(self.num_quantiles, bool)
                or not isinstance(self.num_quantiles, int)
                or self.num_quantiles < 1
            ):
                raise ValueError("model.quantile.num_quantiles must be a positive integer")
            self.quantile_huber_kappa = float(quantile_config.get("huber_kappa", 1.0))
            if not math.isfinite(self.quantile_huber_kappa) or self.quantile_huber_kappa <= 0:
                raise ValueError("model.quantile.huber_kappa must be finite and positive")
            self.quantile_repval_grad = quantile_config.get("repval_grad", True)
            if not isinstance(self.quantile_repval_grad, bool):
                raise ValueError("model.quantile.repval_grad must be a boolean")
            # Legacy categorical checkpoints retain exactly their previous keys.
            self.register_buffer("_categorical_quantile_marker", torch.tensor(1, dtype=torch.int8))
        self.register_load_state_dict_pre_hook(self._check_value_ensemble_checkpoint)
        self.distance_space = str(config.get("distance_space", "raw"))
        if self.distance_space not in ("raw", "symlog"):
            raise ValueError("model.distance_space must be 'raw' or 'symlog'")
        self.ucb_beta = float(config.get("beta", 0.1))
        if not math.isfinite(self.ucb_beta) or self.ucb_beta < 0:
            raise ValueError("model.beta must be finite and non-negative")

        trunc = config.get("dynamic_trunc", {})
        self.dynamic_trunc_enabled = bool(trunc.get("enabled", True))
        self.reward_bank_config = RewardBankConfig.from_settings(trunc.get("reward_bank"))
        if self.reward_bank_config is not None and (not self.dynamic_trunc_enabled or self.uncer_metric != "wasser"):
            raise ValueError("reward_bank requires dynamic_trunc.enabled=true and uncer_metric=wasser")
        self.dynamic_trunc_warmup_steps = trunc.get("warmup_steps", 50_000)
        if (
            isinstance(self.dynamic_trunc_warmup_steps, bool)
            or not isinstance(self.dynamic_trunc_warmup_steps, int)
            or self.dynamic_trunc_warmup_steps < 0
        ):
            raise ValueError("dynamic_trunc.warmup_steps must be a non-negative integer")
        if self.dynamic_trunc_enabled and self.value_ensemble_size < 2:
            raise ValueError(
                "Dynamic truncation requires at least 2 value heads; "
                "set model.dynamic_trunc.enabled=false for a single-head baseline"
            )
        self.dynamic_trunc_quantile = float(trunc.get("quantile", 0.95))
        self.dynamic_trunc_threshold_scale = float(trunc.get("threshold_scale", 1.0))
        self.dynamic_trunc_min_horizon = trunc.get("min_horizon", 8)
        bypass_prob = trunc.get("bypass_prob", 0.0)
        if isinstance(bypass_prob, bool) or not isinstance(bypass_prob, (int, float)) or not 0 <= bypass_prob <= 1:
            raise ValueError("dynamic_trunc.bypass_prob must be a finite probability in [0, 1]")
        self.dynamic_trunc_bypass_prob = float(bypass_prob)
        if not 0.0 <= self.dynamic_trunc_quantile <= 1.0:
            raise ValueError("dynamic_trunc.quantile must be in [0, 1]")
        if not math.isfinite(self.dynamic_trunc_threshold_scale) or self.dynamic_trunc_threshold_scale <= 0:
            raise ValueError("dynamic_trunc.threshold_scale must be finite and positive")
        if (
            isinstance(self.dynamic_trunc_min_horizon, bool)
            or not isinstance(self.dynamic_trunc_min_horizon, int)
            or self.dynamic_trunc_min_horizon < 0
        ):
            raise ValueError("dynamic_trunc.min_horizon must be a non-negative integer")
        if self.imag_horizon < 1:
            raise ValueError("imag_horizon must be at least 1")
        self.trunc_kappa = ThresholdEMA(float(trunc.get("threshold_ema", 0.999))) if self.dynamic_trunc_enabled else None

        adv_trunc = trunc.get("advantage", {})
        self.adv_trunc_mode = str(adv_trunc.get("mode", "off"))
        self.adv_trunc_max_factor = float(adv_trunc.get("max_factor", 2.0))
        if self.adv_trunc_mode not in ("off", "positive_only", "signed"):
            raise ValueError("dynamic_trunc.advantage.mode must be 'off', 'positive_only' or 'signed'")
        if not math.isfinite(self.adv_trunc_max_factor) or self.adv_trunc_max_factor < 1:
            raise ValueError("dynamic_trunc.advantage.max_factor must be finite and >= 1")
        self.adv_scale = None
        if self.dynamic_trunc_enabled and self.adv_trunc_mode != "off":
            if self.uncer_metric == "ucb":
                raise ValueError("Advantage truncation requires nonnegative uncertainty; ucb is not supported")
            self.adv_scale = AdvantageScaleEMA(
                quantile=float(adv_trunc.get("scale_quantile", 0.9)),
                decay=float(adv_trunc.get("scale_ema", 0.99)),
                eps=float(adv_trunc.get("scale_eps", 1e-6)),
            )

        # World model components
        shapes = {k: tuple(v.shape) for k, v in obs_space.spaces.items()}
        self.encoder = networks.MultiEncoder(config.encoder, shapes)
        self.embed_size = self.encoder.out_dim
        self.rssm = rssm.RSSM(
            config.rssm,
            self.embed_size,
            self.act_dim,
        )
        self.reward = networks.MLPHead(config.reward, self.rssm.feat_size)
        self.cont = networks.MLPHead(config.cont, self.rssm.feat_size)

        config.actor.shape = (act_space.n,) if hasattr(act_space, "n") else tuple(map(int, act_space.shape))
        self.act_discrete = False
        if hasattr(act_space, "multi_discrete"):
            config.actor.dist = config.actor.dist.multi_disc
            self.act_discrete = True
        elif hasattr(act_space, "discrete"):
            config.actor.dist = config.actor.dist.disc
            self.act_discrete = True
        else:
            config.actor.dist = config.actor.dist.cont

        # Actor-critic components
        self.actor = networks.MLPHead(config.actor, self.rssm.feat_size)
        if self.mixed_value_ensemble:
            # Resolve Hydra parent interpolations before making a standalone copy.
            quantile_critic = OmegaConf.create(OmegaConf.to_container(config.critic, resolve=True))
            quantile_critic.shape = [self.num_quantiles]
            quantile_critic.dist = {"name": "quantile", "huber_kappa": self.quantile_huber_kappa}
            self.value = nn.ModuleList(
                [
                    networks.MLPHead(config.critic, self.rssm.feat_size),
                    networks.MLPHead(quantile_critic, self.rssm.feat_size),
                ]
            )
            print("Value ensemble: categorical_quantile (2 members)")
        else:
            self.value = nn.ModuleList(
                [networks.MLPHead(config.critic, self.rssm.feat_size) for _ in range(self.value_ensemble_size)]
            )
        self.slow_target_update = int(config.slow_target_update)
        self.slow_target_fraction = float(config.slow_target_fraction)
        self._slow_value = copy.deepcopy(self.value) #约束Value的训练，不要变化太大
        for param in self._slow_value.parameters():
            param.requires_grad = False
        self._slow_value_updates = 0

        self._loss_scales = dict(config.loss_scales) #各个loss前面的系数
        self._log_grads = bool(config.log_grads) #梯度和参数更新统计的日志开关，默认False,用于观察训练是否稳定

        modules = {
            "rssm": self.rssm,
            "actor": self.actor,
            "value": self.value,
            "reward": self.reward,
            "cont": self.cont,
            "encoder": self.encoder,
        }

        if self.rep_loss == "dreamer":
            self.decoder = networks.MultiDecoder(
                config.decoder,
                self.rssm._deter,
                self.rssm.flat_stoch,
                shapes,
            )
            recon = self._loss_scales.pop("recon") #1.0
            self._loss_scales.update({k: recon for k in self.decoder.all_keys})
            modules.update({"decoder": self.decoder})
        elif self.rep_loss == "r2dreamer" or self.rep_loss == "infonce":
            # add projector for latent to embedding
            self.prj = Projector(self.rssm.feat_size, self.embed_size)
            modules.update({"projector": self.prj})
            self.barlow_lambd = float(config.r2dreamer.lambd)
        elif self.rep_loss == "dreamerpro":
            dpc = config.dreamer_pro
            self.warm_up = int(dpc.warm_up)
            self.num_prototypes = int(dpc.num_prototypes)
            self.proto_dim = int(dpc.proto_dim)
            self.temperature = float(dpc.temperature)
            self.sinkhorn_eps = float(dpc.sinkhorn_eps)
            self.sinkhorn_iters = int(dpc.sinkhorn_iters)
            self.ema_update_every = int(dpc.ema_update_every)
            self.ema_update_fraction = float(dpc.ema_update_fraction)
            self.freeze_prototypes_iters = int(dpc.freeze_prototypes_iters)
            self.aug_max_delta = float(dpc.aug.max_delta)
            self.aug_same_across_time = bool(dpc.aug.same_across_time)
            self.aug_bilinear = bool(dpc.aug.bilinear)

            self._prototypes = nn.Parameter(torch.randn(self.num_prototypes, self.proto_dim))
            self.obs_proj = nn.Linear(self.embed_size, self.proto_dim)
            self.feat_proj = nn.Linear(self.rssm.feat_size, self.proto_dim)
            self._ema_encoder = copy.deepcopy(self.encoder)
            self._ema_obs_proj = copy.deepcopy(self.obs_proj)
            for param in self._ema_encoder.parameters():
                param.requires_grad = False
            for param in self._ema_obs_proj.parameters():
                param.requires_grad = False
            self._ema_updates = 0
            modules.update({
                "prototypes": self._prototypes,
                "obs_proj": self.obs_proj,
                "feat_proj": self.feat_proj,
                "ema_encoder": self._ema_encoder,
                "ema_obs_proj": self._ema_obs_proj,
            })
        # count number of parameters in each module
        for key, module in modules.items(): #打印各个网络的大小
            if isinstance(module, nn.Parameter):
                print(f"{module.numel():>14,}: {key}")
            else:
                print(f"{sum(p.numel() for p in module.parameters()):>14,}: {key}")
        self._named_params = OrderedDict()
        for name, module in modules.items():
            if isinstance(module, nn.Parameter):
                self._named_params[name] = module
            else:
                for param_name, param in module.named_parameters():
                    self._named_params[f"{name}.{param_name}"] = param
        print(f"Optimizer has: {sum(p.numel() for p in self._named_params.values())} parameters.")

        def _agc(params):
            clip_grad_agc_(params, float(config.agc), float(config.pmin), foreach=True)

        self._agc = _agc  #自适应梯度裁剪Adaptive Gradient Clipping，在optimizer更新前，缩小过大的梯度
        self._optimizer = LaProp(
            self._named_params.values(),
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
        )
        self._scaler = GradScaler() #保护小梯度

        def lr_lambda(step):
            if config.warmup:
                return min(1.0, (step + 1) / config.warmup)
            return 1.0

        self._scheduler = LambdaLR(self._optimizer, lr_lambda=lr_lambda) #先逐渐增大学习率，再保持不变

        self.reconstruction_config = None
        self.reconstruction_updates = 0
        self._reconstruction_candidates = None
        self.physics_head = None
        physics_config = config.get("physics_decoder", {})
        self.physics_grad_to_wm = bool(physics_config.get("grad_to_wm", False))
        if physics_config.get("enabled", False):
            from reconstruction.decoder import Float64Adam, OnlinePhysicsDecoder

            self.physics_head = OnlinePhysicsDecoder(self.rssm.feat_size, physics_config)
            self.physics_optimizer = Float64Adam(self.physics_head.parameters(), lr=float(physics_config.lr))
            self.physics_loss_scale = float(physics_config.loss_scale)
            self.physics_grad_clip = float(physics_config.grad_clip)
        self.train()
        self.clone_and_freeze()    #把所有网络都克隆一份，以供actor-critic learning使用
        if config.compile:
            print("Compiling update function with torch.compile...")
            self._cal_grad = torch.compile(self._cal_grad, mode="reduce-overhead")

    @staticmethod
    def _check_value_ensemble_checkpoint(
        module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """Reject cross-mode loads before copying even shape-compatible parameters."""
        key = prefix + "_categorical_quantile_marker"
        if (key in state_dict) != module.mixed_value_ensemble:
            raise RuntimeError("Value ensemble mode mismatch: categorical and categorical_quantile checkpoints differ")
        if key in state_dict:
            marker = state_dict[key]
            if not torch.is_tensor(marker) or marker.ndim != 0 or marker.item() != 1:
                raise RuntimeError("Unsupported categorical_quantile checkpoint marker")

    def _update_slow_target(self):
        """Update each slow value head from its matching online head."""
        if self._slow_value_updates % self.slow_target_update == 0:
            with torch.no_grad():
                mix = self.slow_target_fraction
                for v, s in zip(self.value.parameters(), self._slow_value.parameters()):
                    s.data.copy_(mix * v.data + (1 - mix) * s.data)
        self._slow_value_updates += 1

    def train(self, mode=True):
        super().train(mode)
        # slow_value should be always eval mode
        self._slow_value.train(False)
        return self

    def clone_and_freeze(self):
        # NOTE: "requires_grad" affects whether a parameter is updated
        # not whether gradients flow through its operations
        self._frozen_encoder = copy.deepcopy(self.encoder)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.encoder.named_parameters(), self._frozen_encoder.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_rssm = copy.deepcopy(self.rssm)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.rssm.named_parameters(), self._frozen_rssm.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_reward = copy.deepcopy(self.reward)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.reward.named_parameters(), self._frozen_reward.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_cont = copy.deepcopy(self.cont)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.cont.named_parameters(), self._frozen_cont.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_actor = copy.deepcopy(self.actor)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.actor.named_parameters(), self._frozen_actor.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_value = copy.deepcopy(self.value)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.value.named_parameters(), self._frozen_value.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_slow_value = copy.deepcopy(self._slow_value)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self._slow_value.named_parameters(), self._frozen_slow_value.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        # Re-establish shared memory after moving the model to a new device
        self.clone_and_freeze()
        return self

    @torch.no_grad()
    def act(self, obs, state, eval=False):
        """Policy inference step."""
        # obs: dict of (B, *), state: (stoch: (B, S, K), deter: (B, D), prev_action: (B, A))
        torch.compiler.cudagraph_mark_step_begin()
        p_obs = self.preprocess(obs) # 图像预处理
        # (B, E)
        embed = self._frozen_encoder(p_obs)
        prev_stoch, prev_deter, prev_action = (
            state["stoch"],
            state["deter"],
            state["prev_action"],
        )
        # (B, S, K), (B, D)
        stoch, deter, _ = self._frozen_rssm.obs_step(prev_stoch, prev_deter, prev_action, embed, obs["is_first"])
        # (B, F)
        feat = self._frozen_rssm.get_feat(stoch, deter)
        action_dist = self._frozen_actor(feat)
        # (B, A)
        action = action_dist.mode if eval else action_dist.rsample() #在高斯分布中采样, .mode返回均值/mu，所以在推理时的action没有不确定性
        return action, TensorDict(
            {"stoch": stoch, "deter": deter, "prev_action": action},
            batch_size=state.batch_size,
        )

    @staticmethod
    def validate_reconstruction_requirements(
        *, physics_enabled, truncation_enabled, rep_loss, min_horizon, imag_horizon
    ):
        """Shared by the early training check and direct model configuration."""
        if not physics_enabled:
            raise ValueError("reconstruction.enabled requires model.physics_decoder.enabled")
        if not truncation_enabled:
            raise ValueError("reconstruction.enabled requires model.dynamic_trunc.enabled")
        if min_horizon >= imag_horizon:
            raise ValueError("Reconstruction requires dynamic_trunc.min_horizon < imag_horizon to produce candidates")
        if rep_loss not in ("dreamer", "r2dreamer"):
            raise ValueError("Branch losses currently support dreamer and r2dreamer representations")

    def configure_reconstruction(self, config):
        self.validate_reconstruction_requirements(
            physics_enabled=self.physics_head is not None,
            truncation_enabled=self.dynamic_trunc_enabled,
            rep_loss=self.rep_loss,
            min_horizon=self.dynamic_trunc_min_horizon,
            imag_horizon=self.imag_horizon,
        )
        self.reconstruction_config = config

    @property
    def reconstruction_candidates(self):
        """Read-only view; consumers use take_reconstruction_candidates to drain it."""
        return self._reconstruction_candidates

    def take_reconstruction_candidates(self):
        packet = self._reconstruction_candidates
        self._reconstruction_candidates = None
        return packet

    def candidate_distance_statistics(self):
        """Describe the deterministic coordinates used by the host-side deduplicator."""
        split = self.rssm.flat_stoch
        return dict(
            flat_stoch=split,
            deter_mean=self.physics_head.input_mean[split:].detach().cpu().numpy(),
            deter_scale=self.physics_head.input_scale[split:].detach().cpu().numpy(),
        )

    @torch.no_grad()
    def decode_physics(self, features):
        if self.physics_head is None:
            raise ValueError("Physics decoder is disabled")
        with autocast(device_type=self.device.type, enabled=False):
            return self.physics_head(torch.as_tensor(features, device=self.device))

    @torch.no_grad()
    def reconstruction_visualization(self, state, depths, seed):
        """Decode one shared imagined trajectory through both visualization paths.

        Use separate RNG state without updating normalizers, gradients or losses.
        The caller supplies already observed current latents, not another obs_step.
        """
        if self.physics_head is None or self.rep_loss != "dreamer" or "image" not in self.decoder.cnn_shapes:
            raise ValueError("Reconstruction visualization requires physics and native image decoders")
        devices = []
        if self.device.type == "cuda":
            devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(int(seed))
            for device in devices:
                torch.cuda.default_generators[device].manual_seed(int(seed))
            with autocast(device_type=self.device.type, dtype=torch.float16):
                features, actions = self._imagine(
                    (state["stoch"].detach().clone(), state["deter"].detach().clone()), max(depths) + 1
                )
                selected = features[:, depths].clone()
                stoch, deter = self.rssm.state_from_feat(selected)
                native = self.decoder(stoch, deter)["image"].mode()
            cores = self.decode_physics(selected)
            return dict(
                features=selected.cpu(),
                actions=actions.cpu(),
                predicted_core=cores.cpu(),
                native_images=native.clamp(0, 1).mul(255).round().to(torch.uint8).cpu(),
            )

    @torch.no_grad()
    def act_with_seeds(self, obs, state, seed_features, seed_actions):
        """Use saved current latents/actions at branch roots; observe other slots normally."""
        root = obs["is_branch"].reshape(-1)
        normal = (~root).nonzero().flatten()
        roots = root.nonzero().flatten()
        result, action = state.clone(), state["prev_action"].clone()
        if len(normal):
            action[normal], normal_state = self.act(obs[normal].clone(), state[normal], eval=False)
            result[normal] = normal_state
        if len(roots):
            features = torch.as_tensor(seed_features, device=self.device)
            actions = torch.as_tensor(seed_actions, device=self.device, dtype=action.dtype)
            if features.shape[0] != len(roots) or actions.shape[0] != len(roots):
                raise ValueError("Branch seeds must match the root slots in ascending order")
            stoch, deter = self.rssm.state_from_feat(features)
            action[roots] = actions
            result["stoch"][roots] = stoch.to(result["stoch"].dtype)
            result["deter"][roots] = deter.to(result["deter"].dtype)
            result["prev_action"][roots] = actions
        return action, result

    @torch.no_grad()
    def get_initial_state(self, B):
        stoch, deter = self.rssm.initial(B)
        action = torch.zeros(B, self.act_dim, dtype=torch.float32, device=self.device)
        return TensorDict({"stoch": stoch, "deter": deter, "prev_action": action}, batch_size=(B,))

    @torch.no_grad()
    def video_pred(self, data, initial):
        torch.compiler.cudagraph_mark_step_begin()
        p_data = self.preprocess(data)
        return self._video_pred(p_data, initial)

    def _video_pred(self, data, initial):
        """Video prediction utility."""
        if self.rep_loss != "dreamer":
            raise NotImplementedError("video_pred requires decoder and is only supported when rep_loss == 'dreamer'.")

        B = min(data["action"].shape[0], 6)
        # (B, T, E)
        embed = self.encoder(data)

        post_stoch, post_deter, _ = self.rssm.observe(
            embed[:B, :5],
            data["action"][:B, :5],
            tuple(val[:B] for val in initial),
            data["is_first"][:B, :5],
            data["is_branch"][:B, :5] if "is_branch" in data else None,
            (data["branch_stoch"][:B, :5], data["branch_deter"][:B, :5]) if "is_branch" in data else None,
        )
        recon = self.decoder(post_stoch, post_deter)["image"].mode()[:B]
        init_stoch, init_deter = post_stoch[:, -1], post_deter[:, -1]
        prior_stoch, prior_deter = self.rssm.imagine_with_action(
            init_stoch,
            init_deter,
            data["action"][:B, 5:],
        )
        openl = self.decoder(prior_stoch, prior_deter)["image"].mode()
        model = torch.cat([recon[:, :5], openl], 1)
        truth = data["image"][:B]
        error = (model - truth + 1.0) / 2.0
        return torch.cat([truth, model, error], 2)

    def update(self, replay_buffer, *, env_step=0):
        """Optimize one batch; env_step uses the trainer's action-repeat-scaled Step."""
        data, index, initial = replay_buffer.sample()
        torch.compiler.cudagraph_mark_step_begin()
        if self.physics_head is not None:
            self.physics_head.validate_labels(data["physics", "core"])
        p_data = self.preprocess(data)
        self._update_slow_target()
        if self.rep_loss == "dreamerpro":
            self.ema_update()
        metrics = {}
        # Only a boolean enters the compiled function, not the changing environment step.
        truncation_active = self.dynamic_trunc_enabled and env_step >= self.dynamic_trunc_warmup_steps
        collect_candidates = (
            self.reconstruction_config is not None
            and self.reconstruction_updates % self.reconstruction_config.candidates.refresh_every_updates == 0
        )
        grad_kwargs = {"truncation_active": truncation_active}
        if self.reconstruction_config is not None:
            grad_kwargs["collect_candidates"] = collect_candidates
        if self.reward_bank_config is not None:
            grad_kwargs["bank_view"] = replay_buffer.reward_bank_view()
        with autocast(device_type=self.device.type, dtype=torch.float16):
            (stoch, deter), mets = self._cal_grad(p_data, initial, **grad_kwargs)
        self._reconstruction_candidates = mets.pop("_candidates", None)
        self.reconstruction_updates += 1
        self._scaler.unscale_(self._optimizer)  # unscale grads in params
        if self.rep_loss == "dreamerpro" and self._ema_updates < self.freeze_prototypes_iters:
            self._prototypes.grad.zero_()
        if self._log_grads:
            old_params = [p.data.clone().detach() for p in self._named_params.values()]
            grads = [p.grad for p in self._named_params.values() if p.grad is not None]  # log grads before clipping
            grad_norm = tools.compute_global_norm(grads)
            grad_rms = tools.compute_rms(grads)
            mets["opt/grad_norm"] = grad_norm
            mets["opt/grad_rms"] = grad_rms
        self._agc(self._named_params.values())  # clipping
        if self.physics_head is not None and self.physics_grad_to_wm:
            self._scaler.unscale_(self.physics_optimizer)
            torch.nn.utils.clip_grad_norm_(self.physics_head.parameters(), self.physics_grad_clip)
            self._scaler.step(self.physics_optimizer)
            self.physics_optimizer.zero_grad(set_to_none=True)
        self._scaler.step(self._optimizer)  # update params
        self._scaler.update()  # adjust scale
        self._scheduler.step()  # increment scheduler
        self._optimizer.zero_grad(set_to_none=True)  # reset grads
        mets["opt/lr"] = self._scheduler.get_lr()[0]
        mets["opt/grad_scale"] = self._scaler.get_scale()
        if self._log_grads:
            updates = [(new - old) for (new, old) in zip(self._named_params.values(), old_params)]
            update_rms = tools.compute_rms(updates)
            params_rms = tools.compute_rms(self._named_params.values())
            mets["opt/param_rms"] = params_rms
            mets["opt/update_rms"] = update_rms
        if self.physics_head is not None and not self.physics_grad_to_wm:
            feat = self.rssm.get_feat(stoch.detach(), deter.detach())
            loss = self.physics_head.training_loss(
                feat, data["physics", "core"], data.get("physics_valid"), validate=False
            )
            (loss * self.physics_loss_scale).backward()
            torch.nn.utils.clip_grad_norm_(self.physics_head.parameters(), self.physics_grad_clip)
            self.physics_optimizer.step()
            self.physics_optimizer.zero_grad(set_to_none=True)
            mets["loss/physics"] = loss.detach()
        metrics.update(mets)
        # update latent vectors in replay buffer
        replay_buffer.update(index, stoch.detach(), deter.detach())
        if self.reward_bank_config is not None:
            metrics.update(replay_buffer.refresh_reward_bank(index, self.rssm.get_feat, self.reward))
        return metrics

    def _cal_grad(self, data, initial, *, truncation_active=None, collect_candidates=False, bank_view=None):
        """Compute gradients for one batch.

        Notes
        -----
        This function computes:
        1) World model loss (dynamics + representation)
        2) Optional representation loss variants (Dreamer, R2-Dreamer, InfoNCE, DreamerPro)
        3) Imagination rollouts for actor-critic updates
        4) Replay-based value learning
        """
        # data: dict of (B, T, *), initial: (stoch: (B, S, K), deter: (B, D))
        losses = {}
        metrics = {}
        # Direct calls without a trainer step are treated as Step 0.
        if truncation_active is None:
            truncation_active = self.dynamic_trunc_warmup_steps == 0
        truncation_active = self.dynamic_trunc_enabled and truncation_active
        B, T = data.shape

        # === World model: posterior rollout and KL losses ===
        # (B, T, E)
        embed = self.encoder(data)
        # (B, T, S, K), (B, T, D), (B, T, S, K)
        branch = data.get("is_branch")
        seeds = (data["branch_stoch"], data["branch_deter"]) if branch is not None else None
        post_stoch, post_deter, post_logit = self.rssm.observe(
            embed, data["action"], initial, data["is_first"], branch, seeds)
        valid = ~branch.squeeze(-1) if branch is not None else None

        def supervised_mean(value):
            if valid is None:
                return value.mean()
            mask = valid.reshape(*valid.shape, *([1] * (value.ndim - 2))).expand_as(value)
            return torch.where(mask, value, 0).sum() / mask.sum().clamp_min(1)

        # (B, T, S, K)
        _, prior_logit = self.rssm.prior(post_deter)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
        losses["dyn"] = supervised_mean(dyn_loss)
        losses["rep"] = supervised_mean(rep_loss)
        # === Representation / auxiliary losses ===
        # (B, T, F)
        feat = self.rssm.get_feat(post_stoch, post_deter)
        if self.rep_loss == "dreamer":
            recon_losses = {
                key: supervised_mean(-dist.log_prob(data[key]))
                for key, dist in self.decoder(post_stoch, post_deter).items()
            }
            losses.update(recon_losses)
        elif self.rep_loss == "r2dreamer":
            # R2-Dreamer: Barlow Twins style redundancy reduction between latent features and encoder embeddings.
            # Flatten batch/time dims for a single cross-correlation matrix.
            # (B, T, F) -> (B*T, F)
            x1 = self.prj(feat[:, :].reshape(B * T, -1))
            # (B, T, E) -> (B*T, E)
            x2 = embed.reshape(B * T, -1).detach()  # this detach is important

            losses["barlow"] = networks.barlow_loss(x1, x2, self.barlow_lambd, valid)
        elif self.rep_loss == "infonce":
            # Contrastive (InfoNCE) objective between projected latent features and encoder embeddings.
            # (B, T, F) -> (B*T, F)
            x1 = self.prj(feat[:, :].reshape(B * T, -1))
            # (B, T, E) -> (B*T, E)
            x2 = embed.reshape(B * T, -1).detach()  # this detach is important
            logits = torch.matmul(x1, x2.T)
            norm_logits = logits - torch.max(logits, 1)[0][:, None]
            labels = torch.arange(norm_logits.shape[0]).long().to(self.device)
            losses["infonce"] = torch.nn.functional.cross_entropy(norm_logits, labels)
        elif self.rep_loss == "dreamerpro":
            # DreamerPro uses augmentation + EMA targets + Sinkhorn assignment.
            with torch.no_grad():
                data_aug = self.augment_data(data)
                initial_aug = (
                    # (B, ...) -> (2B, ...)
                    torch.cat([initial[0], initial[0]], dim=0),
                    torch.cat([initial[1], initial[1]], dim=0),
                )
                ema_proj = self.ema_proj(data_aug)

            embed_aug = self.encoder(data_aug)
            post_stoch_aug, post_deter_aug, _ = self.rssm.observe(
                embed_aug, data_aug["action"], initial_aug, data_aug["is_first"]
            )
            proto_losses = self.proto_loss(post_stoch_aug, post_deter_aug, embed_aug, ema_proj)
            losses.update(proto_losses)
        else:
            raise NotImplementedError

        # reward and continue
        losses["rew"] = supervised_mean(-self.reward(feat).log_prob(to_f32(data["reward"])))
        cont = 1.0 - to_f32(data["is_terminal"])
        losses["con"] = supervised_mean(-self.cont(feat).log_prob(cont))
        # log
        metrics["dyn_entropy"] = supervised_mean(self.rssm.get_dist(prior_logit).entropy())
        metrics["rep_entropy"] = supervised_mean(self.rssm.get_dist(post_logit).entropy())

        # === Imagination rollout for actor-critic ===
        # (B*T, S, K), (B*T, D)
        start = (
            post_stoch.reshape(-1, *post_stoch.shape[2:]).detach(),
            post_deter.reshape(-1, *post_deter.shape[2:]).detach(),
        )
        # (B, T, ...) -> (B*T, ...)
        imag_feat, imag_action = self._imagine(start, self.imag_horizon + 1)
        imag_feat, imag_action = imag_feat.detach(), imag_action.detach()

        # (B*T, T_imag, 1)
        imag_reward = self._frozen_reward(imag_feat).mode()
        # (B*T, T_imag, 1)  probability of continuation
        imag_cont = self._frozen_cont(imag_feat).mean
        # (value_ensemble_size, B*T, T_imag, 1)
        imag_values = torch.stack([head(imag_feat).mode() for head in self._frozen_value])
        imag_slow_values = torch.stack([head(imag_feat).mode() for head in self._frozen_slow_value])
        if self.mixed_value_ensemble:
            # Expectation of the equal categorical/quantile mixture, in raw returns.
            imag_value = imag_values.mean(dim=0)
        elif self.value_ensemble_size == 1:
            imag_value = imag_values[0]
        else:
            # One pair per update, shared by batch, time, bootstrap, and advantage.
            value_pair = torch.randperm(self.value_ensemble_size, device=imag_feat.device)[:2]
            # (B*T, T_imag, 1): average scalar predictions, not distribution logits.
            imag_value = imag_values.index_select(0, value_pair).mean(dim=0)
        imag_value_dist = [head(imag_feat) for head in self.value]
        # (B*T, H, 1): each trajectory gates on its own current-state score.
        imag_uncertainty = cal_ens_uncertainty(
            imag_value_dist, imag_values, self.uncer_metric, beta=self.ucb_beta, distance_space=self.distance_space
        )
        disc = 1 - 1 / self.horizon
        # (B*T, T_imag, 1)
        weight = torch.cumprod(imag_cont * disc, dim=1)
        loss_mask = 1.0
        last = torch.zeros_like(imag_cont)
        term = 1 - imag_cont
        # Keep the untruncated advantage available independently of the optional gate.
        # It uses the same trajectory/value baseline; no extra rollout or head sampling.
        full_ret = self._lambda_return(last, term, imag_reward, imag_value, imag_value, disc, self.lamb)
        full_adv = (full_ret - imag_value[:, :-1]).detach().float()
        metrics["imag_adv_full_raw"] = full_adv.mean(dim=0)
        trunc_score = imag_uncertainty
        if self.adv_scale is not None:
            gate_adv, adv_scale = self.adv_scale(full_adv)
            trunc_score = advantage_truncation_score(
                imag_uncertainty, gate_adv, mode=self.adv_trunc_mode, max_factor=self.adv_trunc_max_factor
            )
            metrics["imag_adv_full"] = gate_adv.mean(dim=0)
            metrics["imag_trunc_score"] = trunc_score.mean(dim=0)
            metrics["dynamic_trunc/adv_scale"] = adv_scale
        if self.dynamic_trunc_enabled:
            raw_threshold = torch.quantile(imag_uncertainty[:, 0].reshape(-1), self.dynamic_trunc_quantile)
            raw_threshold = raw_threshold * self.dynamic_trunc_threshold_scale
            threshold = self.trunc_kappa(raw_threshold)
            if truncation_active:
                prefix_mask = build_truncation_mask(trunc_score, threshold, self.dynamic_trunc_min_horizon)
                if bank_view is not None:
                    before_bank = prefix_mask.float().sum(dim=1).mean()
                    arrivals = imag_feat[:, 1:]
                    if self.reward_bank_config.distance_input == "deter":
                        arrivals = arrivals[..., -post_deter.shape[-1]:]
                    trunc_score, hits = discount_reward_prefix(
                        trunc_score, arrivals, bank_view, self.reward_bank_config
                    )
                    prefix_mask = build_truncation_mask(trunc_score, threshold, self.dynamic_trunc_min_horizon)
                    metrics["imag_trunc_score"] = trunc_score.mean(dim=0)
                    metrics["reward_bank/hit_rate"] = hits.float().mean()
                    metrics["reward_bank/trajectory_hit_rate"] = hits.any(dim=1).float().mean()
                    metrics["reward_bank/horizon_before"] = before_bank
                trunc_mask, bypass_rate = apply_trajectory_bypass(prefix_mask, self.dynamic_trunc_bypass_prob)
                loss_mask = normalized_mask(trunc_mask)
                last = mask_to_last(trunc_mask)
                keep_rate = trunc_mask.float().mean()
                effective_horizon = trunc_mask.float().sum(dim=1).mean()
                horizon_before_bypass = (
                    effective_horizon
                    if self.dynamic_trunc_bypass_prob == 0.0
                    else prefix_mask.float().sum(dim=1).mean()
                )
            else:
                keep_rate = imag_uncertainty.new_tensor(1.0)
                effective_horizon = imag_uncertainty.new_tensor(float(self.imag_horizon))
                horizon_before_bypass = effective_horizon
                bypass_rate = imag_uncertainty.new_zeros(())
                if bank_view is not None:
                    metrics["reward_bank/hit_rate"] = bypass_rate
                    metrics["reward_bank/trajectory_hit_rate"] = bypass_rate
                    metrics["reward_bank/horizon_before"] = effective_horizon
            if bank_view is not None:
                metrics["reward_bank/horizon_after"] = horizon_before_bypass
            metrics["dynamic_trunc/active"] = imag_uncertainty.new_tensor(float(truncation_active))
            metrics["dynamic_trunc/threshold_raw"] = raw_threshold
            metrics["dynamic_trunc/threshold"] = threshold
            metrics["dynamic_trunc/keep_rate"] = keep_rate
            metrics["dynamic_trunc/effective_horizon"] = effective_horizon
            metrics["dynamic_trunc/effective_horizon_before_bypass"] = horizon_before_bypass
            metrics["dynamic_trunc/bypass_rate"] = bypass_rate
            if self.adv_scale is not None:
                actual_mask = trunc_mask if truncation_active else torch.ones_like(trunc_score, dtype=torch.bool)
                raw_mask = (
                    build_truncation_mask(imag_uncertainty, threshold, self.dynamic_trunc_min_horizon)
                    if truncation_active
                    else actual_mask
                )
                positive_drop, negative_drop = advantage_drop_fractions(full_adv, weight[:, :-1], actual_mask)
                metrics["dynamic_trunc/raw_effective_horizon"] = raw_mask.float().sum(dim=1).mean()
                metrics["dynamic_trunc/positive_adv_drop_fraction"] = positive_drop
                metrics["dynamic_trunc/negative_adv_drop_fraction"] = negative_drop
        if collect_candidates and truncation_active:
            depth = trunc_mask.squeeze(-1).sum(1).long()
            row = torch.arange(B * T, device=imag_feat.device)
            safe_depth = depth.clamp(max=self.imag_horizon - 1)
            score = full_adv[row, safe_depth, 0]
            eligible = (
                (depth < self.imag_horizon)
                & (score > 0)
                & ~data["is_recon"].reshape(-1)
                & ~data["is_last"].reshape(-1)
            )
            ranked = torch.where(eligible, score, -torch.inf)
            n = min(B * T, self.reconstruction_config.candidates.capacity)
            selected = torch.topk(ranked, n).indices
            metrics["_candidates"] = {
                "score": ranked[selected].detach(),
                "depth": depth[selected].detach(),
                "feature": imag_feat[selected, safe_depth[selected]].detach(),
                "actions": imag_action[selected].detach(),
                "origin": data["origin"].reshape(-1, 2)[selected].detach(),
                "context": data["physics", "context"].reshape(B * T, -1)[selected].detach(),
            }
        # Reuse full returns without truncation; otherwise keep the original masked recursion.
        ret = (
            full_ret
            if not truncation_active
            else self._lambda_return(last, term, imag_reward, imag_value, imag_value, disc, self.lamb)
        )  # (B*T, T_imag-1, 1)
        ret_for_stats = torch.where(trunc_mask, ret, imag_value[:, :-1]) if truncation_active else ret
        ret_offset, ret_scale = self.return_ema(ret_for_stats)
        # (B*T, T_imag-1, 1)
        adv = (ret - imag_value[:, :-1]) / ret_scale

        policy = self.actor(imag_feat)
        # (B*T, T_imag-1, 1)
        logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1)
        entropy = policy.entropy()[:, :-1].unsqueeze(-1)
        losses["policy"] = torch.mean(
            weight[:, :-1].detach() * loss_mask * -(logpi * adv.detach() + self.act_entropy * entropy)
        )

        # (B*T, T_imag, 1)
        tar_padded = torch.cat([ret, 0 * ret[:, -1:]], 1) #补一个0，(M,15,1) -> (M,16,1)
        losses["value"] = self._value_loss(
            imag_value_dist, tar_padded, imag_slow_values, weight, loss_mask, metrics=metrics, prefix="value"
        )
        # log
        ret_normed = (ret - ret_offset) / ret_scale
        metrics["ret"] = torch.mean(ret_normed)
        metrics["ret_005"] = self.return_ema.ema_vals[0]
        metrics["ret_095"] = self.return_ema.ema_vals[1]
        metrics["adv"] = torch.mean(adv)
        metrics["adv_std"] = torch.std(adv)
        metrics["con"] = torch.mean(imag_cont)
        metrics["rew"] = torch.mean(imag_reward)
        metrics["val"] = torch.mean(imag_value)
        metrics["tar"] = torch.mean(ret)
        metrics["slowval"] = torch.mean(imag_slow_values)
        metrics["value_ensemble_std"] = imag_values.std(dim=0, unbiased=False).mean()
        if self.mixed_value_ensemble:
            metrics["value_ensemble_size"] = imag_value.new_tensor(self.value_ensemble_size)
        uncertainty_metric = f"imag_{self.uncer_metric}"
        metrics[uncertainty_metric] = imag_uncertainty.mean(dim=0)  # (H, 1), retaining the imagination time axis
        metrics["weight"] = torch.mean(weight)
        metrics["action_entropy"] = torch.mean(entropy)
        metrics.update(tools.tensorstats(imag_action, "action"))

        # === Replay-based value learning (keep gradients through world model) === TODO_JYY，这处很棘手，要考虑rep_value如何分配权重
        last, term, reward = (
            to_f32(data["is_last"]),
            to_f32(data["is_terminal"]),
            to_f32(data["reward"]),
        )
        feat = self.rssm.get_feat(post_stoch, post_deter)
        boot = ret[:, 0].reshape(B, T, 1)
        # Target predictions need no gradients; replay features below remain attached for repval.
        with torch.no_grad():
            values = torch.stack([head(feat).mode() for head in self._frozen_value])
            slow_values = torch.stack([head(feat).mode() for head in self._frozen_slow_value])
        value = values.mean(dim=0)
        disc = 1 - 1 / self.horizon
        weight = 1.0 - last
        if branch is not None:
            jump = branch | data["is_first"]
            last = torch.where(jump, 1., last)
            term = torch.where(jump, 1., term)
            reward = torch.where(jump, 0., reward)
            # The root's outgoing real transition is valid; only its incoming edge is fictitious.
            weight = weight.clone()
            weight[:, :-1] *= (~jump[:, 1:]).float()
            valid_transitions = ~jump
            metrics["reconstruction/batch_valid_fraction"] = (
                (data["is_recon"] & valid_transitions).float().sum()
                / valid_transitions.float().sum().clamp_min(1)
            )
        ret = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)
        ret_padded = torch.cat([ret, 0 * ret[:, -1:]], 1)

        # Keep this attached to the world model so gradients can flow through
        value_dist = self._replay_value_dist(feat)
        losses["repval"] = self._value_loss(
            value_dist, ret_padded, slow_values, weight, metrics=metrics, prefix="repval"
        )
        # log
        metrics.update(tools.tensorstats(ret, "ret_replay"))
        metrics.update(tools.tensorstats(value, "value_replay"))
        metrics.update(tools.tensorstats(slow_values.mean(dim=0), "slow_value_replay"))
        metrics["value_ensemble_std_replay"] = values.std(dim=0, unbiased=False).mean()

        total_loss = sum([v * self._loss_scales[k] for k, v in losses.items()])
        if self.physics_head is not None and self.physics_grad_to_wm:
            # update() validates labels before entering this compiled function.
            physics_loss = self.physics_head.training_loss(
                feat, data["physics", "core"], data.get("physics_valid"), validate=False
            )
            total_loss = total_loss + self.physics_loss_scale * physics_loss
            metrics["loss/physics"] = physics_loss.detach()
        self._scaler.scale(total_loss).backward()

        metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
        metrics.update({"opt/loss": total_loss})
        return (post_stoch, post_deter), metrics

    def _replay_value_dist(self, feat):
        """Detach only the quantile input when disabling its world-model contribution."""
        return [
            head(feat.detach() if self.mixed_value_ensemble and i == 1 and not self.quantile_repval_grad else feat)
            for i, head in enumerate(self.value)
        ]

    def _value_loss(self, value_dists, target, slow_values, weight, loss_mask=1.0, *, metrics=None, prefix="value"):
        """Average member losses using one return target and a matching slow target per member.

        value_dists: list of distributions with batch (B, T), target/weight: (B, T, 1),
        slow_values: (value_ensemble_size, B, T, 1).
        Gradients flow through the features used to construct the distributions when attached.
        """
        target = target.detach()
        weight = weight[:, :-1].detach()
        weight = weight * loss_mask
        losses = []
        for i, dist in enumerate(value_dists):
            nll = -dist.log_prob(target) - dist.log_prob(slow_values[i].detach())
            losses.append(torch.mean(weight * nll[:, :-1].unsqueeze(-1)))
        if self.mixed_value_ensemble and metrics is not None:
            for name, loss in zip(("categorical", "quantile"), losses):
                metrics[f"loss/{prefix}_{name}"] = loss.detach()
        return torch.stack(losses).mean()

    @torch.no_grad()
    def _imagine(self, start, imag_horizon): #TODO_JYY
        """Roll out the policy in latent space."""
        # (B, S, K), (B, D)
        feats = []
        actions = []
        stoch, deter = start
        for _ in range(imag_horizon):
            # (B, F)
            feat = self._frozen_rssm.get_feat(stoch, deter)
            # (B, A)
            action = self._frozen_actor(feat).rsample()
            # Append feat and its corresponding sampled action at the same time step.
            feats.append(feat)
            actions.append(action)
            stoch, deter = self._frozen_rssm.img_step(stoch, deter, action)

        # Stack along sequence dim T_imag.
        # (B, T_imag, F), (B, T_imag, A)
        return torch.stack(feats, dim=1), torch.stack(actions, dim=1)

    @torch.no_grad()
    def _lambda_return(self, last, term, reward, value, boot, disc, lamb):
        """
        lamb=1 means discounted Monte Carlo return.
        lamb=0 means fixed 1-step return.
        """
        assert last.shape == term.shape == reward.shape == value.shape == boot.shape
        live = (1 - to_f32(term))[:, 1:] * disc
        cont = (1 - to_f32(last))[:, 1:] * lamb #TODO_JYY
        interm = reward[:, 1:] + (1 - cont) * live * boot[:, 1:]
        out = [boot[:, -1]]
        for i in reversed(range(live.shape[1])):
            out.append(interm[:, i] + live[:, i] * cont[:, i] * out[-1])
        return torch.stack(list(reversed(out))[:-1], 1)

    @torch.no_grad()
    def preprocess(self, data):
        if "image" in data:
            data["image"] = to_f32(data["image"]) / 255.0
        return data

    @torch.no_grad()
    def augment_data(self, data):
        data_aug = {k: torch.cat([v, v], axis=0) for k, v in data.items()}
        # (B, T, H, W, C) -> (B, T, C, H, W)
        image = data_aug["image"].permute(0, 1, 4, 2, 3)
        data_aug["image"] = self.random_translate(
            image,
            self.aug_max_delta,
            same_across_time=self.aug_same_across_time,
            bilinear=self.aug_bilinear,
        )
        # (B, T, C, H, W) -> (B, T, H, W, C)
        data_aug["image"] = data_aug["image"].permute(0, 1, 3, 4, 2)
        return data_aug

    @torch.no_grad()
    def ema_proj(self, data):
        with torch.no_grad():
            embed = self._ema_encoder(data)
            proj = self._ema_obs_proj(embed)
        return F.normalize(proj, p=2, dim=-1)

    @torch.no_grad()
    def ema_update(self):
        prototypes = F.normalize(self._prototypes, p=2, dim=-1)
        self._prototypes.data.copy_(prototypes)
        if self._ema_updates % self.ema_update_every == 0:
            mix = self.ema_update_fraction if self._ema_updates > 0 else 1.0
            for s, d in zip(self.encoder.parameters(), self._ema_encoder.parameters()):
                d.data.copy_(mix * s.data + (1 - mix) * d.data)
            for s, d in zip(self.obs_proj.parameters(), self._ema_obs_proj.parameters()):
                d.data.copy_(mix * s.data + (1 - mix) * d.data)
        self._ema_updates += 1

    def sinkhorn(self, scores):
        """Sinkhorn-Knopp normalization.

        Notes
        -----
        Given a score matrix, we iteratively normalize rows and columns in log
        space so that the resulting assignment matrix is approximately doubly
        stochastic.
        """
        shape = scores.shape
        K = shape[0]
        scores = scores.reshape(-1)
        log_Q = F.log_softmax(scores / self.sinkhorn_eps, dim=0)
        log_Q = log_Q.reshape(K, -1)
        N = log_Q.shape[1]
        for _ in range(self.sinkhorn_iters):
            log_row_sums = torch.logsumexp(log_Q, dim=1, keepdim=True)
            log_Q = log_Q - log_row_sums - math.log(K)
            log_col_sums = torch.logsumexp(log_Q, dim=0, keepdim=True)
            log_Q = log_Q - log_col_sums - math.log(N)
        log_Q = log_Q + math.log(N)
        Q = torch.exp(log_Q)
        return Q.reshape(shape)

    def proto_loss(self, post_stoch, post_deter, embed, ema_proj):
        prototypes = F.normalize(self._prototypes, p=2, dim=-1)

        obs_proj = self.obs_proj(embed)
        obs_norm = torch.norm(obs_proj, dim=-1)
        obs_proj = F.normalize(obs_proj, p=2, dim=-1)

        B, T = obs_proj.shape[:2]
        # (B, T, P) -> (B*T, P)
        obs_proj = obs_proj.reshape(B * T, -1)
        obs_scores = torch.matmul(obs_proj, prototypes.T)
        # (B*T, K) -> (B, T, K) -> (K, B, T)
        obs_scores = obs_scores.reshape(B, T, -1).permute(2, 0, 1)
        obs_scores = obs_scores[:, :, self.warm_up :]
        obs_logits = F.log_softmax(obs_scores / self.temperature, dim=0)
        obs_logits_1, obs_logits_2 = torch.chunk(obs_logits, 2, dim=1)

        # (B, T, P) -> (B*T, P)
        ema_proj = ema_proj.reshape(B * T, -1)
        ema_scores = torch.matmul(ema_proj, prototypes.T)
        # (B*T, K) -> (B, T, K) -> (K, B, T)
        ema_scores = ema_scores.reshape(B, T, -1).permute(2, 0, 1)
        ema_scores = ema_scores[:, :, self.warm_up :]
        ema_scores_1, ema_scores_2 = torch.chunk(ema_scores, 2, dim=1)

        with torch.no_grad():
            ema_targets_1 = self.sinkhorn(ema_scores_1)
            ema_targets_2 = self.sinkhorn(ema_scores_2)
        ema_targets = torch.cat([ema_targets_1, ema_targets_2], dim=1)

        feat = self.rssm.get_feat(post_stoch, post_deter)
        feat_proj = self.feat_proj(feat)
        feat_norm = torch.norm(feat_proj, dim=-1)
        feat_proj = F.normalize(feat_proj, p=2, dim=-1)

        # (B, T, P) -> (B*T, P)
        feat_proj = feat_proj.reshape(B * T, -1)
        feat_scores = torch.matmul(feat_proj, prototypes.T)
        # (B*T, K) -> (B, T, K) -> (K, B, T)
        feat_scores = feat_scores.reshape(B, T, -1).permute(2, 0, 1)
        feat_scores = feat_scores[:, :, self.warm_up :]
        feat_logits = F.log_softmax(feat_scores / self.temperature, dim=0)

        swav_loss = -0.5 * torch.mean(torch.sum(ema_targets_2 * obs_logits_1, dim=0)) - 0.5 * torch.mean(
            torch.sum(ema_targets_1 * obs_logits_2, dim=0)
        )
        temp_loss = -torch.mean(torch.sum(ema_targets * feat_logits, dim=0))
        norm_loss = torch.mean(torch.square(obs_norm - 1)) + torch.mean(torch.square(feat_norm - 1))

        return {
            "swav": swav_loss,
            "temp": temp_loss,
            "norm": norm_loss,
        }

    @torch.no_grad()
    def random_translate(self, x, max_delta, same_across_time=False, bilinear=False):
        B, T, C, H, W = x.shape
        x_flat = x.reshape(B * T, C, H, W)
        pad = int(max_delta)

        # Pad
        x_padded = F.pad(x_flat, (pad, pad, pad, pad), "replicate")
        h_padded, w_padded = H + 2 * pad, W + 2 * pad

        # Create base grid
        eps_h = 1.0 / h_padded
        eps_w = 1.0 / w_padded
        arange_h = torch.linspace(-1.0 + eps_h, 1.0 - eps_h, h_padded, device=x.device, dtype=x.dtype)[:H]
        arange_w = torch.linspace(-1.0 + eps_w, 1.0 - eps_w, w_padded, device=x.device, dtype=x.dtype)[:W]
        arange_h = arange_h.unsqueeze(1).repeat(1, W).unsqueeze(2)
        arange_w = arange_w.unsqueeze(0).repeat(H, 1).unsqueeze(2)
        base_grid = torch.cat([arange_w, arange_h], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(B * T, 1, 1, 1)

        # Create shift
        if same_across_time:
            shift = torch.randint(0, 2 * pad + 1, size=(B, 1, 1, 1, 2), device=x.device, dtype=x.dtype)
            shift = shift.repeat(1, T, 1, 1, 1).reshape(B * T, 1, 1, 2)
        else:
            shift = torch.randint(0, 2 * pad + 1, size=(B * T, 1, 1, 2), device=x.device, dtype=x.dtype)

        shift = shift * 2.0 / torch.tensor([w_padded, h_padded], device=x.device, dtype=x.dtype)

        # Apply shift and sample
        grid = base_grid + shift
        mode = "bilinear" if bilinear else "nearest"
        x_translated = F.grid_sample(x_padded, grid, mode=mode, padding_mode="zeros", align_corners=False)

        return x_translated.reshape(B, T, C, H, W)
