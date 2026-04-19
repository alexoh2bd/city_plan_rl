import copy
import logging
import math
import random
from collections import deque
from pathlib import Path
from typing import Any, List, Mapping

import numpy as np
import torch
import wandb
from torch import nn

from citylearn.agents.rlc import RLC
from citylearn.citylearn import CityLearnEnv
from networks import Critic, Actor


def _env_label_for_checkpoint(schema: object) -> str:
    """Short, filesystem-safe subdirectory name for checkpoints.

    After ``CityLearnEnv`` loads, ``schema`` is a dict; ``Path(str(schema)).stem`` was
    the entire JSON repr and exceeded ``NAME_MAX`` (Errno 36).
    """
    if isinstance(schema, str):
        p = Path(schema)
        if p.suffix.lower() == '.json' and p.name == 'schema.json':
            return p.parent.name
        if '/' in schema or '\\' in schema:
            return p.stem
        return schema
    if isinstance(schema, Mapping):
        root = schema.get('root_directory') or ''
        name = Path(str(root)).name
        if name:
            return name
    return 'citylearn_env'


def gaussian_log_prob(mean: torch.Tensor, log_std: torch.Tensor, pre_tanh_x: torch.Tensor) -> torch.Tensor:
    """Log probability of pre_tanh_x under N(mean, exp(log_std)), corrected for tanh squashing.

    The correction term subtracts log|d(tanh(x))/dx| = log(1 - tanh(x)^2)
    to account for the change of variables from the Gaussian to the squashed distribution.
    """
    std = log_std.exp()
    gaussian_log_p = -0.5 * (
        ((pre_tanh_x - mean) / std).pow(2) + 2 * log_std + math.log(2 * math.pi)
    )
    action = torch.tanh(pre_tanh_x)
    log_prob = gaussian_log_p.sum(-1, keepdim=True)
    log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(-1, keepdim=True)
    return log_prob


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done):
        self.buffer.append((obs, action, float(reward), next_obs, float(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            np.array(obs, dtype=np.float32),
            np.array(actions, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            np.array(next_obs, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class LocalAgent(RLC):
    def __init__(self, env: CityLearnEnv, use_wandb: bool = False, **kwargs: Any):
        super().__init__(env, **kwargs)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_wandb = use_wandb

        # observation_dimension and action_dimension come from RLC (encoded obs size)
        obs_dim = self.observation_dimension[0]
        action_dim = self.action_dimension[0]

        self.actor = Actor(in_dims=obs_dim, action_size=action_dim).to(self.device)

        # Twin critics take concatenated (obs, action) → Q-value scalar
        self.critic1 = Critic(in_dims=obs_dim + action_dim, out_dims=1).to(self.device)
        self.critic2 = Critic(in_dims=obs_dim + action_dim, out_dims=1).to(self.device)
        self.target_critic1 = copy.deepcopy(self.critic1)
        self.target_critic2 = copy.deepcopy(self.critic2)

        self.actor_optimizer = torch.optim.AdamW(self.actor.parameters(), lr=self.lr)
        self.critic1_optimizer = torch.optim.AdamW(self.critic1.parameters(), lr=self.lr)
        self.critic2_optimizer = torch.optim.AdamW(self.critic2.parameters(), lr=self.lr)

        self.replay_buffer = ReplayBuffer(int(self.replay_buffer_capacity))
        self.critic_loss_fn = nn.SmoothL1Loss()

        self.gamma: float = 0.99
        self._global_step: int = 0

        # Per-agent running normalisation stats (set after standardize_start_time_step)
        self.norm_mean = [None for _ in self.action_space]
        self.norm_std  = [None for _ in self.action_space]
        self.r_norm_std = [None for _ in self.action_space]
        self.normalized = [False for _ in self.action_space]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_encoded_observations(self, index: int, observations: List[float]) -> np.ndarray:
        return np.array(
            [j for j in np.hstack(self.encoders[index] * np.array(observations, dtype=float)) if j is not None],
            dtype=float,
        )

    def get_normalized_observations(self, index: int, observations: np.ndarray) -> np.ndarray:
        return (observations - self.norm_mean[index]) / (self.norm_std[index] + 1e-5)

    def get_normalized_reward(self, index: int, reward: float) -> float:
        return reward / (self.r_norm_std[index] + 1e-5)

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, observations: List[List[float]], deterministic: bool = None) -> List[List[float]]:
        deterministic = False if deterministic is None else deterministic

        if self.time_step > self.end_exploration_time_step or deterministic:
            actions = self._policy_predict(observations, deterministic)
        else:
            actions = [list(self.action_scaling_coefficient * s.sample()) for s in self.action_space]

        self.actions = actions
        self.next_time_step()
        return actions

    def _policy_predict(self, observations: List[List[float]], deterministic: bool) -> List[List[float]]:
        actions = []
        for i, obs in enumerate(observations):
            obs_enc = self.get_encoded_observations(i, obs)
            if self.normalized[i]:
                obs_enc = self.get_normalized_observations(i, obs_enc)
            obs_t = torch.FloatTensor(obs_enc).unsqueeze(0).to(self.device)

            with torch.no_grad():
                mean, log_std, _ = self.actor(obs_t)
                if deterministic:
                    action = torch.tanh(mean)
                else:
                    std = log_std.exp()
                    eps = torch.randn_like(mean)
                    action = torch.tanh(mean + std * eps)

            a = action.cpu().numpy()[0]
            # rescale from tanh range [-1, 1] → env action space bounds
            low, high = self.action_space[i].low, self.action_space[i].high
            a = low + 0.5 * (a + 1.0) * (high - low)
            actions.append(a)
        return actions

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(
        self,
        observations: List[List[float]],
        actions: List[List[float]],
        reward: List[float],
        next_observations: List[List[float]],
        terminated: bool,
        truncated: bool,
    ):
        # Encode and push each agent's transition into the replay buffer
        for i, (obs, a, r, next_obs) in enumerate(zip(observations, actions, reward, next_observations)):
            obs_enc  = self.get_encoded_observations(i, obs)
            next_enc = self.get_encoded_observations(i, next_obs)

            if self.normalized[i]:
                obs_enc  = self.get_normalized_observations(i, obs_enc)
                next_enc = self.get_normalized_observations(i, next_enc)
                r        = self.get_normalized_reward(i, r)

            self.replay_buffer.push(obs_enc, a, r, next_enc, float(terminated))

        # Compute running normalisation stats once enough data is collected
        if self.time_step >= self.standardize_start_time_step:
            for i in range(len(self.action_space)):
                if not self.normalized[i]:
                    X = np.array([t[0] for t in self.replay_buffer.buffer], dtype=float)
                    self.norm_mean[i] = X.mean(axis=0)
                    self.norm_std[i]  = X.std(axis=0) + 1e-5
                    R = np.array([t[2] for t in self.replay_buffer.buffer], dtype=float)
                    self.r_norm_std[i] = R.std() / self.reward_scaling + 1e-5
                    self.normalized[i] = True

        if len(self.replay_buffer) < self.batch_size:
            return

        for _ in range(self.update_per_time_step):
            obs_b, act_b, rew_b, next_b, done_b = self.replay_buffer.sample(self.batch_size)

            T = torch.FloatTensor
            obs_t  = T(obs_b).to(self.device)
            act_t  = T(act_b).to(self.device)
            rew_t  = T(rew_b).unsqueeze(1).to(self.device)
            next_t = T(next_b).to(self.device)
            done_t = T(done_b).unsqueeze(1).to(self.device)

            # ── Bellman target (no gradients) ─────────────────────────────
            with torch.no_grad():
                next_mean, next_log_std, _ = self.actor(next_t)
                next_std = next_log_std.exp()
                eps = torch.randn_like(next_mean)
                next_pre_tanh = next_mean + next_std * eps
                next_action   = torch.tanh(next_pre_tanh)
                next_log_pi   = gaussian_log_prob(next_mean, next_log_std, next_pre_tanh)

                sa_next  = torch.cat([next_t, next_action], dim=-1)
                q1_next  = self.target_critic1(sa_next, "SA")
                q2_next  = self.target_critic2(sa_next, "SA")
                q_target = torch.min(q1_next, q2_next) - self.alpha * next_log_pi
                bellman_target = rew_t + (1.0 - done_t) * self.gamma * q_target

            # ── Critic update ─────────────────────────────────────────────
            sa = torch.cat([obs_t, act_t], dim=-1)
            q1_pred = self.critic1(sa, "SA")
            q2_pred = self.critic2(sa, "SA")

            critic1_loss = self.critic_loss_fn(q1_pred, bellman_target)
            critic2_loss = self.critic_loss_fn(q2_pred, bellman_target)

            self.critic1_optimizer.zero_grad()
            critic1_loss.backward()
            self.critic1_optimizer.step()

            self.critic2_optimizer.zero_grad()
            critic2_loss.backward()
            self.critic2_optimizer.step()

            # ── Actor update ──────────────────────────────────────────────
            new_mean, new_log_std, _ = self.actor(obs_t)
            new_std = new_log_std.exp()
            eps = torch.randn_like(new_mean)
            new_pre_tanh = new_mean + new_std * eps
            new_action   = torch.tanh(new_pre_tanh)
            new_log_pi   = gaussian_log_prob(new_mean, new_log_std, new_pre_tanh)

            sa_new = torch.cat([obs_t, new_action], dim=-1)
            q_new  = torch.min(self.critic1(sa_new, "SA"), self.critic2(sa_new, "SA"))

            actor_loss = (self.alpha * new_log_pi - q_new).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # ── Soft-update target critics (Polyak) ───────────────────────
            for target_p, p in zip(self.target_critic1.parameters(), self.critic1.parameters()):
                target_p.data.copy_((1.0 - self.tau) * target_p.data + self.tau * p.data)
            for target_p, p in zip(self.target_critic2.parameters(), self.critic2.parameters()):
                target_p.data.copy_((1.0 - self.tau) * target_p.data + self.tau * p.data)

            self._global_step += 1
            if self.use_wandb:
                wandb.log({
                    'loss/critic1':    critic1_loss.item(),
                    'loss/critic2':    critic2_loss.item(),
                    'loss/actor':      actor_loss.item(),
                    'q/mean_q1':       q1_pred.mean().item(),
                    'q/mean_q2':       q2_pred.mean().item(),
                    'q/bellman_target': bellman_target.mean().item(),
                    'policy/mean_log_pi': new_log_pi.mean().item(),
                    'policy/mean_std': new_std.mean().item(),
                }, step=self._global_step)

    # ------------------------------------------------------------------
    # Transfer
    # ------------------------------------------------------------------

    def transfer_to_env(self, env: CityLearnEnv) -> None:
        """Swap the environment while keeping all network weights.

        Updates every env-dependent attribute (observation/action spaces,
        encoders, episode length) and resets normalisation stats and the
        replay buffer so stale statistics from the old env don't bleed in.
        Network weights and optimiser states are preserved for transfer.
        """
        # --- env-level attributes (Agent properties with setters) ---
        self.env = env
        self.observation_names  = env.observation_names
        self.action_names       = env.unwrapped.action_names
        self.observation_space  = env.observation_space
        self.action_space       = env.action_space
        self.episode_time_steps = env.unwrapped.time_steps
        self.building_metadata  = env.unwrapped.get_metadata()['buildings']

        # --- RLC attributes that depend on episode length ---
        # passing None lets the setters default to episode_time_steps-based values
        self.standardize_start_time_step = None
        self.end_exploration_time_step   = None

        # --- re-build observation encoders for the new env ---
        self.encoders = self.set_encoders()

        # --- reset normalisation stats (old env stats are invalid) ---
        self.norm_mean  = [None for _ in self.action_space]
        self.norm_std   = [None for _ in self.action_space]
        self.r_norm_std = [None for _ in self.action_space]
        self.normalized = [False for _ in self.action_space]

        # --- clear replay buffer ---
        self.replay_buffer = ReplayBuffer(int(self.replay_buffer_capacity))

        # --- reset internal time-step and action history ---
        self.reset()

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, directory: str, env_name: str, episode: int) -> None:
        """Save all network weights and optimiser states to a .pt file."""
        env_dir = Path(directory) / env_name
        env_dir.mkdir(parents=True, exist_ok=True)
        path = env_dir / f'epoch_{episode:04d}.pt'
        torch.save({
            'episode':            episode,
            'env_name':           env_name,
            'global_step':        self._global_step,
            'actor':              self.actor.state_dict(),
            'critic1':            self.critic1.state_dict(),
            'critic2':            self.critic2.state_dict(),
            'target_critic1':     self.target_critic1.state_dict(),
            'target_critic2':     self.target_critic2.state_dict(),
            'actor_optimizer':    self.actor_optimizer.state_dict(),
            'critic1_optimizer':  self.critic1_optimizer.state_dict(),
            'critic2_optimizer':  self.critic2_optimizer.state_dict(),
        }, path)
        logging.info(f'Checkpoint saved → {path}')

    @classmethod
    def load_checkpoint(cls, path: str, env: CityLearnEnv, use_wandb: bool = False, **kwargs) -> 'LocalAgent':
        """Restore a LocalAgent from a checkpoint saved by save_checkpoint.

        Builds a fresh agent sized to `env`, then loads all network and
        optimiser state dicts.  The agent is ready for deterministic rollout
        immediately; `transfer_to_env` can be called afterwards to swap envs.
        """
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        agent = cls(env, use_wandb=use_wandb, **kwargs)
        agent.actor.load_state_dict(ckpt['actor'])
        agent.critic1.load_state_dict(ckpt['critic1'])
        agent.critic2.load_state_dict(ckpt['critic2'])
        agent.target_critic1.load_state_dict(ckpt['target_critic1'])
        agent.target_critic2.load_state_dict(ckpt['target_critic2'])
        agent.actor_optimizer.load_state_dict(ckpt['actor_optimizer'])
        agent.critic1_optimizer.load_state_dict(ckpt['critic1_optimizer'])
        agent.critic2_optimizer.load_state_dict(ckpt['critic2_optimizer'])
        agent._global_step = ckpt.get('global_step', 0)
        logging.info(f'Checkpoint loaded ← {path}')
        return agent

    # ------------------------------------------------------------------
    # Learn (overrides Agent.learn to save after every episode)
    # ------------------------------------------------------------------

    def learn(
        self,
        episodes: int = None,
        deterministic: bool = None,
        deterministic_finish: bool = None,
        logging_level: int = None,
        checkpoint_dir: str = 'data/city',
    ) -> None:
        """Run training for `episodes` episodes, saving a checkpoint after each one.

        Delegates each individual episode to the base-class `learn(episodes=1)`
        so all built-in logging and episode-tracker logic is preserved.
        """
        episodes = 1 if episodes is None else episodes
        deterministic = False if deterministic is None else deterministic
        deterministic_finish = False if deterministic_finish is None else deterministic_finish

        env_name = _env_label_for_checkpoint(self.env.unwrapped.schema)

        for episode in range(episodes):
            det = deterministic or (deterministic_finish and episode >= episodes - 1)
            super().learn(episodes=1, deterministic=det, logging_level=logging_level)
            if not det:
                self.save_checkpoint(checkpoint_dir, env_name, episode)


if __name__ == "__main__":
    env_list = [
        'citylearn_challenge_2023_phase_3_1',
        'citylearn_challenge_2023_phase_3_2',
        'citylearn_challenge_2023_phase_3_3',
    ]
    EPISODES_PER_ENV = 50

    wandb.init(project='city_plan_rl', name='sac_multi_env')

    # Build agent once on the first env; networks are sized from its obs/action dims.
    # All phase_3 envs share the same observation and action structure, so the
    # weights transfer directly. If dims differed, new network heads would be needed.
    model = LocalAgent(
        CityLearnEnv(env_list[0], central_agent=True),
        use_wandb=True,
    )

    for env_name in env_list:
        print(f'\n{"="*60}\nTraining on {env_name}\n{"="*60}')
        env = CityLearnEnv(env_name, central_agent=True)
        model.transfer_to_env(env)

        # learn() calls predict → env.step → update every timestep
        model.learn(episodes=EPISODES_PER_ENV, deterministic_finish=True)

        # ── Evaluate and log KPIs for this env ────────────────────────
        kpis = model.env.evaluate()
        kpis = kpis.pivot(index='cost_function', columns='name', values='value').round(3)
        kpis = kpis.dropna(how='all')
        print(kpis)

        kpi_log = {f'kpi/{env_name}/{fn}': row.mean() for fn, row in kpis.iterrows()}
        wandb.log(kpi_log, step=model._global_step)

    wandb.finish()
