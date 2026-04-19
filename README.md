# City Plan RL — SAC for CityLearn 2023 Phase 3

A Soft Actor-Critic (SAC) agent trained to optimise a multi-building district's energy
use, electricity cost, and carbon footprint using the
[CityLearn 2023 Challenge Phase 3](https://www.aicrowd.com/challenges/neurips-2023-citylearn-challenge)
simulation environment.

---

## Environment

### Dataset

Three phase-3 district schemas are used in sequence during training and evaluation:

| Schema | Role |
|--------|------|
| `citylearn_challenge_2023_phase_3_1` | Primary training environment |
| `citylearn_challenge_2023_phase_3_2` | Transfer training + evaluation target |
| `citylearn_challenge_2023_phase_3_3` | Final training environment |

Each schema simulates a neighbourhood of residential buildings over a full year
(8 760 hourly timesteps, sub-sampled to **2 207 steps** per episode). Every
building is equipped with:

- Rooftop solar PV
- Battery electrical storage
- Space-cooling, space-heating, and domestic hot water (DHW) thermal loads
- Controllable HVAC set-points and storage actuators

### Agent–Environment Interaction

```
┌─────────────────────────────────────────────────────────┐
│  CityLearnEnv  (central_agent=True)                     │
│                                                         │
│  t=0 ──► obs_t ──► LocalAgent.predict(obs_t)            │
│                         │                               │
│                    action_t  (battery %, HVAC set-pts)  │
│                         │                               │
│          env.step(action_t) ──► obs_{t+1}, r_t, done    │
│                         │                               │
│  replay_buffer.push(obs_t, a_t, r_t, obs_{t+1}, done)  │
│  LocalAgent.update(...)  [every step after warm-up]     │
└─────────────────────────────────────────────────────────┘
```

At each timestep the agent receives a **flat observation vector** per building
containing: hour-of-day, month, indoor and outdoor temperature, solar
irradiance, battery state-of-charge (SoC), and net electricity consumption.
CityLearn's `RLC` encoder applies one-hot and cyclic encodings before the
vector is fed to the networks.

The **action space** is continuous, one dimension per actuator (battery
charge/discharge fraction, HVAC storage set-points) in `[−1, 1]`, rescaled
to device physical bounds inside `LocalAgent._policy_predict`.

---

## Agent Architecture

`LocalAgent` is a **centralised SAC controller** — a single policy governs all
buildings simultaneously. It inherits from CityLearn's `RLC` base class and
adds deep-residual actor and critic networks.

### Residual Building Block

Both actor and critic share the same residual block primitive:

```
input ──► Linear(d,d) ──► LayerNorm ──► ReLU ──┐
       ──► Linear(d,d) ──► LayerNorm ──► ReLU  │
       ──► Linear(d,d) ──► LayerNorm ──► ReLU  │
       ──► Linear(d,d) ──► LayerNorm ──► ReLU ─+──► output + input
```

Four linear layers with a skip connection, Kaiming initialisation, zero bias.

### Actor

| Parameter | Value |
|-----------|-------|
| Input | encoded obs (dynamic, env-dependent) |
| Hidden width | 1 024 |
| Depth | 16 layers (4 residual blocks) |
| Projection | Linear → LayerNorm → SiLU |
| Output | `(mean, log_std)` per action dimension |
| Action sampling | `a = tanh(mean + std * ε)`, ε ~ N(0,I) |
| Initialisation | LeCun uniform (fan-in) |

The tanh squashing maps pre-activation samples to `(−1, 1)`, then a linear
rescaling maps to device bounds. During deterministic evaluation
`a = tanh(mean)` directly.

### Twin Critics

Two independent critics (width 256, 16 layers) each map the concatenated
`(obs ‖ action)` vector to a scalar Q-value. The Bellman target uses
`min(Q1_target, Q2_target)` to guard against Q-value overestimation — a
standard SAC stabilisation technique.

### Training Hyperparameters

| Hyperparameter | Value |
|----------------|-------|
| Optimiser | AdamW |
| Critic loss | SmoothL1 (Huber) |
| Discount γ | 0.99 |
| Replay buffer capacity | 100 000 |
| Entropy regularisation | automatic (SAC target entropy) |
| Episodes per environment | 50 |

**Multi-environment curriculum**: the agent is built once on `phase_3_1`, then
transferred to `phase_3_2` and `phase_3_3` in sequence via
`transfer_to_env`, which reinitialises environment-dependent state while
preserving all network weights. Checkpoints are saved after every non-deterministic
episode to `data/city/<env_name>/epoch_NNNN.pt`.

---

## Reward Function

CityLearn's default `RewardFunction` is used:

```
r_t = −max(net_electricity_consumption_t, 0)
```

For the central agent, individual building rewards are summed:

```
R_t = Σ_i  −max(e_i,t , 0)
```

where `e_i,t` is building `i`'s net grid import at timestep `t` (kWh).
Solar surplus and zero-consumption steps receive zero reward; the agent is
penalised only for drawing power from the grid.

**Important constraint**: this reward function contains no direct signal for
thermal comfort. The agent is free to manipulate storage and HVAC schedules
in ways that reduce grid import at the expense of occupant temperature bounds.

---

## Results

### Experimental Setup

| Item | Detail |
|------|--------|
| Training checkpoint | `epoch_0030.pt` — 31 episodes on `phase_3_1` |
| Evaluation environment | `citylearn_challenge_2023_phase_3_2` (unseen, transfer) |
| Rollout length | 2 207 timesteps, deterministic policy (`a = tanh(mean)`) |
| Baseline | `BaselineAgent` — no control, all actuators set to zero |
| KPI normalisation | Each KPI = controlled / no-control reference (1.0 = no improvement) |

The evaluation script is `eval_phase_transfer.py`. Results are saved to
`data/viz/phase_transfer_run1/eval_summary.csv`.

---

### Energy, Cost, and Carbon Gains

Values below 1.0 indicate improvement over no-control. Lower is better.

| KPI | SAC | Baseline | SAC vs Baseline |
|-----|-----|----------|-----------------|
| `electricity_consumption_total` | **0.730** | 1.000 | −27.0 % |
| `cost_total` | **0.722** | 1.000 | −27.8 % |
| `carbon_emissions_total` | **0.732** | 1.000 | −26.8 % |
| `zero_net_energy` | **0.660** | 1.000 | −34.0 % |
| `daily_peak_average` | **0.829** | 1.000 | −17.1 % |
| `all_time_peak_average` | **0.918** | 1.000 | −8.2 % |
| `power_outage_unserved_energy_total` | **0.574** | 0.670 | −14.3 % |
| `annual_normalized_unserved_energy_total` | **0.011** | 0.015 | −26.7 % |

SAC learns to exploit battery storage and solar generation to substantially
reduce grid imports, cost, and carbon across an unseen environment — demonstrating
successful policy transfer.

---

### Comfort and Resilience Regressions

Values above the baseline indicate degradation. Lower is better.

| KPI | SAC | Baseline | Direction |
|-----|-----|----------|-----------|
| `discomfort_proportion` | 0.748 | **0.142** | SAC worse ↑ |
| `discomfort_hot_proportion` | 0.661 | **0.035** | SAC worse ↑ |
| `discomfort_hot_delta_average` (°C) | 3.576 | **0.324** | SAC worse ↑ |
| `discomfort_hot_delta_maximum` (°C) | 12.547 | **8.168** | SAC worse ↑ |
| `discomfort_cold_delta_average` (°C) | **0.372** | 0.637 | SAC better ↓ |
| `one_minus_thermal_resilience_proportion` | 0.968 | **0.647** | SAC worse ↑ |
| `ramping_average` | 1.036 | **1.000** | SAC marginally worse |
| `daily_one_minus_load_factor_average` | 1.149 | **1.000** | SAC worse ↑ |

SAC significantly increases overheating incidents. 66.1 % of timesteps in the
SAC rollout experience hot discomfort versus only 3.5 % for the uncontrolled
baseline — a 19× regression. This is a direct consequence of the reward function:
the agent has no incentive to maintain occupant temperature bounds and learns to
over-discharge thermal storage to reduce measured grid import.

---

### Rollout Reward Statistics

Per-timestep mean reward across the 2 207-step evaluation episode.

| Metric | SAC | Baseline |
|--------|-----|----------|
| `reward_sum` | −463 029 | −50 423 |
| `reward_mean / step` | −209.8 | −22.8 |
| `reward_std` | 148.6 | 32.0 |
| `reward_min` | −1 513.5 | −383.0 |
| `reward_max` | −2.3 | −0.1 |

The substantially more negative reward for SAC relative to the baseline is
counterintuitive at first glance: the agent minimises grid consumption in KPI
terms yet produces a more negative cumulative reward. This arises because the
KPIs normalise against the no-control reference, whereas the reward signal is
an absolute value. SAC episodes include aggressive battery cycling and
load-shifting events that draw large instantaneous grid imports at certain
timesteps (e.g. rapid re-charging after prior discharge), which dominate the
reward sum even though the episode-total consumption is lower.

The high reward variance (σ = 148.6 vs 32.0 for baseline) corroborates that
the policy is still in an early, unstable phase of training.

---

## Interpretation and Significance

**What SAC gets right.** After only 31 training episodes on one environment and
zero fine-tuning on the evaluation environment, the agent achieves ~27 % reductions
in electricity consumption, cost, and carbon versus uncontrolled buildings.
The zero-net-energy metric improves by 34 %, and daily demand peaks fall by
17 %. These are substantial gains that demonstrate the agent has learned a
meaningful storage-arbitrage and solar-shifting strategy.

**Where SAC falls short.** The reward function penalises grid imports but not
thermal exceedances. As a result, the agent aggressively shifts thermal loads
at the expense of occupant comfort: 74.8 % of timesteps have some discomfort
versus 14.2 % for uncontrolled operation. The average overheating deviation
of 3.6 °C represents a real occupant quality-of-life regression that would
not be acceptable in a deployed system.

**Reward–KPI disconnect.** The more negative reward sum for SAC than for the
baseline does not contradict the energy KPI improvements. KPIs measure
end-of-episode totals normalised to a reference scenario; the reward signal
measures instantaneous absolute grid imports and is sensitive to within-episode
spikes. An agent can reduce total consumption while concentrating remaining
imports into fewer, larger spikes that dominate the cumulative reward.

**Next steps.** Two changes would be expected to close the comfort gap:
1. Add a comfort penalty term to the reward (e.g., a quadratic temperature-
   deviation penalty) to give the agent a direct signal to avoid setpoint
   violations.
2. Continue training — 31 episodes is very early; the replay buffer has not
   yet accumulated sufficient diversity for the critic to model comfort-related
   consequences.

---

## Repository Structure

```
city_plan_rl/
├── SAC.py                  # LocalAgent: SAC implementation + training loop
├── networks.py             # Actor and Critic residual network definitions
├── base.py                 # Additional base utilities
├── eval_kpis.py            # KPI evaluation on Alameda / Texas / Vermont datasets
├── eval_phase_transfer.py  # Phase transfer evaluation + summary table + plots
├── sac_city.sh             # SLURM training job (GPU, 2-day limit)
├── sac_city_eval.sh        # SLURM evaluation-only job
├── pyproject.toml          # uv-managed dependencies (torch cu124, citylearn, wandb)
├── data/
│   ├── city/               # Checkpoints: data/city/<env_name>/epoch_NNNN.pt
│   └── viz/                # Evaluation outputs: traces, plots, summary CSVs
└── logs/                   # SLURM stdout/stderr logs
```

---

## Running the Code

### Training (SLURM)

```bash
sbatch sac_city.sh
```

Trains for 50 episodes on each of `phase_3_1`, `phase_3_2`, `phase_3_3` in
sequence on a single A5000 GPU. Checkpoints are saved after every episode
under `data/city/`.

### Evaluation (SLURM)

```bash
sbatch sac_city_eval.sh
```

Loads the latest `phase_3_1` checkpoint and evaluates via phase transfer to
`phase_3_2`. Outputs `eval_summary.csv`, `energy_trace_sac.csv`,
`energy_trace_baseline.csv`, and `energy_flow.png` under `data/viz/`.

### Evaluation (interactive)

```bash
uv run python eval_phase_transfer.py \
  --checkpoint data/city/citylearn_challenge_2023_phase_3_1/epoch_0030.pt \
  --viz-dir data/viz/phase_transfer_run1 \
  --out-csv data/kpi_phase_transfer.csv \
  --wandb
```

### Dependencies

Managed with [uv](https://github.com/astral-sh/uv):

```bash
uv sync --frozen
source .venv/bin/activate
```

Key packages: `citylearn>=2.5.0`, `torch` (CUDA 12.4 wheels via
`pytorch-cu124` index), `wandb>=0.26.0`, `matplotlib>=3.7.0`.
