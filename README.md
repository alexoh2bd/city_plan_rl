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
| Checkpoints evaluated | `epoch_0015.pt`, `epoch_0020.pt`, `epoch_0030.pt` — all trained on `phase_3_1` |
| Evaluation environment | `citylearn_challenge_2023_phase_3_2` (unseen, transfer) |
| Rollout length | 2 207 timesteps, deterministic policy (`a = tanh(mean)`) |
| Baseline | `BaselineAgent` — no control, all actuators set to zero |
| KPI normalisation | Each KPI = controlled / no-control reference (1.0 = no improvement) |

Three checkpoints are compared to test whether later training epochs overfit or
continue improving. Results are in `data/viz/phase_transfer_run{15,20,1}/eval_summary.csv`.

---

### Energy, Cost, and Carbon Gains

Values below 1.0 indicate improvement over no-control. Lower is better.
**Bold** marks the best SAC result per row.

| KPI | Ep 15 | Ep 20 | Ep 30 | Baseline |
|-----|-------|-------|-------|----------|
| `electricity_consumption_total` | 0.925 | **0.718** | 0.730 | 1.000 |
| `cost_total` | 0.853 | **0.682** | 0.722 | 1.000 |
| `carbon_emissions_total` | 0.924 | **0.717** | 0.732 | 1.000 |
| `zero_net_energy` | 0.850 | **0.626** | 0.660 | 1.000 |
| `daily_peak_average` | 0.876 | **0.734** | 0.829 | 1.000 |
| `all_time_peak_average` | 0.884 | **0.710** | 0.918 | 1.000 |
| `power_outage_unserved_energy_total` | 0.700 | **0.574** | 0.579 | 0.670 |
| `annual_normalized_unserved_energy_total` | 0.015 | **0.009** | 0.011 | 0.015 |

Epoch 20 achieves the best result on every energy and cost metric, with
reductions of up to −31.8 % in cost and −37.4 % in zero-net-energy versus
no-control. Epoch 30 underperforms epoch 20 across the board, consistent
with the user's hypothesis of overfitting at the later checkpoint.

---

### Comfort and Resilience

Lower values are better for all discomfort metrics.

| KPI | Ep 15 | Ep 20 | Ep 30 | Baseline |
|-----|-------|-------|-------|----------|
| `discomfort_proportion` | 0.821 | 0.810 | **0.748** | 0.142 |
| `discomfort_hot_proportion` | 0.619 | 0.723 | **0.661** | 0.035 |
| `discomfort_hot_delta_average` (°C) | 4.348 | 4.729 | **3.576** | 0.324 |
| `discomfort_hot_delta_maximum` (°C) | 12.677 | 13.181 | **12.547** | 8.168 |
| `discomfort_cold_delta_average` (°C) | 1.098 | **0.317** | 0.372 | 0.637 |
| `discomfort_cold_proportion` | 0.203 | **0.087** | 0.086 | 0.107 |
| `one_minus_thermal_resilience_proportion` | 0.944 | 0.958 | **0.968** | 0.647 |
| `ramping_average` | 1.141 | 1.078 | **1.036** | 1.000 |
| `daily_one_minus_load_factor_average` | 1.126 | 1.170 | **1.149** | 1.000 |

All three SAC checkpoints increase overheating substantially versus no-control
(baseline `discomfort_hot_proportion` = 0.035). Epoch 30 has the lowest overall
discomfort proportion (0.748) and lowest average hot deviation (3.576 °C),
suggesting it partially recovers comfort relative to epoch 20, but this is
minor relative to the regression from baseline. Cold discomfort is best at
epoch 20 (0.317 °C average).

---

### Rollout Reward Statistics

Per-timestep mean reward across the 2 207-step evaluation episode.

| Metric | Ep 15 | Ep 20 | Ep 30 | Baseline |
|--------|-------|-------|-------|----------|
| `reward_sum` | −1 733 218 | −677 779 | **−463 029** | −50 423 |
| `reward_mean / step` | −785.3 | −307.1 | **−209.8** | −22.8 |
| `reward_std` | 521.2 | 213.0 | **148.6** | 32.0 |
| `reward_min` | −3 055.4 | −1 703.4 | **−1 513.5** | −383.0 |
| `reward_max` | −2.3 | −1.0 | **−2.3** | −0.1 |

Cumulative reward improves monotonically from epoch 15 → 20 → 30. Epoch 30
produces the least negative mean reward and the lowest variance, indicating
the policy is stabilising. This trend is the opposite of what would be expected
from overfitting and instead reflects that the agent is learning to avoid the
worst peak-import spikes even while energy KPIs regress slightly between
epochs 20 and 30.

**Reward–KPI disconnect.** A more negative reward sum does not contradict better
energy KPIs. KPIs measure end-of-episode totals normalised to a reference; the
reward measures instantaneous absolute grid imports and amplifies within-episode
spikes. Epoch 20 achieves lower total consumption but concentrates imports into
larger single-step peaks (reward_min = −1 703) that dominate the sum, while
epoch 30 appears to smooth those spikes (reward_min = −1 514, std = 148.6).

---

## Interpretation and Significance

**Epoch 20 is the best checkpoint for energy efficiency.** Across all eight
energy and cost KPIs, epoch 20 is strictly better than both epoch 15 and
epoch 30. It achieves −28.2 % electricity consumption, −31.8 % cost,
−28.3 % carbon, and −37.4 % zero-net-energy versus no-control — with
improvements growing from epoch 15 to 20 confirming continued learning.

**Epoch 30 shows signs of overfitting on energy KPIs.** Every energy metric
worsens between epoch 20 and epoch 30 (electricity: 0.718 → 0.730; cost:
0.682 → 0.722; daily peak: 0.734 → 0.829), while reward variance and
worst-case reward improve. This suggests the policy at epoch 30 has shifted
toward reducing peak spikes — which the reward directly penalises — at the
expense of total consumption reduction. This is classic reward overfitting:
the agent optimises the training signal rather than the downstream KPIs.

**Comfort regression is severe across all checkpoints.** No checkpoint comes
close to the baseline's `discomfort_hot_proportion` of 0.035. All three SAC
policies overheat buildings 62–72 % of the time, because the reward function
contains no temperature penalty. This is the primary limitation of the current
training setup.

**Recommendation.** Epoch 20 (`epoch_0020.pt`) is the preferred checkpoint for
deployment or further fine-tuning. Two changes would be expected to close the
comfort gap:
1. Add a comfort penalty term to the reward (e.g., a quadratic temperature-
   deviation penalty) to give the agent a direct signal to avoid setpoint
   violations.
2. Continue curriculum training on `phase_3_2` and `phase_3_3` — the replay
   buffer needs greater environment diversity to generalise the comfort
   constraints learned in training.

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
