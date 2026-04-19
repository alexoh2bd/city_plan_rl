#!/usr/bin/env python3
"""Evaluate a Phase 3_1 SAC checkpoint on Phase 3_2 with optional baseline comparison and energy traces.

Examples
--------
# SAC transfer + baseline, compact traces and plots under data/viz/run1/
uv run python eval_phase_transfer.py \\
    --checkpoint data/city/citylearn_challenge_2023_phase_3_1/epoch_0035.pt \\
    --viz-dir data/viz/run1

# SAC only, no visualization
uv run python eval_phase_transfer.py --checkpoint data/city/.../epoch_0035.pt --skip-baseline

# Also dump CityLearn per-step CSV exports (large on full episodes)
uv run python eval_phase_transfer.py --checkpoint ... --citylearn-render --render-root data/viz/cl_exports

# Combined ``eval_summary.csv``: District column from ``evaluate()`` plus rollout reward stats (sac vs baseline).
"""

from __future__ import annotations

import argparse
import logging
from copy import deepcopy
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pandas as pd
from citylearn.agents.base import BaselineAgent
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet

from SAC import LocalAgent

logging.basicConfig(level=logging.INFO)

DEFAULT_SOURCE = 'citylearn_challenge_2023_phase_3_1'
DEFAULT_EVAL = 'citylearn_challenge_2023_phase_3_2'


def _build_env(
    dataset_name: str,
    *,
    central_agent: bool = True,
    citylearn_render: bool = False,
    render_root: Optional[Path] = None,
    render_session: Optional[str] = None,
) -> CityLearnEnv:
    if not citylearn_render:
        return CityLearnEnv(dataset_name, central_agent=central_agent)

    ds = DataSet()
    schema = deepcopy(ds.get_schema(dataset_name))
    schema['render_mode'] = 'during'
    schema['render'] = True
    if render_session:
        schema['render_session_name'] = render_session
    render_root = Path(render_root or 'data/viz/citylearn_render')
    render_root.mkdir(parents=True, exist_ok=True)
    return CityLearnEnv(
        schema,
        central_agent=central_agent,
        render_directory=str(render_root.resolve()),
    )


def _district_row(env: CityLearnEnv) -> dict[str, Any]:
    raw = env.unwrapped
    row: dict[str, Any] = {'time_step': int(raw.time_step)}
    nec = solar = cool = heat = dhw = 0.0
    soc_vals: List[float] = []
    for b in raw.buildings:
        nec += float(b.net_electricity_consumption[-1])
        solar += float(b.solar_generation[-1])
        cool += float(b.cooling_demand[-1])
        heat += float(b.heating_demand[-1])
        dhw += float(b.dhw_demand[-1])
        es = b.electrical_storage
        if es is not None:
            soc_vals.append(float(es.soc[-1]))
    row['net_electricity_consumption_sum'] = nec
    row['solar_generation_sum'] = solar
    row['cooling_demand_sum'] = cool
    row['heating_demand_sum'] = heat
    row['dhw_demand_sum'] = dhw
    row['battery_soc_mean'] = float(np.mean(soc_vals)) if soc_vals else 0.0
    return row


def _pivot_kpis(kpis_df: pd.DataFrame) -> pd.DataFrame:
    t = kpis_df.pivot(index='cost_function', columns='name', values='value').round(3)
    return t.dropna(how='all')


def _kpi_series_district_mean(table: pd.DataFrame) -> pd.Series:
    """One scalar per cost_function: prefer ``District`` column, else mean across buildings."""
    if table.empty:
        return pd.Series(dtype=float)
    if 'District' in table.columns:
        return table['District'].astype(float)
    num = table.select_dtypes(include=[np.number])
    return num.mean(axis=1) if len(num.columns) else table.iloc[:, 0].astype(float)


def _rollout_reward_stats(reward_means: List[float]) -> pd.Series:
    """Aggregate env step rewards (mean over agents per step)."""
    if not reward_means:
        return pd.Series({
            'rollout_reward_sum': np.nan,
            'rollout_reward_mean': np.nan,
            'rollout_reward_std': np.nan,
            'rollout_reward_min': np.nan,
            'rollout_reward_max': np.nan,
            'rollout_n_steps': 0.0,
        })
    arr = np.asarray(reward_means, dtype=np.float64)
    return pd.Series({
        'rollout_reward_sum': float(arr.sum()),
        'rollout_reward_mean': float(arr.mean()),
        'rollout_reward_std': float(arr.std()),
        'rollout_reward_min': float(arr.min()),
        'rollout_reward_max': float(arr.max()),
        'rollout_n_steps': float(arr.size),
    })


def build_eval_summary_table(
    table_sac: Optional[pd.DataFrame],
    table_bl: Optional[pd.DataFrame],
    rewards_sac: List[float],
    rewards_bl: List[float],
) -> pd.DataFrame:
    """Rows: CityLearn ``evaluate`` cost_functions (district scalars) + rollout reward metrics. Columns: sac | baseline."""
    s_kpi = _kpi_series_district_mean(table_sac) if table_sac is not None else pd.Series(dtype=float)
    b_kpi = _kpi_series_district_mean(table_bl) if table_bl is not None else pd.Series(dtype=float)
    kpi = pd.DataFrame({'sac': s_kpi, 'baseline': b_kpi})
    kpi = kpi.sort_index()

    s_r = _rollout_reward_stats(rewards_sac)
    b_r = _rollout_reward_stats(rewards_bl)
    rew = pd.DataFrame({'sac': s_r, 'baseline': b_r})

    out = pd.concat([kpi, rew], axis=0)
    out.index.name = 'metric'
    return out


def deterministic_rollout(
    agent: Any,
    *,
    trace_csv: Optional[Path] = None,
    max_steps: Optional[int] = None,
) -> tuple[bool, List[float]]:
    """Return (completed_episode, reward_means_per_env_step).

    ``reward_means`` is the mean of the env's reward list at each ``step`` (after ``predict``).
    """
    rows: list[dict[str, Any]] = []
    reward_means: List[float] = []
    observations, _ = agent.env.reset()
    agent.episode_time_steps = agent.episode_tracker.episode_time_steps
    if trace_csv is not None:
        rows.append(_district_row(agent.env))

    terminated = False
    steps = 0
    while not terminated:
        if max_steps is not None and steps >= max_steps:
            if trace_csv is not None and rows:
                trace_csv.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(trace_csv, index=False)
            return False, reward_means

        actions = agent.predict(observations, deterministic=True)
        next_observations, rewards, terminated, truncated, _ = agent.env.step(actions)
        steps += 1

        rm = float(np.mean(np.asarray(rewards, dtype=np.float64))) if rewards else 0.0
        reward_means.append(rm)

        if trace_csv is not None:
            r = _district_row(agent.env)
            r['reward_mean'] = rm
            rows.append(r)

        observations = [o for o in next_observations]

    if trace_csv is not None and rows:
        trace_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(trace_csv, index=False)
    return True, reward_means


def _plot_traces(viz_dir: Path, sac_csv: Optional[Path], baseline_csv: Optional[Path], no_plots: bool) -> None:
    if no_plots:
        return
    import matplotlib.pyplot as plt

    sac = pd.read_csv(sac_csv) if sac_csv is not None and sac_csv.is_file() else None
    base = pd.read_csv(baseline_csv) if baseline_csv is not None and baseline_csv.is_file() else None
    if sac is None and base is None:
        return

    viz_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    ax = axes.ravel()

    def _plot_series(ax_i, col: str, title: str) -> None:
        if sac is not None and col in sac.columns:
            ax_i.plot(sac['time_step'], sac[col], label='sac', alpha=0.85)
        if base is not None and col in base.columns:
            ax_i.plot(base['time_step'], base[col], label='baseline', alpha=0.85)
        ax_i.set_title(title)
        ax_i.legend(fontsize=8)
        ax_i.grid(True, alpha=0.3)

    _plot_series(ax[0], 'net_electricity_consumption_sum', 'Net electricity (sum)')
    _plot_series(ax[1], 'solar_generation_sum', 'Solar generation (sum)')
    _plot_series(ax[2], 'battery_soc_mean', 'Battery SOC (mean)')
    ax3 = ax[3]
    if sac is not None:
        if 'cooling_demand_sum' in sac.columns:
            ax3.plot(sac['time_step'], sac['cooling_demand_sum'], label='sac cool', alpha=0.8)
        if 'heating_demand_sum' in sac.columns:
            ax3.plot(sac['time_step'], sac['heating_demand_sum'], label='sac heat', alpha=0.8)
    if base is not None:
        if 'cooling_demand_sum' in base.columns:
            ax3.plot(base['time_step'], base['cooling_demand_sum'], '--', label='base cool', alpha=0.7)
        if 'heating_demand_sum' in base.columns:
            ax3.plot(base['time_step'], base['heating_demand_sum'], '--', label='base heat', alpha=0.7)
    ax3.set_title('Cooling / heating demand (sum)')
    ax3.legend(fontsize=7)
    ax3.grid(True, alpha=0.3)

    fig.suptitle('Phase transfer vs baseline — district aggregates')
    fig.tight_layout()
    out = viz_dir / 'energy_flow.png'
    fig.savefig(out, dpi=120)
    plt.close(fig)
    logging.info('Saved plot → %s', out)


def main() -> None:
    p = argparse.ArgumentParser(description='Eval Phase 3_1 SAC ckpt on Phase 3_2 + optional baseline & viz.')
    p.add_argument('--checkpoint', type=str, required=True, help='Path to .pt from SAC training (Phase 3_1).')
    p.add_argument('--source-env', type=str, default=DEFAULT_SOURCE, help='Dataset id used when saving checkpoint.')
    p.add_argument('--eval-env', type=str, default=DEFAULT_EVAL, help='Dataset id for rollout / KPIs.')
    p.add_argument('--skip-baseline', action='store_true', help='Do not run BaselineAgent on eval-env.')
    p.add_argument('--viz-dir', type=Path, default=None, help='Write traces + energy_flow.png here.')
    p.add_argument('--no-plots', action='store_true', help='Skip matplotlib even if traces exist.')
    p.add_argument('--no-trace', action='store_true', help='Do not write energy_trace_*.csv (overrides viz-dir tracing).')
    p.add_argument('--max-steps', type=int, default=None, help='Debug: cap steps (KPI evaluate skipped if truncated).')
    p.add_argument('--citylearn-render', action='store_true', help='Enable CityLearn render_mode=during (heavy).')
    p.add_argument('--render-root', type=Path, default=Path('data/viz/citylearn_render'), help='Directory for CityLearn CSV exports.')
    p.add_argument('--render-session-sac', type=str, default='phase_transfer_sac', help='Render subfolder name for SAC env.')
    p.add_argument('--render-session-baseline', type=str, default='phase_transfer_baseline', help='Render subfolder for baseline env.')
    p.add_argument('--out-csv', type=Path, default=None, help='Stem for KPI CSVs: adds _sac and _baseline suffixes.')
    p.add_argument(
        '--summary-csv',
        type=Path,
        default=None,
        help='Write combined District KPIs + rollout reward metrics (default: <viz-dir>/eval_summary.csv or <out-csv stem>_eval_summary.csv).',
    )
    p.add_argument('--wandb', action='store_true')
    p.add_argument('--wandb-run', type=str, default='phase_transfer_eval')

    args = p.parse_args()

    trace_sac = trace_base = None
    if args.viz_dir and not args.no_trace:
        args.viz_dir.mkdir(parents=True, exist_ok=True)
        trace_sac = args.viz_dir / 'energy_trace_sac.csv'
        trace_base = args.viz_dir / 'energy_trace_baseline.csv'

    if args.wandb:
        import wandb
        wandb.init(project='city_plan_rl', name=args.wandb_run)

    wb_step = 0
    table_sac: Optional[pd.DataFrame] = None
    table_bl: Optional[pd.DataFrame] = None
    rewards_sac: List[float] = []
    rewards_bl: List[float] = []

    env_src = _build_env(args.source_env, citylearn_render=False)
    env_tgt = _build_env(
        args.eval_env,
        citylearn_render=args.citylearn_render,
        render_root=args.render_root,
        render_session=args.render_session_sac,
    )
    agent = LocalAgent.load_checkpoint(args.checkpoint, env_src, use_wandb=args.wandb)
    agent.transfer_to_env(env_tgt)

    print(f'\n{"=" * 60}\nSAC transfer: {args.source_env} → {args.eval_env}\n{"=" * 60}')
    completed_sac, rewards_sac = deterministic_rollout(agent, trace_csv=trace_sac, max_steps=args.max_steps)
    if completed_sac:
        kpis_sac = agent.env.evaluate()
        table_sac = _pivot_kpis(kpis_sac)
        print(table_sac)
        if args.out_csv is not None:
            path = args.out_csv.parent / f'{args.out_csv.stem}_sac{args.out_csv.suffix}'
            path.parent.mkdir(parents=True, exist_ok=True)
            table_sac.to_csv(path)
            logging.info('Wrote %s', path)
        if args.wandb:
            import wandb
            for fn, row in table_sac.iterrows():
                wandb.log({f'kpi/sac_transfer/{fn}': row.mean()}, step=wb_step)
            wb_step += 1
    else:
        logging.warning('SAC rollout incomplete (--max-steps); skipping KPI evaluate().')

    if not args.skip_baseline:
        env_bl = _build_env(
            args.eval_env,
            citylearn_render=args.citylearn_render,
            render_root=args.render_root,
            render_session=args.render_session_baseline,
        )
        baseline = BaselineAgent(env_bl)
        print(f'\n{"=" * 60}\nBaseline on {args.eval_env}\n{"=" * 60}')
        completed_bl, rewards_bl = deterministic_rollout(baseline, trace_csv=trace_base, max_steps=args.max_steps)
        if completed_bl:
            kpis_bl = baseline.env.evaluate()
            table_bl = _pivot_kpis(kpis_bl)
            print(table_bl)
            if args.out_csv is not None:
                path = args.out_csv.parent / f'{args.out_csv.stem}_baseline{args.out_csv.suffix}'
                path.parent.mkdir(parents=True, exist_ok=True)
                table_bl.to_csv(path)
                logging.info('Wrote %s', path)
            if args.wandb:
                import wandb
                for fn, row in table_bl.iterrows():
                    wandb.log({f'kpi/baseline/{fn}': row.mean()}, step=wb_step)
        else:
            logging.warning('Baseline rollout incomplete; skipping KPI evaluate().')

    summary = build_eval_summary_table(table_sac, table_bl, rewards_sac, rewards_bl)
    print(f'\n{"=" * 60}\nCombined summary (District KPIs + rollout rewards)\n{"=" * 60}')
    print(summary.to_string())
    summary_path = args.summary_csv
    if summary_path is None:
        if args.viz_dir is not None:
            summary_path = args.viz_dir / 'eval_summary.csv'
        elif args.out_csv is not None:
            summary_path = args.out_csv.parent / f'{args.out_csv.stem}_eval_summary.csv'
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_path)
        logging.info('Wrote %s', summary_path)

    if args.wandb:
        import wandb
        for metric, row in summary.iterrows():
            if 'sac' in row.index and pd.notna(row['sac']):
                wandb.log({f'summary/{metric}/sac': float(row['sac'])}, step=wb_step)
            if 'baseline' in row.index and pd.notna(row['baseline']):
                wandb.log({f'summary/{metric}/baseline': float(row['baseline'])}, step=wb_step)
        wb_step += 1

    if args.viz_dir and not args.no_plots:
        _plot_traces(args.viz_dir, trace_sac, trace_base, args.no_plots)

    if args.wandb:
        import wandb
        if args.viz_dir and not args.no_plots:
            pimg = args.viz_dir / 'energy_flow.png'
            if pimg.is_file():
                wandb.log({'viz/energy_flow': wandb.Image(str(pimg))}, step=wb_step)
        wandb.finish()


if __name__ == '__main__':
    main()
