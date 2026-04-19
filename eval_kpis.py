#!/usr/bin/env python3
"""Evaluate CityLearn KPIs on Alameda, Travis (TX), and Chittenden (VT) neighborhood datasets.

Supports BaselineAgent, RBC variants, and a trained SAC LocalAgent loaded from a checkpoint.

Usage examples
--------------
# RBC / baseline only:
python eval_kpis.py

# Include trained SAC (pass the last checkpoint produced by SAC.py):
python eval_kpis.py --sac-checkpoint data/city/citylearn_challenge_2023_phase_3_3/epoch_0049.pt

# Log to W&B as well:
python eval_kpis.py --sac-checkpoint <path> --wandb
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd
from citylearn.agents.base import BaselineAgent
from citylearn.agents.rbc import HourRBC, OptimizedRBC
from citylearn.citylearn import CityLearnEnv

from SAC import LocalAgent

NEIGHBORHOOD_DATASETS: dict[str, str] = {
    "alameda": "ca_alameda_county_neighborhood",
    "texas":   "tx_travis_county_neighborhood",
    "vermont": "vt_chittenden_county_neighborhood",
}

NON_SAC_AGENTS: dict[str, type] = {
    "baseline":      BaselineAgent,
    "hour_rbc":      HourRBC,
    "optimized_rbc": OptimizedRBC,
}


def run_one(dataset_name: str, agent_cls: type, sac_checkpoint: Optional[str] = None) -> pd.DataFrame:
    """Roll out one deterministic episode and return the KPI table.

    For LocalAgent, the trained checkpoint is loaded and the agent is
    transferred to the target neighborhood env before evaluation.
    For all other agents the env is freshly constructed and the agent is
    instantiated normally (no learning, purely rule-based / BAU).
    """
    env = CityLearnEnv(dataset_name, central_agent=True)

    if agent_cls is LocalAgent:
        if sac_checkpoint is None:
            raise ValueError("--sac-checkpoint is required when evaluating the SAC agent")
        # Load weights from the training checkpoint, then move to the target env.
        # A throwaway env is needed to size the networks before transfer_to_env.
        agent = LocalAgent.load_checkpoint(sac_checkpoint, env)
    else:
        agent = agent_cls(env)

    agent.learn(episodes=1, deterministic=True)
    kpis = agent.env.evaluate()
    table = kpis.pivot(index="cost_function", columns="name", values="value").round(3)
    return table.dropna(how="all")


def eval_neighborhood(sac_checkpoint: Optional[str] = None, use_wandb: bool = False, wandb_run: str = "neighborhood_kpis", out_csv: Optional[Path] = None) -> None:
    agents: dict[str, type] = dict(NON_SAC_AGENTS)
    if sac_checkpoint is not None:
        agents["sac"] = LocalAgent

    if use_wandb:
        import wandb
        wandb.init(project="city_plan_rl", name=wandb_run)

    step = 0
    for label, dataset_name in NEIGHBORHOOD_DATASETS.items():
        for agent_name, agent_cls in agents.items():
            run_label = f"{label}/{agent_name}"
            print(f"\n{'=' * 60}\n{run_label}  ({dataset_name})\n{'=' * 60}")
            table = run_one(dataset_name, agent_cls, sac_checkpoint=sac_checkpoint)
            print(table)

            if out_csv is not None:
                dest = out_csv.parent / f"{out_csv.stem}_{label}_{agent_name}{out_csv.suffix}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                table.to_csv(dest)
                print(f"Wrote {dest}")

            if use_wandb:
                import wandb
                for cost_fn, row in table.iterrows():
                    wandb.log({f"kpi/{run_label}/{cost_fn}": row.mean()}, step=step)
                step += 1

    if use_wandb:
        import wandb
        wandb.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description="KPI evaluation on neighborhood datasets.")
    parser.add_argument(
        "--sac-checkpoint",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to a .pt checkpoint from SAC.py training.  "
             "If omitted the SAC agent is skipped.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        metavar="STEM",
        help="Write one CSV per (dataset × agent) using this path stem.  "
             "E.g. --out-csv data/kpi.csv → data/kpi_alameda_sac.csv etc.",
    )
    parser.add_argument("--wandb", action="store_true", help="Log KPI means to W&B.")
    parser.add_argument(
        "--wandb-run",
        type=str,
        default="neighborhood_kpis",
        help="W&B run name (default: neighborhood_kpis).",
    )
    args = parser.parse_args()
    eval_neighborhood(
        sac_checkpoint=args.sac_checkpoint,
        use_wandb=args.wandb,
        wandb_run=args.wandb_run,
        out_csv=args.out_csv,
    )


if __name__ == "__main__":
    main()
