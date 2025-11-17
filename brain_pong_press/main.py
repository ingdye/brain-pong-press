from __future__ import annotations

import os
import yaml
from pathlib import Path
import argparse

from psychopy import visual, core

from brain_pong_press.block import TrialBlock
from brain_pong_press.utils import load_defaults, get_game_params

WIN_SIZE = [1200, 800]


def handle_game_config(config: str | Path | None):
    params = load_defaults()
    if config is None:
        return params

    with open(config, "r") as f:
        custom = yaml.safe_load(f)

    params.update(custom)
    return params


def handle_levels(levels: str | Path | None):
    if not levels:
        return None

    with open(levels, "r") as f:
        level_configs = yaml.safe_load(f)
    return level_configs


def run_experiment(
    save_dir: str | Path,
    n_blocks: int,
    n_trials: int,
    levels: str | Path | None = None,
    config: str | Path | None = None,
    overwrite: bool = False,
):
    """Top-level function that runs the pong task in its entirety

    Args:
        save_dir: Output directory for experiment data.
        n_blocks: Number of trial blocks to run.
        n_trials: Number of trials per block.
        levels: Path to YAML file with level configurations.
        config: Path to YAML file with runtime parameter overrides.
        overwrite: Allow overwriting existing output directory.
    """
    blocks = range(n_blocks)

    params = handle_game_config(config)
    levels = handle_levels(levels)

    os.makedirs(save_dir, exist_ok=overwrite)

    game_params = get_game_params(params)

    win = visual.Window(
        size=params["win_size"],
        fullscr=False,
        winType="pyglet",
        color="black",
        units="pix",
    )

    current_level = params["init_level"]
    total_points = params["init_points"]
    for b in blocks:
        trial_block = TrialBlock(
            b,
            n_trials,
            save_dir,
            levels,
            current_level,
            total_points,
            params["block_pre_delay"],
            params["performance_criteria"],
            win=win,
            game_params=game_params,
            use_aggressive_leveling=params["use_aggressive_leveling"],
        )
        completed = trial_block.run()

        if not completed:
            print("Experiment ended early by user")
            break

        total_points = trial_block.total_points
        current_level = trial_block.current_level

    win.close()
    core.quit()
    print("DONE!")


def handler(args: argparse.Namespace) -> int:
    run_experiment(
        save_dir=args.save_dir,
        n_blocks=args.blocks,
        n_trials=args.trials,
        levels=args.levels,
        config=args.config,
        overwrite=args.overwrite,
    )
    return 0


def create_parser(
    parser: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    _parser = parser or argparse.ArgumentParser()
    positional = _parser.add_argument_group("positional arguments")
    required = _parser.add_argument_group("required parameters")
    optional = _parser.add_argument_group("optional parameters")

    positional.add_argument(
        "save_dir", type=Path, metavar="OUT_DIR", help="Output directory"
    )

    required.add_argument(
        "--blocks", "-b", type=int, required=True, help="Set the number of trial blocks"
    )
    required.add_argument(
        "--trials",
        "-t",
        type=int,
        required=True,
        help="Set the number of trials per block",
    )

    optional.add_argument(
        "--levels",
        "-l",
        type=str,
        help="Path to a YAML file containing level configurations. If not "
        "provided, then the experiments a single constant level across trials. "
        "Will overwrite paddle_size and points_increment if used.",
    )
    optional.add_argument(
        "--config",
        "-c",
        type=str,
        help="Path to a YAML file containing runtime parameter configurations "
        "Any key in the file overwrites default configuration. If not provided, "
        "then default configuration is used",
    )
    optional.add_argument(
        "--overwrite", "-o", action="store_true", help="Allow output overwriting"
    )

    _parser.set_defaults(handler=handler)
    return _parser


def main() -> int:
    parser = create_parser()
    args = parser.parse_args()
    if hasattr(args, "handler"):
        return args.handler(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    main()
