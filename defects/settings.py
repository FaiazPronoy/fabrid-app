import argparse
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEIGHTS_ENV = "FABRID_APP_WEIGHTS"
DATA_ENV = "FABRID_APP_DATA"
ZONE_ENV = "FABRID_APP_TZ"
DEFAULT_ZONE = "Asia/Dhaka"


def add_folders(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--weights", type=Path, default=None, help=f"weights folder, or set {WEIGHTS_ENV}"
    )
    parser.add_argument("--data", type=Path, default=None, help=f"data folder, or set {DATA_ENV}")


def folders(args: argparse.Namespace, root: Path, env=None) -> tuple[Path | None, Path]:
    env = os.environ if env is None else env
    weights = args.weights or (Path(env[WEIGHTS_ENV]) if env.get(WEIGHTS_ENV) else None)
    data = args.data or (Path(env[DATA_ENV]) if env.get(DATA_ENV) else Path(root) / "data")
    return weights, data


def zone_name(env=None) -> str:
    env = os.environ if env is None else env
    name = env.get(ZONE_ENV) or DEFAULT_ZONE
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return "UTC"
    return name


def now(env=None) -> str:
    return datetime.now(ZoneInfo(zone_name(env))).isoformat(timespec="seconds")


def zone_label(env=None) -> str:
    name = zone_name(env)
    offset = datetime.now(ZoneInfo(name)).strftime("%z")
    hours = f"UTC{offset[0]}{int(offset[1:3])}" + (f":{offset[3:]}" if offset[3:] != "00" else "")
    return f"{name.split('/')[-1].replace('_', ' ')} time, {hours}"
