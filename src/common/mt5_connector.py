"""
MT5 connection helper.

This supports two modes:

1. If config/mt5.yaml is filled:
   - terminal_path
   - login
   - password
   - server

2. If config/mt5.yaml is empty:
   - mt5.initialize() will try to use the already-open/logged-in MT5 terminal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import MetaTrader5 as mt5
import yaml


def load_mt5_config(path: str | Path = "config/mt5.yaml") -> dict[str, Any]:
    config_path = Path(path)

    if not config_path.exists():
        return {}

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def initialize_mt5(config_path: str | Path = "config/mt5.yaml") -> bool:
    config = load_mt5_config(config_path)

    terminal_path = str(config.get("terminal_path") or "").strip()
    login = int(config.get("login") or 0)
    password = str(config.get("password") or "").strip()
    server = str(config.get("server") or "").strip()

    initialize_kwargs: dict[str, Any] = {}

    if terminal_path:
        initialize_kwargs["path"] = terminal_path

    if login > 0:
        initialize_kwargs["login"] = login

    if password:
        initialize_kwargs["password"] = password

    if server:
        initialize_kwargs["server"] = server

    if initialize_kwargs:
        return bool(mt5.initialize(**initialize_kwargs))

    return bool(mt5.initialize())


def shutdown_mt5() -> None:
    mt5.shutdown()


def print_mt5_error(prefix: str = "MT5 error") -> None:
    print(f"{prefix}: {mt5.last_error()}")
