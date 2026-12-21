"""Self-contained 960x576 Playwright Chromium Generalization Arena environments."""

from __future__ import annotations

from typing import Any

from unjev.arena.envs._browser import ArenaBrowserHost
from unjev.arena.envs.dino_runner import DinoRunnerEnv
from unjev.arena.envs.minesweeper_full import MinesweeperFullEnv
from unjev.arena.envs.solitaire import SolitaireEnv
from unjev.arena.envs.unseen_web import UnseenWebEnv
from unjev.arena.types import ArenaEnv


def make_env(suite: str, **kwargs: Any) -> ArenaEnv:
    """Instantiate one of the HTML5/Playwright Arena environments by suite name."""
    key = str(suite).lower().strip()
    if key == "minesweeper":
        return MinesweeperFullEnv(**kwargs)
    if key == "solitaire":
        return SolitaireEnv(**kwargs)
    if key == "dino":
        return DinoRunnerEnv(**kwargs)
    if key == "unseen_web":
        return UnseenWebEnv(**kwargs)
    raise ValueError(
        f"Unknown Playwright arena suite {suite!r} (expected 'minesweeper', 'solitaire', 'dino', 'unseen_web')"
    )


__all__ = [
    "ArenaBrowserHost",
    "DinoRunnerEnv",
    "MinesweeperFullEnv",
    "SolitaireEnv",
    "UnseenWebEnv",
    "make_env",
]
