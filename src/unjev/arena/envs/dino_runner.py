"""Held-out zero-shot Offline Browser Dino Runner (deterministic step-synced physics) at 960x576."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from unjev.arena.envs._browser import ArenaBrowserHost
from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH, ArenaAction, ArenaObs

INSTRUCTION = "Play the offline Dino runner game and jump over obstacles."

# Deterministic step-synced track geometry (canvas 900x340 inside 960x576 frame)
_TRACK_W = 900.0
_GROUND_Y = 275.0
_DINO_X = 120.0
_DINO_W = 46.0
_DINO_H = 52.0
_JUMP_VY = 28.0
_GRAVITY = 7.0
_OBSTACLE_SPEED = 42.0  # px per discrete agent step -> smooth 7-step jump arc (~294px horizontal span)


@dataclass
class _Obstacle:
    obs_id: int
    x: float
    w: float
    h: float
    kind: str  # "cactus_small" | "cactus_tall" | "cactus_double"
    cleared: bool = False


class DinoRunnerEnv:
    """Zero-shot Offline Browser Dino Runner with 1 deterministic physics tick per agent step."""

    suite_name: str = "dino"

    def __init__(
        self,
        *,
        max_steps: int = 45,
        browser: ArenaBrowserHost | None = None,
    ) -> None:
        self.max_steps = int(max_steps)
        self._owns_browser = browser is None
        self._browser = browser or ArenaBrowserHost(ARENA_WIDTH, ARENA_HEIGHT)

        self._seed: int = 0
        self._rng = random.Random(0)
        self._dino_y: float = 0.0  # elevation above ground (>= 0)
        self._dino_vy: float = 0.0
        self._obstacles: list[_Obstacle] = []
        self._next_obs_id: int = 1
        self._steps: int = 0
        self._alive_steps: int = 0
        self._obstacles_cleared: int = 0
        self._jump_key_count: int = 0
        self._jump_click_count: int = 0
        self._jump_scroll_count: int = 0
        self._wait_count: int = 0
        self._collided: bool = False
        self._terminated: bool = False
        self._termination_reason: str = ""
        self._last_action_label: str = "RUN"

    def __enter__(self) -> "DinoRunnerEnv":
        self._browser.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_browser:
            self._browser.close()

    def _spawn_obstacle(self, x_pos: float) -> None:
        kind = self._rng.choice(("cactus_small", "cactus_tall", "cactus_double"))
        if kind == "cactus_small":
            w, h = 24.0, 40.0
        elif kind == "cactus_tall":
            w, h = 28.0, 52.0
        else:
            w, h = 44.0, 42.0
        self._obstacles.append(_Obstacle(obs_id=self._next_obs_id, x=x_pos, w=w, h=h, kind=kind))
        self._next_obs_id += 1

    def _score(self) -> int:
        return int(self._alive_steps * 10 + self._obstacles_cleared * 100)

    def _render_html(self) -> str:
        # Render crisp Chrome-offline SVG scene at 960x576
        dino_top = _GROUND_Y - _DINO_H - self._dino_y
        leg_a = 6 if (self._steps % 2 == 0 or self._dino_y > 1) else 0
        leg_b = 0 if (self._steps % 2 == 0 or self._dino_y > 1) else 6
        dino_col = "#dc2626" if self._collided else "#334155"

        obs_svgs: list[str] = []
        for o in self._obstacles:
            if o.x + o.w < -40 or o.x > _TRACK_W + 60:
                continue
            oy = _GROUND_Y - o.h
            if o.kind == "cactus_double":
                obs_svgs.append(
                    f'<g transform="translate({o.x:.1f},{oy:.1f})">'
                    f'<rect x="6" y="4" width="11" height="{o.h - 4:.1f}" rx="4" fill="#15803d"/>'
                    f'<rect x="0" y="14" width="8" height="6" rx="2" fill="#15803d"/>'
                    f'<rect x="25" y="0" width="12" height="{o.h:.1f}" rx="4" fill="#166534"/>'
                    f'<rect x="35" y="12" width="9" height="6" rx="2" fill="#166534"/>'
                    f"</g>"
                )
            else:
                obs_svgs.append(
                    f'<g transform="translate({o.x:.1f},{oy:.1f})">'
                    f'<rect x="{o.w*0.32:.1f}" y="0" width="{o.w*0.38:.1f}" height="{o.h:.1f}" rx="4" fill="#15803d"/>'
                    f'<rect x="0" y="{o.h*0.28:.1f}" width="{o.w*0.36:.1f}" height="7" rx="3" fill="#15803d"/>'
                    f'<rect x="0" y="{o.h*0.16:.1f}" width="6" height="{o.h*0.22:.1f}" rx="3" fill="#15803d"/>'
                    f'<rect x="{o.w*0.64:.1f}" y="{o.h*0.40:.1f}" width="{o.w*0.36:.1f}" height="7" rx="3" fill="#15803d"/>'
                    f'<rect x="{o.w - 6:.1f}" y="{o.h*0.24:.1f}" width="6" height="{o.h*0.26:.1f}" rx="3" fill="#15803d"/>'
                    f"</g>"
                )

        # Parallax clouds & ground dashes
        cloud_x1 = (780 - (self._steps * 18)) % 920
        cloud_x2 = (360 - (self._steps * 12)) % 920
        dashes = "".join(
            f'<rect x="{((i * 58 - self._steps * 26) % 920):.1f}" y="{_GROUND_Y + 9:.1f}" '
            f'width="{18 + (i % 3) * 8}" height="3" fill="#94a3b8"/>'
            for i in range(16)
        )
        status_overlay = ""
        if self._collided:
            status_overlay = (
                '<rect x="315" y="96" width="270" height="72" rx="12" fill="rgba(220,38,38,0.92)"/>'
                '<text x="450" y="139" text-anchor="middle" fill="#ffffff" font-size="26" font-weight="900">G A M E   O V E R</text>'
            )
        elif self._terminated:
            status_overlay = (
                '<rect x="300" y="96" width="300" height="72" rx="12" fill="rgba(22,163,74,0.92)"/>'
                '<text x="450" y="139" text-anchor="middle" fill="#ffffff" font-size="25" font-weight="900">RUN COMPLETE!</text>'
            )

        return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: 960px; height: 576px; overflow: hidden; background: #f8fafc; color: #1e293b;
  font-family: 'Liberation Mono', 'DejaVu Sans Mono', monospace; }}
.shell {{ width: 960px; height: 576px; display: flex; flex-direction: column; padding: 18px 30px; gap: 14px; }}
.hdr {{ display: flex; align-items: center; justify-content: space-between; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }}
.title {{ font-size: 20px; font-weight: 900; color: #0f172a; }}
.scores {{ display: flex; gap: 22px; font-size: 17px; font-weight: 800; color: #334155; }}
.canvas-box {{ width: 900px; height: 340px; background: #ffffff; border: 2px solid #cbd5e1; border-radius: 14px;
  overflow: hidden; box-shadow: 0 6px 20px rgba(15,23,42,0.08); cursor: pointer; }}
.controls {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; }}
.hint {{ font-size: 14px; color: #475569; font-family: 'Liberation Sans', sans-serif; }}
.jump-btn {{ width: 220px; height: 56px; border-radius: 12px; border: 2px solid #0f172a; background: #2563eb;
  color: #ffffff; font-size: 20px; font-weight: 900; cursor: pointer; letter-spacing: 0.05em;
  box-shadow: 0 4px 0 #1e3a8a; }}
</style></head>
<body><div class="shell">
  <div class="hdr">
    <div class="title">NO INTERNET — DINO RUNNER</div>
    <div class="scores">
      <span>CLEARED {self._obstacles_cleared:02d}</span>
      <span>STEP {self._steps:02d}/{self.max_steps:02d}</span>
      <span>SCORE {self._score():05d}</span>
    </div>
  </div>
  <div class="canvas-box" data-uid="dino_canvas">
    <svg width="900" height="340" viewBox="0 0 900 340">
      <rect x="0" y="0" width="900" height="340" fill="#f8fafc"/>
      <g opacity="0.7">
        <ellipse cx="{cloud_x1}" cy="64" rx="34" ry="12" fill="#cbd5e1"/>
        <ellipse cx="{cloud_x2}" cy="96" rx="26" ry="10" fill="#cbd5e1"/>
      </g>
      <line x1="0" y1="{_GROUND_Y}" x2="900" y2="{_GROUND_Y}" stroke="#475569" stroke-width="3"/>
      {dashes}
      {''.join(obs_svgs)}
      <g transform="translate({_DINO_X:.1f},{dino_top:.1f})">
        <rect x="18" y="0" width="26" height="18" rx="4" fill="{dino_col}"/>
        <rect x="33" y="4" width="4" height="4" fill="#ffffff"/>
        <rect x="10" y="16" width="24" height="22" rx="4" fill="{dino_col}"/>
        <rect x="0" y="20" width="12" height="10" rx="3" fill="{dino_col}"/>
        <rect x="30" y="22" width="10" height="5" rx="2" fill="{dino_col}"/>
        <rect x="12" y="38" width="7" height="{14 - leg_a}" rx="2" fill="{dino_col}"/>
        <rect x="24" y="38" width="7" height="{14 - leg_b}" rx="2" fill="{dino_col}"/>
      </g>
      {status_overlay}
    </svg>
  </div>
  <div class="controls">
    <div class="hint">Press <b>Enter</b> or click <b>JUMP</b> to leap over approaching cacti · Seed #{self._seed}</div>
    <button class="jump-btn" data-uid="btn_jump">JUMP</button>
  </div>
</div></body></html>"""

    def _obs(self) -> ArenaObs:
        self._browser.load_html(self._render_html(), reset_blank=False)
        img = self._browser.screenshot_rgb()
        return ArenaObs(
            image_rgb=img,
            instruction=INSTRUCTION,
            meta={
                "dino_y": round(self._dino_y, 2),
                "dino_vy": round(self._dino_vy, 2),
                "obstacles_cleared": self._obstacles_cleared,
                "alive_steps": self._alive_steps,
                "score": self._score(),
                "collided": self._collided,
            },
        )

    def reset(self, seed: int = 0) -> ArenaObs:
        self._seed = int(seed)
        self._rng = random.Random(self._seed * 1009 + 7)
        self._dino_y = 0.0
        self._dino_vy = 0.0
        self._obstacles = []
        self._next_obs_id = 1
        self._steps = 0
        self._alive_steps = 0
        self._obstacles_cleared = 0
        self._jump_key_count = 0
        self._jump_click_count = 0
        self._jump_scroll_count = 0
        self._wait_count = 0
        self._collided = False
        self._terminated = False
        self._termination_reason = ""
        self._last_action_label = "RUN"

        # Seed initial clearable obstacle stream (>= 430px spacing = >= 10 ticks apart)
        x = float(self._rng.randint(360, 470))
        while x < _TRACK_W + 900.0:
            self._spawn_obstacle(x)
            x += float(self._rng.randint(430, 580))

        self._browser.start()
        self._browser.page.goto("about:blank", wait_until="load")
        return self._obs()

    def _check_collision(self) -> bool:
        # Forgiving inner hitbox for fair visual judgment
        dx0 = _DINO_X + 10.0
        dx1 = _DINO_X + _DINO_W - 8.0
        dy_bot = self._dino_y
        for o in self._obstacles:
            ox0 = o.x + 4.0
            ox1 = o.x + o.w - 4.0
            if dx1 > ox0 and dx0 < ox1 and dy_bot < (o.h - 6.0):
                return True
        return False

    def step(self, action: ArenaAction) -> tuple[ArenaObs, bool, dict[str, Any]]:
        if self._terminated:
            return self._obs(), True, {"legal": False, "hit": False, "badge": "DONE", "termination_reason": self._termination_reason}

        self._steps += 1
        did_jump = False
        legal = True
        badge = "RUN"

        if action.type == "key" and action.key in ("enter", "tab", "space", "up", "arrowup"):
            self._jump_key_count += 1
            if self._dino_y <= 1e-6:
                self._dino_vy = _JUMP_VY
                did_jump = True
                badge = f"JUMP ({action.key.upper()})"
            else:
                badge = "AIRBORNE"
        elif action.type == "click":
            uid = self._browser.hit_test_uid(action.x, action.y)
            if uid in ("btn_jump", "dino_canvas"):
                self._jump_click_count += 1
                if self._dino_y <= 1e-6:
                    self._dino_vy = _JUMP_VY
                    did_jump = True
                    badge = "JUMP (CLICK)"
                else:
                    badge = "AIRBORNE"
            else:
                legal = False
                badge = "OFF TRACK"
        elif action.type == "scroll" and action.scroll_dy < 0.0:
            self._jump_scroll_count += 1
            if self._dino_y <= 1e-6:
                self._dino_vy = _JUMP_VY
                did_jump = True
                badge = "JUMP (SCROLL)"
            else:
                badge = "AIRBORNE"
        elif action.type == "wait":
            self._wait_count += 1
            badge = "WAIT (RUN)"
        elif action.type == "done":
            legal = False
            badge = "DONE (RUN)"

        # Advance deterministic step-synced physics by 1 tick
        if self._dino_y > 0.0 or self._dino_vy > 0.0:
            self._dino_y += self._dino_vy
            self._dino_vy -= _GRAVITY
            if self._dino_y <= 0.0:
                self._dino_y = 0.0
                self._dino_vy = 0.0

        cleared_this_step = 0
        for o in self._obstacles:
            o.x -= _OBSTACLE_SPEED
            if not o.cleared and (o.x + o.w) < _DINO_X:
                o.cleared = True
                self._obstacles_cleared += 1
                cleared_this_step += 1

        # Keep obstacle queue populated ahead of track
        self._obstacles = [o for o in self._obstacles if o.x + o.w > -100.0]
        farthest = max((o.x for o in self._obstacles), default=400.0)
        if farthest < _TRACK_W + 400.0:
            self._spawn_obstacle(farthest + float(self._rng.randint(430, 580)))

        if self._check_collision():
            self._collided = True
            self._terminated = True
            self._termination_reason = "collision"
            badge = "COLLISION!"
        else:
            self._alive_steps += 1
            if cleared_this_step > 0:
                badge = f"CLEARED #{self._obstacles_cleared}!"
            if self._steps >= self.max_steps:
                self._terminated = True
                self._termination_reason = "survived_max_steps"

        obs = self._obs()
        hit = (not self._collided) and (cleared_this_step > 0 or did_jump)
        hud = {
            "Score": self._score(),
            "Cleared": self._obstacles_cleared,
            "Alive": f"{self._alive_steps}/{self.max_steps}",
        }
        info = {
            "legal": legal,
            "hit": hit,
            "badge": badge,
            "hud_stats": hud,
            "termination_reason": self._termination_reason if self._terminated else "",
        }
        return obs, self._terminated, info

    def oracle_action(self) -> ArenaAction:
        """Jump cleanly via KEY(enter) when the next obstacle enters the optimal jump window, else WAIT."""
        if self._dino_y <= 1e-6:
            for o in self._obstacles:
                dist = o.x - (_DINO_X + _DINO_W)
                if 20.0 <= dist <= 125.0:
                    return ArenaAction(type="key", key="enter")
        return ArenaAction(type="wait")

    def episode_metrics(self) -> dict[str, Any]:
        denom = float(max(1, self._steps))
        total_jumps = self._jump_key_count + self._jump_click_count + self._jump_scroll_count
        won = (not self._collided) and self._alive_steps >= self.max_steps
        return {
            "success": bool(won),
            "won": bool(won),
            "collided": bool(self._collided),
            "obstacles_cleared": int(self._obstacles_cleared),
            "alive_steps": int(self._alive_steps),
            "score": int(self._score()),
            "jump_key_rate": round(self._jump_key_count / denom, 4),
            "jump_click_rate": round(self._jump_click_count / denom, 4),
            "jump_action_rate": round(total_jumps / denom, 4),
            "wait_rate": round(self._wait_count / denom, 4),
            "steps": int(self._steps),
        }
