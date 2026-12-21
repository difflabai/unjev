"""Canonical schema, vocabularies, and interpretable action codecs for MineOS (unjev/xs)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_IMAGE_SIZE = 384
SCHEMA_VERSION = "mineos-xs-v1"

# ---------------------------------------------------------------------------
# Interpretable Action Grammar: CLICK(x, y) | TYPE(text) | DONE()
# ---------------------------------------------------------------------------
ACTION_TYPES: tuple[str, ...] = ("click", "type", "done")
ACTION_TYPE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(ACTION_TYPES)}
ID_TO_ACTION_TYPE: dict[int, str] = {i: name for i, name in enumerate(ACTION_TYPES)}

# Fixed character vocabulary: V = 37 (<PAD>=0, a-z=1..26, 0-9=27..36)
PAD_CHAR = "<PAD>"
CHAR_VOCAB: tuple[str, ...] = (
    (PAD_CHAR,)
    + tuple(chr(c) for c in range(ord("a"), ord("z") + 1))
    + tuple(str(d) for d in range(10))
)
CHAR_TO_ID: dict[str, int] = {ch: i for i, ch in enumerate(CHAR_VOCAB)}
ID_TO_CHAR: dict[int, str] = {i: ch for i, ch in enumerate(CHAR_VOCAB)}
CHAR_VOCAB_SIZE = len(CHAR_VOCAB)  # 37
MAX_TEXT_LEN = 8
ACTION_DIM_CHAR = len(ACTION_TYPES) + 2 + MAX_TEXT_LEN * CHAR_VOCAB_SIZE  # 3 + 2 + 296 = 301
ACTION_DIM_VOCAB = len(ACTION_TYPES) + 2 + 65  # 3 + 2 + 65 = 70

# Bounded core typing vocabulary (64 curated lowercase [a-z0-9]{3,8} words).
# Index 0 is reserved for "<NONE>" (non-type actions); indices 1..64 are CORE_WORDS.
# OOD_WORDS (16 words) are strictly held out for holdout_ood_text (vocab_id = -1).
NONE_WORD = "<NONE>"
CORE_WORDS: tuple[str, ...] = (
    # Arcade callsigns & player names (16)
    "ace", "neo", "nova", "zero", "kai", "rex", "max", "ada",
    "bob99", "alice", "guest", "admin", "pilot", "spark", "pixel", "turbo",
    # Code words & nouns (24)
    "alpha", "bravo", "delta", "gamma", "omega", "sigma", "mango", "cedar",
    "amber", "cobalt", "ivory", "coral", "frost", "blaze", "comet", "orbit",
    "radar", "laser", "vault", "quest", "nexus", "prism", "pulse", "vapor",
    # UI / command words (12)
    "hello", "start", "reset", "clear", "check", "notes", "score", "bonus",
    "stage", "level", "ready", "valid",
    # Numeric seeds & PIN codes (12)
    "1024", "2026", "4096", "8080", "3141", "7777",
    "9001", "5120", "6400", "2560", "1337", "4242",
)
assert len(CORE_WORDS) == 64

OOD_WORDS: tuple[str, ...] = (
    "zebra", "quartz", "velvet", "falcon", "zenith", "myrtle", "copper", "nebula",
    "cipher", "vector", "matrix", "dynamo", "9182", "5309", "8472", "6174",
)
assert len(OOD_WORDS) == 16
assert set(CORE_WORDS).isdisjoint(set(OOD_WORDS))
assert all(3 <= len(w) <= MAX_TEXT_LEN and re.fullmatch(r"[a-z0-9]+", w) for w in CORE_WORDS + OOD_WORDS)

WORD_VOCAB: tuple[str, ...] = (NONE_WORD,) + CORE_WORDS
WORD_TO_ID: dict[str, int] = {w: i for i, w in enumerate(WORD_VOCAB)}
ID_TO_WORD: dict[int, str] = {i: w for i, w in enumerate(WORD_VOCAB)}
WORD_VOCAB_SIZE = len(WORD_VOCAB)  # 65

# Visual themes & fonts split strictly across train/val vs holdout_ood_visual
TRAIN_THEMES: tuple[str, ...] = ("win95_classic", "light_modern", "cool_slate", "warm_paper")
OOD_THEMES: tuple[str, ...] = ("dark_neon", "retro_amber")
ALL_THEMES: tuple[str, ...] = TRAIN_THEMES + OOD_THEMES

TRAIN_FONTS: tuple[str, ...] = ("OpenSans", "LiberationSans", "Carlito")
OOD_FONTS: tuple[str, ...] = ("Cantarell", "AdwaitaSans")
ALL_FONTS: tuple[str, ...] = TRAIN_FONTS + OOD_FONTS

TASK_FAMILIES: tuple[str, ...] = (
    "minesweeper_clear",
    "direct_type",
    "click_then_type",
    "dialog_workflow",
    "settings_multitarget",
)

HOLDOUT_BUCKETS: tuple[str, ...] = ("in_dist", "ood_visual", "ood_text")


# ---------------------------------------------------------------------------
# Text & Action Codec Helpers
# ---------------------------------------------------------------------------
def sanitize_text(text: str) -> str:
    """Normalize text to lowercase alphanumeric within MAX_TEXT_LEN."""
    cleaned = re.sub(r"[^a-z0-9]", "", text.lower())
    return cleaned[:MAX_TEXT_LEN]


def encode_text_chars(text: str, max_len: int = MAX_TEXT_LEN) -> list[int]:
    """Encode text as a fixed-length [max_len] list of char IDs in [0, CHAR_VOCAB_SIZE)."""
    cleaned = sanitize_text(text)[:max_len]
    ids = [CHAR_TO_ID[ch] for ch in cleaned]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


def decode_text_chars(char_ids: list[int] | tuple[int, ...]) -> str:
    """Decode fixed-length char IDs back into a string (stripping <PAD>=0)."""
    chars: list[str] = []
    for cid in char_ids:
        cid_int = int(cid)
        if cid_int == 0:
            continue
        if 0 < cid_int < CHAR_VOCAB_SIZE:
            chars.append(ID_TO_CHAR[cid_int])
    return "".join(chars)


def encode_text_vocab(text: str) -> int:
    """Map text to WORD_VOCAB id (0 for empty, 1..64 for CORE_WORDS, -1 for OOD)."""
    cleaned = sanitize_text(text)
    if not cleaned:
        return 0
    return WORD_TO_ID.get(cleaned, -1)


def decode_text_vocab(vocab_id: int) -> str:
    """Decode WORD_VOCAB id back to string (returns '' for 0 or out-of-range)."""
    vid = int(vocab_id)
    if vid <= 0 or vid >= WORD_VOCAB_SIZE:
        return ""
    return ID_TO_WORD[vid]


def find_instruction_span(instruction: str, text: str) -> tuple[int, int]:
    """Return exact [start, end) char offsets of quoted text inside instruction, or (-1, -1)."""
    if not text:
        return (-1, -1)
    quoted = f"'{text}'"
    idx = instruction.find(quoted)
    if idx != -1:
        return (idx + 1, idx + 1 + len(text))
    idx = instruction.find(text)
    if idx != -1:
        return (idx, idx + len(text))
    return (-1, -1)


# ---------------------------------------------------------------------------
# Geometry Helpers (normalized [0, 1] coordinates)
# ---------------------------------------------------------------------------
BBox = tuple[float, float, float, float]  # (x0, y0, x1, y1) in [0, 1]


def point_in_bbox(x: float, y: float, bbox: BBox) -> bool:
    x0, y0, x1, y1 = bbox
    return (x0 <= x <= x1) and (y0 <= y <= y1)


def bbox_center(bbox: BBox) -> tuple[float, float]:
    x0, y0, x1, y1 = bbox
    return (0.5 * (x0 + x1), 0.5 * (y0 + y1))


def bbox_l2_center_distance(x: float, y: float, bbox: BBox) -> float:
    cx, cy = bbox_center(bbox)
    return math.hypot(x - cx, y - cy)


def bbox_boundary_distance(x: float, y: float, bbox: BBox) -> float:
    """Euclidean distance from (x, y) to bbox (0.0 if inside)."""
    x0, y0, x1, y1 = bbox
    dx = max(x0 - x, 0.0, x - x1)
    dy = max(y0 - y, 0.0, y - y1)
    return math.hypot(dx, dy)


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Action:
    """Canonical interpretable computer-use action."""

    type: str  # "click" | "type" | "done"
    x: float = 0.0
    y: float = 0.0
    text: str = ""

    def __post_init__(self) -> None:
        if self.type not in ACTION_TYPE_TO_ID:
            raise ValueError(f"Invalid action type: {self.type!r}")
        object.__setattr__(self, "x", float(max(0.0, min(1.0, self.x))))
        object.__setattr__(self, "y", float(max(0.0, min(1.0, self.y))))
        if self.type == "type":
            object.__setattr__(self, "text", sanitize_text(self.text))
        else:
            object.__setattr__(self, "text", "")

    @property
    def type_id(self) -> int:
        return ACTION_TYPE_TO_ID[self.type]

    @property
    def xy_valid(self) -> bool:
        return self.type == "click"

    def canonical_str(self) -> str:
        if self.type == "click":
            return f"CLICK(x={self.x:.3f}, y={self.y:.3f})"
        if self.type == "type":
            return f'TYPE(text="{self.text}")'
        return "DONE()"

    def to_dict(self, instruction: str = "") -> dict[str, Any]:
        span = find_instruction_span(instruction, self.text) if self.type == "type" else (-1, -1)
        return {
            "type": self.type,
            "type_id": self.type_id,
            "x": round(self.x, 5),
            "y": round(self.y, 5),
            "xy_valid": self.xy_valid,
            "text": self.text,
            "text_vocab_id": encode_text_vocab(self.text) if self.type == "type" else 0,
            "text_char_ids": encode_text_chars(self.text) if self.type == "type" else [0] * MAX_TEXT_LEN,
            "text_instruction_span": [span[0], span[1]],
            "canonical_str": self.canonical_str(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Action":
        return cls(
            type=str(d["type"]),
            x=float(d.get("x", 0.0)),
            y=float(d.get("y", 0.0)),
            text=str(d.get("text", "")),
        )


_CLICK_RE = re.compile(
    r"^\s*CLICK\s*\(\s*(?:x\s*=\s*)?([0-9]*\.?[0-9]+)\s*,\s*(?:y\s*=\s*)?([0-9]*\.?[0-9]+)\s*\)\s*$",
    re.IGNORECASE,
)
_TYPE_RE = re.compile(
    r"""^\s*TYPE\s*\(\s*(?:text\s*=\s*)?['"]([a-zA-Z0-9]*)['"]\s*\)\s*$""",
    re.IGNORECASE,
)
_DONE_RE = re.compile(r"^\s*DONE\s*\(\s*\)\s*$", re.IGNORECASE)


def parse_canonical_action(text: str) -> Action:
    """Parse canonical action string back into an Action."""
    m = _CLICK_RE.match(text)
    if m:
        return Action(type="click", x=float(m.group(1)), y=float(m.group(2)))
    m = _TYPE_RE.match(text)
    if m:
        return Action(type="type", text=m.group(1))
    if _DONE_RE.match(text):
        return Action(type="done")
    raise ValueError(f"Could not parse canonical action: {text!r}")


def encode_action_vector(action: Action, text_head: str = "char") -> np.ndarray:
    """Encode an Action into a differentiable ParticleGAN action vector (aligned with #13).

    - text_head='char' -> float32 [301]:
        [0:3]   one-hot action_type {click, type, done}
        [3:5]   click xy in [-1, 1]^2 (2*xy - 1) on CLICK; [0.0, 0.0] on TYPE/DONE
        [5:301] [8, 37] flattened per-slot char one-hot (exact <PAD> one-hot on non-TYPE)
    - text_head='vocab' -> float32 [70]:
        [0:3]   one-hot action_type
        [3:5]   click xy in [-1, 1]^2 on CLICK; [0.0, 0.0] on TYPE/DONE
        [5:70]  [65] word vocab one-hot (0=<NONE> on non-TYPE or OOD)
    """
    if text_head == "char":
        vec = np.zeros(ACTION_DIM_CHAR, dtype=np.float32)
        vec[action.type_id] = 1.0
        if action.type == "click":
            vec[3] = 2.0 * action.x - 1.0
            vec[4] = 2.0 * action.y - 1.0
        slots = np.zeros((MAX_TEXT_LEN, CHAR_VOCAB_SIZE), dtype=np.float32)
        if action.type == "type":
            cids = encode_text_chars(action.text)
            for s, cid in enumerate(cids):
                slots[s, cid] = 1.0
        else:
            slots[:, 0] = 1.0  # exact <PAD> one-hot on non-TYPE
        vec[5:] = slots.reshape(-1)
        return vec

    if text_head == "vocab":
        vec = np.zeros(ACTION_DIM_VOCAB, dtype=np.float32)
        vec[action.type_id] = 1.0
        if action.type == "click":
            vec[3] = 2.0 * action.x - 1.0
            vec[4] = 2.0 * action.y - 1.0
        if action.type == "type":
            vid = encode_text_vocab(action.text)
            vec[5 + (vid if vid >= 0 else 0)] = 1.0
        else:
            vec[5] = 1.0  # <NONE>
        return vec

    raise ValueError(f"Unsupported text_head: {text_head!r} (expected 'char' or 'vocab')")


def decode_action_vector(
    vec: np.ndarray,
    text_head: str = "char",
    unscale_gated_xy: bool = False,
) -> Action:
    """Decode a real or soft ParticleGAN action vector [301] / [70] back into an Action."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    p_type = arr[0:3]
    type_id = int(np.argmax(p_type))
    atype = ID_TO_ACTION_TYPE[type_id]

    if atype == "click":
        xy = arr[3:5].copy()
        if unscale_gated_xy and p_type[0] > 1e-3:
            xy = np.clip(xy / float(p_type[0]), -1.0, 1.0)
        x = float(np.clip(0.5 * (xy[0] + 1.0), 0.0, 1.0))
        y = float(np.clip(0.5 * (xy[1] + 1.0), 0.0, 1.0))
        return Action(type="click", x=x, y=y)

    if atype == "type":
        if text_head == "char":
            if arr.shape[0] != ACTION_DIM_CHAR:
                raise ValueError(f"Expected vector len {ACTION_DIM_CHAR}, got {arr.shape[0]}")
            slots = arr[5:].reshape(MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
            cids = np.argmax(slots, axis=-1).tolist()
            return Action(type="type", text=decode_text_chars(cids))
        if text_head == "vocab":
            if arr.shape[0] != ACTION_DIM_VOCAB:
                raise ValueError(f"Expected vector len {ACTION_DIM_VOCAB}, got {arr.shape[0]}")
            vid = int(np.argmax(arr[5:]))
            return Action(type="type", text=decode_text_vocab(vid))
        raise ValueError(f"Unsupported text_head: {text_head!r}")

    return Action(type="done")


@dataclass(frozen=True)
class ValidAction:
    """A valid optimal action mode for a given state (supports bbox regions & multimodal targets)."""

    type: str  # "click" | "type" | "done"
    mode_id: str  # e.g. "cell_1_3", "btn_save", "type_input_code", "done"
    widget_id: str = ""
    widget_label: str = ""
    bbox: BBox = (0.0, 0.0, 0.0, 0.0)
    text: str = ""

    def matches(self, action: Action) -> bool:
        if action.type != self.type:
            return False
        if self.type == "click":
            return point_in_bbox(action.x, action.y, self.bbox)
        if self.type == "type":
            return sanitize_text(action.text) == sanitize_text(self.text)
        return True  # done

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "mode_id": self.mode_id,
            "widget_id": self.widget_id,
            "widget_label": self.widget_label,
            "bbox": [round(float(v), 5) for v in self.bbox],
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ValidAction":
        b = d.get("bbox", [0.0, 0.0, 0.0, 0.0])
        return cls(
            type=str(d["type"]),
            mode_id=str(d.get("mode_id", "")),
            widget_id=str(d.get("widget_id", "")),
            widget_label=str(d.get("widget_label", "")),
            bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            text=str(d.get("text", "")),
        )


@dataclass
class Widget:
    """Interactive UI widget inside a MineOS window."""

    id: str
    kind: str  # "button" | "text_input" | "checkbox" | "close_btn"
    label: str
    bbox: BBox  # normalized [x0, y0, x1, y1]
    text: str = ""
    checked: bool = False
    focused: bool = False
    style: str = "secondary"  # "primary" | "secondary" | "danger" | "icon"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "bbox": [round(float(v), 5) for v in self.bbox],
            "text": self.text,
            "checked": bool(self.checked),
            "focused": bool(self.focused),
            "style": self.style,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Widget":
        b = d["bbox"]
        return cls(
            id=str(d["id"]),
            kind=str(d["kind"]),
            label=str(d["label"]),
            bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            text=str(d.get("text", "")),
            checked=bool(d.get("checked", False)),
            focused=bool(d.get("focused", False)),
            style=str(d.get("style", "secondary")),
        )


@dataclass
class MinesweeperBoard:
    """Serializable Minesweeper board state + normalized screen geometry."""

    rows: int
    cols: int
    board_bbox: BBox  # normalized rect enclosing the grid
    mines: list[list[bool]]  # rows x cols
    revealed: list[list[bool]]  # rows x cols
    flagged: list[list[bool]]  # rows x cols
    clues: list[list[int]]  # rows x cols adjacent mine counts
    exploded_cell: tuple[int, int] | None = None
    status: str = "playing"  # "playing" | "won" | "lost"

    def cell_bbox(self, r: int, c: int) -> BBox:
        x0, y0, x1, y1 = self.board_bbox
        cw = (x1 - x0) / self.cols
        ch = (y1 - y0) / self.rows
        return (x0 + c * cw, y0 + r * ch, x0 + (c + 1) * cw, y0 + (r + 1) * ch)

    def remaining_safe_count(self) -> int:
        cnt = 0
        for r in range(self.rows):
            for c in range(self.cols):
                if not self.mines[r][c] and not self.revealed[r][c]:
                    cnt += 1
        return cnt

    def mine_count(self) -> int:
        return sum(1 for r in range(self.rows) for c in range(self.cols) if self.mines[r][c])

    def flag_count(self) -> int:
        return sum(1 for r in range(self.rows) for c in range(self.cols) if self.flagged[r][c])

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "cols": self.cols,
            "board_bbox": [round(float(v), 5) for v in self.board_bbox],
            "mines": self.mines,
            "revealed": self.revealed,
            "flagged": self.flagged,
            "clues": self.clues,
            "exploded_cell": list(self.exploded_cell) if self.exploded_cell is not None else None,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MinesweeperBoard":
        b = d["board_bbox"]
        exp = d.get("exploded_cell")
        return cls(
            rows=int(d["rows"]),
            cols=int(d["cols"]),
            board_bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            mines=[[bool(v) for v in row] for row in d["mines"]],
            revealed=[[bool(v) for v in row] for row in d["revealed"]],
            flagged=[[bool(v) for v in row] for row in d["flagged"]],
            clues=[[int(v) for v in row] for row in d["clues"]],
            exploded_cell=(int(exp[0]), int(exp[1])) if exp is not None else None,
            status=str(d.get("status", "playing")),
        )


@dataclass
class UIState:
    """Complete Markov visual & interactive state of a MineOS screen."""

    screen_kind: str  # "minesweeper" | "dialog_input" | "dialog_settings"
    window_title: str
    window_bbox: BBox
    theme: str
    font: str
    layout_variant: str = "standard"  # "standard" | "flipped_hud"
    prompt_banner: str = ""
    status_banner: str = ""  # "" | "YOU WIN!" | "SAVED!" | "DEFUSED!" | "ACCEPTED!" | "APPLIED!" | "BOOM! MINE HIT"
    status_kind: str = "none"  # "none" | "success" | "error"
    widgets: list[Widget] = field(default_factory=list)
    board: MinesweeperBoard | None = None
    clicked_widgets: list[str] = field(default_factory=list)
    done_called: bool = False

    def get_widget(self, widget_id: str) -> Widget | None:
        for w in self.widgets:
            if w.id == widget_id:
                return w
        return None

    def focused_widget(self) -> Widget | None:
        for w in self.widgets:
            if w.kind == "text_input" and w.focused:
                return w
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "screen_kind": self.screen_kind,
            "window_title": self.window_title,
            "window_bbox": [round(float(v), 5) for v in self.window_bbox],
            "theme": self.theme,
            "font": self.font,
            "layout_variant": self.layout_variant,
            "prompt_banner": self.prompt_banner,
            "status_banner": self.status_banner,
            "status_kind": self.status_kind,
            "widgets": [w.to_dict() for w in self.widgets],
            "board": self.board.to_dict() if self.board is not None else None,
            "clicked_widgets": list(self.clicked_widgets),
            "done_called": bool(self.done_called),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "UIState":
        wb = d["window_bbox"]
        return cls(
            screen_kind=str(d["screen_kind"]),
            window_title=str(d["window_title"]),
            window_bbox=(float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3])),
            theme=str(d["theme"]),
            font=str(d["font"]),
            layout_variant=str(d.get("layout_variant", "standard")),
            prompt_banner=str(d.get("prompt_banner", "")),
            status_banner=str(d.get("status_banner", "")),
            status_kind=str(d.get("status_kind", "none")),
            widgets=[Widget.from_dict(w) for w in d.get("widgets", [])],
            board=MinesweeperBoard.from_dict(d["board"]) if d.get("board") is not None else None,
            clicked_widgets=[str(x) for x in d.get("clicked_widgets", [])],
            done_called=bool(d.get("done_called", False)),
        )


@dataclass
class GoalSpec:
    """Declarative goal specification evaluated on UIState."""

    family: str  # one of TASK_FAMILIES
    subtype: str = ""  # e.g. "multi_button", "multi_checkbox", "defuse", "highscore", "setup", "flagged", "deduce"
    target_input_id: str = ""
    target_text: str = ""
    submit_widget_id: str = ""
    any_click_widget_ids: list[str] = field(default_factory=list)
    required_checked_ids: list[str] = field(default_factory=list)
    success_banner: str = "DONE!"

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "subtype": self.subtype,
            "target_input_id": self.target_input_id,
            "target_text": self.target_text,
            "submit_widget_id": self.submit_widget_id,
            "any_click_widget_ids": list(self.any_click_widget_ids),
            "required_checked_ids": list(self.required_checked_ids),
            "success_banner": self.success_banner,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GoalSpec":
        return cls(
            family=str(d["family"]),
            subtype=str(d.get("subtype", "")),
            target_input_id=str(d.get("target_input_id", "")),
            target_text=str(d.get("target_text", "")),
            submit_widget_id=str(d.get("submit_widget_id", "")),
            any_click_widget_ids=[str(x) for x in d.get("any_click_widget_ids", [])],
            required_checked_ids=[str(x) for x in d.get("required_checked_ids", [])],
            success_banner=str(d.get("success_banner", "DONE!")),
        )


@dataclass
class EpisodeSpec:
    """Serializable episode record stored in episodes/{split}.jsonl."""

    episode_id: str
    split: str  # "train" | "val" | "test_holdout"
    holdout_bucket: str  # "in_dist" | "ood_visual" | "ood_text"
    seed: int
    task_family: str
    instruction: str
    optimal_steps: int
    is_multimodal_discrete: bool
    canonical_signature: str
    initial_state: UIState
    goal: GoalSpec

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "split": self.split,
            "holdout_bucket": self.holdout_bucket,
            "seed": self.seed,
            "task_family": self.task_family,
            "instruction": self.instruction,
            "optimal_steps": self.optimal_steps,
            "is_multimodal_discrete": self.is_multimodal_discrete,
            "canonical_signature": self.canonical_signature,
            "initial_state": self.initial_state.to_dict(),
            "goal": self.goal.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EpisodeSpec":
        return cls(
            episode_id=str(d["episode_id"]),
            split=str(d["split"]),
            holdout_bucket=str(d["holdout_bucket"]),
            seed=int(d["seed"]),
            task_family=str(d["task_family"]),
            instruction=str(d["instruction"]),
            optimal_steps=int(d["optimal_steps"]),
            is_multimodal_discrete=bool(d["is_multimodal_discrete"]),
            canonical_signature=str(d["canonical_signature"]),
            initial_state=UIState.from_dict(d["initial_state"]),
            goal=GoalSpec.from_dict(d["goal"]),
        )
