"""Adapters for 100% Apache-2.0/MIT HuggingFace GUI datasets -> unified 640x384 unjev/sm format."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import re
import zipfile
from pathlib import Path
from typing import Any, Callable

import pyarrow.parquet as pq
from PIL import Image

from unjev.sm_env.schema import (
    BBox,
    SM_HEIGHT,
    SM_KEY_TO_ID,
    SM_WIDTH,
    SmAction,
    SmValidAction,
    bbox_center,
    letterbox_image,
)

SpanComputer = Callable[[str, str], tuple[int, int]]

_BOX_RE = re.compile(r"<box>\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*</box>")
_POINT_RE = re.compile(r"<point>\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*</point>")
_OA_CLICK_RE = re.compile(r"pyautogui\.(?:click|doubleClick|doubleclick|leftClick)\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)")
_OA_WRITE_RE = re.compile(r"""pyautogui\.write\(\s*(['"])(.+?)\1""")
_OA_PRESS_RE = re.compile(r"""pyautogui\.press\(\s*(['"])([a-zA-Z0-9_]+)\1""")
_OA_SCROLL_RE = re.compile(r"pyautogui\.scroll\(\s*([-0-9.]+)")


def _is_mostly_ascii(text: str, min_ratio: float = 0.85) -> bool:
    s = text.strip()
    if not s:
        return False
    ascii_cnt = sum(1 for ch in s if ord(ch) < 128)
    return (ascii_cnt / float(len(s))) >= min_ratio


def _save_letterboxed_png(img: Image.Image, out_path: Path) -> tuple[str, Any]:
    """Letterbox image to 640x384, write PNG atomically if absent, return (raw_sha256, LetterboxTransform)."""
    lb_img, tf = letterbox_image(img, target_w=SM_WIDTH, target_h=SM_HEIGHT)
    raw_hash = hashlib.sha256(lb_img.tobytes()).hexdigest()[:24]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.is_file():
        lb_img.save(out_path, format="PNG", compress_level=3)
    return raw_hash, tf


def _parse_guiact_box(elem: dict[str, Any], orig_w: int, orig_h: int) -> tuple[float, float, float, float] | None:
    """Return normalized [x0, y0, x1, y1] in original image coordinates."""
    rel = str(elem.get("related") or "")
    m = _BOX_RE.search(rel)
    if m:
        vals = [float(m.group(i)) for i in range(1, 5)]
        x0, x1 = sorted((max(0.0, min(1.0, vals[0])), max(0.0, min(1.0, vals[2]))))
        y0, y1 = sorted((max(0.0, min(1.0, vals[1])), max(0.0, min(1.0, vals[3]))))
        if x1 > x0 + 1e-4 and y1 > y0 + 1e-4:
            return (x0, y0, x1, y1)
    ab = str(elem.get("absolute") or "")
    m = _BOX_RE.search(ab)
    if m and orig_w > 0 and orig_h > 0:
        vals = [float(m.group(i)) for i in range(1, 5)]
        x0, x1 = sorted((max(0.0, min(1.0, vals[0] / orig_w)), max(0.0, min(1.0, vals[2] / orig_w))))
        y0, y1 = sorted((max(0.0, min(1.0, vals[1] / orig_h)), max(0.0, min(1.0, vals[3] / orig_h))))
        if x1 > x0 + 1e-4 and y1 > y0 + 1e-4:
            return (x0, y0, x1, y1)
    return None


def _sample_click_from_bbox(rng: random.Random | None, bbox: BBox, inset: float = 0.12) -> tuple[float, float]:
    if rng is None:
        return bbox_center(bbox)
    x0, y0, x1, y1 = bbox
    ix = (x1 - x0) * inset
    iy = (y1 - y0) * inset
    return (rng.uniform(x0 + ix, x1 - ix), rng.uniform(y0 + iy, y1 - iy))


def _make_step_record(
    *,
    step_id: str,
    episode_id: str,
    step_idx: int,
    split: str,
    source: str,
    holdout_bucket: str,
    task_family: str,
    subtype: str,
    image_path: str,
    image_hash: str,
    instruction: str,
    action: SmAction,
    valid_actions: list[SmValidAction],
    is_alt_mode: bool = False,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "row_id": -1,
        "step_id": step_id,
        "episode_id": episode_id,
        "step_idx": step_idx,
        "split": split,
        "source": source,
        "holdout_bucket": holdout_bucket,
        "task_family": task_family,
        "subtype": subtype,
        "image_path": image_path,
        "image_hash": image_hash,
        "width": SM_WIDTH,
        "height": SM_HEIGHT,
        "instruction": instruction,
        "action": action.to_dict(),
        "valid_actions": [v.to_dict() for v in valid_actions],
        "is_multimodal_discrete": len(valid_actions) >= 2,
        "is_alt_mode": is_alt_mode,
        "meta": extra_meta or {},
    }


# ---------------------------------------------------------------------------
# 1. OS-Copilot/ScreenSpot-v2 (Apache-2.0 — External Zero-Shot Holdout ONLY)
# ---------------------------------------------------------------------------
def build_screenspot_v2(
    raw_dir: Path,
    out_root: Path,
    max_rows: int | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Parse OS-Copilot/ScreenSpot-v2 (bbox format [x, y, w, h] px) -> 640x384 holdout steps."""
    zip_path = raw_dir / "screenspotv2_image.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"Missing ScreenSpot-v2 zip at {zip_path}")

    files = [
        ("desktop", raw_dir / "screenspot_desktop_v2.json"),
        ("web", raw_dir / "screenspot_web_v2.json"),
        ("mobile", raw_dir / "screenspot_mobile_v2.json"),
    ]
    rows_out: list[dict[str, Any]] = []
    img_hashes: set[str] = set()
    img_cache: dict[str, tuple[str, str, Any]] = {}

    with zipfile.ZipFile(zip_path) as zf:
        znames = set(zf.namelist())
        idx = 0
        for platform, jpath in files:
            data = json.loads(jpath.read_text(encoding="utf-8"))
            for item in data:
                if max_rows is not None and len(rows_out) >= max_rows:
                    break
                fname = str(item["img_filename"])
                zkey = f"screenspotv2_image/{fname}"
                if zkey not in znames:
                    continue
                instr = str(item.get("instruction") or "").strip()
                bbox_xywh = item.get("bbox")
                if not instr or not bbox_xywh or len(bbox_xywh) != 4:
                    continue
                x, y, bw, bh = [float(v) for v in bbox_xywh]
                if bw <= 1.0 or bh <= 1.0:
                    continue

                if fname not in img_cache:
                    with Image.open(io.BytesIO(zf.read(zkey))) as im:
                        rel_path = f"images/screenspot_v2/{Path(fname).stem}.png"
                        h, tf = _save_letterboxed_png(im, out_root / rel_path)
                        img_cache[fname] = (rel_path, h, tf)
                rel_path, h, tf = img_cache[fname]
                img_hashes.add(h)

                lb_box = tf.map_bbox_px(x, y, x + bw, y + bh)
                cx, cy = bbox_center(lb_box)
                act = SmAction(type="click", x=cx, y=cy)
                valid = SmValidAction(type="click", mode_id="target_0", bbox=lb_box, point=(cx, cy))
                dtype = str(item.get("data_type") or "elem")
                rows_out.append(
                    _make_step_record(
                        step_id=f"ss2_{idx:05d}",
                        episode_id=f"ss2_{idx:05d}",
                        step_idx=0,
                        split="screenspot_v2",
                        source="screenspot_v2",
                        holdout_bucket="zero_shot_external",
                        task_family=f"screenspot_{platform}",
                        subtype=f"{platform}_{dtype}",
                        image_path=rel_path,
                        image_hash=h,
                        instruction=instr,
                        action=act,
                        valid_actions=[valid],
                        extra_meta={"data_source": item.get("data_source", ""), "letterbox": tf.to_dict()},
                    )
                )
                idx += 1

    return rows_out, img_hashes


# ---------------------------------------------------------------------------
# 2. ServiceNow/ui-vision (MIT — External Zero-Shot Desktop Holdout ONLY)
# ---------------------------------------------------------------------------
def build_ui_vision(
    raw_dir: Path,
    out_root: Path,
    max_rows: int | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Parse ServiceNow/ui-vision element_grounding_basic.json (bbox [x0,y0,x1,y1] px) -> 640x384 holdout."""
    jpath = raw_dir / "annotations" / "element_grounding" / "element_grounding_basic.json"
    img_dir = raw_dir / "images" / "element_grounding"
    if not jpath.is_file():
        raise FileNotFoundError(f"Missing UI-Vision json at {jpath}")

    data = json.loads(jpath.read_text(encoding="utf-8"))
    rows_out: list[dict[str, Any]] = []
    img_hashes: set[str] = set()
    img_cache: dict[str, tuple[str, str, Any]] = {}

    for idx, item in enumerate(data):
        if max_rows is not None and len(rows_out) >= max_rows:
            break
        base_name = Path(str(item["image_path"])).name
        src_img = img_dir / base_name
        if not src_img.is_file():
            continue
        instr = str(item.get("prompt_to_evaluate") or "").strip()
        bb = item.get("bbox")
        if not instr or not bb or len(bb) != 4:
            continue
        x0, y0, x1, y1 = [float(v) for v in bb]
        if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
            continue

        if base_name not in img_cache:
            with Image.open(src_img) as im:
                rel_path = f"images/ui_vision/{Path(base_name).stem}.png"
                h, tf = _save_letterboxed_png(im, out_root / rel_path)
                img_cache[base_name] = (rel_path, h, tf)
        rel_path, h, tf = img_cache[base_name]
        img_hashes.add(h)

        # Scale bbox relative to actual image size if annotation image_size differs slightly
        ann_sz = item.get("image_size")
        if ann_sz and len(ann_sz) == 2 and ann_sz[0] > 0 and ann_sz[1] > 0:
            sx = tf.orig_w / float(ann_sz[0])
            sy = tf.orig_h / float(ann_sz[1])
            x0, x1 = x0 * sx, x1 * sx
            y0, y1 = y0 * sy, y1 * sy

        lb_box = tf.map_bbox_px(x0, y0, x1, y1)
        cx, cy = bbox_center(lb_box)
        act = SmAction(type="click", x=cx, y=cy)
        valid = SmValidAction(type="click", mode_id="target_0", bbox=lb_box, point=(cx, cy))
        plat = str(item.get("platform") or "desktop")
        etype = str(item.get("element_type") or "elem")
        rows_out.append(
            _make_step_record(
                step_id=f"uiv_{idx:05d}",
                episode_id=f"uiv_{idx:05d}",
                step_idx=0,
                split="ui_vision",
                source="ui_vision",
                holdout_bucket="zero_shot_external",
                task_family="ui_vision_desktop",
                subtype=f"{plat}:{etype}",
                image_path=rel_path,
                image_hash=h,
                instruction=instr,
                action=act,
                valid_actions=[valid],
                extra_meta={"category": item.get("category", ""), "letterbox": tf.to_dict()},
            )
        )

    return rows_out, img_hashes


# ---------------------------------------------------------------------------
# 3. Writer/omniact (MIT — Train / Val / Official Test Split)
# ---------------------------------------------------------------------------
def _resolve_omniact_zip_path(raw_path: str, znames: set[str]) -> str | None:
    if raw_path in znames:
        return raw_path
    # Handle screen_1.png <-> screen1.png naming inconsistency in OmniAct data.zip
    alt = re.sub(r"screen_(\d+)\.png$", r"screen\1.png", raw_path)
    if alt in znames:
        return alt
    alt2 = re.sub(r"screen(\d+)\.png$", r"screen_\1.png", raw_path)
    if alt2 in znames:
        return alt2
    return None


def _find_omniact_box_for_point(
    zf: zipfile.ZipFile,
    znames: set[str],
    box_path: str,
    x_px: float,
    y_px: float,
    box_cache: dict[str, list[tuple[float, float, float, float]]],
) -> tuple[float, float, float, float] | None:
    if not box_path:
        return None
    resolved = box_path if box_path in znames else re.sub(r"screen_(\d+)\.json$", r"screen\1_boxes.json", box_path)
    if resolved not in znames:
        return None
    if resolved not in box_cache:
        boxes: list[tuple[float, float, float, float]] = []
        try:
            raw_b = json.loads(zf.read(resolved).decode("utf-8", errors="replace"))
            vals = raw_b.values() if isinstance(raw_b, dict) else (raw_b if isinstance(raw_b, list) else [])
            for item in vals:
                if isinstance(item, dict):
                    tl = item.get("top_left")
                    br = item.get("bottom_right")
                    if tl and br and len(tl) == 2 and len(br) == 2:
                        x0, y0 = float(tl[0]), float(tl[1])
                        x1, y1 = float(br[0]), float(br[1])
                        if x1 > x0 + 2 and y1 > y0 + 2:
                            boxes.append((x0, y0, x1, y1))
        except Exception:
            pass
        box_cache[resolved] = boxes

    # Pick tightest containing box (minimum area) around (x_px, y_px)
    best: tuple[float, float, float, float] | None = None
    best_area = float("inf")
    for b in box_cache[resolved]:
        if b[0] - 4 <= x_px <= b[2] + 4 and b[1] - 4 <= y_px <= b[3] + 4:
            area = (b[2] - b[0]) * (b[3] - b[1])
            if area < best_area:
                best_area = area
                best = b
    return best


def build_omniact_split(
    raw_dir: Path,
    out_root: Path,
    oa_split: str,  # "train" | "val" | "test"
    target_split: str,  # "train" | "val" | "omniact_test"
    span_computer: SpanComputer,
    forbidden_hashes: set[str] | None = None,
    max_rows: int | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Parse Writer/omniact split into clean single-step actions (click/type/scroll/key)."""
    jpath = raw_dir / f"{oa_split}.json"
    zip_path = raw_dir / "data.zip"
    if not jpath.is_file() or not zip_path.is_file():
        raise FileNotFoundError(f"Missing OmniAct files in {raw_dir}")

    oa_data = json.loads(jpath.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    entries = list(oa_data.items())
    if target_split == "train":
        rng.shuffle(entries)

    rows_out: list[dict[str, Any]] = []
    img_hashes: set[str] = set()
    img_cache: dict[str, tuple[str, str, Any]] = {}
    box_cache: dict[str, list[tuple[float, float, float, float]]] = {}
    seen_dedup: set[tuple[str, str]] = set()
    forbidden = forbidden_hashes or set()

    with zipfile.ZipFile(zip_path) as zf:
        znames = set(zf.namelist())
        for k, entry in entries:
            if max_rows is not None and len(rows_out) >= max_rows:
                break
            tfn = str(entry.get("task") or "")
            ifn = _resolve_omniact_zip_path(str(entry.get("image") or ""), znames)
            if not tfn or tfn not in znames or ifn is None:
                continue

            raw_txt = zf.read(tfn).decode("utf-8", errors="replace")
            if "Output Script:" not in raw_txt:
                continue
            task_part, script_part = raw_txt.split("Output Script:", 1)
            instr = task_part.replace("Task:", "").strip()
            if not instr or not _is_mostly_ascii(instr):
                continue
            lines = [l.strip() for l in script_part.strip().splitlines() if l.strip() and not l.strip().startswith("#")]
            if not lines:
                continue

            dedup_key = (ifn, instr.lower())
            if dedup_key in seen_dedup:
                continue

            # Decode & letterbox image (cached per unique zip entry)
            if ifn not in img_cache:
                with Image.open(io.BytesIO(zf.read(ifn))) as im:
                    slug = hashlib.md5(ifn.encode("utf-8")).hexdigest()[:12]
                    rel_path = f"images/{target_split}/oa_{slug}.png"
                    h, tf = _save_letterboxed_png(im, out_root / rel_path)
                    img_cache[ifn] = (rel_path, h, tf)
            rel_path, h, tf = img_cache[ifn]
            if h in forbidden:
                continue

            cmd = lines[0]
            act: SmAction | None = None
            valid: SmValidAction | None = None
            subtype = "desktop" if "/desktop/" in ifn else "web"

            mc = _OA_CLICK_RE.search(cmd)
            mw = _OA_WRITE_RE.search(cmd)
            mp = _OA_PRESS_RE.search(cmd)
            ms = _OA_SCROLL_RE.search(cmd)

            if mc:
                x_px, y_px = float(mc.group(1)), float(mc.group(2))
                if not (0 <= x_px <= tf.orig_w and 0 <= y_px <= tf.orig_h):
                    continue
                nx, ny = tf.map_point_px(x_px, y_px)
                box_px = _find_omniact_box_for_point(zf, znames, str(entry.get("box") or ""), x_px, y_px, box_cache)
                if box_px is not None:
                    # Ensure bbox strictly encloses the clicked point even when matched via +-4px tolerance
                    lb_box = tf.map_bbox_px(
                        min(box_px[0], x_px),
                        min(box_px[1], y_px),
                        max(box_px[2], x_px),
                        max(box_px[3], y_px),
                    )
                else:
                    # Fallback crisp +-20px box around exact click point
                    r_px = max(16.0, min(tf.orig_w, tf.orig_h) * 0.022)
                    lb_box = tf.map_bbox_px(max(0.0, x_px - r_px), max(0.0, y_px - r_px), min(float(tf.orig_w), x_px + r_px), min(float(tf.orig_h), y_px + r_px))
                act = SmAction(type="click", x=nx, y=ny)
                valid = SmValidAction(type="click", mode_id="oa_click", bbox=lb_box, point=(nx, ny))
            elif mw:
                text_val = mw.group(2).strip()
                s0, s1 = span_computer(instr, text_val)
                if s0 <= 0 or s1 < s0:
                    continue
                act = SmAction(type="type", text=text_val, span_start=s0, span_end=s1)
                valid = SmValidAction(type="type", mode_id="oa_type", text=text_val, span_start=s0, span_end=s1)
            elif mp:
                key_raw = mp.group(2).lower()
                if key_raw == "return":
                    key_raw = "enter"
                elif key_raw == "esc":
                    key_raw = "escape"
                if key_raw not in SM_KEY_TO_ID or key_raw == "<NONE>":
                    continue
                act = SmAction(type="key", key=key_raw)
                valid = SmValidAction(type="key", mode_id=f"oa_key_{key_raw}", key=key_raw)
            elif ms:
                # PyAutoGUI scroll: positive=up, negative=down -> invert to match scroll_dy > 0 = down
                raw_sc = float(ms.group(1))
                if abs(raw_sc) < 1e-6:
                    continue
                dy = max(-1.0, min(1.0, -raw_sc / 500.0))
                if abs(dy) < 0.2:
                    dy = 0.5 if raw_sc < 0 else -0.5
                act = SmAction(type="scroll", scroll_dy=dy)
                valid = SmValidAction(type="scroll", mode_id="oa_scroll", scroll_dir=1 if dy > 0 else -1)

            if act is None or valid is None:
                continue

            seen_dedup.add(dedup_key)
            img_hashes.add(h)
            rows_out.append(
                _make_step_record(
                    step_id=f"oa_{target_split}_{len(rows_out):05d}",
                    episode_id=f"oa_{target_split}_{k}",
                    step_idx=0,
                    split=target_split,
                    source="omniact",
                    holdout_bucket="official_test" if target_split == "omniact_test" else "in_dist",
                    task_family=f"omniact_{subtype}",
                    subtype=subtype,
                    image_path=rel_path,
                    image_hash=h,
                    instruction=instr,
                    action=act,
                    valid_actions=[valid],
                    extra_meta={"omniact_key": str(k), "letterbox": tf.to_dict()},
                )
            )

    return rows_out, img_hashes


# ---------------------------------------------------------------------------
# 4. yiye2023/GUIAct (Apache-2.0 — Balanced Web-Single + Web-Multi)
# ---------------------------------------------------------------------------
def _parse_guiact_row_action(
    row: dict[str, Any],
    span_computer: SpanComputer,
    orig_w: int,
    orig_h: int,
) -> tuple[str, dict[str, Any]] | None:
    """Inspect a GUIAct annotation row and classify into unified action spec before image decoding."""
    instr = str(row.get("question") or "").strip()
    if not instr or len(instr) < 4 or not _is_mostly_ascii(instr):
        return None
    acts = row.get("actions_label") or []
    if not acts:
        return None
    names = [str(a.get("name") or "").lower() for a in acts]

    # Case 1: Scroll
    if names[0] == "scroll":
        sc = acts[0].get("scroll") or {}
        rel = sc.get("related") or {}
        ab = sc.get("absolute") or {}
        down_v = float(rel.get("down", 0.0) or 0.0)
        up_v = float(rel.get("up", 0.0) or 0.0)
        if down_v == 0.0 and up_v == 0.0:
            down_px = float(ab.get("down", 0.0) or 0.0)
            up_px = float(ab.get("up", 0.0) or 0.0)
            dy = (down_px - up_px) / max(1.0, float(orig_h or 768))
        else:
            dy = down_v - up_v
        if abs(dy) < 0.05:
            dy = 0.65  # default scroll down when GUIAct gives scroll without magnitude
        dy = max(-1.0, min(1.0, dy))
        return ("scroll", {"scroll_dy": dy, "instruction": instr})

    # Case 2: Answer -> DONE()
    if names == ["answer"]:
        return ("done", {"instruction": instr})

    # Case 3: Input / Type (compound click+input+enter or input):
    # If input text appears verbatim in instruction -> TYPE(span); else fall back to CLICK(input_box)!
    for a in acts:
        if str(a.get("name") or "").lower() == "input":
            text_val = str(a.get("text") or "").strip()
            if text_val:
                s0, s1 = span_computer(instr, text_val)
                if s0 > 0 and s1 >= s0:
                    return ("type", {"text": text_val, "span_start": s0, "span_end": s1, "instruction": instr})
            # Fallback: click the input element's bbox if present
            elem = a.get("element") or (acts[0].get("element") if acts else None) or {}
            box = _parse_guiact_box(elem, orig_w, orig_h)
            if box is not None:
                return ("click", {"box_norm": box, "instruction": instr, "subtype": "input_focus"})
            return None

    # Case 4: Click
    if names[0] == "click":
        elem = acts[0].get("element") or {}
        box = _parse_guiact_box(elem, orig_w, orig_h)
        if box is not None:
            return ("click", {"box_norm": box, "instruction": instr, "subtype": "click"})
        # Point fallback
        pt = acts[0].get("point") or {}
        m = _POINT_RE.search(str(pt.get("related") or ""))
        if m:
            px, py = float(m.group(1)), float(m.group(2))
            if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0:
                box = (max(0.0, px - 0.025), max(0.0, py - 0.025), min(1.0, px + 0.025), min(1.0, py + 0.025))
                return ("click", {"box_norm": box, "instruction": instr, "subtype": "click_pt"})

    return None


def build_guiact_from_json_and_parquet(
    *,
    json_path: Path,
    parquet_path: Path,
    out_root: Path,
    target_split: str,  # "train" | "val" | "guiact_test"
    source_tag: str,  # "guiact_web_single" | "guiact_web_multi"
    span_computer: SpanComputer,
    quotas: dict[str, int] | None = None,
    allowed_image_ids: set[str] | None = None,
    forbidden_image_ids: set[str] | None = None,
    forbidden_hashes: set[str] | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    """Stream GUIAct parquet images ONLY for selected rows (low RAM!) and emit 640x384 step records."""
    if not json_path.is_file() or not parquet_path.is_file():
        raise FileNotFoundError(f"Missing GUIAct files: {json_path} / {parquet_path}")

    raw_rows = json.loads(json_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    forb_ids = forbidden_image_ids or set()
    forb_hashes = forbidden_hashes or set()

    # Step 1: Pre-filter and select rows by action quota BEFORE touching the 5.3 GB parquet!
    by_type: dict[str, list[tuple[dict[str, Any], str, dict[str, Any]]]] = {
        "click": [],
        "type": [],
        "scroll": [],
        "done": [],
    }
    for r in raw_rows:
        img_id = str(r.get("image_id") or "")
        if not img_id or img_id in forb_ids:
            continue
        if allowed_image_ids is not None and img_id not in allowed_image_ids:
            continue
        sz = r.get("image_size") or {}
        ow = int(sz.get("width", 1366) or 1366)
        oh = int(sz.get("height", 768) or 768)
        parsed = _parse_guiact_row_action(r, span_computer, ow, oh)
        if parsed is None:
            continue
        atype, spec = parsed
        by_type[atype].append((r, atype, spec))

    selected: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
    for atype, items in by_type.items():
        if target_split == "train":
            rng.shuffle(items)
        cap = quotas.get(atype) if quotas is not None else None
        if cap is not None:
            selected.extend(items[:cap])
        else:
            selected.extend(items)

    # Group selected rows by image_id so we stream the parquet ONCE!
    rows_by_img: dict[str, list[tuple[dict[str, Any], str, dict[str, Any]]]] = {}
    for tup in selected:
        iid = str(tup[0]["image_id"])
        rows_by_img.setdefault(iid, []).append(tup)
    needed_ids = set(rows_by_img.keys())

    rows_out: list[dict[str, Any]] = []
    used_hashes: set[str] = set()
    used_img_ids: set[str] = set()
    sample_rng = random.Random(seed + 1337) if target_split == "train" else None

    pf = pq.ParquetFile(parquet_path)
    seen_ids_in_pq: set[str] = set()
    for batch in pf.iter_batches(columns=["__index_level_0__", "base64"], batch_size=64):
        d = batch.to_pydict()
        ids_col = d["__index_level_0__"]
        b64_col = d["base64"]
        for img_id, b64_str in zip(ids_col, b64_col):
            img_id_s = str(img_id)
            if img_id_s not in needed_ids or img_id_s in seen_ids_in_pq:
                continue
            seen_ids_in_pq.add(img_id_s)
            try:
                raw_bytes = base64.b64decode(b64_str)
                slug = hashlib.sha1(img_id_s.encode("utf-8")).hexdigest()[:16]
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    rel_path = f"images/{target_split}/ga_{slug}.png"
                    h, tf = _save_letterboxed_png(im, out_root / rel_path)
            except Exception:
                continue
            if h in forb_hashes:
                # Delete written image if it collided with a holdout split
                p_del = out_root / rel_path
                if p_del.is_file():
                    p_del.unlink()
                continue

            used_hashes.add(h)
            used_img_ids.add(img_id_s)

            for r, atype, spec in rows_by_img[img_id_s]:
                instr = spec["instruction"]
                uid = str(r.get("uid") or f"{img_id_s}_{len(rows_out)}")
                if atype == "click":
                    lb_box = tf.map_bbox_norm(*spec["box_norm"])
                    cx, cy = _sample_click_from_bbox(sample_rng, lb_box)
                    act = SmAction(type="click", x=cx, y=cy)
                    valid = SmValidAction(type="click", mode_id="ga_click", bbox=lb_box, point=bbox_center(lb_box))
                    sub = spec.get("subtype", "click")
                elif atype == "type":
                    act = SmAction(type="type", text=spec["text"], span_start=spec["span_start"], span_end=spec["span_end"])
                    valid = SmValidAction(type="type", mode_id="ga_type", text=spec["text"], span_start=spec["span_start"], span_end=spec["span_end"])
                    sub = "span_type"
                elif atype == "scroll":
                    dy = float(spec["scroll_dy"])
                    act = SmAction(type="scroll", scroll_dy=dy)
                    valid = SmValidAction(type="scroll", mode_id="ga_scroll", scroll_dir=1 if dy >= 0 else -1)
                    sub = "scroll_down" if dy >= 0 else "scroll_up"
                else:
                    act = SmAction(type="done")
                    valid = SmValidAction(type="done", mode_id="ga_done")
                    sub = "answer_done"

                rows_out.append(
                    _make_step_record(
                        step_id=f"ga_{target_split}_{len(rows_out):05d}",
                        episode_id=uid,
                        step_idx=0,
                        split=target_split,
                        source=source_tag,
                        holdout_bucket="official_test" if target_split == "guiact_test" else "in_dist",
                        task_family=source_tag,
                        subtype=sub,
                        image_path=rel_path,
                        image_hash=h,
                        instruction=instr,
                        action=act,
                        valid_actions=[valid],
                        extra_meta={"image_id": img_id_s, "letterbox": tf.to_dict()},
                    )
                )
        if len(seen_ids_in_pq) >= len(needed_ids):
            break

    return rows_out, used_hashes, used_img_ids
