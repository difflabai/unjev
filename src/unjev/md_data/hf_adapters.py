"""Permissive (Apache-2.0/MIT) 960x576 HF adapters + SM holdout mirror for data/unjev/md.

Strict invariants enforced:
- Native 960x576 aspect-preserving letterboxing (matching QKV encoder & Arena resolution).
- Every candidate train/val image checked against HoldoutImageBlocklist (SHA-256 + dHash + 16x16 MAD < 3.0).
- Episode-level train/val splitting (zero episode or image overlap across train/val/holdouts).
- Zero Arena leakage (MiniWoB/all adapters filter out minesweeper/solitaire/chess/dino tasks).
- Unfocused inputs in GUIAct & Mind2Web emit CLICK(bbox) (`requires_focus_click=True`), NEVER unfocused TYPE.
- Every TYPE step in guide/miniwob strictly gated on BOTH prior-click focus AND valid instruction token span.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import re
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import pyarrow.parquet as pq
from PIL import Image

from unjev.md_data.dedup import HoldoutImageBlocklist
from unjev.md_env.schema import (
    MD_HEIGHT,
    MD_WIDTH,
    build_prev_actions_list,
    horizon_bucket,
)
from unjev.sm_env.schema import (
    BBox,
    SM_KEY_TO_ID,
    SmAction,
    SmValidAction,
    bbox_center,
    letterbox_image,
)

SpanComputer = Callable[[str, str], tuple[int, int]]

_BOX_RE = re.compile(r"<box>\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*</box>")
_POINT_RE = re.compile(r"<point>\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*</point>")
_PY_CLICK_RE = re.compile(
    r"pyautogui\.(?:click|doubleClick|doubleclick|leftClick)\(\s*(?:x\s*=\s*)?([-0-9.]+)\s*,\s*(?:y\s*=\s*)?([-0-9.]+)"
)
_PY_WRITE_RE = re.compile(r"""pyautogui\.write\(\s*(?:message\s*=\s*)?(['"])(.+?)\1""")
_PY_PRESS_RE = re.compile(r"""pyautogui\.press\(\s*(?:keys\s*=\s*)?(['"])([a-zA-Z0-9_]+)\1""")
_PY_SCROLL_RE = re.compile(r"pyautogui\.scroll\(\s*(?:clicks\s*=\s*)?([-0-9.]+)")
_ARENA_FORBIDDEN_RE = re.compile(
    r"(?<![a-z])(minesweeper|solitaire|klondike|freecell|spider[\s_-]*solitaire|chess|dino[\s_-]*runner|northstar[\s_-]*home)(?![a-z])",
    re.IGNORECASE,
)


def _is_mostly_ascii(text: str, min_ratio: float = 0.85) -> bool:
    s = text.strip()
    if not s:
        return False
    asc = sum(1 for ch in s if ord(ch) < 128)
    return (asc / float(len(s))) >= min_ratio


def _is_arena_forbidden(text: str) -> bool:
    return bool(_ARENA_FORBIDDEN_RE.search(text or ""))


def _episode_split_by_hash(key: str, val_frac: float = 0.05) -> str:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 1000) < int(round(val_frac * 1000)) else "train"


def _save_960_checked(
    img: Image.Image,
    out_path: Path,
    blocklist: HoldoutImageBlocklist,
) -> tuple[str, Any] | None:
    """Letterbox to 960x576, verify against SHA-256 + dHash + MAD < 3.0 blocklist, save PNG."""
    lb_img, tf = letterbox_image(img, target_w=MD_WIDTH, target_h=MD_HEIGHT)
    blocked, _, sha, _ = blocklist.check_image(lb_img)
    if blocked:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.is_file():
        lb_img.save(out_path, format="PNG", compress_level=1)
    return sha, tf


def _decode_and_save_one(
    raw_b: bytes,
    out_path: Path,
    blocklist: HoldoutImageBlocklist,
) -> tuple[str, Any, int, int] | None:
    try:
        with Image.open(io.BytesIO(raw_b)) as im:
            ow, oh = im.size
            chk = _save_960_checked(im, out_path, blocklist)
        if chk is None:
            return None
        return (chk[0], chk[1], ow, oh)
    except Exception:
        return None


def _batch_save_from_zip(
    zf: zipfile.ZipFile,
    items: list[tuple[str, str, str]],  # (key, zkey, rel_path)
    md_root: Path,
    blocklist: HoldoutImageBlocklist,
    max_workers: int = 12,
    chunk_size: int = 256,
) -> dict[str, tuple[str, str, Any, int, int]]:
    """Read zip entries sequentially in bounded chunks and decode/letterbox/dedup/save in parallel threads."""
    out: dict[str, tuple[str, str, Any, int, int]] = {}
    if not items:
        return out
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i in range(0, len(items), chunk_size):
            chunk = items[i : i + chunk_size]
            loaded: list[tuple[str, str, bytes]] = []
            for key, zkey, rel_path in chunk:
                try:
                    loaded.append((key, rel_path, zf.read(zkey)))
                except Exception:
                    continue
            futs = [
                (key, rel_path, ex.submit(_decode_and_save_one, raw_b, md_root / rel_path, blocklist))
                for key, rel_path, raw_b in loaded
            ]
            for key, rel_path, fut in futs:
                res = fut.result()
                if res is not None:
                    out[key] = (rel_path, res[0], res[1], res[2], res[3])
    return out


def _make_md_step(
    *,
    step_id: str,
    episode_id: str,
    step_idx: int,
    horizon_len: int,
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
    requires_focus_click: bool = False,
    prev_actions: list[dict[str, Any]] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "row_id": -1,
        "step_id": step_id,
        "episode_id": episode_id,
        "step_idx": int(step_idx),
        "split": split,
        "source": source,
        "holdout_bucket": holdout_bucket,
        "task_family": task_family,
        "subtype": subtype,
        "image_path": image_path,
        "image_hash": image_hash,
        "width": MD_WIDTH,
        "height": MD_HEIGHT,
        "instruction": instruction,
        "action": action.to_dict(),
        "valid_actions": [v.to_dict() for v in valid_actions],
        "is_multimodal_discrete": len(valid_actions) >= 2,
        "is_alt_mode": False,
        "horizon_len": int(horizon_len),
        "horizon_bucket": horizon_bucket(horizon_len),
        "requires_focus_click": bool(requires_focus_click),
        "prev_actions": list(prev_actions or []),
        "meta": extra_meta or {},
    }


def _sample_point_in_box(rng: random.Random, bbox: BBox, inset: float = 0.12) -> tuple[float, float]:
    x0, y0, x1, y1 = bbox
    ix = (x1 - x0) * inset
    iy = (y1 - y0) * inset
    return (rng.uniform(x0 + ix, x1 - ix), rng.uniform(y0 + iy, y1 - iy))


# ---------------------------------------------------------------------------
# 0. Mirror ALL 5 Untouched SM Holdouts at Crisp 960x576 & Populate Blocklist
# ---------------------------------------------------------------------------
SM_HOLDOUT_SPLITS: tuple[str, ...] = (
    "guiact_test",
    "omniact_test",
    "screenspot_v2",
    "ui_vision",
    "browser_holdout",
)


def mirror_sm_holdouts_960(
    sm_root: Path,
    md_root: Path,
    blocklist: HoldoutImageBlocklist,
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    """Mirror all 5 untouched sm holdouts at 960x576 and register EVERY image in `blocklist`."""
    holdout_rows: dict[str, list[dict[str, Any]]] = {}
    forbidden_guiact_img_ids: set[str] = set()
    sm_img960 = sm_root / "images_960x576"
    if not sm_img960.is_dir():
        raise FileNotFoundError(f"Missing crisp 960x576 sm images dir: {sm_img960}")

    for split in SM_HOLDOUT_SPLITS:
        src_jsonl = sm_root / "steps" / f"{split}.jsonl"
        if not src_jsonl.is_file():
            raise FileNotFoundError(f"Missing sm holdout jsonl: {src_jsonl}")
        raw_rows = [json.loads(line) for line in src_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]

        # Group by episode to compute true horizon_len & prev_actions (for multi-step browser_holdout!)
        ep_len: dict[str, int] = {}
        for r in raw_rows:
            ep = str(r["episode_id"])
            ep_len[ep] = ep_len.get(ep, 0) + 1

        ep_hist: dict[str, list[SmAction]] = {}
        seen_copied: dict[str, str] = {}
        out_rows: list[dict[str, Any]] = []

        for r in raw_rows:
            old_rel = str(r["image_path"])  # images/{split}/{file}.png
            sub_rel = old_rel[len("images/") :] if old_rel.startswith("images/") else old_rel
            src_img = sm_img960 / sub_rel
            if not src_img.is_file():
                raise FileNotFoundError(f"Missing 960x576 holdout image: {src_img}")
            dst_rel = f"images/{sub_rel}"
            dst_img = md_root / dst_rel
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            if dst_rel not in seen_copied:
                if not dst_img.is_file():
                    try:
                        os.link(src_img, dst_img)
                    except OSError:
                        shutil.copy2(src_img, dst_img)
                with Image.open(dst_img) as im:
                    sha = blocklist.add_image(im)
                seen_copied[dst_rel] = sha

            if split == "guiact_test":
                gid = str((r.get("meta") or {}).get("image_id") or "")
                if gid:
                    forbidden_guiact_img_ids.add(gid)

            ep = str(r["episode_id"])
            s_idx = int(r["step_idx"])
            h_len = ep_len[ep]
            hist = ep_hist.setdefault(ep, [])
            prev_acts = build_prev_actions_list(hist) if s_idx > 0 else []
            act_obj = SmAction.from_dict(r["action"])

            nr = dict(r)
            nr["width"] = MD_WIDTH
            nr["height"] = MD_HEIGHT
            nr["image_path"] = dst_rel
            nr["image_hash"] = seen_copied[dst_rel]
            nr["horizon_len"] = h_len
            nr["horizon_bucket"] = horizon_bucket(h_len)
            nr["requires_focus_click"] = False
            nr["prev_actions"] = prev_acts
            out_rows.append(nr)
            hist.append(act_obj)

        holdout_rows[split] = out_rows

    # Also mirror episodes/browser_holdout.jsonl so closed-loop live eval runs directly on md_root
    src_ep = sm_root / "episodes" / "browser_holdout.jsonl"
    if src_ep.is_file():
        dst_ep = md_root / "episodes" / "browser_holdout.jsonl"
        dst_ep.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_ep, dst_ep)

    blocklist.finalize()
    return holdout_rows, forbidden_guiact_img_ids


# ---------------------------------------------------------------------------
# 1. GUIAct Adapter (Apache-2.0 — ALREADY ON DISK at data/unjev/sm/_raw/guiact)
#    Strictly train files ONLY; unfocused `input` -> CLICK(bbox) (`requires_focus_click=True`)!
# ---------------------------------------------------------------------------
def _parse_guiact_box(elem: dict[str, Any], orig_w: int, orig_h: int) -> BBox | None:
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


def _parse_guiact_md_action(row: dict[str, Any], orig_w: int, orig_h: int) -> tuple[str, dict[str, Any]] | None:
    """Parse a GUIAct train row WITHOUT ever emitting unfocused TYPE."""
    instr = str(row.get("question") or "").strip()
    if not instr or len(instr) < 4 or not _is_mostly_ascii(instr) or _is_arena_forbidden(instr):
        return None
    acts = row.get("actions_label") or []
    if isinstance(acts, dict):
        acts = [acts]
    if not acts:
        return None
    names = [str(a.get("name") or "").lower() for a in acts]

    if names[0] == "scroll":
        sc = acts[0].get("scroll") or {}
        rel = sc.get("related") or {}
        ab = sc.get("absolute") or {}
        down_v = float(rel.get("down", 0.0) or 0.0)
        up_v = float(rel.get("up", 0.0) or 0.0)
        if down_v == 0.0 and up_v == 0.0:
            dy = (float(ab.get("down", 0.0) or 0.0) - float(ab.get("up", 0.0) or 0.0)) / max(1.0, float(orig_h or 768))
        else:
            dy = down_v - up_v
        if abs(dy) < 0.05:
            dy = 0.55
        dy = max(-0.80, min(0.80, dy))
        return ("scroll", {"scroll_dy": dy, "instruction": instr, "subtype": "scroll"})

    if names == ["answer"]:
        return ("done", {"instruction": instr, "subtype": "answer_done"})

    if names[0] == "enter":
        return ("key", {"key": "enter", "instruction": instr, "subtype": "key_enter"})

    # STRICT FOCUS FIX (#242): Unfocused GUIAct `input` ALWAYS emits CLICK(input_bbox)!
    for a in acts:
        if str(a.get("name") or "").lower() == "input":
            elem = a.get("element") or (acts[0].get("element") if acts else None) or {}
            box = _parse_guiact_box(elem, orig_w, orig_h)
            if box is not None:
                return ("click", {"box_norm": box, "instruction": instr, "subtype": "input_focus", "req_focus": True})
            return None

    if names[0] == "click":
        elem = acts[0].get("element") or {}
        box = _parse_guiact_box(elem, orig_w, orig_h)
        if box is not None:
            return ("click", {"box_norm": box, "instruction": instr, "subtype": "click", "req_focus": False})
        pt = acts[0].get("point") or {}
        m = _POINT_RE.search(str(pt.get("related") or ""))
        if m:
            px, py = float(m.group(1)), float(m.group(2))
            if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0:
                box = (max(0.0, px - 0.025), max(0.0, py - 0.025), min(1.0, px + 0.025), min(1.0, py + 0.025))
                return ("click", {"box_norm": box, "instruction": instr, "subtype": "click_pt", "req_focus": False})
    return None


def _stream_guiact_parquet_images(
    parquet_path: Path,
    wanted_id_to_rel: dict[str, str],
    md_root: Path,
    blocklist: HoldoutImageBlocklist,
    max_workers: int = 12,
) -> dict[str, tuple[str, str, Any]]:
    """Stream GUIAct parquet (`__index_level_0__`, `base64`), check blocklist & save 960x576 PNGs across threads."""
    pf = pq.ParquetFile(parquet_path)
    names = set(pf.schema.names)
    id_col = "__index_level_0__" if "__index_level_0__" in names else ("image_id" if "image_id" in names else pf.schema.names[0])
    val_col = "base64" if "base64" in names else ("image" if "image" in names else pf.schema.names[1])
    out: dict[str, tuple[str, str, Any]] = {}
    seen: set[str] = set()

    def _job(s_id: str, val: Any, rel_path: str) -> tuple[str, str, str, Any] | None:
        try:
            if isinstance(val, dict) and "bytes" in val:
                raw_b = bytes(val["bytes"])
            elif isinstance(val, (bytes, bytearray)):
                raw_b = bytes(val)
            else:
                raw_b = base64.b64decode(str(val))
            res = _decode_and_save_one(raw_b, md_root / rel_path, blocklist)
            if res is None:
                return None
            return (s_id, rel_path, res[0], res[1])
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for batch in pf.iter_batches(columns=[id_col, val_col], batch_size=192):
            if len(seen) >= len(wanted_id_to_rel):
                break
            d = batch.to_pydict()
            futs = []
            for iid, val in zip(d[id_col], d[val_col]):
                s_id = str(iid)
                if s_id not in wanted_id_to_rel or s_id in seen or val is None:
                    continue
                seen.add(s_id)
                futs.append(ex.submit(_job, s_id, val, wanted_id_to_rel[s_id]))
            for fut in futs:
                res = fut.result()
                if res is not None:
                    out[res[0]] = (res[1], res[2], res[3])
    return out


def build_md_guiact_multi(
    *,
    guiact_raw_dir: Path,
    md_root: Path,
    blocklist: HoldoutImageBlocklist,
    forbidden_image_ids: set[str],
    train_target: int = 12000,
    val_target: int = 500,
    seed: int = 101,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build multi-step GUIAct web-multi episodes (split strictly by uid_record episode ID!)."""
    jpath = guiact_raw_dir / "web-multi_train_data.json"
    ppath = guiact_raw_dir / "web-multi_train_images.parquet"
    raw = json.loads(jpath.read_text(encoding="utf-8"))
    items = list(raw.values()) if isinstance(raw, dict) else raw

    # Group strictly by uid_record episode prefix
    eps: dict[str, list[tuple[int, dict[str, Any], str, dict[str, Any]]]] = {}
    for r in items:
        img_id = str(r.get("image_id") or "")
        if not img_id or img_id in forbidden_image_ids:
            continue
        sz = r.get("image_size") or {}
        ow, oh = int(sz.get("width", 1280) or 1280), int(sz.get("height", 720) or 720)
        parsed = _parse_guiact_md_action(r, ow, oh)
        if parsed is None:
            continue
        uid = str(r.get("uid") or img_id)
        m_st = re.search(r"_step_(\d+)$", uid)
        st_num = int(m_st.group(1)) if m_st else 0
        ep_key = re.sub(r"_step_\d+$", "", uid)
        eps.setdefault(ep_key, []).append((st_num, r, parsed[0], parsed[1]))

    rng = random.Random(seed)
    tr_eps: list[str] = []
    va_eps: list[str] = []
    for ek in sorted(eps.keys()):
        if _episode_split_by_hash(f"guiact_m:{ek}", val_frac=0.05) == "val":
            va_eps.append(ek)
        else:
            tr_eps.append(ek)
    rng.shuffle(tr_eps)
    rng.shuffle(va_eps)

    # Select episode subsets meeting quotas BEFORE touching 5.5 GB parquet
    def _pick_eps(ep_keys: list[str], quota: int) -> list[tuple[str, list[tuple[int, dict[str, Any], str, dict[str, Any]]]]]:
        picked = []
        tot = 0
        for ek in ep_keys:
            if tot >= quota:
                break
            seq = sorted(eps[ek], key=lambda x: x[0])
            picked.append((ek, seq))
            tot += len(seq)
        return picked

    sel_tr = _pick_eps(tr_eps, int(train_target * 1.05))
    sel_va = _pick_eps(va_eps, int(val_target * 1.15))

    wanted_rel: dict[str, str] = {}
    for split_tag, picked in (("train", sel_tr), ("val", sel_va)):
        for _, seq in picked:
            for _, r, _, _ in seq:
                iid = str(r["image_id"])
                slug = hashlib.md5(iid.encode("utf-8")).hexdigest()[:14]
                wanted_rel[iid] = f"images/{split_tag}/gm_{slug}.png"
    img_meta_map = _stream_guiact_parquet_images(ppath, wanted_rel, md_root, blocklist)

    def _materialize(picked, split: str, cap: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ek, seq in picked:
            if len(out) >= cap:
                break
            ep_rows: list[dict[str, Any]] = []
            hist: list[SmAction] = []
            for local_idx, (_, r, atype, spec) in enumerate(seq):
                img_id = str(r["image_id"])
                meta = img_meta_map.get(img_id)
                if meta is None:
                    continue
                rel_path, sha, tf = meta

                if atype == "click":
                    lb_box = tf.map_bbox_norm(*spec["box_norm"])
                    px, py = _sample_point_in_box(rng, lb_box) if split == "train" else bbox_center(lb_box)
                    act = SmAction(type="click", x=px, y=py)
                    valid = SmValidAction(type="click", mode_id="gm_click", bbox=lb_box, point=bbox_center(lb_box))
                elif atype == "scroll":
                    dy = float(spec["scroll_dy"])
                    act = SmAction(type="scroll", scroll_dy=dy)
                    valid = SmValidAction(type="scroll", mode_id="gm_scroll", scroll_dir=1 if dy > 0 else -1)
                elif atype == "key":
                    act = SmAction(type="key", key=spec["key"])
                    valid = SmValidAction(type="key", mode_id=f"gm_key_{spec['key']}", key=spec["key"])
                else:
                    act = SmAction(type="done")
                    valid = SmValidAction(type="done", mode_id="gm_done")

                ep_rows.append(
                    _make_md_step(
                        step_id=f"gm_{split}_{len(out) + len(ep_rows):06d}",
                        episode_id=f"gm_{ek}",
                        step_idx=len(ep_rows),
                        horizon_len=0,
                        split=split,
                        source="guiact_web_multi",
                        holdout_bucket="in_dist",
                        task_family="guiact_web_multi",
                        subtype=spec["subtype"],
                        image_path=rel_path,
                        image_hash=sha,
                        instruction=spec["instruction"],
                        action=act,
                        valid_actions=[valid],
                        requires_focus_click=bool(spec.get("req_focus", False)),
                        prev_actions=build_prev_actions_list(hist) if len(ep_rows) > 0 else [],
                        extra_meta={"image_id": img_id, "letterbox": tf.to_dict()},
                    )
                )
                hist.append(act)

            h_len = len(ep_rows)
            if h_len == 0:
                continue
            hb = horizon_bucket(h_len)
            for er in ep_rows:
                er["horizon_len"] = h_len
                er["horizon_bucket"] = hb
            out.extend(ep_rows)
        return out[:cap]

    return _materialize(sel_tr, "train", train_target), _materialize(sel_va, "val", val_target)


def build_md_guiact_single(
    *,
    guiact_raw_dir: Path,
    md_root: Path,
    blocklist: HoldoutImageBlocklist,
    forbidden_image_ids: set[str],
    train_target: int = 14000,
    val_target: int = 500,
    seed: int = 102,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build single-step GUIAct web-single grounding (split strictly by image_id!)."""
    jpath = guiact_raw_dir / "web-single_train_data.json"
    ppath = guiact_raw_dir / "web-single_train_images.parquet"
    raw = json.loads(jpath.read_text(encoding="utf-8"))
    items = list(raw.values()) if isinstance(raw, dict) else raw

    rng = random.Random(seed)
    tr_by_type: dict[str, list[tuple[dict[str, Any], str, dict[str, Any]]]] = {"click": [], "scroll": [], "done": [], "key": []}
    va_by_type: dict[str, list[tuple[dict[str, Any], str, dict[str, Any]]]] = {"click": [], "scroll": [], "done": [], "key": []}

    for r in items:
        img_id = str(r.get("image_id") or "")
        if not img_id or img_id in forbidden_image_ids:
            continue
        sz = r.get("image_size") or {}
        ow, oh = int(sz.get("width", 1920) or 1920), int(sz.get("height", 1080) or 1080)
        parsed = _parse_guiact_md_action(r, ow, oh)
        if parsed is None:
            continue
        atype, spec = parsed
        if atype not in tr_by_type:
            continue
        sp = _episode_split_by_hash(f"guiact_s:{img_id}", val_frac=0.05)
        (va_by_type if sp == "val" else tr_by_type)[atype].append((r, atype, spec))

    def _quota_pick(by_t: dict[str, list], total: int) -> list[tuple[dict[str, Any], str, dict[str, Any]]]:
        q = {"click": int(total * 0.78), "scroll": int(total * 0.14), "done": int(total * 0.07), "key": int(total * 0.02)}
        sel = []
        for k, arr in by_t.items():
            rng.shuffle(arr)
            sel.extend(arr[: q.get(k, 0)])
        return sel

    sel_tr = _quota_pick(tr_by_type, int(train_target * 1.05))
    sel_va = _quota_pick(va_by_type, int(val_target * 1.15))
    wanted_rel: dict[str, str] = {}
    for split_tag, sel in (("train", sel_tr), ("val", sel_va)):
        for r, _, _ in sel:
            iid = str(r["image_id"])
            slug = hashlib.md5(iid.encode("utf-8")).hexdigest()[:14]
            wanted_rel[iid] = f"images/{split_tag}/gs_{slug}.png"
    img_meta_map = _stream_guiact_parquet_images(ppath, wanted_rel, md_root, blocklist)

    def _mat(sel, split: str, cap: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r, atype, spec in sel:
            if len(out) >= cap:
                break
            img_id = str(r["image_id"])
            cached = img_meta_map.get(img_id)
            if cached is None:
                continue
            rel_path, sha, tf = cached
            if atype == "click":
                lb_box = tf.map_bbox_norm(*spec["box_norm"])
                px, py = _sample_point_in_box(rng, lb_box) if split == "train" else bbox_center(lb_box)
                act = SmAction(type="click", x=px, y=py)
                valid = SmValidAction(type="click", mode_id="gs_click", bbox=lb_box, point=bbox_center(lb_box))
            elif atype == "scroll":
                dy = float(spec["scroll_dy"])
                act = SmAction(type="scroll", scroll_dy=dy)
                valid = SmValidAction(type="scroll", mode_id="gs_scroll", scroll_dir=1 if dy > 0 else -1)
            elif atype == "key":
                act = SmAction(type="key", key=spec["key"])
                valid = SmValidAction(type="key", mode_id=f"gs_key_{spec['key']}", key=spec["key"])
            else:
                act = SmAction(type="done")
                valid = SmValidAction(type="done", mode_id="gs_done")

            idx = len(out)
            out.append(
                _make_md_step(
                    step_id=f"gs_{split}_{idx:06d}",
                    episode_id=f"gs_{split}_{idx:06d}",
                    step_idx=0,
                    horizon_len=1,
                    split=split,
                    source="guiact_web_single",
                    holdout_bucket="in_dist",
                    task_family="guiact_web_single",
                    subtype=spec["subtype"],
                    image_path=rel_path,
                    image_hash=sha,
                    instruction=spec["instruction"],
                    action=act,
                    valid_actions=[valid],
                    requires_focus_click=bool(spec.get("req_focus", False)),
                    prev_actions=[],
                    extra_meta={"image_id": img_id, "letterbox": tf.to_dict()},
                )
            )
        return out

    return _mat(sel_tr, "train", train_target), _mat(sel_va, "val", val_target)


# ---------------------------------------------------------------------------
# 2. Aguvis Stage-2 Multi-Step Web Adapters (Apache-2.0: mind2web, guide, miniwob)
# ---------------------------------------------------------------------------
def _extract_aguvis_instruction(convs: list[dict[str, Any]]) -> str:
    hum = next((str(c.get("value") or "") for c in convs if c.get("from") == "human"), "")
    m = re.search(r"Instruction:\s*(.+?)(?:\n\nPrevious actions:|\nPrevious actions:|$)", hum, re.S)
    if m:
        return " ".join(m.group(1).strip().split())
    return ""


def _parse_aguvis_os_action(
    os_val: str,
    instr: str,
    span_computer: SpanComputer,
    allow_standalone_type: bool,
) -> tuple[str, dict[str, Any]] | None:
    lines = [l.strip() for l in (os_val or "").splitlines() if l.strip()]
    if not lines:
        return None
    l0 = lines[0]
    is_compound = len(lines) > 1 and any("pyautogui.write" in x for x in lines[1:])

    mc = _PY_CLICK_RE.search(l0)
    if mc:
        x, y = float(mc.group(1)), float(mc.group(2))
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return None
        return ("click", {"x": x, "y": y, "req_focus": is_compound, "subtype": "focus_click" if is_compound else "click"})

    mw = _PY_WRITE_RE.search(l0)
    if mw and allow_standalone_type:
        txt = mw.group(2).strip()
        if not txt:
            return None
        s0, s1 = span_computer(instr, txt)
        if s0 > 0 and s1 >= s0:
            return ("type", {"text": txt, "span_start": s0, "span_end": s1, "subtype": "focused_write"})
        return None

    ms = _PY_SCROLL_RE.search(l0)
    if ms:
        raw_sc = float(ms.group(1))
        if abs(raw_sc) < 1e-6:
            return None
        # PyAutoGUI scroll: positive=up, negative=down -> invert for scroll_dy > 0 = down
        dy = max(-0.75, min(0.75, -raw_sc / 10.0 if abs(raw_sc) <= 15 else -raw_sc / 500.0))
        if abs(dy) < 0.25:
            dy = 0.5 if raw_sc < 0 else -0.5
        return ("scroll", {"scroll_dy": dy, "subtype": "scroll"})

    mp = _PY_PRESS_RE.search(l0)
    if mp:
        k = mp.group(2).lower()
        k = "enter" if k == "return" else ("escape" if k == "esc" else k)
        if k in SM_KEY_TO_ID and k != "<NONE>":
            return ("key", {"key": k, "subtype": f"key_{k}"})
    return None


def build_md_aguvis_source(
    *,
    source_name: str,  # "aguvis_mind2web" | "aguvis_guide" | "aguvis_miniwob"
    json_path: Path,
    zip_path: Path,
    md_root: Path,
    blocklist: HoldoutImageBlocklist,
    span_computer: SpanComputer,
    train_target: int,
    val_target: int,
    seed: int = 201,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse Aguvis Stage-2 Apache-2.0 multi-step trajectories into crisp 960x576 md episodes."""
    data = json.loads(json_path.read_text(encoding="utf-8"))

    # Group strictly by episode ID
    eps: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, row in enumerate(data):
        img = str(row.get("image") or "")
        if not img or _is_arena_forbidden(img):
            continue
        if source_name == "aguvis_mind2web":
            # Mind2Web filename format: <uuid-5-parts>-<action-uuid-5-parts>.jpg
            parts = img.rsplit("-", 5)
            ep_key = parts[0] if len(parts) >= 6 else img
            order_k = idx
        elif source_name == "aguvis_miniwob":
            ep_key = img.split("_step")[0]
            m = re.search(r"_step(\d+)", img)
            order_k = int(m.group(1)) if m else idx
        else:  # aguvis_guide
            ep_key = re.sub(r"_\d+\.png$", "", img)
            m = re.search(r"_(\d+)\.png$", img)
            order_k = int(m.group(1)) if m else idx
        eps.setdefault(ep_key, []).append((order_k, row))

    rng = random.Random(seed)
    tr_keys, va_keys = [], []
    for ek in sorted(eps.keys()):
        if _episode_split_by_hash(f"{source_name}:{ek}", val_frac=0.06) == "val":
            va_keys.append(ek)
        else:
            tr_keys.append(ek)
    rng.shuffle(tr_keys)
    rng.shuffle(va_keys)

    prefix_tag = {"aguvis_mind2web": "am2w", "aguvis_guide": "agd", "aguvis_miniwob": "amw"}[source_name]

    with zipfile.ZipFile(zip_path) as zf:
        by_base = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}

        def _materialize(ep_keys: list[str], split: str, cap: int) -> list[dict[str, Any]]:
            # Pass 1: Pre-parse candidate episodes up to 1.08x cap and collect zip images to decode in parallel
            parsed_eps: list[tuple[str, list[tuple[str, str, str, str, dict[str, Any]]]]] = []
            zip_jobs: list[tuple[str, str, str]] = []
            seen_keys: set[str] = set()
            est_rows = 0
            est_limit = int(cap * 1.08) + 20

            for ek in ep_keys:
                if est_rows >= est_limit:
                    break
                seq = sorted(eps[ek], key=lambda x: x[0])
                ep_items: list[tuple[str, str, str, str, dict[str, Any]]] = []
                prev_was_click = False
                for _, row in seq:
                    img_name = Path(str(row.get("image") or "")).name
                    zkey = by_base.get(img_name)
                    if not zkey:
                        continue
                    convs = row.get("conversations") or []
                    instr = _extract_aguvis_instruction(convs)
                    if not instr or not _is_mostly_ascii(instr) or _is_arena_forbidden(instr):
                        continue
                    os_val = next((str(c.get("value") or "") for c in convs if c.get("recipient") == "os"), "")
                    allow_type = (source_name != "aguvis_mind2web") and prev_was_click
                    parsed = _parse_aguvis_os_action(os_val, instr, span_computer, allow_standalone_type=allow_type)
                    if parsed is None:
                        prev_was_click = False
                        continue
                    atype, spec = parsed
                    prev_was_click = (atype == "click")
                    slug = hashlib.md5(f"{source_name}:{img_name}".encode("utf-8")).hexdigest()[:14]
                    rel_path = f"images/{split}/{prefix_tag}_{slug}.png"
                    ep_items.append((img_name, rel_path, instr, atype, spec))
                    if img_name not in seen_keys:
                        seen_keys.add(img_name)
                        zip_jobs.append((img_name, zkey, rel_path))
                if ep_items:
                    parsed_eps.append((ek, ep_items))
                    est_rows += len(ep_items)

            img_meta = _batch_save_from_zip(zf, zip_jobs, md_root, blocklist, max_workers=12)

            out: list[dict[str, Any]] = []
            for ek, ep_items in parsed_eps:
                if len(out) >= cap:
                    break
                ep_rows: list[dict[str, Any]] = []
                hist: list[SmAction] = []
                for img_name, rel_path, instr, atype, spec in ep_items:
                    meta = img_meta.get(img_name)
                    if meta is None:
                        continue
                    rel_path, sha, tf, _, _ = meta
                    if atype == "click":
                        nx, ny = tf.map_point_norm(spec["x"], spec["y"])
                        r_x, r_y = 0.024, 0.032
                        lb_box = (max(0.0, nx - r_x), max(0.0, ny - r_y), min(1.0, nx + r_x), min(1.0, ny + r_y))
                        act = SmAction(type="click", x=nx, y=ny)
                        valid = SmValidAction(type="click", mode_id=f"{prefix_tag}_click", bbox=lb_box, point=(nx, ny))
                    elif atype == "type":
                        act = SmAction(type="type", text=spec["text"], span_start=spec["span_start"], span_end=spec["span_end"])
                        valid = SmValidAction(
                            type="type",
                            mode_id=f"{prefix_tag}_type",
                            text=spec["text"],
                            span_start=spec["span_start"],
                            span_end=spec["span_end"],
                        )
                    elif atype == "scroll":
                        dy = float(spec["scroll_dy"])
                        act = SmAction(type="scroll", scroll_dy=dy)
                        valid = SmValidAction(type="scroll", mode_id=f"{prefix_tag}_scroll", scroll_dir=1 if dy > 0 else -1)
                    else:
                        act = SmAction(type="key", key=spec["key"])
                        valid = SmValidAction(type="key", mode_id=f"{prefix_tag}_key", key=spec["key"])

                    ep_rows.append(
                        _make_md_step(
                            step_id=f"{prefix_tag}_{split}_{len(out) + len(ep_rows):06d}",
                            episode_id=f"{prefix_tag}_{hashlib.md5(ek.encode('utf-8')).hexdigest()[:12]}",
                            step_idx=len(ep_rows),
                            horizon_len=0,
                            split=split,
                            source=source_name,
                            holdout_bucket="in_dist",
                            task_family=source_name,
                            subtype=spec["subtype"],
                            image_path=rel_path,
                            image_hash=sha,
                            instruction=instr,
                            action=act,
                            valid_actions=[valid],
                            requires_focus_click=bool(spec.get("req_focus", False)),
                            prev_actions=build_prev_actions_list(hist) if len(ep_rows) > 0 else [],
                            extra_meta={"orig_img": img_name, "letterbox": tf.to_dict()},
                        )
                    )
                    hist.append(act)

                h_len = len(ep_rows)
                if h_len == 0:
                    continue
                hb = horizon_bucket(h_len)
                for er in ep_rows:
                    er["horizon_len"] = h_len
                    er["horizon_bucket"] = hb
                out.extend(ep_rows)
            return out[:cap]

        return _materialize(tr_keys, "train", train_target), _materialize(va_keys, "val", val_target)


# ---------------------------------------------------------------------------
# 3. OS-Atlas Desktop Grounding (Apache-2.0 — Linux + macOS, multi-element reuse!)
# ---------------------------------------------------------------------------
def build_md_os_atlas_desktop(
    *,
    os_atlas_dir: Path,
    md_root: Path,
    blocklist: HoldoutImageBlocklist,
    train_target: int = 12000,
    val_target: int = 500,
    max_elems_per_img: int = 6,
    seed: int = 301,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sample crisp Linux + macOS desktop grounding elements with high image reuse (~2.5k imgs -> 12.5k steps!)."""
    rng = random.Random(seed)
    tr_out: list[dict[str, Any]] = []
    va_out: list[dict[str, Any]] = []

    configs = [
        ("linux", os_atlas_dir / "desktop_domain/linux_splited.json", os_atlas_dir / "desktop_domain/linux_images.zip", int(train_target * 0.62), int(val_target * 0.62)),
        ("macos", os_atlas_dir / "desktop_domain/macos_splited.json", os_atlas_dir / "desktop_domain/macos_images.zip", train_target - int(train_target * 0.62), val_target - int(val_target * 0.62)),
    ]

    for platform, jpath, zpath, tr_cap, va_cap in configs:
        entries = json.loads(jpath.read_text(encoding="utf-8"))
        rng.shuffle(entries)
        with zipfile.ZipFile(zpath) as zf:
            by_base = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}
            cand_items: list[tuple[str, str, list[tuple[str, BBox, str]]]] = []
            zip_jobs: list[tuple[str, str, str]] = []
            est_tr, est_va = 0, 0
            lim_tr, lim_va = int(tr_cap * 1.08) + 20, int(va_cap * 1.15) + 10

            for item in entries:
                if est_tr >= lim_tr and est_va >= lim_va:
                    break
                fname = Path(str(item.get("img_filename") or "")).name
                zkey = by_base.get(fname)
                if not zkey:
                    continue
                split = _episode_split_by_hash(f"osatlas_{platform}:{fname}", val_frac=0.05)
                if (split == "train" and est_tr >= lim_tr) or (split == "val" and est_va >= lim_va):
                    continue

                elems = list(item.get("elements") or [])
                valid_elems = []
                for el in elems:
                    inst = " ".join(str(el.get("instruction") or "").strip().split())
                    bb = el.get("bbox")
                    if not inst or len(inst) < 2 or len(inst) > 120 or not _is_mostly_ascii(inst) or _is_arena_forbidden(inst):
                        continue
                    if not bb or len(bb) != 4:
                        continue
                    x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in bb]
                    if x1 <= x0 + 0.005 or y1 <= y0 + 0.005 or (x1 - x0) > 0.65 or (y1 - y0) > 0.65:
                        continue
                    valid_elems.append((inst, (x0, y0, x1, y1), str(el.get("data_type") or "elem")))
                if not valid_elems:
                    continue
                rng.shuffle(valid_elems)
                chosen = valid_elems[:max_elems_per_img]
                slug = hashlib.md5(f"osa_{platform}:{fname}".encode("utf-8")).hexdigest()[:14]
                rel_path = f"images/{split}/osa_{platform[:3]}_{slug}.png"
                cand_items.append((fname, split, chosen))
                zip_jobs.append((fname, zkey, rel_path))
                if split == "train":
                    est_tr += len(chosen)
                else:
                    est_va += len(chosen)

            img_meta = _batch_save_from_zip(zf, zip_jobs, md_root, blocklist, max_workers=12)
            p_tr: list[dict[str, Any]] = []
            p_va: list[dict[str, Any]] = []
            for fname, split, chosen in cand_items:
                meta = img_meta.get(fname)
                if meta is None:
                    continue
                rel_path, sha, tf, _, _ = meta
                bucket = p_tr if split == "train" else p_va
                cap = tr_cap if split == "train" else va_cap
                for inst, box_n, dtype in chosen:
                    if len(bucket) >= cap:
                        break
                    lb_box = tf.map_bbox_norm(*box_n)
                    px, py = _sample_point_in_box(rng, lb_box) if split == "train" else bbox_center(lb_box)
                    prompt = f"Click on {inst}" if not inst.lower().startswith(("click", "select", "open", "press")) else inst
                    act = SmAction(type="click", x=px, y=py)
                    valid = SmValidAction(type="click", mode_id="osa_click", bbox=lb_box, point=bbox_center(lb_box))
                    idx = len(bucket)
                    bucket.append(
                        _make_md_step(
                            step_id=f"osa_{platform[:3]}_{split}_{idx:06d}",
                            episode_id=f"osa_{platform[:3]}_{split}_{idx:06d}",
                            step_idx=0,
                            horizon_len=1,
                            split=split,
                            source=f"os_atlas_{platform}",
                            holdout_bucket="in_dist",
                            task_family=f"desktop_{platform}",
                            subtype=dtype[:24],
                            image_path=rel_path,
                            image_hash=sha,
                            instruction=prompt,
                            action=act,
                            valid_actions=[valid],
                            requires_focus_click=False,
                            prev_actions=[],
                            extra_meta={"letterbox": tf.to_dict()},
                        )
                    )
            tr_out.extend(p_tr)
            va_out.extend(p_va)
    return tr_out, va_out


# ---------------------------------------------------------------------------
# 4. Aria-UI Ubuntu Desktop Grounding (Apache-2.0 — batch2 clean functional/spatial!)
# ---------------------------------------------------------------------------
def build_md_aria_ui_desktop(
    *,
    aria_dir: Path,
    md_root: Path,
    blocklist: HoldoutImageBlocklist,
    train_target: int = 6000,
    val_target: int = 300,
    max_elems_per_img: int = 6,
    seed: int = 401,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse Aria-UI clean Ubuntu desktop batch2 with rich functional/spatial instructions."""
    jpath = aria_dir / "desktop/aria_ui_desktop_fix_batch_2_with_instructions.json"
    zpath = aria_dir / "desktop/screenshots_fix_batch2.zip"
    entries = json.loads(jpath.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    rng.shuffle(entries)

    tr_out: list[dict[str, Any]] = []
    va_out: list[dict[str, Any]] = []

    with zipfile.ZipFile(zpath) as zf:
        by_base = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}
        cand_items: list[tuple[str, str, list[tuple[str, tuple[float, float, float, float], str]]]] = []
        zip_jobs: list[tuple[str, str, str]] = []
        est_tr, est_va = 0, 0
        lim_tr, lim_va = int(train_target * 1.08) + 20, int(val_target * 1.15) + 10

        for item in entries:
            if est_tr >= lim_tr and est_va >= lim_va:
                break
            fname = Path(str(item.get("img_file") or "")).name
            zkey = by_base.get(fname)
            if not zkey:
                continue
            split = _episode_split_by_hash(f"aria_ubuntu:{fname}", val_frac=0.05)
            if (split == "train" and est_tr >= lim_tr) or (split == "val" and est_va >= lim_va):
                continue

            elems = list(item.get("elements") or [])
            valid_elems = []
            for el in elems:
                pos = el.get("position (top-left x&y)")
                sz = el.get("size (w&h)")
                insts = el.get("instructions") or []
                if not pos or not sz or len(pos) != 2 or len(sz) != 2 or not insts:
                    continue
                x, y = float(pos[0]), float(pos[1])
                bw, bh = float(sz[0]), float(sz[1])
                if bw < 6 or bh < 6:
                    continue
                inst = " ".join(str(rng.choice(insts)).strip().split())
                if not inst or len(inst) < 4 or len(inst) > 150 or not _is_mostly_ascii(inst) or _is_arena_forbidden(inst):
                    continue
                valid_elems.append((inst, (x, y, x + bw, y + bh), str(el.get("tag") or "elem")))
            if not valid_elems:
                continue
            rng.shuffle(valid_elems)
            chosen = valid_elems[:max_elems_per_img]
            slug = hashlib.md5(f"aria:{fname}".encode("utf-8")).hexdigest()[:14]
            rel_path = f"images/{split}/aria_{slug}.png"
            cand_items.append((fname, split, chosen))
            zip_jobs.append((fname, zkey, rel_path))
            if split == "train":
                est_tr += len(chosen)
            else:
                est_va += len(chosen)

        img_meta = _batch_save_from_zip(zf, zip_jobs, md_root, blocklist, max_workers=12)
        for fname, split, chosen in cand_items:
            meta = img_meta.get(fname)
            if meta is None:
                continue
            rel_path, sha, tf, ow, oh = meta
            bucket = tr_out if split == "train" else va_out
            cap = train_target if split == "train" else val_target
            for inst, (x0, y0, x1, y1), tag in chosen:
                if len(bucket) >= cap:
                    break
                if x0 < 0 or y0 < 0 or x1 > ow + 4 or y1 > oh + 4:
                    continue
                lb_box = tf.map_bbox_px(x0, y0, min(x1, float(ow)), min(y1, float(oh)))
                if lb_box[2] <= lb_box[0] + 0.004 or lb_box[3] <= lb_box[1] + 0.004:
                    continue
                px, py = _sample_point_in_box(rng, lb_box) if split == "train" else bbox_center(lb_box)
                act = SmAction(type="click", x=px, y=py)
                valid = SmValidAction(type="click", mode_id="aria_click", bbox=lb_box, point=bbox_center(lb_box))
                idx = len(bucket)
                bucket.append(
                    _make_md_step(
                        step_id=f"aria_{split}_{idx:06d}",
                        episode_id=f"aria_{split}_{idx:06d}",
                        step_idx=0,
                        horizon_len=1,
                        split=split,
                        source="aria_ui_ubuntu",
                        holdout_bucket="in_dist",
                        task_family="desktop_ubuntu",
                        subtype=tag[:24],
                        image_path=rel_path,
                        image_hash=sha,
                        instruction=inst,
                        action=act,
                        valid_actions=[valid],
                        requires_focus_click=False,
                        prev_actions=[],
                        extra_meta={"letterbox": tf.to_dict()},
                    )
                )
    return tr_out, va_out


__all__ = [
    "SM_HOLDOUT_SPLITS",
    "build_md_aguvis_source",
    "build_md_aria_ui_desktop",
    "build_md_guiact_multi",
    "build_md_guiact_single",
    "build_md_os_atlas_desktop",
    "mirror_sm_holdouts_960",
]
