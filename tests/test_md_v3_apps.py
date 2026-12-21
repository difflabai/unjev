"""CPU-only unit & live Playwright integration tests for train_v3/val_v3 zero-shortcut tasks."""

from __future__ import annotations

import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

import pytest
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from unjev.md_data.integrity import _FORBIDDEN_TASK_RE
from unjev.md_env.browser_env import _extract_dom_boxes, _hit_test_uid
from unjev.md_env.schema import (
    MD_HEIGHT,
    MD_SEED_BASES,
    MD_WEB_THEMES,
    MD_WIDTH,
)
from unjev.md_env.v3_apps import (
    MD_V3_FAMILIES,
    V3_SEED_BASES,
    V3_WEB_THEMES,
    _EXTRA_DINO_RE,
    _SHORTCUT_RE,
    MdProximityDodgeGame,
    make_md_v3_app,
)
from unjev.md_env.wait_apps import WAIT_SEED_BASES
from unjev.sm_bridge.data import (
    SM_SPLIT_OFFSETS,
    SmHyperGANData,
    clear_sm_metadata_stores,
    decode_sm_row_id,
    encode_sm_row_id,
)
from unjev.sm_bridge.evaluation import SmValEvaluator, score_sm_action
from unjev.sm_env.schema import (
    SM_BROWSER_ALL_THEMES,
    SM_KEY_TO_ID,
    SM_SPLITS,
)
from unjev.sm_models.action_codec import (
    SM_ACTION_DIM_6,
    SmAction,
    decode_sm_action_vector,
    encode_sm_action_vector,
)
from unjev.vlm.visual101m import (
    SM_SPLIT_ORDER,
    compute_instruction_span,
    decode_instruction_span,
    decode_sm_row_id as vlm_decode_sm_row_id,
    encode_sm_row_id as vlm_encode_sm_row_id,
)

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_DUMMY_BOXES = {
    "btn_evade": (0.6, 0.8, 0.85, 0.9),
    "kbd_filter": (0.2, 0.3, 0.7, 0.4),
    "btn_continue": (0.6, 0.7, 0.85, 0.8),
    "btn_preview": (0.6, 0.7, 0.85, 0.8),
    "tab_f_0": (0.2, 0.3, 0.7, 0.4),
    "typo_inp": (0.2, 0.3, 0.7, 0.4),
    "f_inp_0": (0.2, 0.25, 0.7, 0.33),
    "f_inp_1": (0.2, 0.40, 0.7, 0.48),
    "f_inp_2": (0.2, 0.55, 0.7, 0.63),
    "btn_submit": (0.2, 0.7, 0.4, 0.78),
    "card_0": (0.1, 0.3, 0.35, 0.7),
    "card_1": (0.38, 0.3, 0.63, 0.7),
    "card_2": (0.66, 0.3, 0.91, 0.7),
    "btn_cta1": (0.4, 0.6, 0.65, 0.7),
    "btn_cta2": (0.4, 0.6, 0.65, 0.7),
    "btn_apply": (0.6, 0.75, 0.8, 0.85),
    **{f"row_btn_{i}": (0.75, 0.2, 0.9, 0.3) for i in range(16)},
    **{f"tog_{i}": (0.2, 0.2 + 0.1 * i, 0.7, 0.28 + 0.1 * i) for i in range(6)},
}


def _load_augment_v3_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "augment_md_v3.py"
    spec = importlib.util.spec_from_file_location("augment_md_v3", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v3_split_registration_and_backward_compat() -> None:
    # Backward compatibility: train..val_v2 offsets strictly unchanged
    expected_prefix = (
        ("train", 0),
        ("val", 1_000_000),
        ("guiact_test", 2_000_000),
        ("omniact_test", 3_000_000),
        ("screenspot_v2", 4_000_000),
        ("ui_vision", 5_000_000),
        ("browser_holdout", 6_000_000),
        ("train_v2", 7_000_000),
        ("val_v2", 8_000_000),
        ("train_v3", 9_000_000),
        ("val_v3", 10_000_000),
    )
    assert SM_SPLIT_ORDER[: len(expected_prefix)] == tuple(name for name, _ in expected_prefix)
    assert SM_SPLITS == SM_SPLIT_ORDER
    for name, off in expected_prefix:
        assert SM_SPLIT_OFFSETS[name] == off
        gid = encode_sm_row_id(name, 123)
        assert gid == off + 123
        assert decode_sm_row_id(gid) == (name, 123)
        assert vlm_encode_sm_row_id(name, 123) == gid
        assert vlm_decode_sm_row_id(gid) == (name, 123)


def test_v3_seed_and_theme_disjointness_and_zero_shortcuts() -> None:
    assert V3_SEED_BASES == {"train": 5_200_000, "val": 6_200_000}
    assert set(V3_SEED_BASES.values()).isdisjoint(set(MD_SEED_BASES.values()))
    assert set(V3_SEED_BASES.values()).isdisjoint(set(WAIT_SEED_BASES.values()))
    assert set(V3_WEB_THEMES).isdisjoint(set(SM_BROWSER_ALL_THEMES))
    assert set(V3_WEB_THEMES).isdisjoint(set(MD_WEB_THEMES))

    for fam_idx, fam in enumerate(MD_V3_FAMILIES):
        for i in range(25):
            seed = V3_SEED_BASES["train"] + fam_idx * 200_000 + i
            app = make_md_v3_app(fam, seed=seed)
            instr = app.instruction
            assert not _FORBIDDEN_TASK_RE.search(instr), f"Forbidden term in {instr!r}"
            assert not _EXTRA_DINO_RE.search(instr), f"Dino term in {instr!r}"
            assert not _SHORTCUT_RE.search(instr), f"Shortcut term in {instr!r}"

            for _ in range(28):
                html = app.render_html()
                assert not _FORBIDDEN_TASK_RE.search(html), f"Forbidden term in HTML of {fam} seed={seed}"
                assert not _EXTRA_DINO_RE.search(html), f"Dino term in HTML of {fam} seed={seed}"
                assert not _SHORTCUT_RE.search(html), f"Shortcut term in HTML of {fam} seed={seed}"
                assert "caret" not in html.lower(), f"Fake caret found in {fam} seed={seed}"
                assert "scroll-track" not in html.lower(), f"Fake scroll-track found in {fam} seed={seed}"
                assert "rows 1-" not in html.lower(), f"Rows counter shortcut found in {fam} seed={seed}"

                act, valids, _, _ = app.oracle_step(_DUMMY_BOXES, compute_instruction_span)
                assert app.instruction == instr
                assert len(valids) >= 1

                # Codec 6-class round-trip check
                sm_act = SmAction.from_dict(act.to_dict())
                vec6 = encode_sm_action_vector(sm_act, num_action_types=6)
                assert vec6.shape == (SM_ACTION_DIM_6,)
                dec = decode_sm_action_vector(
                    vec6,
                    instruction=instr,
                    unscale_gated_xy=False,
                    span_decoder=decode_instruction_span,
                )
                assert dec.type == act.type
                if act.type == "key":
                    assert act.key in SM_KEY_TO_ID and act.key != "<NONE>"
                    assert dec.key == act.key
                elif act.type == "type":
                    assert act.span_start > 0 and act.span_end >= act.span_start
                    assert dec.text == act.text

                hit_uid = valids[0]["mode_id"] if act.type == "click" else ""
                app.apply(act, hit_uid)
                if app.done or act.type == "done":
                    break
            assert app.done, f"Episode failed to terminate: {fam} seed={seed}"


def test_v3_proximity_dodge_zero_marker_cooldown_wait_and_key_click_split() -> None:
    modes = Counter()
    keys = Counter()
    subtypes = Counter()
    directions = Counter()

    for i in range(60):
        app = make_md_v3_app("md_proximity_dodge", seed=V3_SEED_BASES["train"] + i)
        assert isinstance(app, MdProximityDodgeGame)
        modes[app.input_mode] += 1
        directions[app.direction] += 1

        for _ in range(28):
            assert not app.has_collision()
            html = app.render_html()
            # Zero static marker text / capture band cues
            assert "marker" not in html.lower()
            assert "sensor band" not in html.lower()
            act, valids, _, st = app.oracle_step(_DUMMY_BOXES, compute_instruction_span)
            subtypes[st] += 1
            if app.input_mode == "key_only":
                assert "<button" not in html.lower(), "KEY-only proximity dodge must render ZERO buttons"
                if act.type == "key":
                    keys[act.key] += 1
                    assert len(valids) == 1 and valids[0]["type"] == "key"
            else:
                if act.type == "click":
                    assert len(valids) == 1 and valids[0]["type"] == "click"
            app.apply(act, valids[0]["mode_id"] if act.type == "click" else "")
            assert not app.has_collision()
            if app.done or act.type == "done":
                break
        assert app.done

    assert modes["key_only"] == 30 and modes["click_only"] == 30
    assert keys["enter"] > 0 and keys["tab"] > 0
    assert directions[-1] > 0 and directions[1] > 0
    assert subtypes["wait_proximity_far"] > 0
    assert (subtypes["wait_cooldown_elevate"] + subtypes["wait_cooldown_shield"]) > 0


def test_v3_keyboard_workflows_all_keys_and_strictly_key_only() -> None:
    sub_kinds = Counter()
    keys = Counter()

    for i in range(80):
        app = make_md_v3_app("md_keyboard_workflows", seed=V3_SEED_BASES["train"] + 200_000 + i)
        sub_kinds[app.sub_kind] += 1
        for _ in range(20):
            html = app.render_html()
            act, valids, _, _ = app.oracle_step(_DUMMY_BOXES, compute_instruction_span)
            if act.type == "key":
                assert act.key in SM_KEY_TO_ID and act.key != "<NONE>"
                assert len(valids) == 1 and valids[0]["type"] == "key" and valids[0]["key"] == act.key
                keys[act.key] += 1
                if app.sub_kind in ("command_filter", "tab_traversal", "typo_backspace"):
                    assert "<button" not in html.lower(), f"Unexpected button in {app.sub_kind}"
                if app.sub_kind == "buttonless_popover" and act.key == "escape":
                    # Popover itself must have zero close/cancel buttons
                    pop_part = html.split('<div class="v3-popover">', 1)[1]
                    assert "<button" not in pop_part.lower(), "Buttonless popover must have ZERO buttons"
            app.apply(act, valids[0]["mode_id"] if act.type == "click" else "")
            if app.done or act.type == "done":
                break
        assert app.done

    assert set(sub_kinds.keys()) == {"command_filter", "buttonless_popover", "tab_traversal", "typo_backspace"}
    assert set(keys.keys()) == {"enter", "escape", "tab", "backspace"}


def test_v3_inline_status_web_anti_shortcut_coverage() -> None:
    sub_kinds = Counter()
    subtypes = Counter()
    done_prev_lens = Counter()
    inline_done = 0
    total_done = 0

    for i in range(120):
        app = make_md_v3_app("md_inline_status_web", seed=V3_SEED_BASES["train"] + 400_000 + i)
        sub_kinds[app.sub_kind] += 1
        hist = []
        for _ in range(20):
            html = app.render_html()
            act, valids, _, st = app.oracle_step(_DUMMY_BOXES, compute_instruction_span)
            subtypes[st] += 1
            if act.type == "done":
                total_done += 1
                done_prev_lens[min(4, len(hist))] += 1
                body = html.split("<body>", 1)[1]
                if "<button" in body.lower() or "<input" in body.lower() or "v3-toggle-row" in body:
                    inline_done += 1
            app.apply(act, valids[0]["mode_id"] if act.type == "click" else "")
            hist.append(act)
            if app.done or act.type == "done":
                break
        assert app.done

    assert set(sub_kinds.keys()) == {
        "native_form_distractor",
        "detail_card_cta",
        "native_scroll_list",
        "inline_toggle_panel",
    }
    # ~50-55% inline-banner DONE keeping controls visible
    inline_ratio = inline_done / float(total_done)
    assert 0.35 <= inline_ratio <= 0.75, f"Unexpected inline DONE ratio: {inline_ratio:.3f}"
    # Strong DONE coverage across len(prev_actions) in {1, 2, 3}
    assert done_prev_lens[1] > 0 and done_prev_lens[2] > 0 and done_prev_lens[3] > 0
    # Distractor-focused inputs, non-DONE detail cards, and bidirectional native scroll
    assert subtypes["focus_from_distractor"] > 0
    assert subtypes["type_target_prefocused"] > 0
    assert subtypes["detail_card_cta1"] > 0 and subtypes["detail_card_cta2"] > 0
    assert subtypes["native_scroll_down"] > 0 and subtypes["native_scroll_up"] > 0


def test_v3_live_playwright_oracle_exact_match_and_byte_exact_append(tmp_path: Path) -> None:
    aug = _load_augment_v3_module()
    clear_sm_metadata_stores()

    # Guardrail: --smoke MUST refuse to write directly into data/unjev/md
    with pytest.raises(ValueError, match="Refusing to run --smoke"):
        aug.main(["--smoke", "--md-root", "data/unjev/md"])

    # Build a tiny fake base v2 split and verify byte-exact append + SmHyperGANData + SmValEvaluator
    base_root = tmp_path / "md_sim"
    (base_root / "steps").mkdir(parents=True)
    base_img = base_root / "images" / "base.png"
    base_img.parent.mkdir(parents=True)
    Image.new("RGB", (MD_WIDTH, MD_HEIGHT), (24, 32, 48)).save(base_img)

    base_row = {
        "row_id": 0,
        "step_id": "base_s00",
        "episode_id": "base_ep0",
        "step_idx": 0,
        "split": "train_v2",
        "source": "pillar2_web",
        "holdout_bucket": "in_dist",
        "task_family": "md_async_workflow",
        "subtype": "done",
        "image_path": "images/base.png",
        "image_hash": "000000000000000000000001",
        "width": MD_WIDTH,
        "height": MD_HEIGHT,
        "instruction": "Confirm completion.",
        "action": SmAction(type="done").to_dict(),
        "valid_actions": [{"type": "done", "mode_id": "done"}],
        "is_multimodal_discrete": False,
        "is_alt_mode": False,
        "horizon_len": 1,
        "horizon_bucket": "short",
        "requires_focus_click": False,
        "prev_actions": [],
        "meta": {"theme": "nord_frost", "seed": 1},
    }
    base_jsonl = base_root / "steps" / "train_v2.jsonl"
    base_jsonl.write_text(json.dumps(base_row, separators=(",", ":")) + "\n", encoding="utf-8")
    base_bytes = base_jsonl.read_bytes()

    # Render live Playwright specs across all 3 families (1 worker, CPU-only)
    specs = aug._build_specs(split="train", n_dodge=2, n_keyboard=4, n_inline=4)
    new_rows = aug._render_parallel(specs, base_root, workers=1)
    assert len(new_rows) >= 35

    # Verify oracle exact_step_match == 1.0000 on every single rendered row
    for r in new_rows:
        sm_act = SmAction.from_dict(r["action"])
        vec6 = encode_sm_action_vector(sm_act, num_action_types=6)
        dec = decode_sm_action_vector(
            vec6,
            instruction=r["instruction"],
            unscale_gated_xy=False,
            span_decoder=decode_instruction_span,
        )
        sc = score_sm_action(dec, r)
        assert sc["exact_match"] is True, f"Oracle exact_step_match failed on {r['step_id']}: {sc}"

    # Verify byte-exact prefix append into train_v3.jsonl
    out_v3 = base_root / "steps" / "train_v3.jsonl"
    _, total_rows = aug._write_v3_jsonl(
        base_jsonl=base_jsonl,
        out_jsonl=out_v3,
        base_count=1,
        new_rows=new_rows,
    )
    assert total_rows == 1 + len(new_rows)
    assert out_v3.read_bytes()[: len(base_bytes)] == base_bytes
    assert base_jsonl.read_bytes() == base_bytes

    # Verify SmHyperGANData(split="train_v3", num_action_types=6) + SmValEvaluator -> exact_step_match == 1.0000!
    ds = SmHyperGANData(
        root=base_root,
        split="train_v3",
        num_action_types=6,
        sampling="sequential",
        include_real_image=False,
        include_wrong_action=False,
        deterministic_shuffle=False,
        history_len=4,
    )
    batch = ds(total_rows, generator=torch.Generator(device="cpu").manual_seed(0))
    assert batch["action"].shape == (total_rows, SM_ACTION_DIM_6)
    assert batch["prev_actions"].shape == (total_rows, 4, SM_ACTION_DIM_6)
    assert all(9_000_000 <= int(gid) < 10_000_000 for gid in batch["row_id"].tolist())

    ev = SmValEvaluator(root=base_root, unscale_gated_xy=False, report_horizon_buckets=True)
    res = ev.evaluate(batches=[{"generated": batch["action"], "reference": batch["row_id"]}], context={})
    assert res["exact_step_match"] == pytest.approx(1.0)
    assert res["key_acc"] == pytest.approx(1.0)
    assert res["wait_acc"] == pytest.approx(1.0)
    assert res["done_acc"] == pytest.approx(1.0)
    clear_sm_metadata_stores()


def test_v3_two_hop_zero_copy_qkv_append_from(tmp_path: Path) -> None:
    """Verify chained zero-copy --append-from (train -> train_v2 -> train_v3 & val -> val_v2 -> val_v3) + JevQKVLookup parity."""
    import hashlib
    from unjev.vlm.qkv_encoder import JevQKVLookup, QKV_SHARDED_LAYOUT, clear_qkv_cache_stores

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("extract_sm_qkv_cache_v3_test", repo_root / "scripts" / "extract_sm_qkv_cache.py")
    assert spec is not None and spec.loader is not None
    ext_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext_mod)

    class _DetMockEncoder:
        model_id = "mock/holo-tiny"
        width = 960
        height = 576
        vis_pool_factor = 2
        num_attn_tokens = 12
        attn_channels = 4
        num_vis_tokens = 6
        vis_dim = 8
        max_txt_len = 8
        txt_dim = 8
        ans_dim = 8
        device = "cpu"
        device_map = None

        def __init__(self) -> None:
            self.encoded_instructions: list[str] = []

        def encode(self, imgs: list[Image.Image], instrs: list[str], *, return_dtype: torch.dtype = torch.float16, output_device: str = "cpu"):
            b = len(instrs)
            self.encoded_instructions.extend(instrs)
            att = torch.empty((b, self.num_attn_tokens, self.attn_channels), dtype=return_dtype)
            vis = torch.empty((b, self.num_vis_tokens, self.vis_dim), dtype=return_dtype)
            txt = torch.empty((b, self.max_txt_len, self.txt_dim), dtype=return_dtype)
            msk = torch.zeros((b, self.max_txt_len), dtype=torch.bool)
            ans = torch.empty((b, self.ans_dim), dtype=return_dtype)
            for i, (im, ins) in enumerate(zip(imgs, instrs)):
                px = int(im.getpixel((0, 0))[0])
                h_ins = int.from_bytes(hashlib.sha256(ins.encode("utf-8")).digest()[:4], "little")
                g_vis = torch.Generator().manual_seed(px + 1000)
                g_txt = torch.Generator().manual_seed(h_ins % (2**31 - 1))
                g_row = torch.Generator().manual_seed((px * 997 + h_ins) % (2**31 - 1))
                att[i] = torch.randn((self.num_attn_tokens, self.attn_channels), generator=g_row).to(return_dtype)
                vis[i] = torch.randn((self.num_vis_tokens, self.vis_dim), generator=g_vis).to(return_dtype)
                t_len = 2 + (h_ins % 5)
                msk[i, :t_len] = True
                t_val = torch.randn((self.max_txt_len, self.txt_dim), generator=g_txt).to(return_dtype)
                t_val[~msk[i]] = 0
                txt[i] = t_val
                ans[i] = torch.randn((self.ans_dim,), generator=g_row).to(return_dtype)
            return {"attn_grid": att, "h_vis_grid": vis, "h_txt": txt, "txt_mask": msk, "h_ans": ans}

    clear_qkv_cache_stores()
    data_root = tmp_path / "md_chain"
    (data_root / "steps").mkdir(parents=True)
    (data_root / "imgs").mkdir(parents=True)
    img_paths = []
    for k in range(6):
        p = data_root / "imgs" / f"img_{k}.png"
        Image.new("RGB", (32, 20), (k * 35 + 15, 25, 45)).save(p)
        img_paths.append(f"imgs/img_{k}.png")

    def _mk(rid: int, img_idx: int, instr: str, atype: str = "click"):
        act = SmAction(type=atype, key="enter" if atype == "key" else "", x=0.5 if atype == "click" else 0.0, y=0.5 if atype == "click" else 0.0).to_dict()
        return {"row_id": rid, "episode_id": f"ep{rid}", "step_idx": 0, "source": "pillar2_web", "instruction": instr, "image_path": img_paths[img_idx], "action": act}

    tr_v1 = [_mk(0, 0, "Click Home"), _mk(1, 1, "Click Profile")]
    tr_v2 = tr_v1 + [_mk(2, 2, "Deploy service", "wait"), _mk(3, 3, "Confirm deploy", "click")]
    tr_v3 = tr_v2 + [_mk(4, 4, "Press Enter on filter", "key"), _mk(5, 5, "Press Escape on sheet", "key")]

    va_v1 = [_mk(0, 0, "Click Home"), _mk(1, 1, "Click Profile")]
    va_v2 = va_v1 + [_mk(2, 2, "Deploy service", "wait")]
    va_v3 = va_v2 + [_mk(3, 4, "Press Enter on filter", "key"), _mk(4, 5, "Finish task", "done")]

    for sp_name, rows in (
        ("train", tr_v1), ("train_v2", tr_v2), ("train_v3", tr_v3),
        ("val", va_v1), ("val_v2", va_v2), ("val_v3", va_v3),
    ):
        (data_root / "steps" / f"{sp_name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    tag = "chain_qkv"
    cache_dir = data_root / "cache"
    enc1 = _DetMockEncoder()
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="train", tag=tag, encoder=enc1,
        batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2, dedup_txt=True,
    )
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="val", tag=tag, encoder=enc1,
        batch_size=2, num_workers=1, shard_size=0, dedup_txt=False,
    )
    # Hop 1: train -> train_v2, val -> val_v2
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="train_v2", tag=tag, encoder=_DetMockEncoder(),
        batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2,
        append_from=cache_dir / f"{tag}_train.json",
    )
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="val_v2", tag=tag, encoder=_DetMockEncoder(),
        batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2,
        append_from=cache_dir / f"{tag}_val.json",
    )
    # Hop 2: train_v2 -> train_v3, val_v2 -> val_v3
    enc_tr3 = _DetMockEncoder()
    meta_tr3 = ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="train_v3", tag=tag, encoder=enc_tr3,
        batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2,
        append_from=cache_dir / f"{tag}_train_v2.json",
    )
    assert len(enc_tr3.encoded_instructions) == 2  # ONLY the 2 new v3 rows!
    assert meta_tr3["layout"] == QKV_SHARDED_LAYOUT and meta_tr3["num_rows"] == 6

    enc_va3 = _DetMockEncoder()
    meta_va3 = ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="val_v3", tag=tag, encoder=enc_va3,
        batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2,
        append_from=cache_dir / f"{tag}_val_v2.json",
    )
    assert len(enc_va3.encoded_instructions) == 2
    assert meta_va3["layout"] == QKV_SHARDED_LAYOUT and meta_va3["num_rows"] == 5

    # From-scratch reference comparison for BIT-EXACT JevQKVLookup parity across 9_000_000 & 10_000_000!
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="train_v3", tag="ref_qkv", encoder=_DetMockEncoder(),
        batch_size=2, num_workers=1, shard_size=3, vis_shard_size=2, txt_shard_size=2, dedup_txt=True,
    )
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="val_v3", tag="ref_qkv", encoder=_DetMockEncoder(),
        batch_size=2, num_workers=1, shard_size=3, vis_shard_size=2, txt_shard_size=2, dedup_txt=False,
    )
    clear_qkv_cache_stores()
    lk_app = JevQKVLookup(cache_dir=cache_dir, tag=tag, split="auto", verify_sha256=True)
    lk_ref = JevQKVLookup(cache_dir=cache_dir, tag="ref_qkv", split="auto", verify_sha256=True)
    for gids in (
        torch.tensor([9_000_000 + i for i in range(6)], dtype=torch.long),
        torch.tensor([10_000_000 + i for i in range(5)], dtype=torch.long),
        torch.tensor([9_000_000, 9_000_003, 9_000_005, 10_000_000, 10_000_004], dtype=torch.long),
    ):
        out_a = lk_app(gids)
        out_r = lk_ref(gids)
        for key in ("attn_grid", "h_vis_grid", "h_txt", "txt_mask", "h_ans"):
            assert torch.equal(out_a[key], out_r[key]), f"2-hop --append-from parity mismatch on {key}"
    clear_qkv_cache_stores()
