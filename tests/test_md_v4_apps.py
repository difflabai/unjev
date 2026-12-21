"""CPU-only unit, live Playwright, and 3-hop zero-copy QKV integration tests for train_v4/val_v4."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

import pytest
import torch
from PIL import Image

from unjev.md_data.integrity import _FORBIDDEN_TASK_RE
from unjev.md_env.schema import (
    MD_HEIGHT,
    MD_SEED_BASES,
    MD_WEB_THEMES,
    MD_WIDTH,
)
from unjev.md_env.v3_apps import (
    V3_SEED_BASES,
    V3_WEB_THEMES,
    MdProximityDodgeGame,
)
from unjev.md_env.v4_apps import (
    MD_V4_FAMILIES,
    V4_SEED_BASES,
    V4_SHORT_QUERIES,
    V4_WEB_THEMES,
    _ENTER_WORD_RE,
    _EXTRA_DINO_RE,
    _IMPLICIT_FORBIDDEN_VERB_RE,
    _SHORTCUT_RE,
    MdProximityDodgeV2Game,
    make_md_v4_app,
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
    "search_inp": (0.2, 0.3, 0.7, 0.4),
    "sec_inp": (0.2, 0.5, 0.7, 0.6),
    "btn_search": (0.72, 0.3, 0.88, 0.4),
    "btn_apply": (0.72, 0.5, 0.88, 0.6),
    "btn_confirm": (0.72, 0.5, 0.88, 0.6),
    "res_open_0": (0.2, 0.45, 0.85, 0.55),
    "sk_tab_0": (0.15, 0.3, 0.45, 0.38),
    "sk_bs_inp": (0.2, 0.3, 0.7, 0.4),
    "btn_sk_confirm": (0.7, 0.7, 0.88, 0.78),
}


def _load_augment_v4_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "augment_md_v4.py"
    spec = importlib.util.spec_from_file_location("augment_md_v4", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v4_split_registration_and_backward_compat() -> None:
    expected = (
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
        ("train_v4", 11_000_000),
        ("val_v4", 12_000_000),
    )
    assert SM_SPLIT_ORDER == tuple(name for name, _ in expected)
    assert SM_SPLITS == SM_SPLIT_ORDER
    for name, off in expected:
        assert SM_SPLIT_OFFSETS[name] == off
        gid = encode_sm_row_id(name, 321)
        assert gid == off + 321
        assert decode_sm_row_id(gid) == (name, 321)
        assert vlm_encode_sm_row_id(name, 321) == gid
        assert vlm_decode_sm_row_id(gid) == (name, 321)


def test_v4_seed_theme_disjointness_short_subwords_and_zero_shortcuts() -> None:
    assert V4_SEED_BASES == {"train": 7_200_000, "val": 8_200_000}
    assert set(V4_SEED_BASES.values()).isdisjoint(set(MD_SEED_BASES.values()))
    assert set(V4_SEED_BASES.values()).isdisjoint(set(WAIT_SEED_BASES.values()))
    assert set(V4_SEED_BASES.values()).isdisjoint(set(V3_SEED_BASES.values()))
    assert set(V4_WEB_THEMES).isdisjoint(set(SM_BROWSER_ALL_THEMES))
    assert set(V4_WEB_THEMES).isdisjoint(set(MD_WEB_THEMES))
    assert set(V4_WEB_THEMES).isdisjoint(set(V3_WEB_THEMES))

    # Every short query MUST be non-hyphenated, 1-2 words, 1-3 Qwen3.5 subwords, and exact round-trip!
    for q in V4_SHORT_QUERIES:
        assert "-" not in q
        assert 1 <= len(q.split()) <= 2
        instr = f"Search for '{q}' in the archive and press Enter."
        s0, s1 = compute_instruction_span(instr, q)
        assert s0 > 0 and s1 >= s0
        assert 1 <= (s1 - s0 + 1) <= 3, f"Short query {q!r} tokenized to {s1 - s0 + 1} subwords"
        assert decode_instruction_span(instr, s0, s1) == q

    for fam_idx, fam in enumerate(MD_V4_FAMILIES):
        for i in range(30):
            seed = V4_SEED_BASES["train"] + fam_idx * 200_000 + i
            app = make_md_v4_app(fam, seed=seed)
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
                    assert act.key != "space"
                    assert dec.key == act.key
                elif act.type == "type":
                    assert act.span_start > 0 and act.span_end >= act.span_start
                    assert dec.text == act.text

                hit_uid = valids[0]["mode_id"] if act.type == "click" else ""
                app.apply(act, hit_uid)
                if app.done or act.type == "done":
                    break
            assert app.done, f"Episode failed to terminate: {fam} seed={seed}"


def test_v4_proximity_dodge_unified_manifold_and_composition() -> None:
    # Unified visual manifold: inherits exact render_html & physics from MdProximityDodgeGame!
    assert issubclass(MdProximityDodgeV2Game, MdProximityDodgeGame)
    assert MdProximityDodgeV2Game.render_html is MdProximityDodgeGame.render_html

    trig_modes = Counter()
    trig_keys = Counter()
    trig_prev_buckets = Counter()
    wait_subtypes = Counter()
    wait_prev0 = Counter()
    kept_dones = 0

    # 96 episodes = 8 full 12-cycles -> exact proportions across all regimes/modes/keys!
    for i in range(96):
        app = make_md_v4_app("md_proximity_dodge_v2", seed=V4_SEED_BASES["train"] + i)
        assert isinstance(app, MdProximityDodgeV2Game)
        assert app.d_min == 16.0 and app.d_max == 104.0 and app.active_total == 3
        hist = []

        for s_idx in range(28):
            assert not app.has_collision()
            html = app.render_html()
            act, valids, _, st = app.oracle_step(_DUMMY_BOXES, compute_instruction_span)
            prev = tuple(a.type for a in reversed(hist[-4:]))

            if app.input_mode == "key_only":
                assert "<button" not in html.lower(), "KEY-only dodge_v2 must render ZERO buttons"
                if act.type == "key":
                    assert act.key in ("enter", "tab")
                    assert len(valids) == 1 and valids[0]["type"] == "key"

            if app.should_keep_step(s_idx, act):
                if act.type in ("click", "key"):
                    trig_modes[act.type] += 1
                    if act.type == "key":
                        trig_keys[act.key] += 1
                    if prev == ():
                        trig_prev_buckets["cold_start"] += 1
                    elif prev in (("wait",), ("wait", "wait")):
                        trig_prev_buckets["after_wait"] += 1
                    elif prev[0] == "wait" and ("click" in prev or "key" in prev):
                        trig_prev_buckets["second_obstacle"] += 1
                    else:
                        trig_prev_buckets["other"] += 1
                elif act.type == "wait":
                    wait_subtypes[st] += 1
                    wait_prev0[prev[0] if prev else "EMPTY"] += 1
                elif act.type == "done":
                    kept_dones += 1

            app.apply(act, valids[0]["mode_id"] if act.type == "click" else "")
            assert not app.has_collision()
            hist.append(act)
            if app.done or act.type == "done":
                break
        assert app.done

    # 96 eps -> 128 triggers (64 CLICK, 32 enter, 32 tab), 48 WAITs, 12 DONEs
    assert trig_modes == {"click": 64, "key": 64}
    assert trig_keys == {"enter": 32, "tab": 32}
    assert trig_prev_buckets == {"cold_start": 32, "after_wait": 64, "second_obstacle": 32}
    assert wait_subtypes["wait_proximity_near_boundary"] == 24
    assert (wait_subtypes["wait_cooldown_elevate"] + wait_subtypes["wait_cooldown_shield"]) == 24
    assert (wait_prev0["click"] + wait_prev0["key"]) >= 16  # kills blind pogo-sticking!
    assert kept_dones == 12


def test_v4_search_type_shapes_focus_implicit_and_post_type_enter() -> None:
    type_total = 0
    type_af = 0
    type_pc = 0
    type_imp = 0
    shapes = Counter()
    post_type_enter = 0
    post_type_enter_with_btn = 0
    done_prev_lens = Counter()
    done_inline_visible = 0
    done_total = 0

    for i in range(100):
        app = make_md_v4_app("md_search_type_v2", seed=V4_SEED_BASES["train"] + 200_000 + i)
        if app.is_implicit_prompt:
            assert not _IMPLICIT_FORBIDDEN_VERB_RE.search(app.instruction)
        hist = []
        for _ in range(20):
            html = app.render_html()
            act, valids, _, st = app.oracle_step(_DUMMY_BOXES, compute_instruction_span)
            prev = [a.type for a in reversed(hist[-4:])]
            if act.type == "type":
                type_total += 1
                assert decode_instruction_span(app.instruction, act.span_start, act.span_end) == act.text
                if not prev:
                    type_af += 1
                elif prev[0] == "click":
                    type_pc += 1
                if app.is_implicit_prompt:
                    type_imp += 1
                sh = "contact_id" if st.endswith("contact_id") else st.split("_")[-1]
                shapes[sh] += 1
            elif act.type == "key" and act.key == "enter":
                assert len(valids) == 1 and valids[0]["type"] == "key" and valids[0]["key"] == "enter"
                if prev and prev[0] == "type":
                    post_type_enter += 1
                    if "_with_btn" in st:
                        assert "<button" in html.lower()
                        post_type_enter_with_btn += 1
            elif act.type == "done":
                done_total += 1
                done_prev_lens[len(prev)] += 1
                body = html.split("<body>", 1)[1]
                if "<button" in body.lower() or "<input" in body.lower():
                    done_inline_visible += 1
            app.apply(act, valids[0]["mode_id"] if act.type == "click" else "")
            hist.append(act)
            if app.done or act.type == "done":
                break
        assert app.done

    assert type_total >= 125
    assert type_af + type_pc == type_total
    assert 0.25 <= (type_af / type_total) <= 0.45
    assert 0.30 <= (type_imp / type_total) <= 0.50
    assert 0.40 <= (shapes["short"] / type_total) <= 0.62
    assert 0.20 <= (shapes["title"] / type_total) <= 0.40
    assert 0.12 <= (shapes["contact_id"] / type_total) <= 0.28
    assert post_type_enter >= 100
    assert post_type_enter_with_btn >= 30
    assert done_prev_lens[1] > 0 and done_prev_lens[2] > 0 and done_prev_lens[3] > 0
    assert done_inline_visible / float(done_total) >= 0.85


def test_v4_single_key_unambiguous_zero_enter() -> None:
    sub_kinds = Counter()
    keys = Counter()
    clicks = 0
    dones = 0

    for i in range(64):
        app = make_md_v4_app("md_single_key_v2", seed=V4_SEED_BASES["train"] + 400_000 + i)
        sub_kinds[app.sub_kind] += 1
        assert not _ENTER_WORD_RE.search(app.instruction), f"Leaked 'enter' in {app.instruction!r}"
        if app.sub_kind == "tab_focus_only":
            # Zero empty-field visual cue: all 6 fields uniformly filled or uniformly empty
            assert len({bool(v) for v in app.field_values}) == 1

        for _ in range(20):
            html = app.render_html()
            assert not _ENTER_WORD_RE.search(html), f"Leaked 'enter' in HTML of {app.sub_kind}"
            act, valids, _, _ = app.oracle_step(_DUMMY_BOXES, compute_instruction_span)
            if act.type == "key":
                assert act.key in ("tab", "backspace")
                assert len(valids) == 1 and valids[0]["type"] == "key" and valids[0]["key"] == act.key
                if app.sub_kind == "tab_focus_only":
                    assert act.key == "tab"
                else:
                    assert act.key == "backspace"
                keys[act.key] += 1
            elif act.type == "click":
                clicks += 1
            elif act.type == "done":
                dones += 1
            app.apply(act, valids[0]["mode_id"] if act.type == "click" else "")
            if app.done or act.type == "done":
                break
        assert app.done

    assert sub_kinds == {"tab_focus_only": 32, "backspace_trim_only": 32}
    assert keys["tab"] >= 80 and keys["backspace"] >= 80
    assert clicks > 0 and dones == 64


def test_v4_live_playwright_oracle_exact_match_and_byte_exact_append(tmp_path: Path) -> None:
    aug = _load_augment_v4_module()
    clear_sm_metadata_stores()

    # Guardrail: --smoke MUST refuse to write directly into data/unjev/md
    with pytest.raises(ValueError, match="Refusing to run --smoke"):
        aug.main(["--smoke", "--md-root", "data/unjev/md"])

    # Build a tiny fake base v3 split and verify byte-exact append + SmHyperGANData + SmValEvaluator
    base_root = tmp_path / "md_sim"
    (base_root / "steps").mkdir(parents=True)
    base_img = base_root / "images" / "base.png"
    base_img.parent.mkdir(parents=True)
    Image.new("RGB", (MD_WIDTH, MD_HEIGHT), (24, 32, 48)).save(base_img)

    base_row = {
        "row_id": 0,
        "step_id": "base_v3_s00",
        "episode_id": "base_v3_ep0",
        "step_idx": 0,
        "split": "train_v3",
        "source": "pillar2_web",
        "holdout_bucket": "in_dist",
        "task_family": "md_inline_status_web",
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
        "meta": {"theme": "sage_desk", "seed": 1},
    }
    base_jsonl = base_root / "steps" / "train_v3.jsonl"
    base_jsonl.write_text(json.dumps(base_row, separators=(",", ":")) + "\n", encoding="utf-8")
    base_bytes = base_jsonl.read_bytes()

    # Render live Playwright specs across all 3 V4 families (1 worker, CPU-only)
    specs = aug._build_specs(split="train", n_dodge=12, n_search=8, n_single_key=6)
    new_rows = aug._render_parallel(specs, base_root, workers=1)
    assert len(new_rows) >= 60

    # Verify oracle exact_step_match == 1.0000 on every single rendered row
    seen_types = Counter()
    for r in new_rows:
        seen_types[r["action"]["type"]] += 1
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
    assert seen_types["click"] > 0 and seen_types["type"] > 0 and seen_types["key"] > 0
    assert seen_types["wait"] > 0 and seen_types["done"] > 0

    # Verify byte-exact prefix append into train_v4.jsonl
    out_v4 = base_root / "steps" / "train_v4.jsonl"
    _, total_rows = aug._write_v4_jsonl(
        base_jsonl=base_jsonl,
        out_jsonl=out_v4,
        base_count=1,
        new_rows=new_rows,
    )
    assert total_rows == 1 + len(new_rows)
    assert out_v4.read_bytes()[: len(base_bytes)] == base_bytes
    assert base_jsonl.read_bytes() == base_bytes

    # Verify SmHyperGANData(split="train_v4", num_action_types=6) + SmValEvaluator -> exact_step_match == 1.0000!
    ds = SmHyperGANData(
        root=base_root,
        split="train_v4",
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
    assert all(11_000_000 <= int(gid) < 12_000_000 for gid in batch["row_id"].tolist())

    ev = SmValEvaluator(root=base_root, unscale_gated_xy=False, report_horizon_buckets=True)
    res = ev.evaluate(batches=[{"generated": batch["action"], "reference": batch["row_id"]}], context={})
    assert res["exact_step_match"] == pytest.approx(1.0)
    assert res["action_type_acc"] == pytest.approx(1.0)
    assert res["span_exact"] == pytest.approx(1.0)
    assert res["key_acc"] == pytest.approx(1.0)
    assert res["wait_acc"] == pytest.approx(1.0)
    assert res["done_acc"] == pytest.approx(1.0)
    clear_sm_metadata_stores()


def test_v4_three_hop_zero_copy_qkv_append_from(tmp_path: Path) -> None:
    """Verify 3-hop zero-copy --append-from (train->v2->v3->v4 & val->v2->v3->v4) + JevQKVLookup parity."""
    from unjev.vlm.qkv_encoder import JevQKVLookup, QKV_SHARDED_LAYOUT, clear_qkv_cache_stores

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "extract_sm_qkv_cache_v4_test", repo_root / "scripts" / "extract_sm_qkv_cache.py"
    )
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

        def encode(
            self,
            imgs: list[Image.Image],
            instrs: list[str],
            *,
            return_dtype: torch.dtype = torch.float16,
            output_device: str = "cpu",
        ):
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
    data_root = tmp_path / "md_chain_v4"
    (data_root / "steps").mkdir(parents=True)
    (data_root / "imgs").mkdir(parents=True)
    img_paths = []
    for k in range(8):
        p = data_root / "imgs" / f"img_{k}.png"
        Image.new("RGB", (32, 20), (k * 28 + 12, 30, 50)).save(p)
        img_paths.append(f"imgs/img_{k}.png")

    def _mk(rid: int, img_idx: int, instr: str, atype: str = "click", key: str = "enter"):
        act = SmAction(
            type=atype,
            key=key if atype == "key" else "",
            x=0.5 if atype == "click" else 0.0,
            y=0.5 if atype == "click" else 0.0,
        ).to_dict()
        return {
            "row_id": rid,
            "episode_id": f"ep{rid}",
            "step_idx": 0,
            "source": "pillar2_web",
            "instruction": instr,
            "image_path": img_paths[img_idx],
            "action": act,
        }

    tr_v1 = [_mk(0, 0, "Click Home"), _mk(1, 1, "Click Profile")]
    tr_v2 = tr_v1 + [_mk(2, 2, "Deploy service", "wait"), _mk(3, 3, "Confirm deploy", "click")]
    tr_v3 = tr_v2 + [_mk(4, 4, "Press Enter on filter", "key", "enter"), _mk(5, 5, "Press Escape on sheet", "key", "escape")]
    tr_v4 = tr_v3 + [_mk(6, 6, "Press Tab to reach Bay Number", "key", "tab"), _mk(7, 7, "Trim folio with Backspace", "key", "backspace")]

    va_v1 = [_mk(0, 0, "Click Home"), _mk(1, 1, "Click Profile")]
    va_v2 = va_v1 + [_mk(2, 2, "Deploy service", "wait")]
    va_v3 = va_v2 + [_mk(3, 4, "Press Enter on filter", "key", "enter"), _mk(4, 5, "Finish task", "done")]
    va_v4 = va_v3 + [_mk(5, 6, "Press Tab to reach Bay Number", "key", "tab"), _mk(6, 7, "Trim folio with Backspace", "key", "backspace")]

    for sp_name, rows in (
        ("train", tr_v1), ("train_v2", tr_v2), ("train_v3", tr_v3), ("train_v4", tr_v4),
        ("val", va_v1), ("val_v2", va_v2), ("val_v3", va_v3), ("val_v4", va_v4),
    ):
        (data_root / "steps" / f"{sp_name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    tag = "chain_v4_qkv"
    cache_dir = data_root / "cache"
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="train", tag=tag, encoder=_DetMockEncoder(),
        batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2, dedup_txt=True,
    )
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="val", tag=tag, encoder=_DetMockEncoder(),
        batch_size=2, num_workers=1, shard_size=0, dedup_txt=False,
    )
    # Hop 1: train -> train_v2, val -> val_v2
    for base_sp, next_sp in (("train", "train_v2"), ("val", "val_v2")):
        ext_mod.extract_qkv_split_cache(
            data_root=data_root, images_root=None, split=next_sp, tag=tag, encoder=_DetMockEncoder(),
            batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2,
            append_from=cache_dir / f"{tag}_{base_sp}.json",
        )
    # Hop 2: train_v2 -> train_v3, val_v2 -> val_v3
    for base_sp, next_sp in (("train_v2", "train_v3"), ("val_v2", "val_v3")):
        ext_mod.extract_qkv_split_cache(
            data_root=data_root, images_root=None, split=next_sp, tag=tag, encoder=_DetMockEncoder(),
            batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2,
            append_from=cache_dir / f"{tag}_{base_sp}.json",
        )
    # Hop 3: train_v3 -> train_v4, val_v3 -> val_v4
    enc_tr4 = _DetMockEncoder()
    meta_tr4 = ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="train_v4", tag=tag, encoder=enc_tr4,
        batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2,
        append_from=cache_dir / f"{tag}_train_v3.json",
    )
    assert len(enc_tr4.encoded_instructions) == 2  # ONLY the 2 new v4 rows!
    assert meta_tr4["layout"] == QKV_SHARDED_LAYOUT and meta_tr4["num_rows"] == 8

    enc_va4 = _DetMockEncoder()
    meta_va4 = ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="val_v4", tag=tag, encoder=enc_va4,
        batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2,
        append_from=cache_dir / f"{tag}_val_v3.json",
    )
    assert len(enc_va4.encoded_instructions) == 2  # ONLY the 2 new v4 rows!
    assert meta_va4["layout"] == QKV_SHARDED_LAYOUT and meta_va4["num_rows"] == 7

    # From-scratch reference comparison for BIT-EXACT JevQKVLookup parity across 11_000_000 & 12_000_000!
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="train_v4", tag="ref_v4_qkv", encoder=_DetMockEncoder(),
        batch_size=2, num_workers=1, shard_size=3, vis_shard_size=2, txt_shard_size=2, dedup_txt=True,
    )
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="val_v4", tag="ref_v4_qkv", encoder=_DetMockEncoder(),
        batch_size=2, num_workers=1, shard_size=3, vis_shard_size=2, txt_shard_size=2, dedup_txt=False,
    )
    clear_qkv_cache_stores()
    lk_app = JevQKVLookup(cache_dir=cache_dir, tag=tag, split="auto", verify_sha256=True)
    lk_ref = JevQKVLookup(cache_dir=cache_dir, tag="ref_v4_qkv", split="auto", verify_sha256=True)
    for gids in (
        torch.tensor([11_000_000 + i for i in range(8)], dtype=torch.long),
        torch.tensor([12_000_000 + i for i in range(7)], dtype=torch.long),
        torch.tensor([11_000_000, 11_000_003, 11_000_005, 11_000_007, 12_000_000, 12_000_006], dtype=torch.long),
    ):
        out_a = lk_app(gids)
        out_r = lk_ref(gids)
        for key in ("attn_grid", "h_vis_grid", "h_txt", "txt_mask", "h_ans"):
            assert torch.equal(out_a[key], out_r[key]), f"3-hop --append-from parity mismatch on {key}"
    clear_qkv_cache_stores()
