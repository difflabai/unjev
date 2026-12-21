"""Locked schema, disjoint themes/entities, and horizon metadata helpers for data/unjev/md."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from unjev.arena.envs.unseen_web import CATALOG as ARENA_NORTHSTAR_CATALOG
from unjev.arena.envs.unseen_web import UNSEEN_EMAILS as ARENA_NORTHSTAR_EMAILS
from unjev.sm_env.schema import (
    SM_ACTION_DIM,
    SM_ACTION_TYPES,
    SM_KEY_VOCAB,
    SM_SPLITS,
    SM_TXT_MAX_LEN,
    SmAction,
    SmValidAction,
)
from unjev.sm_env.web_apps import OOD_STRINGS as SM_OOD_STRINGS

MD_WIDTH = 960
MD_HEIGHT = 576
MD_SCHEMA_VERSION = "unjev-md-v1"
MD_PREV_ACTIONS_LEN = 4

MD_SPLITS: tuple[str, ...] = SM_SPLITS
MD_ACTION_TYPES: tuple[str, ...] = SM_ACTION_TYPES
MD_KEY_VOCAB: tuple[str, ...] = SM_KEY_VOCAB
MD_TXT_MAX_LEN: int = SM_TXT_MAX_LEN
MD_ACTION_DIM: int = SM_ACTION_DIM

# Disjoint seed namespaces (sm uses 100_000 / 1_100_000 / 2_100_000)
MD_SEED_BASES: dict[str, int] = {
    "train": 3_000_000,
    "val": 4_000_000,
}

# 5 Brand-new CSS themes strictly disjoint from sm_env (light_tailwind, classic_bootstrap,
# material_blue, dark_slate, retro_terminal) AND Arena Northstar (cream/forest/terracotta).
MD_WEB_THEMES: tuple[str, ...] = (
    "nord_frost",
    "indigo_saas",
    "graphite_pro",
    "plum_studio",
    "ocean_teal",
)

MD_WEB_FAMILIES: tuple[str, ...] = (
    "md_project_board",
    "md_booking_wizard",
    "md_scroll_directory",
    "md_multi_form_tabs",
    "md_file_manager",
    "md_inbox_triage",
)

MD_GAME_FAMILIES: tuple[str, ...] = (
    "md_checkers",
    "md_pair_match",
    "md_gate_reflex",
)


def horizon_bucket(horizon_len: int) -> str:
    """Bucket episode length into short (1-2), med (3-6), or long (7+)."""
    h = int(horizon_len)
    if h <= 2:
        return "short"
    if h <= 6:
        return "med"
    return "long"


def build_prev_actions_list(history: list[SmAction], max_len: int = MD_PREV_ACTIONS_LEN) -> list[dict[str, Any]]:
    """Return up to `max_len` prior actions ordered MOST-RECENT FIRST: [a_{t-1}, a_{t-2}, ...]."""
    if not history:
        return []
    return [a.to_dict() for a in reversed(history[-max_len:])]


# ---------------------------------------------------------------------------
# Strictly Disjoint Entity & String Pools (verified at import time!)
# ---------------------------------------------------------------------------
MD_TICKET_TITLES: tuple[str, ...] = (
    "Cache invalidation lag",
    "OAuth refresh retry",
    "Webhook signature check",
    "CSV parser utf8 fix",
    "Metrics rollup delay",
    "Billing retry queue",
    "Rate limit burst cap",
    "Session timeout banner",
    "GraphQL batch loader",
    "Search index shard",
    "Audit log rotation",
    "TLS cert renewal",
)

MD_COMMENTS: tuple[str, ...] = (
    "verified locally",
    "patch merged",
    "needs staging check",
    "repro confirmed",
    "ready for release",
    "metrics look stable",
    "added unit test",
    "approved for deploy",
    "rolling back flag",
    "escalated to sre",
)

MD_CITIES: tuple[str, ...] = (
    "Toronto",
    "Dublin",
    "Lisbon",
    "Vienna",
    "Montreal",
    "Kyoto",
    "Helsinki",
    "Prague",
    "Munich",
    "Antwerp",
    "Lyon",
    "Ghent",
)

MD_ROOMS: tuple[str, ...] = (
    "Skyline Studio A",
    "Harbor Loft 4B",
    "Courtyard Suite 12",
    "Atrium Desk 07",
    "Pavilion Pod 3C",
    "Gallery Room 09",
    "Observatory Booth 2",
    "Terrace Lounge 5A",
    "Foundry Hall 8D",
    "Summit Pod 11",
    "Veranda Suite 6F",
    "Commons Bay 14",
)

MD_EMAILS: tuple[str, ...] = (
    "maya@workgrid.example",
    "liam@harborlabs.example",
    "priya@cloudops.example",
    "noah@vectordesk.example",
    "sofia@pulsehq.example",
    "owen@metricflow.example",
    "chloe@stackline.example",
    "ethan@relaybox.example",
    "amara@buildhub.example",
    "diego@sprintkit.example",
)

MD_DIRECTORY_ITEMS: tuple[str, ...] = (
    "Atlas Ingress",
    "Boreal Scheduler",
    "Catalyst Broker",
    "Drift Collector",
    "Envoy Mesh",
    "Flux Pipeline",
    "Geyser Worker",
    "Harbor Registry",
    "Iris Telemetry",
    "Jolt Dispatcher",
    "Kite Proxy",
    "Lattice Store",
    "Mosaic Search",
    "Nexus Runner",
    "Opal Ledger",
    "Prism Gateway",
    "Quarry Index",
    "Relay Engine",
    "Spire Vault",
    "Tempo Queue",
    "Umbra Cache",
    "Vector Router",
    "Wren Monitor",
    "Yonder Sync",
)

MD_FILES: tuple[str, ...] = (
    "q3_budget.xlsx",
    "release_notes.md",
    "schema_v4.sql",
    "roadmap_2027.pdf",
    "incident_042.txt",
    "onboarding_guide.docx",
    "api_spec_v2.yaml",
    "benchmark_raw.csv",
    "architecture_v3.svg",
    "sprint_retro.md",
)

MD_RENAME_TARGETS: tuple[str, ...] = (
    "q4_budget_final.xlsx",
    "release_v5.md",
    "schema_prod.sql",
    "roadmap_final.pdf",
    "postmortem_042.txt",
    "team_handbook.docx",
    "api_spec_v3.yaml",
    "metrics_clean.csv",
    "system_diagram.svg",
    "retro_summary.md",
)

MD_SENDERS: tuple[str, ...] = (
    "Hannah Park",
    "David Chen",
    "Rachel Green",
    "Samuel Ortiz",
    "Nadia Petrov",
    "Kenji Sato",
    "Grace Mensah",
    "Tariq Al-Mansoor",
    "Laura Lindholm",
    "Victor Morales",
)

MD_REPLIES: tuple[str, ...] = (
    "confirmed for tuesday",
    "sent the updated deck",
    "looks good to ship",
    "will review by noon",
    "shared access link",
    "thanks for the heads up",
    "merged into release",
    "scheduled the sync",
)

MD_FORM_VALUES: tuple[str, ...] = (
    "prod-cluster-2",
    "eu-central-1",
    "webhook-v4",
    "eng-platform",
    "team-core",
    "sla-gold",
    "retention-90d",
    "audit-strict",
    "sync-hourly",
    "alert-pager",
)


def _assert_disjoint_pools() -> None:
    forbidden = {s.lower() for s in SM_OOD_STRINGS}
    forbidden.update(e.lower() for e in ARENA_NORTHSTAR_EMAILS)
    forbidden.update(p.name.lower() for p in ARENA_NORTHSTAR_CATALOG)
    forbidden.update(p.sku.lower() for p in ARENA_NORTHSTAR_CATALOG)

    all_md = (
        MD_TICKET_TITLES
        + MD_COMMENTS
        + MD_CITIES
        + MD_ROOMS
        + MD_EMAILS
        + MD_DIRECTORY_ITEMS
        + MD_FILES
        + MD_RENAME_TARGETS
        + MD_SENDERS
        + MD_REPLIES
        + MD_FORM_VALUES
    )
    overlap = {s.lower() for s in all_md} & forbidden
    assert not overlap, f"MD entity pools overlap forbidden holdout/Arena strings: {overlap}"


_assert_disjoint_pools()


@dataclass
class MdEpisodeSpec:
    """Declarative specification for a single Playwright 960x576 md episode."""

    episode_id: str
    split: str  # "train" | "val"
    pillar: str  # "pillar2_web" | "pillar3_game"
    task_family: str
    theme: str
    seed: int
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "split": self.split,
            "pillar": self.pillar,
            "task_family": self.task_family,
            "theme": self.theme,
            "seed": self.seed,
            "params": self.params,
        }


__all__ = [
    "MD_ACTION_DIM",
    "MD_ACTION_TYPES",
    "MD_CITIES",
    "MD_COMMENTS",
    "MD_DIRECTORY_ITEMS",
    "MD_EMAILS",
    "MD_FILES",
    "MD_FORM_VALUES",
    "MD_GAME_FAMILIES",
    "MD_HEIGHT",
    "MD_KEY_VOCAB",
    "MD_PREV_ACTIONS_LEN",
    "MD_RENAME_TARGETS",
    "MD_REPLIES",
    "MD_ROOMS",
    "MD_SCHEMA_VERSION",
    "MD_SEED_BASES",
    "MD_SENDERS",
    "MD_SPLITS",
    "MD_TICKET_TITLES",
    "MD_TXT_MAX_LEN",
    "MD_WEB_FAMILIES",
    "MD_WEB_THEMES",
    "MD_WIDTH",
    "MdEpisodeSpec",
    "SmAction",
    "SmValidAction",
    "build_prev_actions_list",
    "horizon_bucket",
]
