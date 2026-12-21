"""Fast, self-contained CPU test suite for NVIDIA NOCA standalone VM support.

Covers:
  1. LetterboxTransform forward + inverse round-trips (960x576, 1920x1080, portrait, bar clamping).
  2. NocaComputerClient + NocaTerminalClient over real local HTTP & HTTPS/TLS (CA cert, Bearer auth,
     inline base64 + artifact_id fetch, POST /actions 1-RTT final_successor, strict wire schemas,
     structured NocaAPIError parsing).
  3. NocaVMEnv full ArenaEnv compliance, all 6 actions, clear_before_type, scroll-at-last-click,
     stale state_id & visual_focus_precondition_failed retry, graceful rejection handling,
     letterbox/un-letterbox end-to-end coordinates, episode_metrics, and video frame rendering.
  4. scripts/run_noca_vm.py CLI arg parsing, --health-check, and --dummy end-to-end run.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import io
import ipaddress
import json
import shutil
import ssl
import subprocess
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from unjev.arena.agent import DummyArenaAgent
from unjev.arena.runner import run_episode
from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH, ArenaAction, ArenaEnv, ArenaObs, VideoRenderConfig
from unjev.arena.video import compose_step_frame, render_episode_video
from unjev.sm_env.schema import (
    LetterboxTransform,
    compute_letterbox_transform,
    letterbox_image,
)
from unjev.vm_env import (
    NocaAPIError,
    NocaComputerClient,
    NocaConnectionError,
    NocaTaskSpec,
    NocaTerminalClient,
    NocaVMEnv,
    load_noca_tasks,
    resolve_noca_token,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_noca_vm  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: Ephemeral TLS certs + Real local HTTP/HTTPS Mock NOCA Server
# ---------------------------------------------------------------------------
def _make_png_bytes(width: int, height: int, rgb: tuple[int, int, int] = (40, 90, 160)) -> bytes:
    im = Image.new("RGB", (width, height), rgb)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _generate_test_ca_and_server_certs(cert_dir: Path) -> tuple[Path, Path, Path]:
    """Generate an ephemeral self-signed CA + 127.0.0.1 server cert/key in `cert_dir`."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = dt.datetime.now(dt.timezone.utc)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "unjev-test-noca-ca")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=False,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )

    srv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    srv_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(srv_name)
        .issuer_name(ca_name)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(srv_key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=True,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                    x509.DNSName("localhost"),
                ]
            ),
            critical=False,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )

    ca_path = cert_dir / "ca.crt"
    srv_cert_path = cert_dir / "server.crt"
    srv_key_path = cert_dir / "server.key"

    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    srv_cert_path.write_bytes(srv_cert.public_bytes(serialization.Encoding.PEM))
    srv_key_path.write_bytes(
        srv_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return ca_path, srv_cert_path, srv_key_path


class _MockNocaServer:
    """In-process real HTTP/HTTPS mock implementing NOCA computer_controller + terminal_controller."""

    def __init__(
        self,
        *,
        token: str = "test-secret-token-123",
        width: int = 1920,
        height: int = 1080,
        use_artifact: bool = False,
        tls_cert: tuple[Path, Path] | None = None,
    ) -> None:
        self.token = token
        self.width = width
        self.height = height
        self.use_artifact = use_artifact
        self.state_counter = 0
        self.txn_counter = 0
        self.artifacts: dict[str, bytes] = {}
        self.recorded_actions: list[dict[str, Any]] = []
        self.recorded_commands: list[dict[str, Any]] = []
        self.recorded_headers: list[dict[str, str]] = []
        self.action_fault_queue: list[tuple[str, Any]] = []
        self.command_rc: int = 0
        self.command_output: str = "PASS\n"
        self.tamper_sha256: bool = False

        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return None

            def _send_json(self, status: int, body: dict[str, Any], req_id: str = "req_test_0001") -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("X-Request-Id", req_id)
                self.end_headers()
                self.wfile.write(raw)

            def _check_auth(self) -> bool:
                auth = self.headers.get("Authorization", "")
                if not auth.startswith("Bearer "):
                    self._send_json(
                        401,
                        {
                            "ok": False,
                            "request_id": "req_auth_fail",
                            "error": {
                                "code": "authentication_required",
                                "message": "bearer authentication is required",
                                "retryable": False,
                                "details": {},
                            },
                        },
                        req_id="req_auth_fail",
                    )
                    return False
                if auth[len("Bearer ") :].strip() != server_ref.token:
                    self._send_json(
                        401,
                        {
                            "ok": False,
                            "request_id": "req_bad_tok",
                            "error": {
                                "code": "invalid_bearer",
                                "message": "bearer authentication failed",
                                "retryable": False,
                                "details": {},
                            },
                        },
                        req_id="req_bad_tok",
                    )
                    return False
                return True

            def _make_geometry(self) -> dict[str, Any]:
                w, h = server_ref.width, server_ref.height
                return {
                    "image_width_px": w,
                    "image_height_px": h,
                    "capture_origin_desktop_px": {"x": 0, "y": 0},
                    "capture_bounds_desktop_px": {"x": 0, "y": 0, "width": w, "height": h},
                    "display_scale": 1.0,
                    "capture_to_desktop_transform": {
                        "a": 1.0,
                        "b": 0.0,
                        "c": 0.0,
                        "d": 1.0,
                        "tx": 0.0,
                        "ty": 0.0,
                    },
                    "rounding_rule": "nearest_half_away_from_zero",
                }

            def _make_image_payload(self, rgb: tuple[int, int, int]) -> dict[str, Any]:
                raw = _make_png_bytes(server_ref.width, server_ref.height, rgb)
                sha = hashlib.sha256(raw).hexdigest()
                if server_ref.tamper_sha256:
                    sha = "0" * 64
                if server_ref.use_artifact:
                    aid = f"artifact_{server_ref.state_counter:06d}"
                    server_ref.artifacts[aid] = raw
                    return {
                        "disposition": "artifact",
                        "artifact_id": aid,
                        "kind": "screenshot",
                        "media_type": "image/png",
                        "decoded_bytes": len(raw),
                        "sha256": sha,
                        "expires_at": "2026-12-20T23:59:59.000Z",
                    }
                return {
                    "disposition": "inline",
                    "media_type": "image/png",
                    "base64": base64.b64encode(raw).decode("ascii"),
                    "decoded_bytes": len(raw),
                    "sha256": sha,
                }

            def do_GET(self) -> None:
                if not self._check_auth():
                    return
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path

                if path == "/health/live":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "request_id": "req_live_0001",
                            "data": {
                                "status": "live",
                                "service_instance_id": "svc_test_0001",
                                "started_at": "2026-12-20T00:00:00.000Z",
                                "process_uptime_ms": 1234,
                            },
                            "warnings": [],
                        },
                    )
                    return

                if path == "/health/ready":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "request_id": "req_ready_0001",
                            "data": {
                                "ready": True,
                                "service_instance_id": "svc_test_0001",
                                "checked_at": "2026-12-20T00:00:01.000Z",
                                "components": [
                                    {
                                        "name": "visual",
                                        "status": "ready",
                                        "checked_at": "2026-12-20T00:00:01.000Z",
                                    }
                                ],
                                "cleanup_unknown": False,
                            },
                            "warnings": [],
                        },
                    )
                    return

                if path == "/health":
                    # Terminal controller health
                    self._send_json(200, {"status": "healthy", "version": "1.0.0"})
                    return

                if path == "/screenshot/capabilities":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "request_id": "req_caps_0001",
                            "data": {
                                "capture_backends": ["pillow_xcb"],
                                "input_pointer_backends": ["xlib_xtest"],
                                "input_keyboard_backends": ["xlib_xtest"],
                                "supported_capture_roots": ["desktop", "display", "window"],
                                "system_cursor_included_by_default": True,
                                "visual_state_ttl_ms": 30000,
                                "max_visual_states": 32,
                                "max_visual_bytes": 67108864,
                                "max_inline_image_bytes": 16777216,
                                "max_derived_width": 4096,
                                "max_derived_height": 4096,
                                "supported_image_media_types": ["image/png", "image/jpeg"],
                                "coordinate_spaces": ["capture_px", "desktop_px"],
                                "rounding_rule": "nearest_half_away_from_zero",
                            },
                            "warnings": [],
                        },
                    )
                    return

                if path == "/screenshot/screen":
                    w, h = server_ref.width, server_ref.height
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "request_id": "req_scr_0001",
                            "data": {
                                "virtual_screen_bounds_desktop_px": {"x": 0, "y": 0, "width": w, "height": h},
                                "displays": [
                                    {
                                        "display_id": "disp-0",
                                        "bounds_desktop_px": {"x": 0, "y": 0, "width": w, "height": h},
                                        "scale": 1.0,
                                        "primary": True,
                                    }
                                ],
                                "coordinate_unit": "desktop_px",
                            },
                            "warnings": [],
                        },
                    )
                    return

                if path == "/screenshot/":
                    server_ref.state_counter += 1
                    sid = f"state_{server_ref.state_counter:08d}"
                    c = (server_ref.state_counter * 31) % 220
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "request_id": f"req_shot_{server_ref.state_counter:04d}",
                            "data": {
                                "state": {
                                    "header": {
                                        "state_id": sid,
                                        "lane": "visual",
                                        "root_id": "root_desktop_01",
                                        "root_generation": 1,
                                        "resource_key": "desktop:display-1",
                                        "resource_epoch": server_ref.state_counter,
                                        "created_at": "2026-12-20T00:00:01.000Z",
                                        "expires_at": "2026-12-20T00:00:31.000Z",
                                        "service_instance_id": "svc_test_0001",
                                    },
                                    "image": self._make_image_payload((c, 80, 140)),
                                    "geometry": self._make_geometry(),
                                    "capture_backend": "pillow_xcb",
                                    "cursor": {
                                        "system_cursor_included": True,
                                        "composition_confirmed": True,
                                    },
                                }
                            },
                            "warnings": [],
                        },
                    )
                    return

                if path.startswith("/artifacts/"):
                    aid = urllib.parse.unquote(path[len("/artifacts/") :])
                    blob = server_ref.artifacts.get(aid)
                    if blob is None:
                        self._send_json(
                            404,
                            {
                                "ok": False,
                                "request_id": "req_art_404",
                                "error": {
                                    "code": "artifact_not_found",
                                    "message": "The requested artifact was not found.",
                                    "retryable": False,
                                    "details": {"artifact_id": aid},
                                },
                            },
                        )
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(blob)))
                    self.send_header("X-Request-Id", "req_art_ok")
                    self.end_headers()
                    self.wfile.write(blob)
                    return

                self._send_json(
                    404,
                    {
                        "ok": False,
                        "request_id": "req_404",
                        "error": {
                            "code": "invalid_request",
                            "message": f"Unknown route {path}",
                            "retryable": False,
                            "details": {"reason": "not_found"},
                        },
                    },
                )

            def do_POST(self) -> None:
                if not self._check_auth():
                    return
                ctype = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                if ctype != "application/json":
                    self._send_json(
                        415,
                        {
                            "ok": False,
                            "request_id": "req_415",
                            "error": {
                                "code": "unsupported_media_type",
                                "message": "This route accepts only application/json.",
                                "retryable": False,
                                "details": {
                                    "received_media_type": ctype or "missing",
                                    "accepted_media_types": ["application/json"],
                                },
                            },
                        },
                    )
                    return

                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path

                if path == "/command/execute":
                    server_ref.recorded_commands.append(body)
                    self._send_json(
                        200,
                        {
                            "success": server_ref.command_rc == 0,
                            "output": server_ref.command_output,
                            "error": None if server_ref.command_rc == 0 else "command failed",
                            "return_code": server_ref.command_rc,
                            "working_directory": body.get("working_directory") or "/home/ubuntu",
                        },
                    )
                    return

                if path == "/actions":
                    server_ref.recorded_headers.append({k.lower(): v for k, v in self.headers.items()})
                    server_ref.recorded_actions.append(body)

                    if server_ref.action_fault_queue:
                        kind, spec = server_ref.action_fault_queue.pop(0)
                        if kind == "http_error":
                            status, code, msg, retryable = spec
                            self._send_json(
                                status,
                                {
                                    "ok": False,
                                    "request_id": "req_fault_http",
                                    "error": {
                                        "code": code,
                                        "message": msg,
                                        "retryable": retryable,
                                        "details": {"reason": code},
                                    },
                                },
                                req_id="req_fault_http",
                            )
                            return
                        if kind == "refused_200":
                            code, msg = spec
                            server_ref.txn_counter += 1
                            self._send_json(
                                200,
                                {
                                    "ok": True,
                                    "request_id": f"req_ref_{server_ref.txn_counter:04d}",
                                    "data": {
                                        "transaction_id": f"txn_ref_{server_ref.txn_counter:06d}",
                                        "base_state_id": body["state_id"],
                                        "lane": "visual",
                                        "replayed_result": False,
                                        "admitted_at": "2026-12-20T00:00:01.000Z",
                                        "completed_at": "2026-12-20T00:00:01.010Z",
                                        "results": [
                                            {
                                                "index": 0,
                                                "action": body["actions"][0]["action"],
                                                "admitted": True,
                                                "grounded": True,
                                                "dispatched": False,
                                                "execution": {
                                                    "lane": "visual",
                                                    "path": "x11",
                                                    "provider": "xlib_xtest",
                                                    "status": "refused",
                                                    "native_call_started": False,
                                                    "native_call_returned": False,
                                                    "provider_accepted": False,
                                                    "system_pointer_moved": False,
                                                },
                                                "verification": {
                                                    "trigger": "not_requested",
                                                    "status": "not_requested",
                                                    "baseline_state_ids": [body["state_id"]],
                                                    "evidence_state_ids": [],
                                                    "evidence": [],
                                                    "preexisting": False,
                                                },
                                                "cleanup": {
                                                    "status": "not_needed",
                                                    "released_buttons": [],
                                                    "released_keys": [],
                                                    "attempted": False,
                                                },
                                                "resource_epochs": [],
                                                "error": {
                                                    "code": code,
                                                    "message": msg,
                                                    "retryable": False,
                                                    "details": {},
                                                },
                                            }
                                        ],
                                        "resource_epochs": [
                                            {
                                                "resource_key": "desktop:display-1",
                                                "mode": "write",
                                                "before": 1,
                                                "after": 1,
                                                "mutation_dispatched": False,
                                            }
                                        ],
                                        "stopped_after": 0,
                                    },
                                    "warnings": [],
                                },
                            )
                            return

                    server_ref.txn_counter += 1
                    server_ref.state_counter += 1
                    new_sid = f"state_{server_ref.state_counter:08d}"
                    c = (server_ref.state_counter * 47) % 220
                    results = [
                        {
                            "index": idx,
                            "action": act["action"],
                            "admitted": True,
                            "grounded": True,
                            "dispatched": True,
                            "execution": {
                                "lane": "visual",
                                "path": "x11",
                                "provider": "xlib_xtest",
                                "status": "dispatched",
                                "native_call_started": True,
                                "native_call_returned": True,
                                "provider_accepted": True,
                                "system_pointer_moved": act["action"] in ("click", "scroll"),
                            },
                            "verification": {
                                "trigger": "not_requested",
                                "status": "not_requested",
                                "baseline_state_ids": [body["state_id"]],
                                "evidence_state_ids": [],
                                "evidence": [],
                                "preexisting": False,
                            },
                            "cleanup": {
                                "status": "not_needed",
                                "released_buttons": [],
                                "released_keys": [],
                                "attempted": False,
                            },
                            "resource_epochs": [],
                        }
                        for idx, act in enumerate(body["actions"])
                    ]
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "request_id": f"req_act_{server_ref.txn_counter:04d}",
                            "data": {
                                "transaction_id": f"txn_act_{server_ref.txn_counter:06d}",
                                "base_state_id": body["state_id"],
                                "lane": "visual",
                                "replayed_result": False,
                                "admitted_at": "2026-12-20T00:00:01.000Z",
                                "completed_at": "2026-12-20T00:00:01.020Z",
                                "results": results,
                                "final_successor_state_id": new_sid,
                                "final_successor": {
                                    "state_id": new_sid,
                                    "lane": "visual",
                                    "created_at": "2026-12-20T00:00:01.020Z",
                                    "predecessor_state_id": body["state_id"],
                                    "visual": {
                                        "image": self._make_image_payload((100, c, 70)),
                                        "geometry": self._make_geometry(),
                                        "cursor": {
                                            "system_cursor_included": True,
                                            "composition_confirmed": True,
                                        },
                                        "diff": {
                                            "status": "not_requested",
                                            "geometry_changed": False,
                                            "changed_regions": [],
                                        },
                                    },
                                },
                                "resource_epochs": [
                                    {
                                        "resource_key": "desktop:display-1",
                                        "mode": "write",
                                        "before": server_ref.state_counter - 1,
                                        "after": server_ref.state_counter,
                                        "mutation_dispatched": True,
                                    }
                                ],
                                "stopped_after": len(results) - 1,
                            },
                            "warnings": [],
                        },
                    )
                    return

                self._send_json(
                    404,
                    {
                        "ok": False,
                        "request_id": "req_post_404",
                        "error": {
                            "code": "invalid_request",
                            "message": f"Unknown route {path}",
                            "retryable": False,
                            "details": {"reason": "not_found"},
                        },
                    },
                )

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.scheme = "http"
        if tls_cert is not None:
            cert_file, key_file = tls_cert
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
            self._httpd.socket = ctx.wrap_socket(self._httpd.socket, server_side=True)
            self.scheme = "https"

        self.port = int(self._httpd.server_address[1])
        self.url = f"{self.scheme}://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)

    def __enter__(self) -> "_MockNocaServer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 1. LetterboxTransform Forward + Inverse Round-Trip Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "orig_w,orig_h",
    [
        (960, 576),   # native 5:3 identity
        (1920, 1080), # 16:9 vertical letterbox bars
        (1280, 720),  # 16:9 vertical letterbox bars
        (600, 1200),  # portrait horizontal letterbox bars
        (2560, 1080), # ultrawide vertical letterbox bars
    ],
)
def test_letterbox_transform_roundtrip_px_and_norm(orig_w: int, orig_h: int) -> None:
    tf = compute_letterbox_transform(orig_w, orig_h, target_w=960, target_h=576)

    for ux, uy in ((0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.25, 0.75), (0.83, 0.12)):
        nx, ny = tf.map_point_norm(ux, uy)
        rx, ry = tf.unmap_point_norm(nx, ny, clamp=True)
        assert rx == pytest.approx(ux, abs=1e-6)
        assert ry == pytest.approx(uy, abs=1e-6)

        px = ux * orig_w
        py = uy * orig_h
        mnx, mny = tf.map_point_px(px, py)
        rpx, rpy = tf.unmap_point_px(mnx * tf.target_w, mny * tf.target_h, clamp=True)
        assert rpx == pytest.approx(px, abs=1e-5)
        assert rpy == pytest.approx(py, abs=1e-5)


def test_letterbox_unmap_bar_clamping() -> None:
    # 1920x1080 -> 960x576: scale=0.5, resized=960x540, pad_x=0, pad_y=18
    tf_wide = compute_letterbox_transform(1920, 1080, target_w=960, target_h=576)
    assert tf_wide.pad_y == pytest.approx(18.0)

    # Top padding bar (canvas_y=5 < 18)
    assert tf_wide.unmap_point_px(480.0, 5.0, clamp=True) == pytest.approx((960.0, 0.0))
    ux_unclamped, uy_unclamped = tf_wide.unmap_point_px(480.0, 5.0, clamp=False)
    assert ux_unclamped == pytest.approx(960.0)
    assert uy_unclamped == pytest.approx(-26.0)

    # Bottom padding bar (canvas_y=570 > 558)
    assert tf_wide.unmap_point_norm(0.5, 570.0 / 576.0, clamp=True) == pytest.approx((0.5, 1.0))
    _, ny_unclamped = tf_wide.unmap_point_norm(0.5, 570.0 / 576.0, clamp=False)
    assert ny_unclamped > 1.0

    # Portrait 600x1200 -> 960x576: horizontal bars on left/right (pad_x > 0, pad_y = 0)
    tf_port = compute_letterbox_transform(600, 1200, target_w=960, target_h=576)
    assert tf_port.pad_x > 0.0 and tf_port.pad_y == pytest.approx(0.0)
    assert tf_port.unmap_point_norm(0.0, 0.5, clamp=True) == pytest.approx((0.0, 0.5))
    assert tf_port.unmap_point_norm(1.0, 0.5, clamp=True) == pytest.approx((1.0, 0.5))
    nx_left, _ = tf_port.unmap_point_norm(0.0, 0.5, clamp=False)
    assert nx_left < 0.0


# ---------------------------------------------------------------------------
# 2. NocaComputerClient + NocaTerminalClient over Real HTTPS/TLS & HTTP
# ---------------------------------------------------------------------------
def test_token_resolution_from_file_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOCA_VM_TOKEN", raising=False)
    monkeypatch.delenv("NOCA_VM_TOKEN_FILE", raising=False)

    # Supports NOCA `<token>\t<scopes>` format and skips comment/blank lines
    tf = tmp_path / "token"
    tf.write_text("\n# comment\nmy-secret-tok\tcomputer.observe.visual,computer.act.visual\n", encoding="utf-8")
    assert resolve_noca_token(token_file=tf) == "my-secret-tok"

    monkeypatch.setenv("NOCA_VM_TOKEN_FILE", str(tf))
    assert resolve_noca_token() == "my-secret-tok"

    monkeypatch.setenv("NOCA_VM_TOKEN", "env-override-tok")
    assert resolve_noca_token() == "env-override-tok"
    # Explicit token_file MUST take precedence over NOCA_VM_TOKEN env var
    assert resolve_noca_token(token_file=tf) == "my-secret-tok"
    # Explicit token takes highest precedence over both explicit token_file and env
    assert resolve_noca_token(token="explicit-tok", token_file=tf) == "explicit-tok"
    assert resolve_noca_token(token="explicit-tok") == "explicit-tok"


def test_noca_clients_https_tls_ca_auth_and_inline_artifact(tmp_path: Path) -> None:
    ca_path, srv_cert, srv_key = _generate_test_ca_and_server_certs(tmp_path)
    tok_file = tmp_path / "token"
    tok_file.write_text("tls-token-xyz\n", encoding="utf-8")

    with _MockNocaServer(
        token="tls-token-xyz",
        width=960,
        height=576,
        use_artifact=False,
        tls_cert=(srv_cert, srv_key),
    ) as srv:
        # 1. Verified HTTPS with matching CA cert + token_file
        with NocaComputerClient(srv.url, token_file=tok_file, ca_cert=ca_path) as client:
            live = client.health_live()
            assert live["status"] == "live"
            ready = client.health_ready()
            assert ready["ready"] is True
            caps = client.capabilities()
            assert "pillow_xcb" in caps["capture_backends"]
            screen = client.screen_info()
            assert screen["virtual_screen_bounds_desktop_px"]["width"] == 960

            # Inline base64 screenshot
            shot = client.screenshot()
            assert shot.state_id == "state_00000001"
            assert shot.width == 960 and shot.height == 576
            assert shot.image.size == (960, 576)

            # 1-RTT POST /actions returning final_successor
            outcome = client.click(shot.state_id, 120.0, 240.0, idempotency_key="idem-click-1")
            assert outcome.all_dispatched is True
            assert outcome.final_successor_state_id == "state_00000002"
            assert outcome.final_successor is not None
            assert outcome.final_successor.state_id == "state_00000002"
            assert outcome.final_successor.image.size == (960, 576)

            # Verify exact strict wire format sent to server
            sent = srv.recorded_actions[-1]
            assert sent["state_id"] == "state_00000001"
            assert sent["idempotency_key"] == "idem-click-1"
            assert sent["deadline_ms"] == 30000
            assert "run_id" not in sent and "expect" not in sent
            assert sent["actions"] == [
                {
                    "action": "click",
                    "target": {"point": {"space": "capture_px", "x": 120.0, "y": 240.0}},
                    "button": "left",
                    "count": 1,
                    "interval_ms": 100,
                }
            ]
            assert srv.recorded_headers[-1]["content-type"] == "application/json"

            # Artifact disposition fallback (both screenshot and 1-RTT successor)
            srv.use_artifact = True
            art_shot = client.screenshot()
            assert art_shot.image.size == (960, 576)
            assert len(srv.artifacts) >= 1

            art_out = client.type_text(art_shot.state_id, "hello")
            assert art_out.all_dispatched and art_out.final_successor is not None
            assert art_out.final_successor.image.size == (960, 576)

            # Tampered sha256 rejected
            srv.tamper_sha256 = True
            with pytest.raises(NocaAPIError) as exc_info:
                client.screenshot()
            assert exc_info.value.error_code == "invalid_screenshot"
            srv.tamper_sha256 = False

        # 2. Terminal client over verified HTTPS
        with NocaTerminalClient(srv.url, token_file=tok_file, ca_cert=ca_path) as term:
            assert term.health()["status"] == "healthy"
            res = term.execute_command("echo ok", working_directory="/tmp")
            assert res.success is True and res.return_code == 0 and "PASS" in res.output
            assert srv.recorded_commands[-1]["command"] == "echo ok"
            assert srv.recorded_commands[-1]["working_directory"] == "/tmp"

        # 3. Missing CA fails TLS verification; insecure=True bypasses
        with NocaComputerClient(srv.url, token="tls-token-xyz") as strict_client:
            with pytest.raises(NocaConnectionError) as tls_exc:
                strict_client.capabilities()
            assert tls_exc.value.error_code == "tls_error"

        with NocaComputerClient(srv.url, token="tls-token-xyz", insecure=True) as insecure_client:
            assert "pillow_xcb" in insecure_client.capabilities()["capture_backends"]

        # 4. Wrong Bearer token raises structured NocaAPIError
        with NocaComputerClient(srv.url, token="wrong-token", ca_cert=ca_path) as bad_auth:
            with pytest.raises(NocaAPIError) as auth_exc:
                bad_auth.capabilities()
            assert auth_exc.value.status_code == 401
            assert auth_exc.value.error_code == "invalid_bearer"
            assert auth_exc.value.retryable is False
            assert auth_exc.value.request_id == "req_bad_tok"


# ---------------------------------------------------------------------------
# 3. NocaVMEnv Full ArenaEnv Compliance, All 6 Actions, Retries & Video Smoke
# ---------------------------------------------------------------------------
def test_noca_vm_env_protocol_all_actions_and_letterbox_unmap() -> None:
    slept: list[float] = []
    with _MockNocaServer(width=1920, height=1080) as srv:
        client = NocaComputerClient(srv.url, token=srv.token)
        term = NocaTerminalClient(srv.url, token=srv.token)
        task = NocaTaskSpec(
            task_id="desktop_flow",
            instruction="Search for 'Cedar Desk Lamp' and press enter.",
            max_steps=12,
            reset_cmd="echo reset-env",
            check_cmd="echo verify-env",
            reset_settle_seconds=0.1,
        )
        env = NocaVMEnv(
            client=client,
            task=task,
            terminal_client=term,
            wait_seconds=0.5,
            scroll_amount=5,
            clear_before_type=True,
            sleep_fn=slept.append,
        )
        assert isinstance(env, ArenaEnv)

        obs = env.reset(seed=0)
        assert isinstance(obs, ArenaObs)
        assert obs.image_rgb.shape == (ARENA_HEIGHT, ARENA_WIDTH, 3)
        assert obs.image_rgb.dtype == np.uint8
        assert obs.instruction == task.instruction
        # Top row must be letterbox background color (15, 20, 30) for 1920x1080 -> 960x576
        assert tuple(obs.image_rgb[0, 0].tolist()) == (15, 20, 30)
        assert srv.recorded_commands[-1]["command"] == "echo reset-env"
        assert slept == [0.1]

        # 1) SCROLL before any click -> targets capture center
        obs, done, info = env.step(ArenaAction(type="scroll", scroll_dy=1.0))
        assert not done and info["legal"] and info["hit"]
        act_scroll0 = srv.recorded_actions[-1]["actions"][0]
        assert act_scroll0["action"] == "scroll"
        assert act_scroll0["direction"] == "down"
        assert act_scroll0["amount"] == 5
        assert act_scroll0["target"]["point"]["space"] == "capture_px"
        assert act_scroll0["target"]["point"]["x"] == pytest.approx(959.5, abs=1.0)
        assert act_scroll0["target"]["point"]["y"] == pytest.approx(539.5, abs=1.0)

        # 2) CLICK at canvas center (0.5, 0.5) -> maps to capture_px (960.0, 540.0)
        obs, done, info = env.step(ArenaAction(type="click", x=0.5, y=0.5))
        assert not done and info["legal"] and info["used_successor"] is True
        act_click = srv.recorded_actions[-1]["actions"][0]
        assert act_click["action"] == "click"
        assert act_click["button"] == "left"
        assert act_click["target"]["point"] == {"space": "capture_px", "x": 960.0, "y": 540.0}

        # 3) CLICK in bottom-right letterbox bar (1.0, 1.0) -> clamped inside half-open [0, 1919]x[0, 1079]
        obs, done, info = env.step(ArenaAction(type="click", x=1.0, y=1.0))
        assert not done and info["legal"]
        act_edge = srv.recorded_actions[-1]["actions"][0]
        assert act_edge["target"]["point"] == {"space": "capture_px", "x": 1919.0, "y": 1079.0}

        # 4) SCROLL UP after click -> scrolls at last clicked capture_px!
        obs, done, info = env.step(ArenaAction(type="scroll", scroll_dy=-0.6))
        assert not done and info["legal"]
        act_scroll1 = srv.recorded_actions[-1]["actions"][0]
        assert act_scroll1["direction"] == "up"
        assert act_scroll1["amount"] == 3
        assert act_scroll1["target"]["point"] == {"space": "capture_px", "x": 1919.0, "y": 1079.0}

        # 5) TYPE with clear_before_type=True -> atomic 3-action batch [Ctrl+A, Backspace, TypeText]
        obs, done, info = env.step(ArenaAction(type="type", text="Cedar Desk Lamp"))
        assert not done and info["legal"]
        batch = srv.recorded_actions[-1]["actions"]
        assert [a["action"] for a in batch] == ["hotkey", "key_press", "type_text"]
        assert batch[0]["keys"] == ["control", "a"] and batch[0]["target"] == {"focused": True}
        assert batch[1]["key"] == "backspace" and batch[1]["target"] == {"focused": True}
        assert batch[2]["text"] == "Cedar Desk Lamp" and batch[2]["replace"] is False

        # 6) KEY enter + KEY back (Alt+Left hotkey)
        obs, done, info = env.step(ArenaAction(type="key", key="enter"))
        assert not done and info["legal"]
        assert srv.recorded_actions[-1]["actions"][0]["action"] == "key_press"
        assert srv.recorded_actions[-1]["actions"][0]["key"] == "enter"

        obs, done, info = env.step(ArenaAction(type="key", key="back"))
        assert not done and info["legal"]
        assert srv.recorded_actions[-1]["actions"][0]["action"] == "hotkey"
        assert srv.recorded_actions[-1]["actions"][0]["keys"] == ["alt", "left"]

        # 7) WAIT -> sleeps and captures fresh screenshot without POST /actions
        prev_action_count = len(srv.recorded_actions)
        obs, done, info = env.step(ArenaAction(type="wait"))
        assert not done and info["legal"]
        assert len(srv.recorded_actions) == prev_action_count
        assert slept[-1] == pytest.approx(0.5)

        # 8) DONE -> terminates & runs check_cmd via terminal_client
        obs, done, info = env.step(ArenaAction(type="done"))
        assert done is True and info["legal"] is True and info["hit"] is True
        assert srv.recorded_commands[-1]["command"] == "echo verify-env"

        metrics = env.episode_metrics()
        assert metrics["success"] is True
        assert metrics["check_evaluated"] is True and metrics["check_passed"] is True
        assert metrics["done_called"] is True
        assert metrics["letterboxed"] is True
        assert metrics["vm_width"] == 1920 and metrics["vm_height"] == 1080
        assert metrics["rejected_actions"] == 0
        assert metrics["wait_steps"] == 1
        env.close()


def test_noca_vm_env_stale_retry_and_graceful_rejection() -> None:
    with _MockNocaServer(width=960, height=576) as srv:
        client = NocaComputerClient(srv.url, token=srv.token)
        env = NocaVMEnv(client=client, task="Click the button", max_stale_retries=1)
        obs = env.reset(seed=0)
        assert obs.image_rgb.shape == (576, 960, 3)

        # Case 1: HTTP 409 state_stale -> refreshes screenshot & succeeds on retry with NEW idempotency_key
        srv.action_fault_queue.append((
            "http_error",
            (409, "state_stale", "State epoch advanced", False),
        ))
        obs, done, info = env.step(ArenaAction(type="click", x=0.25, y=0.5))
        assert not done and info["legal"] is True and info["stale_retries"] == 1
        req_fail, req_ok = srv.recorded_actions[-2], srv.recorded_actions[-1]
        assert req_fail["state_id"] != req_ok["state_id"]
        assert req_fail["idempotency_key"] != req_ok["idempotency_key"]

        # Case 2: HTTP 200 refused with visual_focus_precondition_failed -> refreshes & retries once
        srv.action_fault_queue.append((
            "refused_200",
            ("visual_focus_precondition_failed", "Active window changed"),
        ))
        obs, done, info = env.step(ArenaAction(type="key", key="tab"))
        assert not done and info["legal"] is True and info["stale_retries"] == 1

        # Case 3: Non-refreshable rejection (policy_refused) -> NEVER crashes episode, recorded cleanly
        srv.action_fault_queue.append((
            "http_error",
            (403, "policy_refused", "Target blocked by policy", False),
        ))
        obs, done, info = env.step(ArenaAction(type="click", x=0.5, y=0.5))
        assert not done and info["legal"] is False and info["hit"] is False
        assert info["error_code"] == "policy_refused"

        metrics = env.episode_metrics()
        assert metrics["letterboxed"] is False
        assert metrics["stale_retries"] == 2
        assert metrics["rejected_actions"] == 1
        env.close()


def test_noca_vm_env_runner_and_video_smoke(tmp_path: Path) -> None:
    with _MockNocaServer(width=960, height=576) as srv:
        client = NocaComputerClient(srv.url, token=srv.token)
        task = NocaTaskSpec(
            task_id="video_smoke",
            instruction="Click center then finish.",
            max_steps=4,
            check_fn=lambda: True,
        )
        env = NocaVMEnv(client=client, task=task)

        seq = [
            ArenaAction(
                type="click",
                x=0.5,
                y=0.5,
                particle_xy=[(0.5, 0.5), (0.51, 0.49)],
                particle_scores=[0.9, 0.7],
                particle_types=["click", "click"],
                selected_particle=0,
            ),
            ArenaAction(type="done"),
        ]
        idx = {"i": 0}

        def _policy(_obs: ArenaObs, _rng: np.random.Generator) -> ArenaAction:
            act = seq[min(idx["i"], len(seq) - 1)]
            idx["i"] += 1
            return act

        agent = DummyArenaAgent(name="mock-noca-agent", policy_fn=_policy)
        ep = run_episode(env, agent, episode_id=task.task_id, seed=0, record_frames=True)
        assert ep.success is True
        assert ep.num_steps == 2
        assert ep.steps[0].frame_rgb.shape == (576, 960, 3)

        # Verify Arena video frame composition always works on CPU
        composed = compose_step_frame(
            ep.steps[0].frame_rgb,
            suite=ep.suite,
            step_idx=0,
            total_steps=ep.num_steps,
            action=ep.steps[0].action,
            instruction=ep.steps[0].instruction,
            legal=ep.steps[0].legal,
            hit=ep.steps[0].hit,
            badge=ep.steps[0].badge,
            hud_stats=ep.steps[0].hud_stats,
            config=VideoRenderConfig(show_particles=True, model_label="test"),
        )
        assert composed.size == (1280, 720)

        # If ffmpeg is installed, also smoke-test full MP4 export
        if shutil.which("ffmpeg"):
            mp4 = render_episode_video(
                ep,
                tmp_path / "noca_smoke.mp4",
                config=VideoRenderConfig(
                    fps=6,
                    step_duration_sec=0.25,
                    title_sec=0.25,
                    summary_sec=0.25,
                    show_particles=True,
                ),
            )
            assert mp4.is_file() and mp4.stat().st_size > 1024
        env.close()


# ---------------------------------------------------------------------------
# 4. Task Loader & CLI (`scripts/run_noca_vm.py`) Smoke Tests
# ---------------------------------------------------------------------------
def test_load_noca_tasks_json_and_jsonl(tmp_path: Path) -> None:
    jf = tmp_path / "tasks.json"
    jf.write_text(
        json.dumps(
            [
                {"task_id": "t1", "instruction": "Open Firefox", "max_steps": 10},
                {"task_id": "t2", "instruction": "Close window", "reset_cmd": "true", "check_cmd": "true"},
            ]
        ),
        encoding="utf-8",
    )
    t_json = load_noca_tasks(jf)
    assert len(t_json) == 2 and t_json[0].task_id == "t1" and t_json[1].check_cmd == "true"

    jlf = tmp_path / "tasks.jsonl"
    jlf.write_text(
        json.dumps({"instruction": "Step one"}) + "\n" + json.dumps({"id": "custom", "instruction": "Step two"}) + "\n",
        encoding="utf-8",
    )
    t_jsonl = load_noca_tasks(jlf)
    assert len(t_jsonl) == 2 and t_jsonl[1].task_id == "custom"


def test_cli_arg_parsing_and_health_check_and_dummy_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Verify full shared CLI flag contract parses cleanly
    ns = run_noca_vm.parse_args(
        [
            "--url", "https://127.0.0.1:8000",
            "--terminal-url", "https://127.0.0.1:8002",
            "--token-file", "/tmp/tok",
            "--ca-cert", "/tmp/ca.crt",
            "--run", "runs/unjev-md-9b-arm-a-2gpu-fed-8h",
            "--checkpoint", "latest",
            "--device", "cuda:0",
            "--instruction", "Click submit",
            "--max-steps", "15",
            "--k", "16",
            "--rerank", "critic",
            "--wait-seconds", "0.5",
            "--scroll-amount", "7",
            "--clear-before-type",
            "--save-video", "out.mp4",
            "--save-json", "out.json",
        ]
    )
    assert ns.url == "https://127.0.0.1:8000"
    assert ns.terminal_url == "https://127.0.0.1:8002"
    assert ns.max_steps == 15 and ns.k == 16 and ns.rerank == "critic"
    assert ns.wait_seconds == 0.5 and ns.scroll_amount == 7 and ns.clear_before_type is True

    # 2. Live HTTPS --health-check + --dummy episode end-to-end against local TLS mock server
    ca_path, srv_cert, srv_key = _generate_test_ca_and_server_certs(tmp_path)
    tok_file = tmp_path / "token"
    tok_file.write_text("cli-secret-token\n", encoding="utf-8")
    health_json = tmp_path / "health.json"
    run_json = tmp_path / "run.json"

    with _MockNocaServer(
        token="cli-secret-token",
        width=960,
        height=576,
        tls_cert=(srv_cert, srv_key),
    ) as srv:
        rc = run_noca_vm.main(
            [
                "--url", srv.url,
                "--terminal-url", srv.url,
                "--ca-cert", str(ca_path),
                "--token-file", str(tok_file),
                "--health-check",
                "--save-json", str(health_json),
            ]
        )
        assert rc == 0
        out_txt = capsys.readouterr().out
        assert "NOCA VM HEALTH CHECK: OK" in out_txt
        assert "960x576" in out_txt
        hdata = json.loads(health_json.read_text(encoding="utf-8"))
        assert hdata["ok"] is True and hdata["native_unjev_960x576"] is True
        assert hdata["terminal_health"]["status"] == "healthy"

        # Dummy episode run via CLI
        rc_run = run_noca_vm.main(
            [
                "--url", srv.url,
                "--ca-cert", str(ca_path),
                "--token-file", str(tok_file),
                "--dummy",
                "--instruction", "Click center of the screen",
                "--max-steps", "2",
                "--save-json", str(run_json),
            ]
        )
        assert rc_run == 0
        rdata = json.loads(run_json.read_text(encoding="utf-8"))
        assert rdata["schema_version"] == "unjev-noca-vm/1"
        assert rdata["num_episodes"] == 1
        assert len(rdata["episodes"][0]["steps"]) == 2


def test_noca_vm_env_edge_cases_empty_type_key_and_scroll_clamp() -> None:
    with _MockNocaServer(width=960, height=576) as srv:
        client = NocaComputerClient(srv.url, token=srv.token)
        env = NocaVMEnv(
            client=client,
            task="Edge-case test",
            clear_before_type=True,
            scroll_amount=50_000,  # exceeds NOCA max 10_000 -> must clamp cleanly
        )
        assert env.scroll_amount == 10_000
        env.reset(seed=0)

        # 1) clear_before_type=True + empty TYPE("") MUST NOT dispatch Ctrl+A / Backspace!
        _, done, info = env.step(ArenaAction(type="type", text=""))
        assert not done and info["legal"] is False and info["badge"] == "EMPTY TYPE"
        assert len(srv.recorded_actions) == 0

        # 2) KEY("<NONE>") and KEY("") MUST NOT dispatch "<none>" or Enter!
        for bad_key in ("<NONE>", "<none>", ""):
            _, done, info = env.step(ArenaAction(type="key", key=bad_key))
            assert not done and info["legal"] is False and info["badge"] == "EMPTY KEY"
        assert len(srv.recorded_actions) == 0

        # 3) Clamped scroll_amount=10_000 dispatches cleanly with valid NOCA amount
        _, done, info = env.step(ArenaAction(type="scroll", scroll_dy=1.0))
        assert not done and info["legal"] is True
        assert len(srv.recorded_actions) == 1
        assert srv.recorded_actions[0]["actions"][0]["amount"] == 10_000

        metrics = env.episode_metrics()
        assert metrics["rejected_actions"] == 4
        env.close()


def test_cli_max_steps_override_and_token_file_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks_file = tmp_path / "tasks.json"
    tasks_file.write_text(
        json.dumps(
            [
                {
                    "task_id": "shrink_cap",
                    "instruction": "Task with high max_steps",
                    "max_steps": 10,
                    "check_cmd": "echo check_ran",
                },
                {
                    "task_id": "expand_cap",
                    "instruction": "Task with low max_steps",
                    "max_steps": 2,
                    "check_cmd": "echo check_ran",
                },
            ]
        ),
        encoding="utf-8",
    )
    tok_file = tmp_path / "token"
    tok_file.write_text("file-token-wins\n", encoding="utf-8")
    # Set a WRONG token in NOCA_VM_TOKEN to verify --token-file takes precedence!
    monkeypatch.setenv("NOCA_VM_TOKEN", "wrong-env-token")

    with _MockNocaServer(token="file-token-wins", width=960, height=576) as srv:
        # 1) --max-steps 3 shrinks task(10) -> 3 AND expands task(2) -> 3, running check_cmd on both!
        out_3 = tmp_path / "out_3.json"
        rc = run_noca_vm.main(
            [
                "--url", srv.url,
                "--terminal-url", srv.url,
                "--token-file", str(tok_file),
                "--dummy",
                "--task-file", str(tasks_file),
                "--max-steps", "3",
                "--save-json", str(out_3),
            ]
        )
        assert rc == 0
        data = json.loads(out_3.read_text(encoding="utf-8"))
        assert data["num_episodes"] == 2
        for ep in data["episodes"]:
            assert ep["num_steps"] == 3
            assert ep["termination_reason"] == "max_steps"
            assert ep["metrics"]["check_evaluated"] is True
            assert ep["metrics"]["check_passed"] is True
            assert ep["success"] is True

        # 2) Direct run_episode(..., max_steps=2) on a task with max_steps=10 still evaluates check_fn
        #    and preserves runner.py's "max_steps" termination_reason
        client = NocaComputerClient(srv.url, token_file=tok_file)
        checked = {"called": False}

        def _check() -> bool:
            checked["called"] = True
            return True

        env = NocaVMEnv(
            client=client,
            task=NocaTaskSpec(task_id="early_cap", instruction="Do work", max_steps=10, check_fn=_check),
        )
        ep_early = run_episode(
            env,
            DummyArenaAgent(seed=0),
            episode_id="early_cap",
            seed=0,
            max_steps=2,
            record_frames=False,
        )
        assert ep_early.num_steps == 2
        assert checked["called"] is True
        assert ep_early.success is True
        assert ep_early.termination_reason == "max_steps"
        env.close()


def test_launch_script_unsafe_state_dir_guard_does_not_chmod(tmp_path: Path) -> None:
    launch_sh = REPO_ROOT / "scripts" / "launch_noca_vm.sh"
    if not launch_sh.is_file():
        pytest.skip("scripts/launch_noca_vm.sh not present")

    # 1) --state-dir /tmp must be rejected by the unsafe guard (never chmod error)
    proc_tmp = subprocess.run(
        ["bash", str(launch_sh), "--state-dir", "/tmp"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_tmp.returncode != 0
    assert "Refusing to mount unsafe --state-dir '/tmp'" in proc_tmp.stderr
    assert "chmod:" not in proc_tmp.stderr

    # 2) --state-dir $HOME must be rejected WITHOUT mutating directory permissions to 0700
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir(mode=0o755)
    fake_home.chmod(0o755)
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(fake_home)}
    proc_home = subprocess.run(
        ["bash", str(launch_sh), "--state-dir", str(fake_home)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_home.returncode != 0
    assert "Refusing to mount unsafe --state-dir" in proc_home.stderr
    assert (fake_home.stat().st_mode & 0o777) == 0o755


def test_noca_vm_env_post_action_delay_captures_settled_frame() -> None:
    slept: list[float] = []
    with _MockNocaServer(width=960, height=576) as srv:
        client = NocaComputerClient(srv.url, token=srv.token)
        env = NocaVMEnv(
            client=client,
            task="Click Applications",
            post_action_delay=0.25,
            sleep_fn=slept.append,
        )
        obs0 = env.reset(seed=0)
        assert obs0.meta["state_id"] == "state_00000001"
        assert slept == []

        # POST /actions returns state_00000002 as final_successor, then post_action_delay
        # sleeps 0.25s and captures fresh settled state_00000003.
        obs1, done, info = env.step(ArenaAction(type="click", x=0.1, y=0.04))
        assert not done and info["legal"] is True
        assert info["used_successor"] is False
        assert obs1.meta["state_id"] == "state_00000003"
        assert slept == [0.25]
        env.close()


def test_arena_agent_resolve_bundle_config_tolerates_unregistered_engine() -> None:
    from unjev.arena.agent import _resolve_bundle_config

    raw_cfg = {
        "schema_version": 1,
        "name": "test/particlestream-compat",
        "recipe": {"name": "unified_v20", "z_dim": 16, "num_particles": 64, "batch_size": 4},
        "engine": {
            "name": "particlestream",
            "args": {"stream_recipe": "stateful_unified_v20", "memory_component": None},
        },
        "components": {
            "generator": {
                "factory": "torch.nn:Linear",
                "args": {"in_features": 16, "out_features": 8},
                "inputs": {"input": "latent"},
            },
            "discriminator": {
                "factory": "torch.nn:Linear",
                "args": {"in_features": 8, "out_features": 1},
                "inputs": {"input": "candidate"},
            },
        },
        "adversarial": {"real": "batch.x", "fake": "generated"},
    }
    resolved = _resolve_bundle_config(raw_cfg)
    assert "generator" in resolved["components"]
    assert "discriminator" in resolved["components"]
    assert resolved["engine"]["name"] == "particlestream"
