"""Zero-extra-dependency HTTPS client for NVIDIA NOCA v0.0.1 standalone VM controllers.

Speaks the strict Pydantic/OpenAPI contracts of:
  - ``computer_controller`` (default ``https://127.0.0.1:8000``):
      * ``GET /health/live``, ``GET /health/ready``
      * ``GET /screenshot/capabilities``, ``GET /screenshot/screen``
      * ``GET /screenshot/`` (inline base64 or artifact reference)
      * ``GET /artifacts/{artifact_id}``
      * ``POST /actions`` (1-RTT action batch returning ``final_successor`` + ``final_successor_state_id``)
  - ``terminal_controller`` (optional, e.g. ``https://127.0.0.1:8002``):
      * ``GET /health``
      * ``POST /command/execute``

Uses only Python stdlib HTTP/TLS (``urllib.request`` + ``ssl``) and ``PIL.Image``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image

DEFAULT_NOCA_VM_URL: str = "https://127.0.0.1:8000"
DEFAULT_NOCA_TERMINAL_URL: str = "https://127.0.0.1:8002"

ENV_NOCA_VM_URL: str = "NOCA_VM_URL"
ENV_NOCA_TERMINAL_URL: str = "NOCA_TERMINAL_URL"
ENV_NOCA_VM_TOKEN: str = "NOCA_VM_TOKEN"
ENV_NOCA_VM_TOKEN_FILE: str = "NOCA_VM_TOKEN_FILE"
ENV_NOCA_VM_CA_CERT: str = "NOCA_VM_CA_CERT"

_MAX_IMAGE_BYTES: int = 96 * 1024 * 1024


class NocaAPIError(RuntimeError):
    """Structured error raised for NOCA controller HTTP/envelope/transport failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 0,
        error_code: str = "unknown_error",
        retryable: bool = False,
        details: Mapping[str, Any] | None = None,
        request_id: str | None = None,
        raw_body: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.error_code = str(error_code)
        self.message = str(message)
        self.retryable = bool(retryable)
        self.details: dict[str, Any] = dict(details or {})
        self.request_id = request_id
        self.raw_body = raw_body

    def __str__(self) -> str:
        rid = f" request_id={self.request_id}" if self.request_id else ""
        return (
            f"NocaAPIError(status={self.status_code}, code={self.error_code!r}, "
            f"retryable={self.retryable}{rid}): {self.message}"
        )


class NocaConnectionError(NocaAPIError):
    """Raised on network, TLS, or socket timeout failures talking to a NOCA controller."""


@dataclass(frozen=True)
class NocaScreenshot:
    """Decoded visual state returned by ``GET /screenshot/`` or ``POST /actions`` successor."""

    state_id: str
    image: Image.Image
    image_bytes: bytes
    media_type: str
    width: int
    height: int
    geometry: dict[str, Any]
    cursor: dict[str, Any] = field(default_factory=dict)
    header: dict[str, Any] = field(default_factory=dict)
    capture_backend: str = ""
    request_id: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NocaActionOutcome:
    """Parsed ``ActionTransactionData`` returned by ``POST /actions``."""

    transaction_id: str
    base_state_id: str
    lane: str
    results: list[dict[str, Any]]
    final_successor_state_id: str | None = None
    final_successor: NocaScreenshot | None = None
    warnings: list[dict[str, Any]] = field(default_factory=list)
    stopped_after: int = 0
    stop_reason: str | None = None
    request_id: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def all_dispatched(self) -> bool:
        return bool(self.results) and all(bool(item.get("dispatched")) for item in self.results)

    @property
    def any_dispatched(self) -> bool:
        return any(bool(item.get("dispatched")) for item in self.results)

    @property
    def first_error(self) -> dict[str, Any] | None:
        for item in self.results:
            err = item.get("error")
            if isinstance(err, Mapping):
                return dict(err)
        return None

    @property
    def first_error_code(self) -> str | None:
        err = self.first_error
        if err is None:
            return None
        code = err.get("code")
        return str(code) if code else None


@dataclass(frozen=True)
class NocaTerminalResult:
    """Parsed ``TerminalResponse`` returned by ``POST /command/execute``."""

    success: bool
    output: str
    error: str | None
    return_code: int | None
    working_directory: str | None
    raw: dict[str, Any] = field(default_factory=dict)


def _read_token_file(path: str | Path) -> str | None:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"NOCA bearer token file not found: {p}")
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Support both raw token lines and NOCA `<token>\t<scopes>` format.
        tok, _, _ = line.partition("\t")
        tok = tok.strip()
        if tok:
            return tok
    return None


def resolve_noca_token(
    token: str | None = None,
    token_file: str | Path | None = None,
) -> str | None:
    """Resolve bearer token with precedence: explicit token > explicit token_file > NOCA_VM_TOKEN > NOCA_VM_TOKEN_FILE."""
    if token is not None and str(token).strip():
        return str(token).strip()
    if token_file is not None and str(token_file).strip():
        return _read_token_file(token_file)

    env_token = os.environ.get(ENV_NOCA_VM_TOKEN, "").strip()
    if env_token:
        return env_token

    env_tf = os.environ.get(ENV_NOCA_VM_TOKEN_FILE, "").strip()
    if env_tf:
        return _read_token_file(env_tf)
    return None


def _build_ssl_context(
    ca_cert: str | Path | None = None,
    *,
    insecure: bool = False,
) -> ssl.SSLContext:
    if insecure:
        return ssl._create_unverified_context()
    resolved_ca = ca_cert if ca_cert is not None else os.environ.get(ENV_NOCA_VM_CA_CERT, "").strip()
    if resolved_ca:
        p = Path(resolved_ca).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"NOCA TLS CA certificate file not found: {p}")
        return ssl.create_default_context(cafile=str(p))
    return ssl.create_default_context()


def _parse_error_payload(
    status_code: int,
    raw_bytes: bytes,
    headers: Mapping[str, str] | None = None,
) -> NocaAPIError:
    request_id: str | None = None
    if headers:
        for k, v in headers.items():
            if k.lower() == "x-request-id":
                request_id = str(v)
                break

    text = raw_bytes.decode("utf-8", errors="replace").strip() if raw_bytes else ""
    parsed: Any = None
    if text:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None

    if isinstance(parsed, Mapping):
        if parsed.get("request_id") and not request_id:
            request_id = str(parsed["request_id"])
        # NOCA computer_controller ErrorEnvelope: {"ok": false, "request_id": ..., "error": {...}}
        err_obj = parsed.get("error")
        if isinstance(err_obj, Mapping):
            code = str(err_obj.get("code") or f"http_{status_code}")
            msg = str(err_obj.get("message") or text or f"HTTP {status_code}")
            retryable = bool(err_obj.get("retryable", status_code in (429, 503, 504)))
            details = err_obj.get("details")
            return NocaAPIError(
                msg,
                status_code=status_code,
                error_code=code,
                retryable=retryable,
                details=details if isinstance(details, Mapping) else {},
                request_id=request_id,
                raw_body=parsed,
            )
        # FastAPI / terminal_controller HTTPException / middleware format: {"detail": "..."}
        if "detail" in parsed:
            detail = parsed["detail"]
            msg = detail if isinstance(detail, str) else json.dumps(detail)
            default_code = {
                401: "authentication_required",
                403: "invalid_bearer",
                404: "not_found",
                422: "validation_error",
                503: "service_unavailable",
            }.get(status_code, f"http_{status_code}")
            return NocaAPIError(
                msg,
                status_code=status_code,
                error_code=default_code,
                retryable=status_code in (429, 502, 503, 504),
                details={"detail": detail},
                request_id=request_id,
                raw_body=parsed,
            )

    return NocaAPIError(
        text or f"HTTP {status_code}",
        status_code=status_code,
        error_code=f"http_{status_code}",
        retryable=status_code in (429, 502, 503, 504),
        request_id=request_id,
        raw_body=parsed if parsed is not None else text,
    )


class _BaseNocaHTTPClient:
    """Shared HTTPS + Bearer auth transport using Python stdlib ``urllib``."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        token_file: str | Path | None = None,
        ca_cert: str | Path | None = None,
        insecure: bool = False,
        timeout: float = 35.0,
    ) -> None:
        url = str(base_url).strip().rstrip("/")
        if not url:
            raise ValueError("base_url must be a non-empty http(s) URL")
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid NOCA controller URL: {base_url!r}")
        self.base_url = url
        self.token = resolve_noca_token(token=token, token_file=token_file)
        self.insecure = bool(insecure)
        self.timeout = float(timeout)
        self._ssl_context = _build_ssl_context(ca_cert=ca_cert, insecure=self.insecure)
        handlers: list[urllib.request.BaseHandler] = []
        if parsed.scheme == "https":
            handlers.append(urllib.request.HTTPSHandler(context=self._ssl_context))
        self._opener = urllib.request.build_opener(*handlers)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Close hook for context-manager parity (urllib creates per-request connections)."""
        return None

    def _headers(self, *, json_body: bool = False, accept: str = "application/json") -> dict[str, str]:
        headers = {
            "Accept": accept,
            "User-Agent": "unjev-noca-client/1.0",
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _raw_request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_payload: Mapping[str, Any] | None = None,
        accept: str = "application/json",
        timeout: float | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        if not path.startswith("/"):
            path = "/" + path
        url = self.base_url + path
        if params:
            clean_params = {k: str(v) for k, v in params.items() if v is not None}
            if clean_params:
                url = url + "?" + urllib.parse.urlencode(clean_params)

        data: bytes | None = None
        has_json = json_payload is not None
        if has_json:
            data = json.dumps(
                json_payload,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(json_body=has_json, accept=accept),
            method=method.upper(),
        )
        req_timeout = self.timeout if timeout is None else float(timeout)
        try:
            with self._opener.open(req, timeout=req_timeout) as resp:
                status = int(getattr(resp, "status", resp.getcode()))
                resp_headers = {k: v for k, v in resp.headers.items()}
                body = resp.read()
                return status, resp_headers, body
        except urllib.error.HTTPError as exc:
            err_body = b""
            try:
                err_body = exc.read()
            except Exception:
                pass
            err_headers = {k: v for k, v in exc.headers.items()} if exc.headers else {}
            raise _parse_error_payload(int(exc.code), err_body, err_headers) from None
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, ssl.SSLError):
                raise NocaConnectionError(
                    f"TLS handshake/verification failed for {url}: {reason}",
                    status_code=0,
                    error_code="tls_error",
                    retryable=False,
                ) from None
            raise NocaConnectionError(
                f"Failed to connect to {url}: {reason}",
                status_code=0,
                error_code="transport_error",
                retryable=True,
            ) from None
        except TimeoutError as exc:
            raise NocaConnectionError(
                f"Request to {url} timed out after {req_timeout:.1f}s: {exc}",
                status_code=0,
                error_code="client_timeout",
                retryable=True,
            ) from None
        except OSError as exc:
            raise NocaConnectionError(
                f"Socket error talking to {url}: {exc}",
                status_code=0,
                error_code="transport_error",
                retryable=True,
            ) from None

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_payload: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        status, headers, body = self._raw_request(
            method,
            path,
            params=params,
            json_payload=json_payload,
            accept="application/json",
            timeout=timeout,
        )
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise NocaAPIError(
                f"Invalid JSON response from {method} {path}: {exc}",
                status_code=status,
                error_code="invalid_response",
                retryable=False,
            ) from None
        if not isinstance(decoded, dict):
            raise NocaAPIError(
                f"Expected JSON object from {method} {path}, got {type(decoded).__name__}",
                status_code=status,
                error_code="invalid_response",
                retryable=False,
                raw_body=decoded,
            )
        return headers, decoded


class NocaComputerClient(_BaseNocaHTTPClient):
    """Strict HTTPS client for NOCA ``computer_controller`` (:8000)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        token: str | None = None,
        token_file: str | Path | None = None,
        ca_cert: str | Path | None = None,
        insecure: bool = False,
        timeout: float = 35.0,
    ) -> None:
        resolved_url = (
            str(base_url).strip()
            if base_url is not None and str(base_url).strip()
            else os.environ.get(ENV_NOCA_VM_URL, DEFAULT_NOCA_VM_URL).strip() or DEFAULT_NOCA_VM_URL
        )
        super().__init__(
            resolved_url,
            token=token,
            token_file=token_file,
            ca_cert=ca_cert,
            insecure=insecure,
            timeout=timeout,
        )

    def _unwrap_envelope(
        self,
        envelope: dict[str, Any],
        *,
        path: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], str | None]:
        req_id = str(envelope["request_id"]) if envelope.get("request_id") else None
        if envelope.get("ok") is not True:
            err = envelope.get("error")
            if isinstance(err, Mapping):
                raise NocaAPIError(
                    str(err.get("message") or f"Controller error on {path}"),
                    status_code=200,
                    error_code=str(err.get("code") or "controller_error"),
                    retryable=bool(err.get("retryable", False)),
                    details=err.get("details") if isinstance(err.get("details"), Mapping) else {},
                    request_id=req_id,
                    raw_body=envelope,
                )
            raise NocaAPIError(
                f"Unexpected non-ok envelope from {path}",
                status_code=200,
                error_code="invalid_response",
                retryable=False,
                request_id=req_id,
                raw_body=envelope,
            )
        data = envelope.get("data")
        if not isinstance(data, dict):
            raise NocaAPIError(
                f"Missing data object in envelope from {path}",
                status_code=200,
                error_code="invalid_response",
                retryable=False,
                request_id=req_id,
                raw_body=envelope,
            )
        warnings = envelope.get("warnings")
        warn_list = [dict(w) for w in warnings if isinstance(w, Mapping)] if isinstance(warnings, list) else []
        return data, warn_list, req_id

    # ------------------------------------------------------------------
    # Read / Health / Discovery routes
    # ------------------------------------------------------------------
    def health_live(self) -> dict[str, Any]:
        """Call ``GET /health/live`` and return ``LiveData``."""
        _, env = self._request_json("GET", "/health/live")
        data, _, _ = self._unwrap_envelope(env, path="/health/live")
        return data

    def health_ready(self) -> dict[str, Any]:
        """Call ``GET /health/ready`` and return ``ReadyData``."""
        _, env = self._request_json("GET", "/health/ready")
        data, _, _ = self._unwrap_envelope(env, path="/health/ready")
        return data

    def capabilities(self) -> dict[str, Any]:
        """Call ``GET /screenshot/capabilities`` and return ``VisualCapabilitiesData``."""
        _, env = self._request_json("GET", "/screenshot/capabilities")
        data, _, _ = self._unwrap_envelope(env, path="/screenshot/capabilities")
        return data

    def screen_info(self) -> dict[str, Any]:
        """Call ``GET /screenshot/screen`` and return ``ScreenGeometryData``."""
        _, env = self._request_json("GET", "/screenshot/screen")
        data, _, _ = self._unwrap_envelope(env, path="/screenshot/screen")
        return data

    def fetch_artifact(
        self,
        artifact_id: str,
        *,
        expected_sha256: str | None = None,
        expected_bytes: int | None = None,
    ) -> tuple[bytes, str]:
        """Download binary artifact bytes from ``GET /artifacts/{artifact_id}``."""
        aid = str(artifact_id).strip()
        if not aid:
            raise ValueError("artifact_id must be non-empty")
        path = "/artifacts/" + urllib.parse.quote(aid, safe="")
        _, headers, body = self._raw_request(
            "GET",
            path,
            accept="image/png, image/jpeg, application/octet-stream",
        )
        media_type = ""
        for k, v in headers.items():
            if k.lower() == "content-type":
                media_type = v.split(";", 1)[0].strip().lower()
                break
        if len(body) > _MAX_IMAGE_BYTES:
            raise NocaAPIError(
                f"Artifact {aid} exceeded max image size ({len(body)} bytes)",
                status_code=200,
                error_code="invalid_screenshot_size",
                retryable=False,
            )
        if expected_bytes is not None and len(body) != int(expected_bytes):
            raise NocaAPIError(
                f"Artifact {aid} byte length mismatch: got {len(body)}, expected {expected_bytes}",
                status_code=200,
                error_code="invalid_screenshot",
                retryable=False,
            )
        if expected_sha256 is not None:
            actual_sha = hashlib.sha256(body).hexdigest()
            if actual_sha != expected_sha256.lower():
                raise NocaAPIError(
                    f"Artifact {aid} sha256 mismatch: got {actual_sha}, expected {expected_sha256}",
                    status_code=200,
                    error_code="invalid_screenshot",
                    retryable=False,
                )
        return body, media_type

    def _decode_image_payload(self, payload: Mapping[str, Any]) -> tuple[Image.Image, bytes, str]:
        disposition = str(payload.get("disposition") or "")
        media_type = str(payload.get("media_type") or "image/png").lower()
        expected_bytes = payload.get("decoded_bytes")
        expected_sha = payload.get("sha256")

        if expected_bytes is not None:
            if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or not (0 < expected_bytes <= _MAX_IMAGE_BYTES):
                raise NocaAPIError(
                    f"Invalid decoded_bytes in image payload: {expected_bytes!r}",
                    status_code=200,
                    error_code="invalid_screenshot_size",
                    retryable=False,
                )

        if disposition == "inline":
            b64_data = payload.get("base64")
            if not isinstance(b64_data, str) or not b64_data:
                raise NocaAPIError(
                    "Inline image payload missing base64 data",
                    status_code=200,
                    error_code="invalid_screenshot",
                    retryable=False,
                )
            try:
                raw = base64.b64decode(b64_data, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise NocaAPIError(
                    f"Invalid base64 image payload: {exc}",
                    status_code=200,
                    error_code="invalid_screenshot",
                    retryable=False,
                ) from None
            if expected_bytes is not None and len(raw) != expected_bytes:
                raise NocaAPIError(
                    f"Inline image byte length mismatch: got {len(raw)}, expected {expected_bytes}",
                    status_code=200,
                    error_code="invalid_screenshot",
                    retryable=False,
                )
            if isinstance(expected_sha, str) and expected_sha:
                actual_sha = hashlib.sha256(raw).hexdigest()
                if actual_sha != expected_sha.lower():
                    raise NocaAPIError(
                        f"Inline image sha256 mismatch: got {actual_sha}, expected {expected_sha}",
                        status_code=200,
                        error_code="invalid_screenshot",
                        retryable=False,
                    )
        elif disposition == "artifact":
            artifact_id = payload.get("artifact_id")
            if not isinstance(artifact_id, str) or not artifact_id.strip():
                raise NocaAPIError(
                    "Artifact image payload missing artifact_id",
                    status_code=200,
                    error_code="invalid_screenshot_artifact",
                    retryable=False,
                )
            raw, fetched_mt = self.fetch_artifact(
                artifact_id,
                expected_sha256=str(expected_sha) if isinstance(expected_sha, str) and expected_sha else None,
                expected_bytes=expected_bytes,
            )
            if fetched_mt:
                media_type = fetched_mt
        else:
            raise NocaAPIError(
                f"Unsupported image payload disposition: {disposition!r}",
                status_code=200,
                error_code="invalid_screenshot",
                retryable=False,
            )

        try:
            with Image.open(io.BytesIO(raw)) as opened:
                img = opened.convert("RGB")
        except Exception as exc:
            raise NocaAPIError(
                f"Failed to decode screenshot image bytes ({media_type}): {exc}",
                status_code=200,
                error_code="invalid_screenshot",
                retryable=False,
            ) from None
        return img, raw, media_type

    def _parse_visual_state(
        self,
        *,
        state_id: str,
        image_payload: Mapping[str, Any],
        geometry: Mapping[str, Any],
        cursor: Mapping[str, Any] | None = None,
        header: Mapping[str, Any] | None = None,
        capture_backend: str = "",
        request_id: str | None = None,
        raw: Mapping[str, Any] | None = None,
    ) -> NocaScreenshot:
        img, img_bytes, media_type = self._decode_image_payload(image_payload)
        geo = dict(geometry)
        width = int(geo.get("image_width_px") or img.width)
        height = int(geo.get("image_height_px") or img.height)
        return NocaScreenshot(
            state_id=str(state_id),
            image=img,
            image_bytes=img_bytes,
            media_type=media_type,
            width=width,
            height=height,
            geometry=geo,
            cursor=dict(cursor or {}),
            header=dict(header or {}),
            capture_backend=str(capture_backend or ""),
            request_id=request_id,
            raw=dict(raw or {}),
        )

    def screenshot(
        self,
        *,
        media_type: str = "image/png",
        root_id: str | None = None,
        display_id: str | None = None,
        model_width: int | None = None,
        deadline_ms: int = 10_000,
    ) -> NocaScreenshot:
        """Capture a visual state via ``GET /screenshot/`` (inline or artifact)."""
        if root_id is not None and display_id is not None:
            raise ValueError("root_id and display_id are mutually exclusive")
        if media_type not in ("image/png", "image/jpeg"):
            raise ValueError(f"Unsupported media_type {media_type!r}; expected 'image/png' or 'image/jpeg'")
        d_ms = int(deadline_ms)
        if not (100 <= d_ms <= 30_000):
            raise ValueError(f"screenshot deadline_ms must be in [100, 30000], got {d_ms}")

        params: dict[str, Any] = {
            "media_type": media_type,
            "deadline_ms": d_ms,
        }
        if root_id is not None:
            params["root_id"] = str(root_id)
        if display_id is not None:
            params["display_id"] = str(display_id)
        if model_width is not None:
            params["model_width"] = int(model_width)

        req_timeout = max(self.timeout, d_ms / 1000.0 + 5.0)
        _, env = self._request_json("GET", "/screenshot/", params=params, timeout=req_timeout)
        data, _, req_id = self._unwrap_envelope(env, path="/screenshot/")
        state = data.get("state")
        if not isinstance(state, Mapping):
            raise NocaAPIError(
                "Missing 'state' object in /screenshot/ response",
                status_code=200,
                error_code="invalid_response",
                retryable=False,
                request_id=req_id,
                raw_body=env,
            )
        header = state.get("header")
        state_id = header.get("state_id") if isinstance(header, Mapping) else None
        image_payload = state.get("image")
        geometry = state.get("geometry")
        if not isinstance(state_id, str) or not isinstance(image_payload, Mapping) or not isinstance(geometry, Mapping):
            raise NocaAPIError(
                "Incomplete VisualStateSummary in /screenshot/ response",
                status_code=200,
                error_code="invalid_response",
                retryable=False,
                request_id=req_id,
                raw_body=env,
            )
        return self._parse_visual_state(
            state_id=state_id,
            image_payload=image_payload,
            geometry=geometry,
            cursor=state.get("cursor") if isinstance(state.get("cursor"), Mapping) else {},
            header=header,
            capture_backend=str(state.get("capture_backend") or ""),
            request_id=req_id,
            raw=dict(state),
        )

    # ------------------------------------------------------------------
    # Action builders (strictly conforming to NOCA v0.0.1 Pydantic schemas)
    # ------------------------------------------------------------------
    @staticmethod
    def build_click_action(
        x: float,
        y: float,
        *,
        space: str = "capture_px",
        button: str = "left",
        count: int = 1,
        interval_ms: int = 100,
    ) -> dict[str, Any]:
        """Build a strict ``ClickAction`` dict for ``POST /actions``."""
        return {
            "action": "click",
            "target": {
                "point": {
                    "space": str(space),
                    "x": float(x),
                    "y": float(y),
                }
            },
            "button": str(button),
            "count": int(count),
            "interval_ms": int(interval_ms),
        }

    @staticmethod
    def build_type_text_action(
        text: str,
        *,
        interval_ms: int = 0,
    ) -> dict[str, Any]:
        """Build a strict ``TypeTextAction`` dict for ``POST /actions`` (``replace=False``)."""
        return {
            "action": "type_text",
            "target": {"focused": True},
            "text": str(text),
            "interval_ms": int(interval_ms),
            "replace": False,
        }

    @staticmethod
    def build_scroll_action(
        x: float,
        y: float,
        direction: str,
        amount: int,
        *,
        space: str = "capture_px",
    ) -> dict[str, Any]:
        """Build a strict ``ScrollAction`` dict for ``POST /actions``."""
        dir_str = str(direction).lower().strip()
        if dir_str not in ("up", "down", "left", "right"):
            raise ValueError(f"Invalid scroll direction: {direction!r}")
        amt = int(amount)
        if not (1 <= amt <= 10_000):
            raise ValueError(f"scroll amount must be in [1, 10000], got {amt}")
        return {
            "action": "scroll",
            "target": {
                "point": {
                    "space": str(space),
                    "x": float(x),
                    "y": float(y),
                }
            },
            "direction": dir_str,
            "amount": amt,
        }

    @staticmethod
    def build_key_press_action(
        key: str,
        *,
        presses: int = 1,
        interval_ms: int = 0,
    ) -> dict[str, Any]:
        """Build a strict ``KeyPressAction`` dict for ``POST /actions``."""
        k = str(key).strip()
        if not k:
            raise ValueError("key must be a non-empty string")
        return {
            "action": "key_press",
            "target": {"focused": True},
            "key": k,
            "presses": int(presses),
            "interval_ms": int(interval_ms),
        }

    @staticmethod
    def build_hotkey_action(keys: Sequence[str]) -> dict[str, Any]:
        """Build a strict ``HotkeyAction`` dict for ``POST /actions``."""
        cleaned = [str(k).strip() for k in keys if str(k).strip()]
        if not (1 <= len(cleaned) <= 32):
            raise ValueError(f"hotkey requires 1..32 non-empty keys, got {len(cleaned)}")
        return {
            "action": "hotkey",
            "target": {"focused": True},
            "keys": cleaned,
        }

    # ------------------------------------------------------------------
    # Mutation execution (`POST /actions`, 1-RTT with final_successor)
    # ------------------------------------------------------------------
    def execute_actions(
        self,
        state_id: str,
        actions: Sequence[Mapping[str, Any]],
        *,
        idempotency_key: str | None = None,
        run_id: str | None = None,
        deadline_ms: int = 30_000,
        materialize_successor: bool = True,
    ) -> NocaActionOutcome:
        """Execute a visual/semantic action batch via ``POST /actions`` and decode ``final_successor``."""
        if not state_id or not str(state_id).strip():
            raise ValueError("state_id must be non-empty")
        act_list = [dict(a) for a in actions]
        if not (1 <= len(act_list) <= 20):
            raise ValueError(f"actions must contain 1..20 items, got {len(act_list)}")
        d_ms = int(deadline_ms)
        if not (100 <= d_ms <= 120_000):
            raise ValueError(f"deadline_ms must be in [100, 120000], got {d_ms}")

        # StrictModel forbids extra keys and unset fields sent as null; omit optional keys when None.
        payload: dict[str, Any] = {
            "state_id": str(state_id),
            "deadline_ms": d_ms,
            "actions": act_list,
        }
        if idempotency_key is not None:
            payload["idempotency_key"] = str(idempotency_key)
        if run_id is not None:
            payload["run_id"] = str(run_id)

        req_timeout = max(self.timeout, d_ms / 1000.0 + 5.0)
        _, env = self._request_json("POST", "/actions", json_payload=payload, timeout=req_timeout)
        data, warnings, req_id = self._unwrap_envelope(env, path="/actions")

        raw_results = data.get("results")
        results_list = [dict(r) for r in raw_results if isinstance(r, Mapping)] if isinstance(raw_results, list) else []

        succ_state_id = data.get("final_successor_state_id")
        final_succ_id = str(succ_state_id) if isinstance(succ_state_id, str) and succ_state_id else None
        final_succ_shot: NocaScreenshot | None = None

        raw_succ = data.get("final_successor")
        if materialize_successor and isinstance(raw_succ, Mapping):
            succ_id = str(raw_succ.get("state_id") or final_succ_id or "")
            vis_payload = raw_succ.get("visual")
            if succ_id and isinstance(vis_payload, Mapping):
                img_p = vis_payload.get("image")
                geo_p = vis_payload.get("geometry")
                if isinstance(img_p, Mapping) and isinstance(geo_p, Mapping):
                    try:
                        final_succ_shot = self._parse_visual_state(
                            state_id=succ_id,
                            image_payload=img_p,
                            geometry=geo_p,
                            cursor=vis_payload.get("cursor") if isinstance(vis_payload.get("cursor"), Mapping) else {},
                            header={
                                "state_id": succ_id,
                                "lane": raw_succ.get("lane", "visual"),
                                "created_at": raw_succ.get("created_at", ""),
                                "predecessor_state_id": raw_succ.get("predecessor_state_id", ""),
                            },
                            request_id=req_id,
                            raw=dict(raw_succ),
                        )
                    except NocaAPIError:
                        # Preserve action outcome even if successor artifact expired.
                        final_succ_shot = None

        return NocaActionOutcome(
            transaction_id=str(data.get("transaction_id") or ""),
            base_state_id=str(data.get("base_state_id") or state_id),
            lane=str(data.get("lane") or "visual"),
            results=results_list,
            final_successor_state_id=final_succ_id,
            final_successor=final_succ_shot,
            warnings=warnings,
            stopped_after=int(data.get("stopped_after", max(0, len(results_list) - 1))),
            stop_reason=str(data["stop_reason"]) if data.get("stop_reason") else None,
            request_id=req_id,
            raw=data,
        )

    # Convenience single-action wrappers
    def click(
        self,
        state_id: str,
        x: float,
        y: float,
        *,
        space: str = "capture_px",
        button: str = "left",
        count: int = 1,
        interval_ms: int = 100,
        idempotency_key: str | None = None,
        deadline_ms: int = 30_000,
    ) -> NocaActionOutcome:
        return self.execute_actions(
            state_id,
            [
                self.build_click_action(
                    x, y, space=space, button=button, count=count, interval_ms=interval_ms
                )
            ],
            idempotency_key=idempotency_key,
            deadline_ms=deadline_ms,
        )

    def type_text(
        self,
        state_id: str,
        text: str,
        *,
        interval_ms: int = 0,
        idempotency_key: str | None = None,
        deadline_ms: int = 30_000,
    ) -> NocaActionOutcome:
        return self.execute_actions(
            state_id,
            [self.build_type_text_action(text, interval_ms=interval_ms)],
            idempotency_key=idempotency_key,
            deadline_ms=deadline_ms,
        )

    def scroll(
        self,
        state_id: str,
        x: float,
        y: float,
        direction: str,
        amount: int,
        *,
        space: str = "capture_px",
        idempotency_key: str | None = None,
        deadline_ms: int = 30_000,
    ) -> NocaActionOutcome:
        return self.execute_actions(
            state_id,
            [self.build_scroll_action(x, y, direction, amount, space=space)],
            idempotency_key=idempotency_key,
            deadline_ms=deadline_ms,
        )

    def key_press(
        self,
        state_id: str,
        key: str,
        *,
        presses: int = 1,
        interval_ms: int = 0,
        idempotency_key: str | None = None,
        deadline_ms: int = 30_000,
    ) -> NocaActionOutcome:
        return self.execute_actions(
            state_id,
            [self.build_key_press_action(key, presses=presses, interval_ms=interval_ms)],
            idempotency_key=idempotency_key,
            deadline_ms=deadline_ms,
        )

    def hotkey(
        self,
        state_id: str,
        keys: Sequence[str],
        *,
        idempotency_key: str | None = None,
        deadline_ms: int = 30_000,
    ) -> NocaActionOutcome:
        return self.execute_actions(
            state_id,
            [self.build_hotkey_action(keys)],
            idempotency_key=idempotency_key,
            deadline_ms=deadline_ms,
        )


class NocaTerminalClient(_BaseNocaHTTPClient):
    """Optional HTTPS client for NOCA ``terminal_controller`` (:8002)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        token: str | None = None,
        token_file: str | Path | None = None,
        ca_cert: str | Path | None = None,
        insecure: bool = False,
        timeout: float = 60.0,
    ) -> None:
        resolved_url = (
            str(base_url).strip()
            if base_url is not None and str(base_url).strip()
            else os.environ.get(ENV_NOCA_TERMINAL_URL, DEFAULT_NOCA_TERMINAL_URL).strip()
            or DEFAULT_NOCA_TERMINAL_URL
        )
        super().__init__(
            resolved_url,
            token=token,
            token_file=token_file,
            ca_cert=ca_cert,
            insecure=insecure,
            timeout=timeout,
        )

    def health(self) -> dict[str, Any]:
        """Call ``GET /health`` on ``terminal_controller``."""
        _, data = self._request_json("GET", "/health")
        return data

    def execute_command(
        self,
        command: str,
        *,
        timeout: float = 30.0,
        working_directory: str | None = None,
    ) -> NocaTerminalResult:
        """Run a synchronous command via ``POST /command/execute``."""
        cmd = str(command)
        if not cmd.strip():
            raise ValueError("command must be non-empty")
        payload: dict[str, Any] = {
            "command": cmd,
            "timeout": float(timeout),
        }
        if working_directory is not None:
            payload["working_directory"] = str(working_directory)

        req_timeout = max(self.timeout, float(timeout) + 5.0)
        _, data = self._request_json(
            "POST",
            "/command/execute",
            json_payload=payload,
            timeout=req_timeout,
        )
        return NocaTerminalResult(
            success=bool(data.get("success", False)),
            output=str(data.get("output") or ""),
            error=str(data["error"]) if data.get("error") is not None else None,
            return_code=int(data["return_code"]) if data.get("return_code") is not None else None,
            working_directory=str(data["working_directory"]) if data.get("working_directory") is not None else None,
            raw=data,
        )
