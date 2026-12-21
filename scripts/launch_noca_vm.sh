#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Host launcher for the standalone NVIDIA NOCA X11 desktop + controller container.
# Supports rootless Podman (including Fedora SELinux :Z + keep-id UID mapping) and Docker.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONTAINER_DIR="${REPO_ROOT}/containers/noca-vm"
CONTAINERFILE="${CONTAINER_DIR}/Containerfile"

# Defaults
RESOLUTION="960x576"
STATE_DIR="${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state"
PORT="8000"
TERMINAL_PORT="8002"
NOVNC_PORT="6080"
ENABLE_NOVNC="1"
WITH_TERMINAL="0"
DO_BUILD="0"
ACTION="start"
CONTAINER_NAME="unjev-noca-vm"
IMAGE_NAME="${NOCA_VM_IMAGE:-unjev-noca-vm:latest}"
NOCA_VERSION="${NOCA_VERSION:-v0.0.1}"
READY_TIMEOUT="${NOCA_READY_TIMEOUT:-90}"
ENGINE="${CONTAINER_ENGINE:-}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Launch or manage a standalone NVIDIA NOCA VM container (X11 + Xfce4 + TigerVNC +
noVNC + NOCA computer_controller, without OpenShell, Multipass, or NOCA's agent).

Options:
  --resolution <WxH>       Virtual display geometry (default: ${RESOLUTION};
                           960x576 matches unjev native 5:3 resolution; also
                           supports 1280x768, 1920x1080, etc.)
  --state-dir <path>       Host directory mounted at /var/lib/noca-state for
                           TLS certs & bearer token (default: ${STATE_DIR})
  --port <port>            Host loopback port for computer_controller HTTPS
                           (default: ${PORT}, bound strictly to 127.0.0.1)
  --terminal-port <port>   Host loopback port for terminal_controller HTTPS
                           when --with-terminal is enabled (default: ${TERMINAL_PORT})
  --novnc-port <port>      Host loopback port for noVNC viewer (default: ${NOVNC_PORT})
  --no-novnc               Disable noVNC web viewer
  --with-terminal          Also start NOCA terminal_controller on :8002
  --build                  Build ${IMAGE_NAME} from containers/noca-vm/Containerfile
                           before starting
  --image <ref>            Container image tag (default: ${IMAGE_NAME})
  --noca-version <tag>     NOCA release tag used with --build (default: ${NOCA_VERSION})
  --name <name>            Container name (default: ${CONTAINER_NAME})
  --timeout <seconds>      Readiness probe timeout in seconds (default: ${READY_TIMEOUT})
  --status                 Show container status and probe /screenshot/capabilities
  --stop                   Stop and remove the named container
  -h, --help               Show this help text

Environment overrides:
  CONTAINER_ENGINE         Force 'podman' or 'docker' (auto-detected if unset)
  NOCA_VM_IMAGE            Default image name (default: unjev-noca-vm:latest)
  NOCA_VERSION             Default NOCA controller release tag (default: v0.0.1)
  NOCA_VNC_PASSWORD        Optional VNC password passed into the container
EOF
}

log() {
    printf '[launch_noca_vm] %s\n' "$*"
}

die() {
    printf '[launch_noca_vm] ERROR: %s\n' "$*" >&2
    exit 1
}

require_value() {
    local flag="$1"
    if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        die "Option ${flag} requires a value"
    fi
}

validate_port() {
    local label="$1"
    local value="$2"
    if [[ ! "${value}" =~ ^[0-9]+$ ]] || [ "${value}" -lt 1 ] || [ "${value}" -gt 65535 ]; then
        die "Invalid ${label} port '${value}' (expected 1..65535)"
    fi
}

# Parse CLI arguments
while [ "$#" -gt 0 ]; do
    case "$1" in
        --resolution)
            require_value "$1" "${2:-}"
            RESOLUTION="$2"
            shift 2
            ;;
        --state-dir)
            require_value "$1" "${2:-}"
            STATE_DIR="$2"
            shift 2
            ;;
        --port)
            require_value "$1" "${2:-}"
            PORT="$2"
            shift 2
            ;;
        --terminal-port)
            require_value "$1" "${2:-}"
            TERMINAL_PORT="$2"
            shift 2
            ;;
        --novnc-port)
            require_value "$1" "${2:-}"
            NOVNC_PORT="$2"
            shift 2
            ;;
        --no-novnc)
            ENABLE_NOVNC="0"
            shift
            ;;
        --with-terminal)
            WITH_TERMINAL="1"
            shift
            ;;
        --build)
            DO_BUILD="1"
            shift
            ;;
        --image)
            require_value "$1" "${2:-}"
            IMAGE_NAME="$2"
            shift 2
            ;;
        --noca-version)
            require_value "$1" "${2:-}"
            NOCA_VERSION="$2"
            shift 2
            ;;
        --name)
            require_value "$1" "${2:-}"
            CONTAINER_NAME="$2"
            shift 2
            ;;
        --timeout)
            require_value "$1" "${2:-}"
            READY_TIMEOUT="$2"
            shift 2
            ;;
        --stop)
            ACTION="stop"
            shift
            ;;
        --status)
            ACTION="status"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "Unknown option: $1 (run with --help for usage)"
            ;;
    esac
done

if [[ ! "${RESOLUTION}" =~ ^[0-9]+x[0-9]+$ ]]; then
    die "Invalid --resolution '${RESOLUTION}' (expected WxH, e.g. 960x576 or 1920x1080)"
fi
validate_port "--port" "${PORT}"
validate_port "--terminal-port" "${TERMINAL_PORT}"
validate_port "--novnc-port" "${NOVNC_PORT}"
if [[ ! "${READY_TIMEOUT}" =~ ^[0-9]+$ ]] || [ "${READY_TIMEOUT}" -lt 1 ]; then
    die "Invalid --timeout '${READY_TIMEOUT}' (expected positive integer seconds)"
fi

detect_engine() {
    if [ -n "${ENGINE}" ]; then
        command -v "${ENGINE}" >/dev/null 2>&1 || die "Configured CONTAINER_ENGINE='${ENGINE}' not found on PATH"
        return 0
    fi
    if command -v podman >/dev/null 2>&1; then
        ENGINE="podman"
    elif command -v docker >/dev/null 2>&1; then
        ENGINE="docker"
    else
        die "Neither 'podman' nor 'docker' found on PATH (set CONTAINER_ENGINE to override)"
    fi
}

engine_basename() {
    basename "${ENGINE}"
}

is_rootless_podman() {
    [ "$(engine_basename)" = "podman" ] || return 1
    local rootless
    rootless="$("${ENGINE}" info --format '{{.Host.Security.Rootless}}' 2>/dev/null || true)"
    [ "${rootless}" = "true" ]
}

needs_selinux_z_label() {
    if [ "$(engine_basename)" = "podman" ]; then
        local se
        se="$("${ENGINE}" info --format '{{.Host.Security.SELinuxEnabled}}' 2>/dev/null || true)"
        [ "${se}" = "true" ] && return 0
    fi
    if command -v selinuxenabled >/dev/null 2>&1 && selinuxenabled; then
        return 0
    fi
    if command -v getenforce >/dev/null 2>&1; then
        local mode
        mode="$(getenforce 2>/dev/null || true)"
        [ "${mode}" = "Enforcing" ] || [ "${mode}" = "Permissive" ]
        return $?
    fi
    return 1
}

validate_state_dir_safe() {
    local resolved home_resolved=""
    if command -v realpath >/dev/null 2>&1; then
        resolved="$(realpath -m -- "${STATE_DIR}")"
        if [ -n "${HOME:-}" ]; then
            home_resolved="$(realpath -m -- "${HOME}")"
        fi
    elif [ -d "${STATE_DIR}" ]; then
        resolved="$(cd "${STATE_DIR}" && pwd -P)"
        if [ -n "${HOME:-}" ] && [ -d "${HOME}" ]; then
            home_resolved="$(cd "${HOME}" && pwd -P)"
        fi
    else
        local parent base
        parent="$(dirname -- "${STATE_DIR}")"
        base="$(basename -- "${STATE_DIR}")"
        if [ -d "${parent}" ]; then
            resolved="$(cd "${parent}" && pwd -P)/${base}"
        else
            resolved="${STATE_DIR}"
        fi
        if [ -n "${HOME:-}" ] && [ -d "${HOME}" ]; then
            home_resolved="$(cd "${HOME}" && pwd -P)"
        fi
    fi

    resolved="${resolved%/}"
    [ -z "${resolved}" ] && resolved="/"
    home_resolved="${home_resolved%/}"

    case "${resolved}" in
        /|/tmp|/var/tmp|/home|/root|/etc|/var|/usr)
            die "Refusing to mount unsafe --state-dir '${resolved}' (use a dedicated subdirectory such as ${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state)"
            ;;
    esac
    if [ -n "${home_resolved}" ] && [ "${resolved}" = "${home_resolved}" ]; then
        die "Refusing to mount unsafe --state-dir '${resolved}' (use a dedicated subdirectory such as ${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state)"
    fi

    mkdir -p "${resolved}"
    chmod 700 "${resolved}"
    STATE_DIR="$(cd "${resolved}" && pwd -P)"
}

container_state() {
    "${ENGINE}" inspect --format '{{.State.Status}}' "${CONTAINER_NAME}" 2>/dev/null || printf 'absent'
}

probe_capabilities() {
    local ca_crt="${STATE_DIR}/ca.crt"
    local token_file="${STATE_DIR}/token"
    [ -r "${ca_crt}" ] && [ -r "${token_file}" ] || return 1

    local token body
    token="$(tr -d '\r\n' < "${token_file}")"
    [ -n "${token}" ] || return 1

    body="$(curl -fsS --max-time 3 \
        --cacert "${ca_crt}" \
        -H "Authorization: Bearer ${token}" \
        "https://127.0.0.1:${PORT}/screenshot/capabilities" 2>/dev/null || true)"
    [ -n "${body}" ] || return 1

    if command -v python3 >/dev/null 2>&1; then
        printf '%s' "${body}" | python3 -c '
import json, sys
try:
    payload = json.load(sys.stdin)
except Exception:
    sys.exit(1)
if payload.get("ok") is not True:
    sys.exit(1)
data = payload.get("data") or {}
ok = bool(data.get("capture_backends")) and bool(data.get("input_pointer_backends"))
sys.exit(0 if ok else 1)
'
        return $?
    fi
    [[ "${body}" == *'"ok":true'* || "${body}" == *'"ok": true'* ]] && [[ "${body}" == *'xlib_xtest'* ]]
}

probe_terminal_health() {
    local ca_crt="${STATE_DIR}/ca.crt"
    local token_file="${STATE_DIR}/token"
    [ -r "${ca_crt}" ] && [ -r "${token_file}" ] || return 1

    local token
    token="$(tr -d '\r\n' < "${token_file}")"
    [ -n "${token}" ] || return 1

    curl -fsS --max-time 3 \
        --cacert "${ca_crt}" \
        -H "Authorization: Bearer ${token}" \
        "https://127.0.0.1:${TERMINAL_PORT}/health" >/dev/null 2>&1
}

print_usage_commands() {
    local term_flag=""
    if [ "${WITH_TERMINAL}" = "1" ]; then
        term_flag=" \\
  --terminal-url https://127.0.0.1:${TERMINAL_PORT}"
    fi

    echo ""
    echo "================================================================"
    echo "NOCA Standalone VM is READY"
    echo "================================================================"
    echo "Container:    ${CONTAINER_NAME} (${ENGINE})"
    echo "Resolution:   ${RESOLUTION}"
    echo "Computer API: https://127.0.0.1:${PORT}"
    if [ "${WITH_TERMINAL}" = "1" ]; then
        echo "Terminal API: https://127.0.0.1:${TERMINAL_PORT}"
    fi
    if [ "${ENABLE_NOVNC}" = "1" ]; then
        echo "noVNC Viewer: http://127.0.0.1:${NOVNC_PORT}/vnc.html?autoconnect=true&resize=scale"
    fi
    echo "State Dir:    ${STATE_DIR}"
    echo ""
    echo "1) Health check (no VLM loaded):"
    cat <<EOF
python scripts/run_noca_vm.py \\
  --url https://127.0.0.1:${PORT} \\
  --ca-cert ${STATE_DIR}/ca.crt \\
  --token-file ${STATE_DIR}/token${term_flag} \\
  --health-check
EOF
    echo ""
    echo "2) Run an existing trained unjev checkpoint:"
    cat <<EOF
python scripts/run_noca_vm.py \\
  --url https://127.0.0.1:${PORT} \\
  --ca-cert ${STATE_DIR}/ca.crt \\
  --token-file ${STATE_DIR}/token${term_flag} \\
  --run runs/unjev-md-9b-arm-a-2gpu-fed-8h \\
  --instruction "Click the Applications menu in the top-left corner" \\
  --save-video noca_demo.mp4
EOF
    echo ""
    echo "Stop when done:"
    echo "  scripts/launch_noca_vm.sh --stop --name ${CONTAINER_NAME}"
    echo "================================================================"
}

do_stop() {
    local state
    state="$(container_state)"
    if [ "${state}" = "absent" ]; then
        log "Container '${CONTAINER_NAME}' does not exist."
        return 0
    fi
    log "Stopping and removing container '${CONTAINER_NAME}' (state=${state})..."
    "${ENGINE}" rm -f "${CONTAINER_NAME}" >/dev/null
    log "Removed container '${CONTAINER_NAME}'."
}

do_status() {
    local state
    state="$(container_state)"
    echo "Engine:    ${ENGINE}"
    echo "Container: ${CONTAINER_NAME} (${state})"
    echo "State dir: ${STATE_DIR}"
    if [ "${state}" != "running" ]; then
        return 1
    fi
    if probe_capabilities; then
        echo "Computer:  READY (https://127.0.0.1:${PORT}/screenshot/capabilities)"
    else
        echo "Computer:  NOT READY (https://127.0.0.1:${PORT}/screenshot/capabilities)"
        return 1
    fi
    if [ "${WITH_TERMINAL}" = "1" ]; then
        if probe_terminal_health; then
            echo "Terminal:  READY (https://127.0.0.1:${TERMINAL_PORT}/health)"
        else
            echo "Terminal:  NOT READY (https://127.0.0.1:${TERMINAL_PORT}/health)"
            return 1
        fi
    fi
    return 0
}

do_build() {
    [ -f "${CONTAINERFILE}" ] || die "Missing Containerfile at ${CONTAINERFILE}"
    log "Building image '${IMAGE_NAME}' with ${ENGINE} (NOCA_VERSION=${NOCA_VERSION})..."
    "${ENGINE}" build \
        -t "${IMAGE_NAME}" \
        -f "${CONTAINERFILE}" \
        --build-arg "NOCA_VERSION=${NOCA_VERSION}" \
        "${CONTAINER_DIR}"
}

do_start() {
    command -v curl >/dev/null 2>&1 || die "'curl' is required for readiness checks"
    validate_state_dir_safe

    if [ "${DO_BUILD}" = "1" ]; then
        do_build
    fi

    if ! "${ENGINE}" image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
        die "Image '${IMAGE_NAME}' not found locally. Re-run with --build to build it from containers/noca-vm/Containerfile."
    fi

    local state
    state="$(container_state)"
    if [ "${state}" = "running" ]; then
        die "Container '${CONTAINER_NAME}' is already running. Use --status to inspect or --stop to stop it first."
    elif [ "${state}" != "absent" ]; then
        log "Removing previous stopped container '${CONTAINER_NAME}' (state=${state})..."
        "${ENGINE}" rm -f "${CONTAINER_NAME}" >/dev/null
    fi

    local mount_spec="${STATE_DIR}:/var/lib/noca-state"
    if needs_selinux_z_label; then
        mount_spec="${mount_spec}:Z"
    fi

    local -a run_args=(
        run -d
        --name "${CONTAINER_NAME}"
        --shm-size=1g
        -p "127.0.0.1:${PORT}:8000"
        -v "${mount_spec}"
        -e "NOCA_RESOLUTION=${RESOLUTION}"
        -e "NOCA_ENABLE_NOVNC=${ENABLE_NOVNC}"
        -e "NOCA_ENABLE_TERMINAL=${WITH_TERMINAL}"
    )

    if is_rootless_podman; then
        # Map host user directly to container ubuntu (UID/GID 1000) so generated
        # 0600 credentials in STATE_DIR remain readable by the host operator.
        run_args+=("--userns=keep-id:uid=1000,gid=1000")
    fi

    if [ "${ENABLE_NOVNC}" = "1" ]; then
        run_args+=(-p "127.0.0.1:${NOVNC_PORT}:6080")
    fi
    if [ "${WITH_TERMINAL}" = "1" ]; then
        run_args+=(-p "127.0.0.1:${TERMINAL_PORT}:8002")
    fi
    if [ -n "${NOCA_VNC_PASSWORD:-}" ]; then
        run_args+=(-e "NOCA_VNC_PASSWORD=${NOCA_VNC_PASSWORD}")
    fi

    log "Starting '${CONTAINER_NAME}' from '${IMAGE_NAME}' (resolution=${RESOLUTION}, state_dir=${STATE_DIR})..."
    "${ENGINE}" "${run_args[@]}" "${IMAGE_NAME}" >/dev/null

    log "Waiting up to ${READY_TIMEOUT}s for https://127.0.0.1:${PORT}/screenshot/capabilities..."
    local elapsed=0
    while [ "${elapsed}" -lt "${READY_TIMEOUT}" ]; do
        state="$(container_state)"
        if [ "${state}" != "running" ]; then
            echo "--- Container logs (${CONTAINER_NAME}) ---" >&2
            "${ENGINE}" logs --tail 60 "${CONTAINER_NAME}" >&2 || true
            die "Container '${CONTAINER_NAME}' stopped unexpectedly (state=${state})"
        fi

        if probe_capabilities; then
            if [ "${WITH_TERMINAL}" != "1" ] || probe_terminal_health; then
                print_usage_commands
                return 0
            fi
        fi

        sleep 1
        elapsed=$((elapsed + 1))
    done

    echo "--- Container logs (${CONTAINER_NAME}) ---" >&2
    "${ENGINE}" logs --tail 60 "${CONTAINER_NAME}" >&2 || true
    die "Timed out after ${READY_TIMEOUT}s waiting for NOCA computer_controller readiness"
}

detect_engine

case "${ACTION}" in
    stop)   do_stop ;;
    status) do_status ;;
    start)  do_start ;;
esac
