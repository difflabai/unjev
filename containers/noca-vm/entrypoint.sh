#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone entrypoint for the NOCA X11 desktop + controller container.
# Starts TigerVNC (:1) -> D-Bus -> AT-SPI -> Xfce4 -> optional noVNC (:6080) ->
# NOCA computer_controller (HTTPS :8000) + optional terminal_controller (HTTPS :8002).

set -euo pipefail

NOCA_RESOLUTION="${NOCA_RESOLUTION:-960x576}"
NOCA_DEPTH="${NOCA_DEPTH:-24}"
NOCA_ENABLE_NOVNC="${NOCA_ENABLE_NOVNC:-1}"
NOCA_ENABLE_TERMINAL="${NOCA_ENABLE_TERMINAL:-0}"
NOCA_STATE_DIR="${NOCA_STATE_DIR:-/var/lib/noca-state}"
NOCA_LOG_DIR="${NOCA_LOG_DIR:-/var/log/noca}"
NOCA_SERVICES_DIR="${NOCA_SERVICES_DIR:-/opt/noca/services}"
NOCA_DISPLAY="${NOCA_DISPLAY:-:1}"
NOCA_COMPUTER_PORT="${NOCA_COMPUTER_PORT:-8000}"
NOCA_NOVNC_PORT="${NOCA_NOVNC_PORT:-6080}"
NOCA_VNC_PORT="${NOCA_VNC_PORT:-5901}"
NOCA_VNC_PASSWORD="${NOCA_VNC_PASSWORD:-}"
NOCA_CERT_EXTRA_SANS="${NOCA_CERT_EXTRA_SANS:-}"

log() {
    printf '[noca-vm] %s\n' "$*"
}

die() {
    printf '[noca-vm] ERROR: %s\n' "$*" >&2
    exit 1
}

is_truthy() {
    case "${1,,}" in
        1|true|yes|on) return 0 ;;
        *) return 1 ;;
    esac
}

# Validate configurable desktop geometry and depth early.
if [[ ! "${NOCA_RESOLUTION}" =~ ^[0-9]+x[0-9]+$ ]]; then
    die "Invalid NOCA_RESOLUTION='${NOCA_RESOLUTION}' (expected WxH, e.g. 960x576 or 1920x1080)"
fi
case "${NOCA_DEPTH}" in
    16|24|32) ;;
    *) die "Invalid NOCA_DEPTH='${NOCA_DEPTH}' (expected 16, 24, or 32)" ;;
esac
if [[ ! "${NOCA_DISPLAY}" =~ ^:[0-9]+$ ]]; then
    die "Invalid NOCA_DISPLAY='${NOCA_DISPLAY}' (expected :N, e.g. :1)"
fi

# Strictly isolate from any host Wayland session variables; NOCA's Linux visual adapter
# fails closed whenever XDG_SESSION_TYPE=wayland or WAYLAND_DISPLAY is present.
unset WAYLAND_DISPLAY SESSION_MANAGER
export XDG_SESSION_TYPE="x11"
export DISPLAY="${NOCA_DISPLAY}"
export XAUTHORITY="${HOME}/.Xauthority"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/runtime-$(id -u)}"
export XDG_CURRENT_DESKTOP="XFCE"
export XDG_SESSION_DESKTOP="xfce"
export DESKTOP_SESSION="xfce"
export GTK_MODULES="gail:atk-bridge"
export NO_AT_BRIDGE="0"
export QT_ACCESSIBILITY="1"
export ACCESSIBILITY_ENABLED="1"
# Prevent WebKitGTK (epiphany-browser) WebProcess crashes under software Xtigervnc
# and unprivileged rootless containers where DRI3/DMABUF and nested bwrap are absent.
export WEBKIT_DISABLE_DMABUF_RENDERER="${WEBKIT_DISABLE_DMABUF_RENDERER:-1}"
export WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS="${WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS:-1}"

init_runtime_dirs() {
    mkdir -p "${XDG_RUNTIME_DIR}" "${NOCA_STATE_DIR}"
    chmod 700 "${XDG_RUNTIME_DIR}" "${NOCA_STATE_DIR}"
    if ! mkdir -p "${NOCA_LOG_DIR}/logs" 2>/dev/null || [ ! -w "${NOCA_LOG_DIR}" ]; then
        NOCA_LOG_DIR="${HOME}/.local/state/noca"
        mkdir -p "${NOCA_LOG_DIR}/logs"
    fi
}

CHILD_PIDS=()

register_pid() {
    CHILD_PIDS+=("$1")
}

cleanup() {
    local status=$?
    trap - TERM INT EXIT
    if [ "${#CHILD_PIDS[@]}" -gt 0 ]; then
        log "Shutting down child processes..."
        for (( idx=${#CHILD_PIDS[@]}-1; idx>=0; idx-- )); do
            pid="${CHILD_PIDS[$idx]}"
            if kill -0 "${pid}" 2>/dev/null; then
                kill -TERM "${pid}" 2>/dev/null || true
            fi
        done
        for _ in $(seq 1 20); do
            alive=0
            for pid in "${CHILD_PIDS[@]}"; do
                if kill -0 "${pid}" 2>/dev/null; then
                    alive=1
                    break
                fi
            done
            [ "${alive}" -eq 0 ] && break
            sleep 0.25
        done
        for pid in "${CHILD_PIDS[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                kill -KILL "${pid}" 2>/dev/null || true
            fi
        done
    fi
    exit "${status}"
}

ensure_tls_and_token() {
    local ca_crt="${NOCA_STATE_DIR}/ca.crt"
    local srv_crt="${NOCA_STATE_DIR}/server.crt"
    local srv_key="${NOCA_STATE_DIR}/server.key"
    local token_file="${NOCA_STATE_DIR}/token"

    if [ ! -s "${ca_crt}" ] || [ ! -s "${srv_crt}" ] || [ ! -s "${srv_key}" ]; then
        log "Generating self-signed CA and TLS server certificate in ${NOCA_STATE_DIR}..."
        local tmp_tls
        tmp_tls="$(mktemp -d)"
        (
            umask 077
            local san="DNS:localhost,IP:127.0.0.1"
            if [ -n "${NOCA_CERT_EXTRA_SANS}" ]; then
                san="${san},${NOCA_CERT_EXTRA_SANS}"
            fi

            # Two-tier CA + leaf cert satisfies strict X.509 verification in OpenSSL 3+
            # and Python 3.11+ ssl.create_default_context(cafile=ca.crt).
            openssl req -x509 -newkey rsa:3072 -noenc -sha256 -days 365 \
                -keyout "${tmp_tls}/ca.key" \
                -out "${tmp_tls}/ca.crt" \
                -subj "/CN=NOCA Standalone VM Local CA" \
                -addext "basicConstraints=critical,CA:TRUE,pathlen:0" \
                -addext "keyUsage=critical,keyCertSign,cRLSign" \
                -addext "subjectKeyIdentifier=hash" \
                >/dev/null 2>&1

            openssl req -newkey rsa:3072 -noenc -sha256 \
                -keyout "${tmp_tls}/server.key" \
                -out "${tmp_tls}/server.csr" \
                -subj "/CN=localhost" \
                >/dev/null 2>&1

            cat > "${tmp_tls}/server.ext" <<EOF
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=${san}
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid,issuer
EOF

            openssl x509 -req -in "${tmp_tls}/server.csr" \
                -CA "${tmp_tls}/ca.crt" \
                -CAkey "${tmp_tls}/ca.key" \
                -CAcreateserial \
                -out "${tmp_tls}/server.crt" \
                -days 365 -sha256 \
                -extfile "${tmp_tls}/server.ext" \
                >/dev/null 2>&1

            install -m 0644 "${tmp_tls}/ca.crt" "${ca_crt}.tmp"
            install -m 0644 "${tmp_tls}/server.crt" "${srv_crt}.tmp"
            install -m 0600 "${tmp_tls}/server.key" "${srv_key}.tmp"
            mv -f "${ca_crt}.tmp" "${ca_crt}"
            mv -f "${srv_crt}.tmp" "${srv_crt}"
            mv -f "${srv_key}.tmp" "${srv_key}"
        )
        rm -rf "${tmp_tls}"
    else
        log "Reusing existing TLS certificates from ${NOCA_STATE_DIR}."
    fi

    if [ ! -s "${token_file}" ]; then
        log "Generating bearer auth token in ${token_file}..."
        (
            umask 077
            local tok
            tok="$(openssl rand -hex 32)"
            printf '%s\n' "${tok}" > "${token_file}.tmp"
            chmod 0600 "${token_file}.tmp"
            mv -f "${token_file}.tmp" "${token_file}"
        )
    else
        log "Reusing existing bearer auth token from ${token_file}."
    fi
}

start_x11_vnc() {
    local display_num="${NOCA_DISPLAY#:}"
    rm -f "/tmp/.X${display_num}-lock" "/tmp/.X11-unix/X${display_num}" 2>/dev/null || true

    # Generate a fresh MIT-MAGIC-COOKIE-1 Xauthority entry for this display.
    rm -f "${XAUTHORITY}"
    touch "${XAUTHORITY}"
    chmod 0600 "${XAUTHORITY}"
    local cookie
    cookie="$(mcookie)"
    xauth -f "${XAUTHORITY}" add "${DISPLAY}" . "${cookie}"

    local -a vnc_args=(
        "${DISPLAY}"
        -geometry "${NOCA_RESOLUTION}"
        -depth "${NOCA_DEPTH}"
        -auth "${XAUTHORITY}"
        -rfbport "${NOCA_VNC_PORT}"
        -localhost yes
        -AlwaysShared
        -desktop "NOCA VM (${NOCA_RESOLUTION})"
    )

    if [ -n "${NOCA_VNC_PASSWORD}" ]; then
        local vnc_dir="${HOME}/.vnc"
        mkdir -p "${vnc_dir}"
        chmod 700 "${vnc_dir}"
        printf '%s\n' "${NOCA_VNC_PASSWORD}" | vncpasswd -f > "${vnc_dir}/passwd"
        chmod 0600 "${vnc_dir}/passwd"
        vnc_args+=(-SecurityTypes VncAuth -rfbauth "${vnc_dir}/passwd")
    else
        # Bound strictly to container loopback 127.0.0.1:5901; host publishes noVNC on 127.0.0.1 only.
        vnc_args+=(-SecurityTypes None)
    fi

    log "Starting Xtigervnc on ${DISPLAY} (${NOCA_RESOLUTION}x${NOCA_DEPTH}, rfbport=${NOCA_VNC_PORT})..."
    Xtigervnc "${vnc_args[@]}" > "${NOCA_LOG_DIR}/logs/xtigervnc.log" 2>&1 &
    local vnc_pid=$!
    register_pid "${vnc_pid}"

    for _ in $(seq 1 60); do
        if ! kill -0 "${vnc_pid}" 2>/dev/null; then
            tail -n 50 "${NOCA_LOG_DIR}/logs/xtigervnc.log" >&2 || true
            die "Xtigervnc exited before X11 display ${DISPLAY} became ready"
        fi
        if xdpyinfo -display "${DISPLAY}" >/dev/null 2>&1; then
            log "X11 display ${DISPLAY} is ready."
            return 0
        fi
        sleep 0.25
    done
    die "Timed out waiting for X11 display ${DISPLAY}"
}

start_dbus_and_atspi() {
    local bus_sock="${XDG_RUNTIME_DIR}/bus"
    rm -f "${bus_sock}"
    export DBUS_SESSION_BUS_ADDRESS="unix:path=${bus_sock}"

    log "Starting session D-Bus at ${DBUS_SESSION_BUS_ADDRESS}..."
    dbus-daemon --session --address="${DBUS_SESSION_BUS_ADDRESS}" --nofork --nopidfile \
        > "${NOCA_LOG_DIR}/logs/dbus.log" 2>&1 &
    local dbus_pid=$!
    register_pid "${dbus_pid}"

    for _ in $(seq 1 40); do
        if ! kill -0 "${dbus_pid}" 2>/dev/null; then
            tail -n 50 "${NOCA_LOG_DIR}/logs/dbus.log" >&2 || true
            die "Session dbus-daemon exited unexpectedly"
        fi
        if [ -S "${bus_sock}" ]; then
            break
        fi
        sleep 0.25
    done
    [ -S "${bus_sock}" ] || die "Timed out waiting for session D-Bus socket ${bus_sock}"

    # Enable toolkit accessibility so GTK/Xfce/Epiphany expose AT-SPI trees.
    if command -v gsettings >/dev/null 2>&1; then
        gsettings set org.gnome.desktop.interface toolkit-accessibility true >/dev/null 2>&1 || true
    fi

    local atspi_launcher=""
    for candidate in /usr/libexec/at-spi-bus-launcher /usr/lib/at-spi2-core/at-spi-bus-launcher; do
        if [ -x "${candidate}" ]; then
            atspi_launcher="${candidate}"
            break
        fi
    done
    if [ -n "${atspi_launcher}" ]; then
        log "Starting AT-SPI bus launcher (${atspi_launcher})..."
        "${atspi_launcher}" --launch-immediately > "${NOCA_LOG_DIR}/logs/atspi.log" 2>&1 &
        register_pid "$!"
    else
        log "Warning: at-spi-bus-launcher not found; semantic accessibility may be unavailable."
    fi
}

ewmh_ready() {
    local check_out stacking_out active_out
    check_out="$(xprop -display "${DISPLAY}" -root _NET_SUPPORTING_WM_CHECK 2>/dev/null || true)"
    [[ "${check_out}" == *"window id # 0x"* ]] || return 1
    stacking_out="$(xprop -display "${DISPLAY}" -root _NET_CLIENT_LIST_STACKING 2>/dev/null || true)"
    [[ "${stacking_out}" == *"window id"* ]] || return 1
    active_out="$(xprop -display "${DISPLAY}" -root _NET_ACTIVE_WINDOW 2>/dev/null || true)"
    [[ "${active_out}" == *"window id"* ]] || return 1
}

start_desktop() {
    log "Starting Xfce4 desktop session..."
    xfce4-session > "${NOCA_LOG_DIR}/logs/xfce4-session.log" 2>&1 &
    local desktop_pid=$!
    register_pid "${desktop_pid}"

    # Wait until xfwm4 registers EWMH properties (_NET_SUPPORTING_WM_CHECK, _NET_ACTIVE_WINDOW);
    # NOCA's X11VisualNative._initialize() probes EWMH once on startup.
    local waited=0
    while [ "${waited}" -lt 60 ]; do
        if ewmh_ready; then
            log "EWMH window manager is active."
            break
        fi
        sleep 0.25
        waited=$((waited + 1))
    done

    if ! ewmh_ready; then
        log "xfce4-session did not register EWMH in time; launching xfwm4 fallback..."
        xfwm4 --replace > "${NOCA_LOG_DIR}/logs/xfwm4.log" 2>&1 &
        register_pid "$!"
        for _ in $(seq 1 40); do
            if ewmh_ready; then
                log "xfwm4 EWMH window manager is active."
                break
            fi
            sleep 0.25
        done
    fi

    ewmh_ready || die "EWMH window manager failed to initialize on ${DISPLAY}"

    # Prevent X11 screen blanking / DPMS during long agent sessions.
    xset -display "${DISPLAY}" s off -dpms s noblank >/dev/null 2>&1 || true
}

start_novnc() {
    if ! is_truthy "${NOCA_ENABLE_NOVNC}"; then
        return 0
    fi
    if ! command -v websockify >/dev/null 2>&1 || [ ! -d /usr/share/novnc ]; then
        log "Warning: websockify or /usr/share/novnc missing; skipping noVNC."
        return 0
    fi
    log "Starting noVNC on 0.0.0.0:${NOCA_NOVNC_PORT} -> 127.0.0.1:${NOCA_VNC_PORT}..."
    websockify --web=/usr/share/novnc "0.0.0.0:${NOCA_NOVNC_PORT}" "127.0.0.1:${NOCA_VNC_PORT}" \
        > "${NOCA_LOG_DIR}/logs/novnc.log" 2>&1 &
    register_pid "$!"
}

start_controllers() {
    local computer_bin="${NOCA_SERVICES_DIR}/computer_controller"
    local terminal_bin="${NOCA_SERVICES_DIR}/terminal_controller"

    [ -x "${computer_bin}" ] || die "Missing executable ${computer_bin}"

    # Configure mandatory TLS and bearer-token environment variables read by NOCA's
    # service_transport.py, computer_controller/api/auth.py, and http_auth/middleware.py.
    export NOCA_SERVICE_TLS_CERT_FILE="${NOCA_STATE_DIR}/server.crt"
    export NOCA_SERVICE_TLS_KEY_FILE="${NOCA_STATE_DIR}/server.key"
    export NOCA_SERVICE_TLS_CA_FILE="${NOCA_STATE_DIR}/ca.crt"
    export NOCA_SERVICE_AUTH_TOKEN_FILE="${NOCA_STATE_DIR}/token"
    export NOCA_SERVICE_AUTH_PUBLIC_DOCS="false"
    export COMPUTER_INTERACTION_HOST="0.0.0.0"
    export COMPUTER_INTERACTION_PORT="${NOCA_COMPUTER_PORT}"
    export TERMINAL_WORKING_DIRECTORY="${TERMINAL_WORKING_DIRECTORY:-${HOME}}"

    # Run with writable working directory so PyInstaller binaries can write ./logs/*.log.
    cd "${NOCA_LOG_DIR}"

    if is_truthy "${NOCA_ENABLE_TERMINAL}"; then
        [ -x "${terminal_bin}" ] || die "NOCA_ENABLE_TERMINAL=1 requested, but ${terminal_bin} is missing"
        log "Starting NOCA terminal_controller on https://0.0.0.0:8002..."
        "${terminal_bin}" > "${NOCA_LOG_DIR}/logs/terminal_controller.stdout.log" 2>&1 &
        register_pid "$!"
    fi

    log "Starting NOCA computer_controller on https://0.0.0.0:${NOCA_COMPUTER_PORT}..."
    "${computer_bin}" > "${NOCA_LOG_DIR}/logs/computer_controller.stdout.log" 2>&1 &
    local computer_pid=$!
    register_pid "${computer_pid}"

    log "NOCA VM services started (DISPLAY=${DISPLAY}, resolution=${NOCA_RESOLUTION})."
    wait "${computer_pid}"
}

main() {
    trap cleanup TERM INT EXIT
    init_runtime_dirs
    ensure_tls_and_token
    start_x11_vnc
    start_dbus_and_atspi
    start_desktop
    start_novnc
    start_controllers
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
