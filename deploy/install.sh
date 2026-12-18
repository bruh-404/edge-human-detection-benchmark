#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/bruh-404/edge-human-detection-benchmark.git"
RAW_BASE="https://raw.githubusercontent.com/bruh-404/edge-human-detection-benchmark/main"
INSTALL_DIR="/opt/edge-guard"
CONFIG_DIR="/etc/edge-guard"
DATA_DIR="/var/lib/edge-guard"
BIN_PATH="/usr/local/bin/edge-guard"
SERVICE_PATH="/etc/systemd/system/edge-guard.service"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

log_info() { echo -e "${CYAN}[INFO]${NC} $1"; }
log_ok()   { echo -e "${GREEN}[OK]${NC}   $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_err()  { echo -e "${RED}[ERR]${NC}  $1"; }

if [[ "${EUID}" -ne 0 ]]; then
    log_err "Please run as root (use: sudo bash install.sh)"
    exit 1
fi

ARCH=$(uname -m)
PLATFORM="linux"
if [[ -f /etc/nv_tegra_release ]]; then
    PLATFORM="jetson"
elif grep -qi "raspberry pi" /proc/device-tree/model 2>/dev/null; then
    PLATFORM="raspberry_pi"
fi

echo -e "${BLUE}==============================================================${NC}"
echo -e "${BLUE}   Edge-Guard Surveillance Installer (${PLATFORM} / ${ARCH})   ${NC}"
echo -e "${BLUE}==============================================================${NC}"

if command -v apt-get >/dev/null 2>&1; then
    log_info "Installing system prerequisites via apt..."
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq python3 python3-venv python3-pip curl git ffmpeg libglib2.0-0 libsm6 libxext6 libxrender1 >/dev/null
    apt-get install -y -qq libgl1 >/dev/null 2>&1 || apt-get install -y -qq libgl1-mesa-glx >/dev/null 2>&1 || true
else
    log_warn "apt-get not detected; ensure python3, python3-venv, curl, git, and ffmpeg are installed."
fi

mkdir -p "${INSTALL_DIR}/app" "${INSTALL_DIR}/weights" "${CONFIG_DIR}" "${DATA_DIR}/recordings" "${DATA_DIR}/snapshots"

log_info "Downloading Edge-Guard application modules..."
for fname in service.py detectors.py recorder.py notifier.py web_ui.py cli_helper.py requirements-deploy.txt config.yaml edge-guard edge-guard.service; do
    curl -fsSL "${RAW_BASE}/deploy/${fname}" -o "${INSTALL_DIR}/app/${fname}"
done

log_info "Downloading default retrained surveillance weights (YOLOv9t & YOLOv8n)..."
curl -fsSL "${RAW_BASE}/weights/retrained/yolov9t_retrained.pt" -o "${INSTALL_DIR}/weights/yolov9t_retrained.pt"
curl -fsSL "${RAW_BASE}/weights/retrained/yolov8n_retrained.pt" -o "${INSTALL_DIR}/weights/yolov8n_retrained.pt"

if [[ ! -f "${CONFIG_DIR}/config.yaml" ]]; then
    cp "${INSTALL_DIR}/app/config.yaml" "${CONFIG_DIR}/config.yaml"
    log_ok "Created initial configuration at ${CONFIG_DIR}/config.yaml"
else
    log_warn "Existing configuration preserved at ${CONFIG_DIR}/config.yaml"
fi

log_info "Setting up Python virtual environment..."
if [[ "${PLATFORM}" == "jetson" ]]; then
    python3 -m venv --system-site-packages "${INSTALL_DIR}/venv"
else
    python3 -m venv "${INSTALL_DIR}/venv"
fi

"${INSTALL_DIR}/venv/bin/pip" install --upgrade pip setuptools wheel -q
"${INSTALL_DIR}/venv/bin/pip" install -r "${INSTALL_DIR}/app/requirements-deploy.txt" -q

if [[ "${PLATFORM}" == "raspberry_pi" ]]; then
    log_info "Installing OpenVINO runtime for Raspberry Pi CPU acceleration..."
    "${INSTALL_DIR}/venv/bin/pip" install openvino -q || log_warn "OpenVINO optional install skipped."
fi

cp "${INSTALL_DIR}/app/edge-guard" "${BIN_PATH}"
chmod +x "${BIN_PATH}" "${INSTALL_DIR}/app/service.py" "${INSTALL_DIR}/app/cli_helper.py"

cp "${INSTALL_DIR}/app/edge-guard.service" "${SERVICE_PATH}"

if command -v systemctl >/dev/null 2>&1; then
    systemctl daemon-reload
    systemctl enable edge-guard.service >/dev/null 2>&1 || true
    log_ok "Systemd service installed and enabled for boot auto-recovery."
fi

echo ""
echo -e "${GREEN}==============================================================${NC}"
echo -e "${GREEN}  Edge-Guard installed successfully!                          ${NC}"
echo -e "${GREEN}==============================================================${NC}"
echo -e "  Run the interactive control menu anytime with:"
echo -e "    ${YELLOW}edge-guard${NC}"
echo ""
echo -e "  Configuration file : ${CYAN}${CONFIG_DIR}/config.yaml${NC}"
echo -e "  Weights directory  : ${CYAN}${INSTALL_DIR}/weights/${NC}"
echo -e "  Recordings & Logs  : ${CYAN}${DATA_DIR}/${NC}"
echo ""
