#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ── Paths ─────────────────────────────────────────────────
CHAT_DIR="/Users/a10362/Documents/Github/eightton-chat"
AGENT_DIR="$SCRIPT_DIR"

# ── Colors ────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
DIM='\033[2m'
NC='\033[0m'

# ── PID tracking ──────────────────────────────────────────
PID_FILE="$SCRIPT_DIR/.pids"

cleanup() {
    echo -e "\n${YELLOW}Shutting down...${NC}"
    if [[ -f "$PID_FILE" ]]; then
        while read -r pid; do
            kill "$pid" 2>/dev/null && echo -e "${RED}  Killed PID $pid${NC}" || true
        done < "$PID_FILE"
        rm -f "$PID_FILE"
    fi
    # Force-kill by port (safety net)
    for port in 8000 3000 21001 21002 21003 21004 21005 21006 27017; do
        lsof -ti:"$port" 2>/dev/null | xargs kill -9 2>/dev/null || true
    done
    echo -e "${GREEN}Done.${NC}"
}

trap cleanup EXIT INT TERM

# ── Kill existing processes ───────────────────────────────
echo -e "${YELLOW}=== Cleaning up previous processes ===${NC}"
for port in 8000 3000 21001 21002 21003 21004 21005 21006 27017; do
    if lsof -ti:"$port" &>/dev/null; then
        lsof -ti:"$port" | xargs kill 2>/dev/null || true
        echo -e "${RED}  Killed process on :$port${NC}"
    fi
done
sleep 1
rm -f "$PID_FILE"
echo ""

# ── Kubectl context check ─────────────────────────────────
echo -e "${YELLOW}=== Checking Kubernetes ===${NC}"
if ! kubectl cluster-info &>/dev/null; then
    echo -e "${RED}  ✗ kubectl not connected. Check your kubeconfig / VPN.${NC}"
    echo -e "${RED}    Port-forwards will be skipped.${NC}"
    echo ""
    K8S_OK=false
else
    CTX=$(kubectl config current-context 2>/dev/null || echo "unknown")
    echo -e "${GREEN}  ✓ context: ${CTX}${NC}"
    K8S_OK=true
fi
echo ""

# ── Port-forward helper ──────────────────────────────────
PF_FAILURES=0

start_pf() {
    local name=$1 ns=$2 svc=$3 local_port=$4 remote_port=$5 health_path=${6:-""}

    kubectl port-forward -n "$ns" "svc/$svc" "$local_port:$remote_port" &>/dev/null &
    local pid=$!
    echo "$pid" >> "$PID_FILE"

    for i in {1..15}; do
        if lsof -ti:"$local_port" &>/dev/null; then
            if [[ -n "$health_path" ]]; then
                if curl -sf --max-time 3 "http://localhost:$local_port$health_path" &>/dev/null; then
                    echo -e "${GREEN}  ✓ $name${NC} ${DIM}:$local_port → $ns/$svc:$remote_port${NC}"
                else
                    echo -e "${YELLOW}  ~ $name${NC} ${DIM}:$local_port (port open, service not responding yet)${NC}"
                fi
            else
                echo -e "${GREEN}  ✓ $name${NC} ${DIM}:$local_port → $ns/$svc:$remote_port${NC}"
            fi
            return
        fi
        sleep 1
    done
    echo -e "${RED}  ✗ $name${NC} FAILED on :$local_port"
    PF_FAILURES=$((PF_FAILURES + 1))
}

# ── MCP Port-Forwards ────────────────────────────────────
echo -e "${YELLOW}=== Port-Forwards ===${NC}"

if [[ "$K8S_OK" == "true" ]]; then
    start_pf "eightton"    axmp-system  eightton-svc                21001 21000 "/mcp/"
    start_pf "persona"     axmp-system  eightton-persona-svc        21002 21000 "/mcp/"
    start_pf "policy"      axmp-system  eightton-policy-gateway-svc 21003 21000 "/mcp/"
    start_pf "pitcrew"     axmp-system  eightton-pit-crew-svc       21004 21000 "/mcp/"
    start_pf "monitor"     axmp-system  eightton-monitor-svc        21005 21000 "/mcp/"
    start_pf "claude-code" aiops-app    eightton-claude-code        21006 80    "/health"
    start_pf "mongodb"     aiops-app    eightton-mongodb            27017 27017

    if [[ $PF_FAILURES -gt 0 ]]; then
        echo -e "\n${RED}  ⚠ $PF_FAILURES port-forward(s) failed. Some features may not work.${NC}"
    fi
else
    echo -e "${DIM}  Skipped (no K8s connection)${NC}"
fi

echo ""

# ── Eightton Agent (port 8000) ────────────────────────────
AGENT_LOG="$AGENT_DIR/agent.log"
echo -e "${YELLOW}=== Starting Eightton Agent ===${NC}"
echo -e "  Model:   ${CYAN}$(grep DEFAULT_MODEL "$AGENT_DIR/.env" 2>/dev/null | cut -d= -f2 || echo 'default')${NC}"
echo -e "  Port:    ${CYAN}8000${NC}"
echo -e "  Log:     ${DIM}${AGENT_LOG}${NC}"

cd "$AGENT_DIR"
python3 -m uvicorn eightton_agent.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --reload \
    --log-level info >> "$AGENT_LOG" 2>&1 &
AGENT_PID=$!
echo "$AGENT_PID" >> "$PID_FILE"

# Wait for agent to be ready
for i in {1..20}; do
    if curl -sf http://localhost:8000/health &>/dev/null; then
        echo -e "${GREEN}  ✓ agent${NC} ${DIM}http://localhost:8000${NC}  (PID $AGENT_PID)"
        break
    fi
    if [[ $i -eq 20 ]]; then
        echo -e "${RED}  ✗ agent FAILED to start${NC}"
    fi
    sleep 1
done
echo ""

# ── Eightton Chat (port 3000) ────────────────────────────
echo -e "${YELLOW}=== Starting Eightton Chat ===${NC}"
echo -e "  Port:    ${CYAN}3000${NC}"

cd "$CHAT_DIR"
npm run dev -- --port 3000 &>/dev/null &
CHAT_PID=$!
echo "$CHAT_PID" >> "$PID_FILE"

# Wait for chat to be ready
for i in {1..30}; do
    if curl -sf http://localhost:3000 &>/dev/null; then
        echo -e "${GREEN}  ✓ chat${NC}  ${DIM}http://localhost:3000${NC}  (PID $CHAT_PID)"
        break
    fi
    if [[ $i -eq 30 ]]; then
        echo -e "${RED}  ✗ chat FAILED to start${NC}"
    fi
    sleep 1
done
echo ""

# ── Summary ──────────────────────────────────────────────
echo -e "${GREEN}=== All Services Running ===${NC}"
echo -e "  ${CYAN}Agent${NC}       http://localhost:8000"
echo -e "  ${CYAN}Chat${NC}        http://localhost:3000"
echo -e "  ${CYAN}MCP${NC}         eightton(:21001) persona(:21002) policy(:21003)"
echo -e "              pitcrew(:21004) monitor(:21005) claude-code(:21006)"
echo -e "  ${CYAN}MongoDB${NC}     localhost:27017"
echo ""
echo -e "${DIM}Press Ctrl+C to stop all services${NC}"

# ── Wait forever ──────────────────────────────────────────
wait
