#!/usr/bin/env bash
# Native Metal 4.1 + Quad-Rail TB5 RDMA engine for Amazon-FMR/Ergo (MXFP4)
# across dual 512 GiB Apple M5 Ultra Mac Studios.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

D="$SCRIPT_DIR"
if [[ -f "$D/.env" ]]; then set -a; source "$D/.env"; set +a; fi
BIN="$D/build/ergo-metal"
MLIB="$D/build/ergo.metallib"
TOPS="${PEER_HOST:-${ERGO_PEER_HOST:-mac-rank1}}"
PEER_ROOT="${PEER_ROOT:-${ERGO_PEER_ROOT:-\$HOME/ergo-metal}}"

MODEL="${MODEL_DIR:-${ERGO_MODEL:-$HOME/models/Ergo}}"
PEER_MODEL="${PEER_MODEL_DIR:-$MODEL}"
DRAFT_MODEL="${DRAFT_DIR:-${ERGO_DRAFT_MODEL-$HOME/models/Ergo-dspark}}"
PEER_DRAFT_MODEL="${PEER_DRAFT_DIR:-$DRAFT_MODEL}"
SPEC_K="${ERGO_SPEC_K:-8}"
SPEC_CONF="${ERGO_SPEC_CONF:-0.25}"
SPEC_TREE="${ERGO_SPEC_TREE:-12}"
SPEC_TREE_THRESH="${ERGO_SPEC_TREE_THRESH:-0.10}"
EP_REP="${ERGO_EP_REP:-24}"
HOT_EXPERTS="${ERGO_HOT_EXPERTS:-$D/configs/hot_experts_ergo.json}"
CHUNK_SIZE="${ERGO_CHUNK:-4096}"
SLOTS="${ERGO_SLOTS:-16}"
CTX="${ERGO_CTX:-1048576}"
DRAFT_LM_Q4="${ERGO_DRAFT_LM_Q4:-1}"
PORT="${PORT:-${ERGO_METAL_PORT:-8092}}"
RDMA_PORT="${RDMA_PORT:-${ERGO_RDMA_PORT:-52559}}"
PEER_IP="${RANK0_IP:-${ERGO_PEER_IP:-192.168.0.1}}"
DEV0="${RDMA_DEV0:-${ERGO_RDMA_DEV0:-rdma_en13}}"
DEV1="${RDMA_DEV1:-${ERGO_RDMA_DEV1:-rdma_en4}}"
DEV2="${RDMA_DEV2:-${ERGO_RDMA_DEV2:-rdma_en3}}"
DEV3="${RDMA_DEV3:-${ERGO_RDMA_DEV3:-rdma_en2}}"
PID0=logs/rank0.pid
PID1=logs/rank1_ssh.pid

resolve_peer_paths() {
  if [[ "$PEER_ROOT" == '$HOME/'* ]]; then
    local rhome
    rhome="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$TOPS" 'printf %s "$HOME"' 2>/dev/null || true)"
    if [[ -n "$rhome" ]]; then
      PEER_ROOT="${rhome}${PEER_ROOT#\$HOME}"
    fi
  fi
  PEER_BIN="$PEER_ROOT/build/ergo-metal"
  PEER_MLIB="$PEER_ROOT/build/ergo.metallib"
  PEER_HOT_EXPERTS="${PEER_HOT_EXPERTS:-$PEER_ROOT/configs/hot_experts_ergo.json}"
}

running() { [[ -f $PID0 ]] && kill -0 "$(cat "$PID0")" 2>/dev/null; }

others_busy() {
  if [[ "${SKIP_CONFLICT_CHECK:-0}" == "1" ]]; then
    return 1
  fi
  local busy=""
  local pat="mlx-serve --serve|mlx-serve worker|mlx_vlm.server|mlx_lm.server|mlx_lm server|omlx serve|deepseek-v41-mlx-lm/serve.py|ergo/serve.py|tensorfold-native (serve|bench)|muse-spark-metal(-fp8)? serve"
  pgrep -f "$pat" >/dev/null && busy+=" rank0"
  ssh -o ConnectTimeout=5 "$TOPS" "pgrep -f \"$pat\" >/dev/null" && busy+=" $TOPS"
  [[ -n $busy ]] && { echo "Another large model server is running on:$busy (stop it first or set SKIP_CONFLICT_CHECK=1)"; return 0; }
  return 1
}

do_build() {
  make -j8
}

do_sync() {
  resolve_peer_paths
  ssh -o ConnectTimeout=5 "$TOPS" "mkdir -p '$PEER_ROOT'"
  rsync -a --exclude logs --exclude .git --exclude .DS_Store --exclude '*.baseline' ./ "$TOPS:$PEER_ROOT/"
}

do_stop() {
  if [[ -f $PID0 ]]; then
    kill -TERM "$(cat "$PID0")" 2>/dev/null || true
  fi
  pkill -TERM -x ergo-metal 2>/dev/null || true
  ssh -o ConnectTimeout=5 "$TOPS" "pkill -TERM -x ergo-metal" 2>/dev/null || true
  for _ in $(seq 1 30); do
    pgrep -x ergo-metal >/dev/null 2>&1 || ssh -o ConnectTimeout=5 "$TOPS" "pgrep -x ergo-metal" >/dev/null 2>&1 || break
    sleep 0.5
  done
  pkill -KILL -x ergo-metal 2>/dev/null || true
  ssh -o ConnectTimeout=5 "$TOPS" "pkill -KILL -x ergo-metal" 2>/dev/null || true
  if [[ -f $PID1 ]]; then
    kill "$(cat "$PID1")" 2>/dev/null || true
  fi
  rm -f "$PID0" "$PID1"
  echo "stopped"
}

do_start() {
  running && { echo "Already running (pid $(cat "$PID0")) on port $PORT"; exit 0; }
  others_busy && exit 1
  [[ -x $BIN && -f $MLIB ]] || { echo "Build first: ./em build"; exit 1; }
  resolve_peer_paths
  mkdir -p logs
  [[ -f logs/rank0.log ]] && mv logs/rank0.log logs/rank0.prev.log
  [[ -f logs/rank1.log ]] && mv logs/rank1.log logs/rank1.prev.log

  local extra=("$@")
  local draft_args=()
  if [[ -n $DRAFT_MODEL && -d $DRAFT_MODEL ]]; then
    draft_args=(--draft-model "$DRAFT_MODEL" --spec-k "$SPEC_K" --spec-conf "$SPEC_CONF" --spec-tree "$SPEC_TREE" --spec-tree-thresh "$SPEC_TREE_THRESH")
    [[ $DRAFT_LM_Q4 -eq 1 ]] && draft_args+=(--draft-lm-q4)
  fi
  local ep_args=()
  if [[ $EP_REP -gt 0 ]]; then
    ep_args=(--ep-rep "$EP_REP" --hot-experts "$HOT_EXPERTS")
  fi
  nohup caffeinate -dis taskpolicy -a -t 0 -l 0 "$BIN" serve \
    --model "$MODEL" --metallib "$MLIB" \
    --chunk "$CHUNK_SIZE" --ctx "$CTX" --slots "$SLOTS" \
    ${ep_args[@]+"${ep_args[@]}"} \
    ${draft_args[@]+"${draft_args[@]}"} \
    --rank 0 --world 2 --peer-ip "$PEER_IP" --rdma-port "$RDMA_PORT" \
    --rdma-dev0 "$DEV0" --rdma-dev1 "$DEV1" --rdma-dev2 "$DEV2" --rdma-dev3 "$DEV3" \
    --host 0.0.0.0 --port "$PORT" --model-id Ergo \
    ${extra[@]+"${extra[@]}"} \
    > logs/rank0.log 2>&1 < /dev/null &
  echo $! > "$PID0"

  sleep 0.5
  local draft_str=""
  if [[ -n $DRAFT_MODEL && -d $DRAFT_MODEL ]]; then
    draft_str="--draft-model '$PEER_DRAFT_MODEL' --spec-k $SPEC_K --spec-conf $SPEC_CONF --spec-tree $SPEC_TREE --spec-tree-thresh $SPEC_TREE_THRESH"
    [[ $DRAFT_LM_Q4 -eq 1 ]] && draft_str+=" --draft-lm-q4"
  fi
  local ep_str=""
  if [[ $EP_REP -gt 0 ]]; then
    ep_str="--ep-rep $EP_REP --hot-experts '$PEER_HOT_EXPERTS'"
  fi
  local peer_env=""
  for ev in ERGO_RDMA_STREAM ERGO_PIPE_CB ERGO_SPIN_WAIT_MS ERGO_RUNTIME_METAL ERGO_SPLIT_BANKS ERGO_KA_MS ERGO_SK4_BN32 ERGO_LOCAL_DRAFT ERGO_WARM_LAYERS ERGO_PLD ERGO_PREFILL_EP_BAL ERGO_DB_PREFILL ERGO_R3_SEG128 ERGO_R3_DEC ERGO_WARM_KV_PAGES ERGO_MAX_KV_PAGES; do
    if [[ -n "${!ev:-}" ]]; then
      peer_env+="$ev='${!ev}' "
    fi
  done
  nohup ssh -o BatchMode=yes -o ServerAliveInterval=15 "$TOPS" \
    "${peer_env}caffeinate -dis taskpolicy -a -t 0 -l 0 '$PEER_BIN' serve --model '$PEER_MODEL' --metallib '$PEER_MLIB' --chunk $CHUNK_SIZE --ctx $CTX --slots $SLOTS $ep_str $draft_str --rank 1 --world 2 --peer-ip '$PEER_IP' --rdma-port $RDMA_PORT --rdma-dev0 '$DEV0' --rdma-dev1 '$DEV1' --rdma-dev2 '$DEV2' --rdma-dev3 '$DEV3' --model-id Ergo ${extra[*]+"${extra[*]}"}" \
    > logs/rank1.log 2>&1 < /dev/null &
  echo $! > "$PID1"

  echo -n "loading Amazon-FMR/Ergo (native Metal 4.1${DRAFT_MODEL:+ + Ergo-dspark K=$SPEC_K conf=$SPEC_CONF tree=$SPEC_TREE}${EP_REP:+ ep_rep=$EP_REP}) across both Mac Studios (~28 s)"
  for _ in $(seq 1 240); do
    if curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then
      echo
      echo "Ready: http://127.0.0.1:$PORT/v1  (model: Ergo)"
      grep -E "loaded weights|dspark.*ready|Listening" logs/rank0.log logs/rank1.log 2>/dev/null || true
      exit 0
    fi
    if ! running; then
      echo
      echo "FAILED — tail of logs/rank0.log & logs/rank1.log:"
      tail -20 logs/rank0.log logs/rank1.log
      do_stop >/dev/null 2>&1
      exit 1
    fi
    echo -n .; sleep 1
  done
  echo
  echo "Timed out waiting for startup; see ./em logs"
  exit 1
}

usage() {
  cat <<'EOF'
Usage: ./em <command> [options]

Commands:
  build                      Compile Metal 4.1 .metallib + C++20 binary
  sync                       Rsync sources & build artifacts to PEER_HOST
  start [extra flags...]     Launch Rank 0 (local) + Rank 1 (PEER_HOST) over quad-rail TB5 RDMA
  stop                       Graceful SIGTERM drain + cleanup on both Macs
  restart [extra flags...]   Stop then start
  status                     HTTP health + unified memory on both Macs
  logs                       Follow logs/rank0.log & logs/rank1.log
  test                       Verify /health, /v1/models, chat+reasoning, tool calling, modality 400
  bench|spec-bench|stage0-probe|calibrate-hot-experts [flags...]
                             Run dual-Mac direct-engine benchmarks & calibration

Environment Variables:
  PEER_HOST / ERGO_PEER_HOST       Rank 1 SSH alias (default: mac-rank1)
  PEER_ROOT / ERGO_PEER_ROOT       Rank 1 install dir (default: $HOME/ergo-metal)
  MODEL_DIR / ERGO_MODEL           Ergo MXFP4 model dir on Rank 0 (default: $HOME/models/Ergo)
  PEER_MODEL_DIR                   Ergo MXFP4 model dir on Rank 1 (default: MODEL_DIR)
  DRAFT_DIR / ERGO_DRAFT_MODEL     Ergo-dspark draft dir on Rank 0 (default: $HOME/models/Ergo-dspark; "" disables)
  PEER_DRAFT_DIR                   Ergo-dspark draft dir on Rank 1 (default: DRAFT_DIR)
  PORT / ERGO_METAL_PORT           HTTP port (default: 8092)
  RDMA_PORT / ERGO_RDMA_PORT       RDMA handshake TCP port (default: 52559)
  RANK0_IP / ERGO_PEER_IP          Rank 0 TB5 Bridge IPv4 (default: 192.168.0.1)
  RDMA_DEV0..3 / ERGO_RDMA_DEV0..3 RDMA devices (default: rdma_en13, rdma_en4, rdma_en3, rdma_en2)
  ERGO_SPEC_K / ERGO_SPEC_CONF     Speculative width & adaptive confidence threshold (default: 8 / 0.25)
  ERGO_SPEC_TREE / ERGO_SPEC_TREE_THRESH  Markov tree nodes & threshold (default: 12 / 0.10)
  ERGO_EP_REP / ERGO_HOT_EXPERTS   Replicated hot experts count & JSON table (default: 24)
  ERGO_CTX / ERGO_SLOTS            Max context length (default: 1048576) & concurrent slots (default: 16)
  ERGO_WARM_KV_PAGES / ERGO_MAX_KV_PAGES  Pre-allocated warm 16K KV pages (default: slots=16 -> 8 GiB) & max pool pages (default: 64 -> 32 GiB)
  ERGO_CHUNK / ERGO_DRAFT_LM_Q4    Prefill chunk size (default: 4096) & Q4 draft LM head (default: 1)
  SKIP_CONFLICT_CHECK              Set to 1 to skip external GPU conflict check
EOF
}

case "${1:-status}" in
build) do_build ;;
sync) do_sync ;;
start) shift; do_start "$@" ;;
stop) do_stop ;;
restart) shift; do_stop; do_start "$@" ;;
status)
  if running; then
    echo "running (rank0 pid $(cat "$PID0")), port $PORT"
    curl -s -m 3 "http://127.0.0.1:$PORT/health" && echo || echo "  http: not answering"
    curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" && echo || true
  else
    echo "stopped"
  fi
  ./tools/mem_macos.sh --proc ergo-metal --json ;;
logs) tail -f logs/rank0.log logs/rank1.log ;;
test)
  echo "== /health =="
  curl -s "http://127.0.0.1:$PORT/health"; echo
  echo "== /v1/models =="
  curl -s "http://127.0.0.1:$PORT/v1/models"; echo
  echo "== chat (reasoning + answer) =="
  curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Ergo","messages":[{"role":"user","content":"What is 17 * 29? Reply concisely."}],"max_tokens":512,"temperature":0.0}' \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); m=d["choices"][0]["message"]; print("reasoning:", repr((m.get("reasoning_content") or "")[:200])); print("content:", repr(m.get("content"))); print("usage:", d.get("usage"))'
  echo "== tool calling =="
  curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Ergo","messages":[{"role":"user","content":"What is the weather in Tokyo?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"max_tokens":512,"temperature":0.0}' \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); m=d["choices"][0]["message"]; print("tool_calls:", json.dumps(m.get("tool_calls"))); print("content:", repr(m.get("content")))'
  echo "== non-text 400 rejection =="
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Ergo","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.jpg"}}]}]}')
  echo "image_url HTTP status: $code (expected 400)"
  ;;
bench|spec-bench|stage0-probe|calibrate-hot-experts)
  subcmd="$1"
  shift
  others_busy && exit 1
  resolve_peer_paths
  local_args=("$@")
  extra_r0=()
  extra_r1=()
  if [[ "$subcmd" != "bench" ]]; then
    extra_r0+=(--draft-model "$DRAFT_MODEL")
    extra_r1+=(--draft-model "$PEER_DRAFT_MODEL")
  fi
  if [[ "$subcmd" == "calibrate-hot-experts" || "$subcmd" == "spec-bench" ]]; then
    extra_r0+=(--hot-experts "$HOT_EXPERTS")
    extra_r1+=(--hot-experts "$PEER_HOT_EXPERTS")
  fi
  "$BIN" "$subcmd" --model "$MODEL" --metallib "$MLIB" --rank 0 --world 2 \
    --peer-ip "$PEER_IP" --rdma-port "$RDMA_PORT" --rdma-dev0 "$DEV0" --rdma-dev1 "$DEV1" --rdma-dev2 "$DEV2" --rdma-dev3 "$DEV3" \
    ${extra_r0[@]+"${extra_r0[@]}"} ${local_args[@]+"${local_args[@]}"} &
  p0=$!
  sleep 0.5
  local_peer_env=""
  for ev in ERGO_RDMA_STREAM ERGO_PIPE_CB ERGO_SPIN_WAIT_MS ERGO_RUNTIME_METAL ERGO_SPLIT_BANKS ERGO_KA_MS ERGO_SK4_BN32 ERGO_LOCAL_DRAFT ERGO_WARM_LAYERS ERGO_PLD ERGO_PREFILL_EP_BAL ERGO_WARM_KV_PAGES ERGO_MAX_KV_PAGES; do
    if [[ -n "${!ev:-}" ]]; then
      local_peer_env+="$ev='${!ev}' "
    fi
  done
  ssh -o BatchMode=yes "$TOPS" "${local_peer_env}'$PEER_BIN' $subcmd --model '$PEER_MODEL' --metallib '$PEER_MLIB' --rank 1 --world 2 --peer-ip '$PEER_IP' --rdma-port $RDMA_PORT --rdma-dev0 '$DEV0' --rdma-dev1 '$DEV1' --rdma-dev2 '$DEV2' --rdma-dev3 '$DEV3' ${extra_r1[*]+"${extra_r1[*]}"} ${local_args[*]+"${local_args[*]}"}" &
  p1=$!
  wait "$p0"; rc0=$?
  wait "$p1"; rc1=$?
  exit $(( rc0 | rc1 ))
  ;;
-h|--help|help)
  usage
  ;;
*)
  usage >&2; exit 2 ;;
esac
