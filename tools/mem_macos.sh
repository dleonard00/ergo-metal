#!/usr/bin/env bash
# Measure real Apple Silicon unified-memory footprint (bytes) across BOTH cluster nodes
# (local `bottom` + remote `mac-rank1`) using vm_stat, ioreg AGXAccelerator, and ps.
# Zero GPU load. Designed for hillclimb_bench.py's memory watchdog (`probe` prints bytes).
#
# Usage:
#   bash tools/mem_macos.sh                # prints max per-node footprint bytes (integer)
#   bash tools/mem_macos.sh --json         # prints structured JSON breakdown for both nodes
#   bash tools/mem_macos.sh --local-only   # probe local node only (skip SSH to remote)
#
# Environment:
#   MEM_REMOTE        Remote SSH host (default: mac-rank1; set empty to skip remote)
#   MEM_PROC_NAME     Process basename filter for ps RSS (default: ergo-metal)
#   MEM_SSH_TIMEOUT   SSH connect timeout seconds (default: 5)
#
# Footprint formula per node (avoids double-counting shared wired Metal allocations and
# ignores clean reclaimable OS file cache):
#   vm_wired_comp_bytes = (Pages_wired_down + Pages_occupied_by_compressor) * hw.pagesize
#   gpu_in_use_bytes    = ioreg AGXAccelerator PerformanceStatistics["In use system memory"]
#   proc_rss_bytes      = sum(ps rss * 1024) for MEM_PROC_NAME processes
#   node_footprint      = max(vm_wired_comp_bytes, gpu_in_use_bytes, proc_rss_bytes)
set -euo pipefail

JSON_MODE=0
LOCAL_ONLY=0
REMOTE="${MEM_REMOTE-mac-rank1}"
PROC_NAME="${MEM_PROC_NAME:-ergo-metal}"
SSH_TIMEOUT="${MEM_SSH_TIMEOUT:-5}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json)
      JSON_MODE=1
      shift
      ;;
    --local-only)
      LOCAL_ONLY=1
      shift
      ;;
    --remote)
      REMOTE="${2:?--remote requires hostname}"
      shift 2
      ;;
    --proc)
      PROC_NAME="${2:?--proc requires process name}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,22p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

probe_node_snippet() {
  local proc_name="$1"
  cat <<'EOF'
pagesize=$(sysctl -n hw.pagesize 2>/dev/null || echo 16384)
vm_out=$(vm_stat 2>/dev/null || true)
wired_pages=$(printf '%s\n' "$vm_out" | awk -F: '/Pages wired down/{gsub(/[^0-9]/,"",$2); print $2+0; exit}')
comp_pages=$(printf '%s\n' "$vm_out" | awk -F: '/Pages occupied by compressor/{gsub(/[^0-9]/,"",$2); print $2+0; exit}')
anon_pages=$(printf '%s\n' "$vm_out" | awk -F: '/Anonymous pages/{gsub(/[^0-9]/,"",$2); print $2+0; exit}')
wired_pages=${wired_pages:-0}
comp_pages=${comp_pages:-0}
anon_pages=${anon_pages:-0}

vm_wired_bytes=$((wired_pages * pagesize))
vm_comp_bytes=$((comp_pages * pagesize))
vm_anon_bytes=$((anon_pages * pagesize))
vm_wired_comp_bytes=$((vm_wired_bytes + vm_comp_bytes))

agx_line=$(ioreg -r -c AGXAccelerator -w 0 2>/dev/null | grep '"PerformanceStatistics" =' | head -n 1 || true)
gpu_in_use_bytes=$(printf '%s\n' "$agx_line" | sed -n 's/.*"In use system memory"=\([0-9][0-9]*\).*/\1/p')
gpu_alloc_bytes=$(printf '%s\n' "$agx_line" | sed -n 's/.*"Alloc system memory"=\([0-9][0-9]*\).*/\1/p')
gpu_in_use_bytes=${gpu_in_use_bytes:-0}
gpu_alloc_bytes=${gpu_alloc_bytes:-0}

EOF
  printf 'proc_rss_kb=$(ps -axo rss=,comm= 2>/dev/null | awk -v pat=%q '\''{n=split($2,a,"/"); if (a[n]==pat || index($2,pat)>0) s+=$1} END{print s+0}'\'')\n' "$proc_name"
  cat <<'EOF'
proc_rss_bytes=$((${proc_rss_kb:-0} * 1024))

swap_raw=$(sysctl -n vm.swapusage 2>/dev/null || true)
swap_used_bytes=$(printf '%s\n' "$swap_raw" | awk '{
  for (i=1; i<=NF; i++) {
    if ($i == "used" && $(i+1) == "=") {
      val=$(i+2)
      unit=substr(val, length(val), 1)
      num=substr(val, 1, length(val)-1) + 0
      if (unit=="G") printf "%.0f", num*1073741824
      else if (unit=="M") printf "%.0f", num*1048576
      else if (unit=="K") printf "%.0f", num*1024
      else printf "%.0f", val+0
      exit
    }
  }
}')
swap_total_bytes=$(printf '%s\n' "$swap_raw" | awk '{
  for (i=1; i<=NF; i++) {
    if ($i == "total" && $(i+1) == "=") {
      val=$(i+2)
      unit=substr(val, length(val), 1)
      num=substr(val, 1, length(val)-1) + 0
      if (unit=="G") printf "%.0f", num*1073741824
      else if (unit=="M") printf "%.0f", num*1048576
      else if (unit=="K") printf "%.0f", num*1024
      else printf "%.0f", val+0
      exit
    }
  }
}')
swap_used_bytes=${swap_used_bytes:-0}
swap_total_bytes=${swap_total_bytes:-0}

footprint=$vm_wired_comp_bytes
if [ "$gpu_in_use_bytes" -gt "$footprint" ]; then footprint=$gpu_in_use_bytes; fi
if [ "$proc_rss_bytes" -gt "$footprint" ]; then footprint=$proc_rss_bytes; fi

host_short=$(hostname -s 2>/dev/null || hostname)
printf '%s %s %s %s %s %s %s %s %s %s\n' \
  "$host_short" "$footprint" "$vm_wired_bytes" "$vm_comp_bytes" "$vm_anon_bytes" \
  "$gpu_in_use_bytes" "$gpu_alloc_bytes" "$proc_rss_bytes" "$swap_used_bytes" "$swap_total_bytes"
EOF
}

SNIPPET=$(probe_node_snippet "$PROC_NAME")

local_line=$(bash -c "$SNIPPET")
read -r l_host l_foot l_wired l_comp l_anon l_gpu_use l_gpu_alloc l_rss l_swap_used l_swap_total <<< "$local_line"

r_ok=0
r_host="${REMOTE:-none}"
r_foot=0; r_wired=0; r_comp=0; r_anon=0; r_gpu_use=0; r_gpu_alloc=0; r_rss=0; r_swap_used=0; r_swap_total=0

if [[ "$LOCAL_ONLY" -eq 0 && -n "$REMOTE" ]]; then
  if remote_line=$(ssh -o BatchMode=yes -o ConnectTimeout="$SSH_TIMEOUT" "$REMOTE" "bash -s" <<< "$SNIPPET" 2>/dev/null); then
    if [[ -n "$remote_line" ]]; then
      read -r r_host r_foot r_wired r_comp r_anon r_gpu_use r_gpu_alloc r_rss r_swap_used r_swap_total <<< "$remote_line"
      r_ok=1
    fi
  else
    echo "WARNING: mem_macos.sh could not reach remote host '$REMOTE'; reporting local node only" >&2
  fi
fi

max_foot=$l_foot
if [[ "$r_foot" -gt "$max_foot" ]]; then
  max_foot=$r_foot
fi

max_swap=$l_swap_used
if [[ "$r_swap_used" -gt "$max_swap" ]]; then
  max_swap=$r_swap_used
fi

if [[ "$JSON_MODE" -eq 1 ]]; then
  printf '{"max_node_bytes":%s,"max_swap_used_bytes":%s,"nodes":[' "$max_foot" "$max_swap"
  printf '{"host":"%s","ok":true,"footprint_bytes":%s,"vm_wired_bytes":%s,"vm_compressor_bytes":%s,"vm_anon_bytes":%s,"gpu_in_use_bytes":%s,"gpu_alloc_bytes":%s,"proc_rss_bytes":%s,"swap_used_bytes":%s,"swap_total_bytes":%s}' \
    "$l_host" "$l_foot" "$l_wired" "$l_comp" "$l_anon" "$l_gpu_use" "$l_gpu_alloc" "$l_rss" "$l_swap_used" "$l_swap_total"
  if [[ "$LOCAL_ONLY" -eq 0 && -n "$REMOTE" ]]; then
    r_ok_bool="false"
    [[ "$r_ok" -eq 1 ]] && r_ok_bool="true"
    printf ',{"host":"%s","ok":%s,"footprint_bytes":%s,"vm_wired_bytes":%s,"vm_compressor_bytes":%s,"vm_anon_bytes":%s,"gpu_in_use_bytes":%s,"gpu_alloc_bytes":%s,"proc_rss_bytes":%s,"swap_used_bytes":%s,"swap_total_bytes":%s}' \
      "$r_host" "$r_ok_bool" "$r_foot" "$r_wired" "$r_comp" "$r_anon" "$r_gpu_use" "$r_gpu_alloc" "$r_rss" "$r_swap_used" "$r_swap_total"
  fi
  printf ']}\n'
else
  printf '%s\n' "$max_foot"
fi
