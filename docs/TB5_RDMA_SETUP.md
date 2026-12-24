# Thunderbolt 5 (TB5) RDMA Setup Guide for Dual Apple Silicon Mac Studios

This guide walks through configuring native macOS **RDMA over Thunderbolt 5** (`librdma`, macOS 26.2+ / 27+) from scratch between two Apple Silicon Mac Studios (e.g., dual 512 GB Apple M5 Ultra Mac Studios) for multi-Mac tensor-parallel / expert-parallel LLM inference.

---

## Hardware Requirements

- **2× Apple Silicon Mac Studios** with Thunderbolt 5 ports (e.g., Apple M5 Ultra, 80-core Metal 4.1 + NAX GPU, 512 GB unified memory each — 1 TB pooled memory).
- **1 to 4× Certified Thunderbolt 5 Cables** (80 Gbps bidirectional / 120 Gbps bandwidth boost; passive 0.8 m–1.0 m cables recommended for lowest latency).
  - **1 cable** provides ~9.3 GB/s unidirectional RDMA.
  - **4 cables (4-rail striping)** provide up to **~37 GB/s RAM-to-RAM** aggregate RDMA bandwidth and sub-15 µs AllReduce latency for decode.
- **macOS 26.2 or newer** (macOS 27.x recommended for Metal 4.1 + NAX).

---

## Step 1: Physically Connect the Thunderbolt 5 Rails

1. Connect **up to 4 Thunderbolt 5 cables** directly point-to-point between the rear Thunderbolt 5 ports of **Node 0 (Rank 0 / primary)** and **Node 1 (Rank 1 / worker)**.
2. Verify all cables negotiate at **80 Gbps (Thunderbolt 5)** in **System Settings → General → About → System Report → Thunderbolt/USB4** (or via CLI):

```bash
system_profiler SPThunderboltDataType | grep -E "Device Name|Speed|Link Width"
```

---

## Step 2: Enable Native macOS Thunderbolt RDMA (Both Macs)

Native RDMA over Thunderbolt must be enabled once on **both** Macs via macOS Recovery:

1. Check current RDMA status:
   ```bash
   rdma_ctl status
   ```
   If it already prints `enabled` on both Macs, skip to Step 3.
2. Shut down the Mac, then press and hold the **Power button** until **"Loading startup options"** appears.
3. Click **Options → Continue**, authenticate as an administrator, and open **Utilities → Terminal** from the menu bar.
4. Enable RDMA:
   ```bash
   rdma_ctl enable
   ```
5. Reboot back into macOS normally and confirm:
   ```bash
   rdma_ctl status
   # Expected: enabled
   ```
6. Repeat on the second Mac.

---

## Step 3: Verify RDMA Devices & Network Interfaces

After enabling RDMA and connecting the TB5 cables, macOS exposes one `rdma_enX` device per connected Thunderbolt cable:

```bash
# List active RDMA devices
ibv_devices

# Inspect link state and active speed on each rail
ibv_devinfo | grep -E "hca_id|state:|active_width|active_speed|link_layer"
```

You should see up to 4 active `rdma_en*` devices (e.g., `rdma_en2`, `rdma_en3`, `rdma_en4`, `rdma_en13`) with `state: PORT_ACTIVE`.

> **Tip:** Interface numbers (`en2`, `en3`, etc.) depend on which physical rear TB5 ports you plug into and can shift if cables are moved. Most engines support `--rdma-dev auto` (or `RDMA_DEV=auto`) to auto-discover active rails.

---

## Step 4: Configure Point-to-Point Static IPv4 on the Thunderbolt Bridge

RDMA queue-pair (QP) handshakes and control-plane messages use a lightweight TCP side-channel over the Thunderbolt Bridge (or LAN). Configuring a static RFC1918 point-to-point subnet on the Thunderbolt Bridge gives ultra-low-latency, deterministic handshakes:

1. Open **System Settings → Network → Thunderbolt Bridge** on **Node 0 (Rank 0)**:
   - Configure IPv4: **Manually**
   - IP Address: `192.168.0.1`
   - Subnet Mask: `255.255.255.0`
   - Router: *(leave blank so internet traffic stays on Ethernet/Wi-Fi)*
2. Repeat on **Node 1 (Rank 1)**:
   - Configure IPv4: **Manually**
   - IP Address: `192.168.0.2`
   - Subnet Mask: `255.255.255.0`
   - Router: *(leave blank)*
3. Verify connectivity from Node 0:
   ```bash
   ping -c 3 192.168.0.2
   ```

*(Alternatively, you can configure this via CLI with `networksetup -setmanual "Thunderbolt Bridge" 192.168.0.1 255.255.255.0` on Node 0 and `192.168.0.2` on Node 1.)*

---

## Step 5: Configure Passwordless SSH (Node 0 → Node 1)

Multi-Mac launch scripts start the Rank 1 worker automatically over SSH:

1. On **Node 1**, enable Remote Login: **System Settings → General → Sharing → Remote Login → On**.
2. On **Node 0**, generate an SSH key (if you don't have one) and copy it to Node 1:
   ```bash
   ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
   ssh-copy-id <user>@192.168.0.2
   ```
3. Add a clean host alias in `~/.ssh/config` on Node 0:
   ```sshconfig
   Host mac-rank1
       HostName 192.168.0.2
       User <your-username>
       IdentityFile ~/.ssh/id_ed25519
       BatchMode yes
       ConnectTimeout 5
   ```
4. Verify passwordless non-interactive SSH:
   ```bash
   ssh mac-rank1 'hostname && rdma_ctl status && ibv_devices'
   ```
5. Pass `PEER_HOST=mac-rank1` (or `--peer-host mac-rank1`) when launching dual-Mac engines.

---

## Step 6: Verify RDMA Link Health & Bandwidth

Before launching a dual-Mac model, confirm bidirectional RDMA transport works across all connected cables:

- If you have [`tbcp`](https://github.com/dleonard00/tbcp) installed:
  ```bash
  tbcp doctor mac-rank1
  tbcp bench mac-rank1
  ```
  Expect **~9.3 GB/s per cable** (up to **~37 GB/s** RAM-to-RAM across 4 TB5 cables) and sub-20 µs ping-pong RTT.
- Or check directly with the engine's built-in cluster/RDMA diagnostic (where provided, e.g., `./muse-spark-bf16 cluster`).

---

## Step 7: macOS Unified Memory & GPU Stability Notes

- **Stock `iogpu.wired_limit_mb=0`:** On 512 GB M5 Ultra Mac Studios, macOS dynamically allows up to ~480 GB GPU working set by default. Keep total wired GPU + RSS strictly **below ~440–445 GiB per Mac** to guarantee `0.00 MB` swap growth and avoid macOS `watchdogd` stalls.
- **Cooldown Between Heavy Teardowns:** When stopping a `>200 GiB` wired GPU server and immediately launching another, wait **5–8 seconds** (`sleep 8`) and verify zero stray GPU processes remain (`pgrep`) so the kernel finishes reclaiming wired pages cleanly.
- **2-Bank Split Residency (`>240 GiB` Models):** Engines loading `>240 GiB` of weights per Mac split weights across two Metal 4 command queues / residency sets (`<240 GiB` each) or use explicit Metal residency budgeting to prevent `IOGPU FAILED To Free` errors.
- **Firewall:** If the macOS Application Firewall is enabled, allow incoming connections on the engine's RDMA handshake TCP port (e.g., `52564`–`52670`) on the Thunderbolt Bridge interface.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ibv_devices` returns empty | RDMA not enabled or no TB5 cable active | Re-run Step 2 (`rdma_ctl enable` in Recovery) on **both** Macs and verify cables |
| `connect(192.168.0.1:52xxx) timed out` | Wrong static IP, firewall blocking TCP handshake, or Rank 0 not listening yet | Verify `ping 192.168.0.2`, check macOS Firewall, confirm `RANK0_IP` / `PEER_HOST` |
| Only 1–2 rails detected instead of 4 | Cable seated in a USB-only port or non-TB5 cable | Use certified TB5 cables in rear Thunderbolt 5 ports; check `system_profiler SPThunderboltDataType` |
| `IOGPU` memory pressure / swap spike | Another model server still holding GPU memory | Stop all other GPU processes on both Macs, wait 8s, check `sysctl vm.swapusage` |
