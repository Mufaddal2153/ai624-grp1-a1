# Live demo script (final presentation, 2026-12-20)

**Live task: `demo_01`.** It is the shortest (about 100 s), it is outside the trace set (frozen 2026-12-19, never
tuned on), it has an early-detail turn (the order ID from turn 4 is needed in turn 6), and it fails in one clear,
explainable place. `demo_02` is the backup. Skip `demo_03` live: turn 3 loops for about 100 s.

## Before going on stage (10 min)

1. Pi on, fan running, on the network (see "Network at the venue"). On the laptop:
   ```powershell
   ssh ai624-grp1@ai624-grp1-pi "vcgencmd get_throttled; vcgencmd measure_temp; pgrep -a llama || echo idle"
   ```
   Expect `throttled=0x0`, below 60 °C, `idle`. If a llama-server is left over, stop it before the demo.
2. Start the live dashboard: `dashboard\start_live.cmd`, then open http://127.0.0.1:8770. The status chips must
   show **Pi online**, **governor performance**, **throttled 0x0**, **idle**.
3. Select **Run on the Pi** and **demo_01**. Do not press Run yet.
4. In a second tab, open the replay with `pi-demo_01_20261220_025459.jsonl` selected, in case it is needed.

## Talk track (about 100 s of run time plus 2 min of talking)

**Before pressing Run (20 s):** "This is the final stack: Qwen3-1.7B in Q8_0 on the Pi, 3 threads, q8_0 K cache,
prompt caching with append-only prompts, tool-output compaction, the answer cap and n-gram speculative decoding.
The task was written after the trace set was frozen, so we never tuned on it. Six user turns; turn 6 needs the
order ID from turn 4."

**Cold start (about 11 s):** press **Run**. "The server starts from scratch and loads the model. The system prompt
with all 30 tool schemas, about 3,000 tokens, is restored from a saved KV snapshot (H6) instead of being prefilled.
The baseline needed 36 minutes to its first call; this takes about 11 seconds."

| Turn | User asks | What happens (Pi recording) | What to point at |
|---|---|---|---|
| 1 | What's on my watchlist? | `get_watchlist()` ✓, about 20 s | **Prompt panel**: only about 180 new tokens prefilled, the rest comes from the cache. **KV gauge**: the system prompt block is already there. |
| 2 | Take OMEG off my watchlist. | `remove_stock_from_watchlist(OMEG)` ✓, about 11 s | **Latency bar**: prefill about 2 s, decode most of the rest. Decode is bandwidth-bound: about 5 tok/s. |
| 3 | Show me the Technology stocks. | `get_available_stocks(Technology)` ✓ | **Tool output**: raw vs shown characters. The list is capped at 32 items (S5b) and long prose at 160 chars (H3), so the context grows slowly. |
| 4 | Buy 15 Tesla at $667.92. | `place_order(TSLA, 667.92, 15)`, scored ✗ | The order is right, but the answer key first looks up the symbol with `get_symbol_by_name("Tesla")`. The model already knows TSLA. BFCL scores the missing lookup as a wrong turn. |
| 5 | Cancel that order. | `cancel_order(12446)` ✓ | **Early detail, short range**: the order ID comes from turn 4's tool output. |
| 6 | Send Bob a message with the order ID. | `send_message(receiver_id="bob", …)` ✗ | **The typical failure**: the model uses a name as the user ID instead of calling `get_user_id("Bob")`. The backend answers "receiver not found". |

**Session summary (20 s):** "4 of 6 turns correct, every call valid, about 100 s of wall time and about 650 J. Peak
memory under 5 GiB. Every turn's latency is split into prefill, decode and tool time; the tool itself takes
milliseconds, so the time is all the model."

**If someone asks why it fails:** "The 1.7B model has the right calls (validity is 100%) but picks the wrong route:
it skips lookups. That is a policy problem, not a format problem. We tried to fix it with LoRA distillation from
Qwen3-8B (S9) and it got worse: it learned to repeat checks. We report that as a negative result."

## If something goes wrong

| Problem | What to do |
|---|---|
| The dashboard shows Pi offline | Check the network (next section). If it is not fixed in 1 minute, switch to **replay**. |
| The run stalls or errors | Press **Stop**, then switch to **replay** of the same task at 1×. Say: "This is the recording from this morning's Pi run, same stack." |
| The page itself fails | Terminal fallback: `ssh ai624-grp1@ai624-grp1-pi` then `cd ~/ai624-grp1-a1 && python3 -m harness.demo --task demo_01 --power`. It prints the same per-turn split. |
| The Pi is above 70 °C or throttled | Say so (we report thermal state with every result) and use replay. |

Replay files made with the final stack (H10 included), 2026-12-20:
`pi-demo_01_20261220_025459.jsonl`, `pi-demo_02_20261220_025659.jsonl`, `pi-demo_03_20261220_025930.jsonl`.
Older recordings were made without H10.

## Network at the venue

**How it works now:** the Pi uses **Ethernet only** (`eth0`, 192.168.0.192 on the home router). Wi-Fi is enabled
but has no saved network. The laptop finds the Pi by mDNS (`ai624-grp1-pi` → `ai624-grp1-pi.local`). Away from
the home router, nothing connects the two.

**Option A, recommended: cable from the laptop to the Pi, with Windows Internet Connection Sharing.**
The laptop has an Ethernet port (Intel I219-V). ICS gives the Ethernet port the address 192.168.137.1 and runs a
DHCP server on it, so the Pi gets a 192.168.137.x address on its own. Ethernet is also what every measurement
used, so the power numbers stay comparable.

1. Plug an Ethernet cable from the laptop into the Pi.
2. Run `ncpa.cpl`, open **Wi-Fi → Properties → Sharing**, tick *Allow other network users to connect…*, choose
   **Ethernet**. This needs admin rights, and the laptop must be on some Wi-Fi network.
3. Wait about 30 s, then test:
   ```powershell
   ssh ai624-grp1@ai624-grp1-pi hostname
   ```
4. If the name does not resolve, find the Pi's address and point the dashboard at it:
   ```powershell
   arp -a -N 192.168.137.1
   ```
   ```powershell
   ssh ai624-grp1@192.168.137.XX hostname
   ```
   Answer `yes` once to save the host key. The dashboards use `BatchMode`, so they cannot answer that prompt. Then
   start the dashboard with the address:
   ```powershell
   $env:PI_HOST = "ai624-grp1@192.168.137.XX"; py -3 dashboard/live_server.py
   ```

**Option B, no ICS: IPv6 link-local over the same cable.** The Pi always has `fe80::40d:41dc:6509:31bf` on `eth0`,
even with no DHCP. Not tested.
```powershell
ssh "ai624-grp1@fe80::40d:41dc:6509:31bf%$((Get-NetAdapter Ethernet).ifIndex)" hostname
```

**Option C: phone hotspot over Wi-Fi.** Run this once on the Pi while it is still reachable at home. You type the
hotspot password yourself; it saves a profile that connects automatically:
`sudo nmcli device wifi connect "<hotspot name>" password "<hotspot password>"`.
Then join the laptop to the same hotspot. Wi-Fi adds a little power draw, so mention it if you show power numbers.

**Rehearse Option A before leaving home:** unplug the Pi from the router, plug it into the laptop, and run steps
2–3. It takes 5 minutes, and finding out at the venue is worse. If none of the options work, use **replay**: the
recordings are real Pi runs.
