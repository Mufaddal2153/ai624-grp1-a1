# Pi setup log

Record of how the measurement Pi was brought up. Every lineage result references this setup.

## 2026-11-06 — First boot

| Item | Value |
|---|---|
| Board | Raspberry Pi 5 Model B Rev 1.0, 8 GB |
| Hostname | `ai624-grp1-pi` |
| OS | Raspberry Pi OS Lite 64-bit — Debian GNU/Linux 13 (trixie) |
| Kernel | `6.18.50+rpt-rpi-2712` (2712 = Pi 5 kernel with 16K pages), built 2026-09-11 |
| Userland | 64-bit (`getconf LONG_BIT` = 64), aarch64 |
| Boot / root storage | USB flash drive, 29.3 GB (`/dev/sda`: 512M boot FAT, 28.8G root ext4), in a USB 3.0 port |
| Swap | `zram0` 2 GB (compressed RAM swap, OS default) + `loop0` 2 GB |
| Network | Wi-Fi (configured in Imager) |
| SSH | password authentication, one shared account |
| Raspberry Pi Connect | off |
| `get_throttled` | `0x0` |
| Temperature at first login | 57.6 °C (first-boot activity; fan to be verified) |
| Flashing tool | Raspberry Pi Imager on the laptop |

Why USB boot: the laptop's old Belkin multi-card reader reported "No Media" for the 128 GB microSD card
(SDXC, newer than that reader supports), so the OS was written to a USB drive instead.

### Old microSD card (inspected read-only, 2026-11-06)
- 119.1 GB SDXC card; Ubuntu 24.04.4 LTS (labels `system-boot` / `writable`).
- Home dirs: `buildfarm` 20K, `pi` 12K, `jdsrobo` **18 GB** → contains someone else's work.

## 2026-11-08 — Moved OS to the microSD card

| Item | Value |
|---|---|
| Boot / root storage | SanDisk 128 GB microSD (`SN128`, 119.1 GiB, UHS-I SDR104), `/dev/mmcblk0`, no USB drive attached |
| OS image | `2026-10-06-raspios-trixie-arm64-lite.img.xz`; write verified byte-for-byte with `cmp` |
| Settings | `user-data`, `network-config`, `meta-data` copied from the Imager-flashed USB boot partition |
| Network | Ethernet + Wi-Fi both up: `192.168.18.103` (`…D5:28`), `192.168.18.104` (`…D5:29`); `.local` name did not resolve from the laptop |
| `get_throttled` | `0x0` |
| Temperature after first boot | 62.6 °C, fan not running, **no `pwmfan` hwmon device** |

Backup of the old card before wiping: `D:\sd_backup_jdsrobo.tar` on the laptop (19 GB; `home opt root usr/local etc
var/lib/dpkg/status`). Verified: exit code 0, 70148 archive entries = 70361 files on card − 213 sockets.
Files only, not a bootable image. Keep until the TA confirms it can be deleted.

Why not USB: the generic USB 2.0 stick (`Disk 2.0`, 29.3 GiB) stalled repeatedly under sustained writes, with
processes stuck in `D` state and no I/O errors. The SD card wrote the image at about 70 MB/s.

### Fan and bootloader fix (2026-11-08)
- Symptom: device tree `cooling_fan/status` = `disabled`, no `pwmfan` hwmon device, fan not spinning at 62.6 °C.
- Fix: added `dtparam=cooling_fan=on` under `[all]` in `/boot/firmware/config.txt`, then rebooted.
- Result: `cooling_fan/status` = `okay`, `pwmfan` present. 0 RPM at 48.3 °C (below the usual ~50 °C start point).
  Forced to full speed (`pwm1` = 255): blades confirmed spinning by eye.
- Bootloader EEPROM updated from Dec 8 2025 to `2026/09/25 15:59:09`.
- Automatic fan start under load still to be confirmed in the stress test.

### OS update (2026-11-08): system frozen from here
- `apt full-upgrade` complete, no packages left to upgrade.
- Kernel `6.18.60+rpt-rpi-2712`, Debian 13.7, page size 16384, bootloader `2026/09/25 15:59:09`, `get_throttled` `0x0`.
- No further OS or firmware updates during measurements.

### Baseline model file (2026-11-08)
- Source: `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Converted on the laptop: `convert_hf_to_gguf.py --outtype bf16`, llama.cpp `dde879bc4f954b809892fd0d660515f42536394a`.
- `Qwen3-1.7B-BF16.gguf`: 4,069,679,488 bytes, tensor data 3.78 GiB, 198 BF16 + 113 F32 tensors.
- SHA-256 `7b147f8d7b909659bccc3c3aa27be7185166aa33ae2ac985e99dcdbb3b88a74f`.
- GGUF metadata: 28 layers, 8 KV heads, embedding 2048 / 16 heads = d_h 128, matching the spec.

### 10-minute stress test (2026-11-09)
- `stress-ng --cpu 4 --timeout 600`, power logged at 5 Hz (`results/stress/stress_10min.jsonl` on the Pi, 3300 samples).
- Idle 2.32 W, load 5.41 W (PMIC rail sum, under-reads wall power). Max temp 67.75 °C, 65.0 °C near the end.
  `get_throttled` 0x0 throughout.
- Fan starts by itself (pwm 75 and blades seen spinning), but `fan1_input` reads 0 RPM even at full load: the
  speed signal is not being reported, so fan RPM is not usable as a metric. Temperature and `get_throttled` are what we log.
- `stress-ng` is not the worst case: llama.cpp also loads memory heavily, so thermals get re-checked in the first `llama-bench` run.

### llama.cpp build on the Pi (2026-11-09)
- Fork commit `dde879bc4f954b809892fd0d660515f42536394a` (`0.8.0-dev`, build 12032), GNU 14.2.0, aarch64.
- `cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF`, then `cmake --build build -j4`.
- Resolved compiler flag: `-mcpu=cortex-a76+crc+crypto+dotprod+noi8mm+nosve+nosme`. KleidiAI off, OpenMP on (defaults).
- Model SHA-256 on the Pi matches the laptop. Models on `/dev/mmcblk0p2` (SD), in `~/ai624-grp1-a1/models`.

## 2026-12-16 — Moved OS and models to a USB 3.0 drive

All runs up to and including 2026-12-06 used the microSD card. Runs from 2026-12-16 on use the USB drive.

| Item | Value |
|---|---|
| Boot / root storage | HP x5000m USB flash drive (rev `PMAP`, 57.7 GB), `/dev/sda`: `sda1` 512M `/boot/firmware`, `sda2` 57.2G root ext4; no microSD inserted |
| Link | USB 3.0 port, negotiated 5000M (`lsusb -t`), driver `usb-storage` (not UAS) |
| Root filesystem created | 2026-12-16 02:11 (+05:00); model files copied 02:25 |
| OS / kernel / page size | unchanged: Debian 13.7, `6.18.60+rpt-rpi-2712`, 16384 |
| Model check | `Qwen3-1.7B-BF16.gguf` SHA-256 `7b147f8d…a74f`, same as on the laptop and the SD card |
| Bootloader `BOOT_ORDER` | `0xf41` (SD first) → **`0xf14` (USB first, SD fallback)**, applied with `rpi-eeprom-config --apply` and checked after reboot |

Why: faster model loading for cold start, and the old microSD card made booting depend on which card was inserted.

**Read speed** (`dd bs=4M iflag=direct`, page cache bypassed): F16 file 175 and 200 MB/s (2 runs), Q8_0 file 197 MB/s.
The SD card loaded models at about 70 MB/s.

**Cold start, Q8_0 + prompt caching, task 101** (fresh reboot, governor `performance`, `get_throttled` 0x0, Pi run
`results/runs/q8-cache-usbcold_20261216_034937`):

| | SD (`q8-cache_p2`, 2026-12-05) | SD (`q8-cache-append_p2`, 2026-12-06) | USB (2026-12-16) |
|---|---|---|---|
| Cold time to first call | 120.6 s | 127.4 s | **109.8 s** |
| Warm time to first call | 99.0 s | 95.3 s | 93.3 s |
| Model load (cold − warm) | 21.6 s | 32.1 s | **16.6 s** (server ready in 14.5 s) |

- Storage only affects model loading. Prefill/decode speed, accuracy, memory and power are not affected.
- About 86 s of the cold start is prefill of the ~3k-token system prompt + 30 tool schemas, so storage is a small
  lever for cold start. The 21.6 s SD figure is likely partly page-cached; 32.1 s matches 2.17 GB at ~70 MB/s.
- Cold-start numbers before 2026-12-16 are SD numbers; compare cold start only within the same storage.

### Power supply incident and fix (2026-12-16)
- Symptom: `get_throttled` = `0x50000` (under-voltage and throttling had occurred since boot), `EXT5V` 4.84 V at
  idle (5.10 V in every earlier run's `env_*.json`). Kernel log had 6 `Undervoltage detected` events in 27 min, 2 of them at idle.
- Cause: the power supply in use was not the official one. Fix: restarted on the official 27 W Pi 5 PSU.
- Check: 10-minute `stress-ng --cpu 4` with power logging (`results/stress/psu_check_20261216.*` on the Pi).
  `EXT5V` 5.076–5.119 V under load, mean 5.49 W, max 7.89 W, max 65.0 °C, `get_throttled` 0x0, 0 under-voltage events.
- The governor resets to `ondemand` on reboot; set `performance` before every run (needs `sudo`; the harness's own
  `sudo tee` attempt cannot prompt for a password).

### Open items
- [ ] Decide on zram swap for measurements (it can hide memory pressure in peak-memory numbers).
- [ ] Mains power cuts occur: flag and rerun any interrupted run; harness must resume from the last finished task.
- [x] USB drive brand/model: HP x5000m, 57.7 GB (2026-12-16). [ ] microSD brand/speed class (not needed while booting from USB).
- [ ] How the OS was moved to USB (fresh flash or clone): to be filled in by whoever did it.
