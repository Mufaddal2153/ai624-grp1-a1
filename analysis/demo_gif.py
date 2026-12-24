"""Animated GIF of a recorded demo run, drawn by the live demo page itself.

    python analysis/demo_gif.py dashboard/recordings/pi-demo_01_20261220_025459.jsonl docs/demo/demo_01_pi.gif \
        --chrome <path to chrome or chrome-headless-shell>

The recording is the event log that dashboard/live_server.py saved while the run happened on the Pi. For each frame
the events up to that moment are handed to dashboard/live.html (no server, no Pi), and headless Chrome takes a
screenshot. Nothing is re-run and nothing is drawn by hand: every number in a frame is from the recorded run.
Needs Pillow and a Chrome/Chromium binary.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

STUB = """<script>
const __EV = %s;
window.fetch = (u) => u.includes("/api/pi") ? new Promise(() => {}) :
  Promise.resolve({json: async () => u.includes("/api/tasks") ? %s : u.includes("/api/recordings") ? [] : {}});
window.EventSource = class {
  constructor() { setTimeout(() => __EV.forEach((e, i) => this.onmessage({data: JSON.stringify({...e, seq: i + 1})})), 0); }
  close() {}
};
</script>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("out")
    ap.add_argument("--chrome", required=True)
    ap.add_argument("--every", type=float, default=2.0, help="seconds of the run between frames")
    ap.add_argument("--frame-ms", type=int, default=500, help="how long each frame is shown")
    ap.add_argument("--width", type=int, default=1280)
    a = ap.parse_args()

    html = (ROOT / "dashboard" / "live.html").read_text(encoding="utf-8")
    evs = [json.loads(line) for line in open(a.recording, encoding="utf-8") if line.strip()]
    hello = evs[0]
    tasks = json.dumps([{"id": hello.get("task"), "group": "Recorded run", "description": hello.get("description", ""),
                         "turns": hello.get("turns", []), "early_detail": hello.get("early_detail", False)}])
    t0, t1 = evs[0]["t"], evs[-1]["t"]
    start = {"ev": "run_start", "t": t0, "target": "pi", "task": hello.get("task"), "free": False, "speed": 1}
    times = [t0 + i * a.every for i in range(int((t1 - t0) / a.every) + 1)] + [t1]

    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for k, t in enumerate(times):
            part = [start] + [e for e in evs if e["t"] <= t]
            if k == len(times) - 1:
                part.append({"ev": "run_end", "t": t1, "reason": "finished"})
            page = tmp / "frame.html"
            page.write_text(html.replace("<head>", "<head>" + STUB % (json.dumps(part), tasks), 1), encoding="utf-8")
            png = tmp / f"frame_{k:03d}.png"
            subprocess.run([a.chrome, "--no-sandbox", f"--user-data-dir={tmp / 'profile'}", "--hide-scrollbars",
                            "--window-size=1600,900", "--virtual-time-budget=1500", f"--screenshot={png}", page.as_uri()],
                           capture_output=True, timeout=120)
            im = Image.open(png).convert("RGB")
            frames.append(im.resize((a.width, round(im.height * a.width / im.width)), Image.LANCZOS))
            print(f"frame {k + 1}/{len(times)} at {t - t0:.0f} s", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    palette = frames[-1].quantize(colors=128, method=Image.MEDIANCUT, dither=Image.NONE)
    gif = [f.quantize(palette=palette, dither=Image.NONE) for f in frames]
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=[a.frame_ms] * (len(gif) - 1) + [6000], loop=0,
                optimize=True)
    frames[-1].save(out.with_name(out.stem + "_end.png"))
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB,", len(gif), "frames")


if __name__ == "__main__":
    main()
