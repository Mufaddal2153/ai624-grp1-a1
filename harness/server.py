"""Thin client for llama-server (stdlib only), optionally launching the server process itself."""
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


class ServerError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status, self.body = status, body

    @property
    def context_overflow(self):
        return "exceeds the available context" in self.body


class LlamaServer:
    def __init__(self, url, proc=None, t_spawn=None):
        self.url = url.rstrip("/")
        self.proc = proc
        self.t_spawn = t_spawn          # wall-clock time the process was started (for cold start)
        self.t_ready = None

    # ---- process management -------------------------------------------------------------------
    @classmethod
    def launch(cls, binary, model, ctx, threads, port, extra, log_path, timeout=1800):
        cmd = [str(Path(binary).resolve()), "-m", str(Path(model).resolve()), "-c", str(ctx), "-t", str(threads), "--host", "127.0.0.1",
               "--port", str(port), "-np", "1", "--jinja", *extra]
        log = open(log_path, "w", encoding="utf-8")
        t_spawn = time.time()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        srv = cls(f"http://127.0.0.1:{port}", proc, t_spawn)
        srv.cmd = cmd
        while time.time() - t_spawn < timeout:
            if proc.poll() is not None:
                raise SystemExit(f"llama-server exited with {proc.returncode}, see {log_path}")
            try:
                if srv.get("/health").get("status") == "ok":
                    srv.t_ready = time.time()
                    return srv
            except (OSError, ServerError):
                pass
            time.sleep(0.5)
        proc.kill()
        raise SystemExit(f"llama-server not ready after {timeout}s, see {log_path}")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    # ---- peak memory (Linux only) --------------------------------------------------------------
    def reset_peak_rss(self):
        """Reset the kernel's peak-RSS counter so it covers just the next session."""
        if self.proc:
            try:
                with open(f"/proc/{self.proc.pid}/clear_refs", "w") as f:
                    f.write("5")
            except OSError:
                pass

    def peak_rss_kb(self):
        if not self.proc:
            return None
        try:
            with open(f"/proc/{self.proc.pid}/status") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1])
        except OSError:
            return None

    # ---- HTTP ----------------------------------------------------------------------------------
    def _request(self, path, body=None, timeout=24 * 3600):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise ServerError(e.code, e.read().decode(errors="replace")) from None

    def get(self, path):
        return self._request(path, timeout=10)

    def post(self, path, body):
        return self._request(path, body)

    def props(self):
        return self.get("/props")

    def render(self, messages, tools, template_kwargs):
        """Exact prompt text llama-server builds from the chat template (same code path as chat completions)."""
        return self.post("/apply-template", {"messages": messages, "tools": tools,
                                             "chat_template_kwargs": template_kwargs})["prompt"]

    def complete(self, prompt, **params):
        return self.post("/completion", {"prompt": prompt, "stream": False, **params})
