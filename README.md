# Long-Context Tool-Calling Agent on a Raspberry Pi 5

AI624 AI on Edge Devices, LUMS, Fall 2026. Project A1, Group 1.

Amna Fiaz (25280106), Mufaddal Hatim (25280084), Muhammad Zaid Iftikhar (25280039), Muhammad Sami Ul Basit (25280025)

An agent that completes multi-step [BFCL](https://github.com/ShishirPatil/gorilla) tasks by calling tools, with every
token processed on an 8 GB Raspberry Pi 5. It runs Qwen3-1.7B through llama.cpp and offers 30 tools (20 TradingBot,
10 MessageAPI) in BFCL's long-context mode. We started from an unoptimized 16-bit baseline and changed one thing at a
time, measuring each change and keeping or rejecting it.

## Results

| Metric | Task set | Baseline | Final |
|---|---|---|---|
| Wall time | 5 tasks, Pi | 66,017 s | 953 s (69.3× faster) |
| Energy | 5 tasks, Pi | 402.3 kJ | 6.4 kJ (63.0× lower) |
| Peak resident memory | 5 tasks, Pi | 5.67 GiB | 5.41 GiB |
| Turn accuracy | 15-task test split | 27/71 | 45/71 |
| Session success | 15-task test split | 1/15 | 5/15 |
| Context overflows | 15-task test split | 10 | 0 |
| Valid calls | 15-task test split | 57/58 | 144/144 |

The baseline ran on the Pi on five test tasks only (101, 111, 113, 120, 130), which took 18.3 hours. Its accuracy on
the full split was measured on a laptop with the same weights and client. The final system ran the full split on the Pi.
Some design decisions used test-split results, so the accuracy may be optimistic for unseen tasks.

- Report: [report.pdf](report.pdf), source in [report/](report/main.tex)
- Every step, with its motivation, change, effect and explanation: [results/lineage.md](results/lineage.md)
- Slides: [docs/final_presentation/final_presentation.pdf](docs/final_presentation/final_presentation.pdf)

## Repository layout

| Path | Contents |
|---|---|
| [harness/](harness/README.md) | Client: prompts, tool execution, validity checks, scoring, logging, output shortening, demo |
| `tasks/` | Frozen dev/test split, 30 tool schemas, 8 custom long tasks, 3 demo tasks, success checks |
| [pi/](pi/README.md) | Setup check, power logger, benchmark and run scripts for the Pi |
| `quant/` | Calibration text and logs for the Q4_K_M experiments |
| `distill/` | LoRA distillation from Qwen3-8B: dataset, training, conversion to GGUF |
| `analysis/` | Scripts that produce the lineage tables, failure analysis and Pareto plots |
| `report/` | LaTeX source of the report and the script that generates its tables and figures |
| `results/` | Run logs, benchmarks, plots, acceptance rules, lineage |
| [dashboard/](dashboard/README.md) | Progress dashboard and live demo page |
| `docs/` | Project specification, presentations, demo notes; `docs/archive/` holds outdated working documents |
| `llama.cpp/` | Runtime, as a pinned submodule |

Not in the repository because of size: `models/`, `hf/` (checkpoints) and `external/` (BFCL).

## Versions and settings

| Component | Version |
|---|---|
| Board | Raspberry Pi 5, 8 GB, 4 × Cortex-A76 at 2.4 GHz, active cooling |
| OS | Debian 13.7, kernel 6.18.60, 16 KiB pages, `performance` governor |
| Compiler | GCC 14.2 |
| llama.cpp | `dde879bc4f954b809892fd0d660515f42536394a` (b12032) |
| BFCL (gorilla) | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` |
| Qwen3-1.7B | Hugging Face revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Client and Pi scripts | Python 3 standard library and Bash |
| Plots and report figures | Matplotlib |
| Distillation | PyTorch 2.14.1 (XPU), Transformers 4.57.6, PEFT (version not recorded) |

All runs use a 16,384-token context, temperature 0, seed 624, thinking disabled, and at most 20 model requests per turn.

## Setup

Run everything from the repository root. On the Pi, clone into the home directory, because `pi/run_one.sh` expects
`~/ai624-grp1-a1`.

### 1. Code and benchmark

```bash
cd ~
git clone --recurse-submodules https://github.com/Mufaddal2153/ai624-grp1-a1
cd ai624-grp1-a1
git clone https://github.com/ShishirPatil/gorilla external/gorilla
git -C external/gorilla checkout 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
python3 -m harness.selftest
```

The self-test needs no model. It replays the reference solution of all 41 tasks and must end with `ALL OK`.

### 2. Build llama.cpp

```bash
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build llama.cpp/build -j4
```

On the Pi, OpenMP is on, KleidiAI is off, and the native build resolves to
`-mcpu=cortex-a76+crc+crypto+dotprod+noi8mm+nosve+nosme`.

### 3. Models

Do the conversion on a laptop or desktop in a Python virtual environment, then copy the GGUF files to `models/` on the Pi.

```bash
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir hf/Qwen3-1.7B
mkdir -p models
python llama.cpp/convert_hf_to_gguf.py hf/Qwen3-1.7B --outtype bf16 --outfile models/Qwen3-1.7B-BF16.gguf
python llama.cpp/convert_hf_to_gguf.py hf/Qwen3-1.7B --outtype f16 --outfile models/Qwen3-1.7B-F16.gguf
llama.cpp/build/bin/llama-quantize models/Qwen3-1.7B-F16.gguf models/Qwen3-1.7B-Q8_0.gguf Q8_0
```

Expected sizes: 4,069,679,488 bytes for BF16 and F16, and 2,165,039,488 bytes for Q8_0. The original F16 and Q8_0
command lines were not recorded, so those two are reconstructed from the metadata in the files.

### 4. Prepare the Pi

```bash
python3 pi/check_setup.py --fix-governor --models-dir models --llama-dir llama.cpp
```

This checks the board, build, power supply and temperature, and sets the `performance` governor, which needs sudo.
`vcgencmd get_throttled` must read `0x0` before any measurement.

## Run the agent

```bash
python3 -m harness.demo --task demo_01 --power    # a prepared task outside the dev and test splits
python3 -m harness.demo --free --power            # type your own requests; an empty line ends the session
```

The defaults are the final configuration. The first run saves a snapshot of the system prompt, which takes about 90 s;
later runs restore it. Drop `--power` when not on a Pi. For the browser version, see [dashboard/](dashboard/README.md).

## Reproduce the reported results

**Baseline on the Pi** (five tasks, about 18 hours). For the full split, use `--split test`, which we estimate would
take more than four days.

```bash
python3 -m harness.run --tag baseline-bf16 --power \
  --split multi_turn_long_context_101,multi_turn_long_context_111,multi_turn_long_context_113,multi_turn_long_context_120,multi_turn_long_context_130 \
  --server-bin llama.cpp/build/bin/llama-server --model models/Qwen3-1.7B-BF16.gguf \
  --ctx 16384 --server-args "--cache-ram 0"
```

**Final system on the Pi** (full test split, about 40 minutes). Use a new run name: an existing one is resumed, and its
finished tasks are skipped.

```bash
bash pi/run_one.sh my-final-run models/Qwen3-1.7B-Q8_0.gguf \
  "--cache-ram 0 -fa off -ctk q8_0 --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8" \
  test --compact-outputs --compact-lists 32 --answer-cap 48 --cap-strings 160 \
  --dedup-text --slot-snapshot --cap-continue-anywhere
```

`pi/run_one.sh` also sets 3 threads, prompt caching, append-only prompts and power logging, and waits for the board to
cool to 50 °C.

**Throughput benchmark on the Pi**

```bash
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag q8_0 --depths 0,2048,4096 -p 128 -n 32
```

**Tables and plots from the logs in this repository** (no Pi or model needed). These overwrite `results/lineage.md` and
`results/plots/`.

```bash
python3 analysis/lineage.py
python3 analysis/pareto.py
```

**The report.** The script regenerates the appendix tables and Figures 2 to 4 from the logs. The build needs XeLaTeX and the
Times New Roman font.

```bash
python3 report/make_assets.py
cd report
xelatex main && bibtex main && xelatex main && xelatex main
```

**Any other step.** `results/lineage.md` names the run folder of each step. The `run_*.json` file in that folder holds
the exact client arguments and server command. The rejected experiments are scripted in `quant/run_s7_host.sh`
(4-bit weights) and `distill/run_s9b.sh` (distillation); both contain paths from our laptop that need changing.

Timing varies between runs, and a single different token can change the path an agent takes. Expect the same scores more
reliably than the same wall time.

## Logs

Each folder in `results/runs/` holds `steps.jsonl` (one line per model request) and `sessions.jsonl` (one line per
task). Pi runs also hold power samples, the server log and an environment report. Fields are described in
[harness/README.md](harness/README.md). Power is the sum over the Pi's power-management rails, which reads below
wall power but is consistent between runs.
