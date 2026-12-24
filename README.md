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

The client and Pi scripts need only Python 3 (the laptop runs used 3.14) and no packages. Plots need Matplotlib.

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

The commands below cover every table and figure of the report. The run folders named here are in `results/runs/`, and
the `run_*.json` file in each holds the exact client arguments and server command that produced it.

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

**The report.** The script regenerates the result tables and data figures from the logs. The build needs XeLaTeX and the
Times New Roman font.

```bash
python3 report/make_assets.py
cd report
xelatex main && bibtex main && xelatex main && xelatex main
```

### Every step on the Pi

Table 6 of the report has one row per step. Each row is one run of the same command with different settings:

```bash
python3 -m harness.run --tag <name> --power --split <tasks> \
  --server-bin llama.cpp/build/bin/llama-server --model models/<model> \
  --ctx 16384 --threads <n> --server-args "<server args>" <client flags>
```

Each row below adds its settings to the row above it. S7 is the exception: it only swaps the model of S8.

| Step | Recorded run | Model | Threads | Server args | Client flags |
|---|---|---|---|---|---|
| S0 | `baseline-bf16_20261123_212743` | `Qwen3-1.7B-BF16.gguf` | 4 | `--cache-ram 0` | none |
| S1 | `f16_p2` | `Qwen3-1.7B-F16.gguf` | 4 | same | none |
| S2 | `f16-cache_p2` | same | 4 | same | `--cache-prompt` |
| S3 | `q8-cache_p2` | `Qwen3-1.7B-Q8_0.gguf` | 4 | same | same |
| S2a | `q8-cache-append_p2` | same | 4 | same | add `--append-prompt` |
| S4 | `s4-t3_n1` | same | 3 | same | same |
| S4b | `s4b-fa0_n1` | same | 3 | add `-fa off` | same |
| S5a | `s5a_n1` | same | 3 | same | add `--compact-outputs` |
| S5b | `s5b32_n1` | same | 3 | same | add `--compact-lists 32` |
| S8 | `s8-ctkq8_n2` | same | 3 | add `-ctk q8_0` | same |
| S7 (rejected) | `s7-q4km-plain_n2` | `Qwen3-1.7B-Q4_K_M-plain.gguf` | 3 | as S8 | as S8 |
| S10 | `s10-cap48_n2` | `Qwen3-1.7B-Q8_0.gguf` | 3 | as S8 | add `--answer-cap 48` |
| S11 | `s11-ngram_n2` | same | 3 | add `--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8` | same |
| H3 | `h3-cap160_n3` | same | 3 | same | add `--cap-strings 160` |
| H1 | `h13-cap160-dedup_n3` | same | 3 | same | add `--dedup-text` |
| H6 | `h6-snapshot_n4` | same | 3 | same | add `--slot-snapshot` |
| H10 | `h10-anywhere_n4` | same | 3 | same | add `--cap-continue-anywhere` |

Tasks (`--split`): S0 to S4b ran the five BFCL tasks of the baseline command above. S5a onward ran those five plus
`custom_long_context_01,custom_long_context_03`. From S4 onward, `pi/run_one.sh` is a shortcut that fixes 3 threads,
`--cache-prompt --append-prompt` and `--power`, as in the final-system command above.

**Full test split on the Pi** (Table 12). Use `pi/run_one.sh` with split `test` and the settings of S8, S11, H1 or H10.
The recorded runs are `s8-full-test_n2`, `final-s11-full-test_n2`, `final-h13-full-test_n3` and
`final-h10-full-test_n4`.

**Paired snapshot test** (H6). Two runs on `multi_turn_long_context_135,multi_turn_long_context_142,custom_long_context_02,custom_long_context_04`,
both with the H1 settings and `--cold-task-start`; one adds `--slot-snapshot`. Recorded as `h6b-control_n4` and
`h6b-snapshot_n4`.

### Accuracy runs on the laptop

Turn and session scores for each step come from the same client on a laptop, with the same GGUF files. We used the
official llama.cpp b12032 Windows release builds, unpacked to `external/llama-win/` (CPU) and
`external/llama-win-vulkan/` (Vulkan). Any build of commit `dde879bc4` should work with `--server-bin` pointed at it,
but scores can differ slightly between kernels.

```bash
# S0 to S5a: CPU build, 4 threads, the model and client flags of the step
python -m harness.run --split test --tag <name> --server-bin external/llama-win/llama-server.exe \
  --model models/<model> --ctx 16384 --threads 4 --server-args "--cache-ram 0" <client flags>

# S5b onward: Vulkan build, each task started on an empty cache
python -m harness.run --split test --tag <name> --server-bin external/llama-win-vulkan/llama-server.exe \
  --model models/<model> --ctx 16384 --threads 4 --server-args "--cache-ram 0 -ngl 99 <speculation args from S11>" \
  --cache-prompt --append-prompt --cold-task-start <client flags>
```

`-fa off`, `-ctk q8_0` and `--slot-snapshot` were not used on the laptop, except `--slot-snapshot` in the H6 run.
For the development split, use `--split dev`. `harness/run_h_host.sh <name> <split> <port> [flags]` wraps the second
command for the S11 settings, and `python -m harness.shard` runs one split as parallel shards.

### Failure analysis (Table 5)

```bash
python -m harness.run --split test --tag baseline-bf16-host --server-bin external/llama-win/llama-server.exe \
  --model models/Qwen3-1.7B-BF16.gguf --ctx 16384 --threads 4 --server-args "--cache-ram 0"
python -m harness.oracle --split test --tag oracle16k-bf16-host --server-bin external/llama-win/llama-server.exe \
  --model models/Qwen3-1.7B-BF16.gguf --ctx 16384 --threads 4
python analysis/gap.py --free results/runs/baseline-bf16-host_<time> --oracle results/runs/oracle16k-bf16-host_<time>
```

The second command repeats every turn from the reference history. To rerun only the analysis on our logs, use
`baseline-bf16-host_20261122_012100` and `oracle16k-bf16-host_20261124_210455`. The check that list truncation hides
no value a reference solution needs is `python -m analysis.cap_check --split dev --caps 16,32,64` (no model needed).

### Benchmarks on the Pi

`pi/night0.sh` runs the thread sweep, the core-pinning check, the flash-attention and cache-format runs of Figure 4,
and STREAM, in about nine hours. It expects `stream.c` in `~/stream/`. The individual commands are:

```bash
# baseline throughput at three depths (BF16; repeat with the F16 and Q8_0 files and -r 3)
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-BF16.gguf --tag baseline-bf16 --depths 0,2048,4096 -p 128 -n 32 -r 1
# threads: prefill and decode at depth 0 and 4,096, then decode only (t = 1, 2, 3, 4)
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag thr-t3 -t 3 --depths 0,4096 -r 2
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag thr-dec-t3 -t 3 --depths 0 -p 0 -n 256 -r 3
taskset -c 1-3 bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag thr-t3-pin123 -t 3 --depths 0,4096 -r 2
# flash attention and cache formats against depth (Figure 4)
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag kv-fa0-f16 --depths 0,8192,15360 -r 1 -- -fa off
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag kv-fa1-f16 --depths 0,8192,15360 -r 1 -- -fa on
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag kv-fa1-q8q8 --depths 0,8192,15360 -r 1 --ctk q8_0 --ctv q8_0 -- -fa on
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag kv-fa1-q8q4 --depths 0,8192,15360 -r 1 --ctk q8_0 --ctv q4_0 -- -fa on
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag kv-fa1-q8q8-32k --depths 28672 -r 1 --ctk q8_0 --ctv q8_0 -- -fa on
# STREAM, optimized build
gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=100000000 -DNTIMES=20 ~/stream/stream.c -o ~/stream/stream_opt
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread ~/stream/stream_opt
```

Results are written to `results/bench/<tag>_<time>/`. The first STREAM measurement (8.5 GB/s) used an earlier build
whose compile flags were not recorded. The memory breakdown comes from starting `llama-server` once per weight format
with `-c 16384 -lv 4` and reading the allocation lines of its log (`results/memory_breakdown_*.log`); the full command
line was not recorded.

### Rejected experiments

These ran on the laptop and need extra Python packages: PyTorch, Transformers, PEFT and PyArrow. Use the laptop
binaries from the section above, or the same tools from `llama.cpp/build/bin/`.

**Q4_K_M weights (S7).** The calibration text from our own traces comes from the development split only.

```bash
python -m quant.make_calib --own distill/data/calib-teacher-chains.jsonl distill/data/calib-student-chains.jsonl \
  --tokenizer hf/Qwen3-1.7B --out-own quant/calib-own.txt --out-generic quant/calib-generic.txt
llama-imatrix -m models/Qwen3-1.7B-F16.gguf -f quant/calib-own.txt -o quant/imatrix-base-own.gguf -c 512 --chunks 256
llama-imatrix -m models/Qwen3-1.7B-F16.gguf -f quant/calib-generic.txt -o quant/imatrix-base-generic.gguf -c 512 --chunks 256
llama-quantize models/Qwen3-1.7B-F16.gguf quant/Qwen3-1.7B-Q4_K_M-plain.gguf Q4_K_M
llama-quantize --imatrix quant/imatrix-base-own.gguf models/Qwen3-1.7B-F16.gguf quant/Qwen3-1.7B-Q4_K_M-imat-own.gguf Q4_K_M
llama-quantize --imatrix quant/imatrix-base-generic.gguf models/Qwen3-1.7B-F16.gguf quant/Qwen3-1.7B-Q4_K_M-imat-generic.gguf Q4_K_M
```

The generic text needs WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`) in the local Hugging Face cache. The
`llama-imatrix` lines are reconstructed from the settings in `results/lineage.md` and the logs in `quant/`; the
original command lines were not saved. `quant/run_s7_host.sh` then scores the three files on the test split with the
S5b settings. The Pi run of the plain file is the S7 row of the table above.

**LoRA distillation (S9, S9b).** The teacher is Qwen3-8B at Q8_0, run on the development split with the S5b laptop
settings (recorded as `teacher-8b-q8-dev-host_20261217_020201`). Its conversion command was not recorded; it follows
the 1.7B commands in Setup. The training set built from that run is in the repository, so training can start at the
second command.

```bash
# needs an idle llama-server with the student model on port 8090, used only to render the chat template
python -m distill.build_dataset --run results/runs/teacher-8b-q8-dev-host_20261217_020201 \
  --url http://127.0.0.1:8090 --out distill/data/teacher-8b-dev.jsonl
python -m distill.train_lora --base hf/Qwen3-1.7B --data distill/data/teacher-8b-dev.jsonl --out distill/runs/lora-r16 --epochs 2
python -m distill.merge_to_gguf --base hf/Qwen3-1.7B --adapter distill/runs/lora-r16/adapter \
  --out distill/runs/lora-r16 --name Qwen3-1.7B-lora-r16 --type Q8_0
```

Score `models/Qwen3-1.7B-lora-r16-Q8_0.gguf` with the laptop command for S5b. S9b is the same with `--epochs 1`;
`distill/run_s9b.sh` chains it, but contains the path of our Python environment. Training ran on an Intel Arc GPU
through PyTorch XPU and took about one hour.

### What is and is not exactly repeatable

Every reported number can be recomputed from the logs in `results/` without a Pi. New runs repeat the settings, not the
exact numbers. Timing varies between runs, and a single different token can change the path an agent takes. Expect the same scores more
reliably than the same wall time.

## Logs

Each folder in `results/runs/` holds `steps.jsonl` (one line per model request) and `sessions.jsonl` (one line per
task). Pi runs also hold power samples, the server log and an environment report. Fields are described in
[harness/README.md](harness/README.md). Power is the sum over the Pi's power-management rails, which reads below
wall power but is consistent between runs.
