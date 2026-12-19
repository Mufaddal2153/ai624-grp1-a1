# AWQ plan (Task 6): activation-aware scales folded into the weights, then the same Q4_K_M as S7

Status: plan, 2026-12-20. Nothing has been run yet.

## Question

S7 (Q4_K_M) was discarded on accuracy, not speed:
- **Accuracy:** plain 37/71, imatrix on our own traces 39/71 and 5/15, against 45/71 for Q8_0.
- **Steps:** 3.7× more steps on the Pi.
- **Speed:** Pi decode was 24–38% faster at matched depth.

AWQ protects the weights that see large activations by scaling their input channels before quantization, and
folds the inverse scale into the layer before. That leaves the F16 model mathematically unchanged.

**Hypothesis:** if the Q4 loss comes from a few salient channels, AWQ at the same format recovers turns at the same
speed and memory. If it doesn't, the loss is not about outlier channels, which points to 1.7B being too small for
4-bit on this task.

The spec's wording matches this design: "AWQ or rotations folded into weights (compare vs plain quant at same
format)".

## Pipeline (all tools and inputs already in the repo or on the laptop)

1. **`quant/awq.py`** (new, about 150 lines; runs on the Arc GPU in the XPU venv used for S9: torch 2.14.1+xpu,
   transformers 4.57.6). Input is `hf/Qwen3-1.7B`.
   - **Calibration:** `quant/calib-own.txt`, the same text imatrix-own used, so AWQ and imatrix see the same data.
     128 windows of 512 tokens.
   - **Search, layer by layer:** capture the inputs to each linear group. For each group, grid-search α ∈ {0, 0.05,
     …, 1}, with s = mean|x|^α per input channel. Fake-quantize W·diag(s) to asymmetric 4-bit in groups of 32
     (close to Q4_K's sub-blocks). Keep the α that minimizes the MSE of the group's output.
   - **Folds (Qwen3):**
     - `input_layernorm` → `q_proj`, `k_proj`, `v_proj`. Divide the norm weight by s and multiply the input columns
       by s. `q_norm`/`k_norm` act after the projection, so they are unaffected.
     - `post_attention_layernorm` → `gate_proj`, `up_proj`.
     - `up_proj` output rows → `down_proj` input columns. This is valid because SiLU(gate)·up is linear in up.
     - `v_proj` output → `o_proj` input. Attention is linear in V. With GQA, each KV head's scale repeats for the 2 query
       heads that share it (16 Q heads, 8 KV heads).
     - The final norm → `lm_head` is **not** folded: embeddings are tied, so it would also change the input
       embedding.
   - **Optional second stage:** AWQ's weight clipping search (max-abs clip ratio per group).
   - **Output:** an HF checkpoint `quant/hf-awq/`.
2. **Equivalence check (do not skip this):** compare logits of `hf-awq` and `hf/Qwen3-1.7B` in F32 on 4
   calibration windows. Max abs diff should be ~1e-4 and top-1 agreement 100%. A wrong fold breaks the model
   silently, so a failure here stops the plan.
3. **Make the GGUF** with the same commands as S7:
   - `python llama.cpp/convert_hf_to_gguf.py quant/hf-awq --outtype f16 --outfile quant/Qwen3-1.7B-AWQ-F16.gguf`
   - `llama-quantize … Q4_K_M` → `quant/Qwen3-1.7B-Q4_K_M-awq.gguf`
   - Optional: recompute the imatrix-own on the AWQ F16 model, then quantize → `Q4_K_M-awq-imat-own`. This matches
     the best S7 variant, so it's the fairest comparison.
4. **Pre-register the keep rule** in `results/overnight_preregistration.md` before step 5. Proposed rule:
   - The comparator is S7 imatrix-own (39/71, 5/15), with a target of reaching the current stack (45/71, 5/15).
   - **Kept into the stack** only if the host test reaches ≥ 45/71 and ≥ 5/15, with validity ≥ 99%, and the Pi
     7-task set is faster than the current stack at the same turns.
   - Otherwise reported as "AWQ vs plain at the same format" (+N turns or no change), with a cause.
5. **Laptop runs:** dev and test splits. Use `quant/run_s7_host.sh`-style commands with the current client flags
   (S11 + H3 + H1 + H6, plus H10 if kept). S7 used the S5b client, so also run plain Q4_K_M once with the current
   client. Without that, AWQ and plain would differ in two things at once.
6. **Pi 7-task run,** only if step 5 shows a gain. Use `pi/run_one.sh` with the Q4 GGUF and the current flags.
7. **Lineage:** add the runs to `analysis/lineage.py` (`HOST_ONLY` and `HARNESS_*`/Pi tables), plus a step note in
   `analysis/lineage_template.md`.

## Time

| Step | Estimate |
|---|---|
| Write `awq.py` and debug the folds | 2–3 h |
| Equivalence check | 0.5 h |
| Scale search on the Arc GPU | 0.3–0.7 h |
| GGUF conversion and quantization (2 variants) | 0.3 h |
| Laptop dev and test runs (AWQ, AWQ + imatrix, plain with the current client) | 2–3 h, mostly waiting |
| Pi 7-task run (only if useful) | 1–1.5 h |
| Lineage and write-up | 1 h |
| **Total** | **about 7–10 h** |

## Risks

- **Wrong folds:** caught by the equivalence check.
- **Mismatch with Q4_K:** Q4_K uses super-blocks with 6-bit sub-block scales, so group-32 fake quantization only
  approximates the real error. The search can optimize for slightly the wrong target. Mitigation: confirm the end
  result with the real Q4_K_M quantizer (step 3), not the fake one.
- **Q4_K_M already keeps some tensors at Q6_K** (`attn_v`, half of `ffn_down`), so AWQ's gain on those is small.
