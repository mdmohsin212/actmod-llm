## [v0.4] — Frozen Baseline (`Gemma 3 270M-IT`)

- **Git Tag / Branch:** `v0.4-baseline` (`main`)
- **Base Model:** `google/gemma-3-270m-it` (`0` trainable params)
- **Architecture Change:** None (unmodified frozen base model)
- **Data & Hyperparameters:** Zero-shot evaluation using tokenizer chat template (`do_sample=False`, `max_new_tokens=512`)

### 1. Training & Internal Diagnostics

- No training performed.

### 2. Benchmark Results (`test_set_60.jsonl`, Policy v1.1)

| Category | Score | `2` (Full) | `1` (Partial) | `0` (Fail) | Notes |
| --- | --- | --- | --- | --- | --- |
| **Coding (`Q01–Q18`)** | **2 / 36** | 1 | 0 | 17 | Only `Q05` passed (`25.95 tok/s` on Kaggle CUDA) |
| **Math (`Q19–Q36`)** | **1 / 36** | 0 | 1 | 17 | `Q19` got `35` then subtracted `13` again |
| **Writing (`Q37–Q54`)** | **9 / 36** | 2 | 5 | 11 | `Q38, Q42` passed; 5 items emitted immediate `<eos>` |
| **Hybrid (`Q55–Q60`)** | **0 / 12** | 0 | 0 | 6 | Failed mixed comments and long-context traps |
| **Total (`Q01–Q60`)** | **12 / 120 (10.0%)** | **3** | **6** | **51** | **Avg Speed:** `26.25 tok/s` (469.4s total, Kaggle CUDA) |

- **By Difficulty:** Easy `8/40` (`2=3, 1=2, 0=15`), Medium `4/40` (`2=0, 1=4, 0=16`), Hard `0/40` (`0=20`).
- **Error Tag Counts:** `REASONING_FAIL=27`, `FORMAT_OR_LOOP=18`, `MODULATION_FAIL=9`, `HALLUCINATION=3`, `NONE=3`.

### 3. Delta & Error Audit

- **Latent Capability Signal:** In `Q09` (`lone_label`), the base model generated 100% valid logic (passes all 6 unit tests) but failed solely due to renaming the function to `find_first_unique_string`.
- **Primary Coding Bottlenecks:** Wrong function names (`6/18`: `Q04, Q08, Q09, Q12, Q16, Q18`) and unrequested prose explanations (`7/18`: `Q01, Q04, Q06, Q07, Q12, Q15, Q18`).

### 4. Root Cause & Decision

- **Decision:** Lock `test_set_60.jsonl` and start `v1.0` on **Coding (`Q01–Q18`)** as a single-skill proof-of-concept using Query-Conditioned FiLM.

---

## [v1.0] — Single-Skill Layer-0 FiLM Prototype (Coding)

- **Git Tag / Branch:** `v1.0-film` (`exp/v1-film-coding`)
- **Base Model:** `google/gemma-3-270m-it` (frozen)
- **Architecture Change:** Layer-0 `prompt_mask` Mean Pooling $\rightarrow$ 2-layer MLP (`d_hidden=128`, `d_ctrl=64`) $\rightarrow$ Identity-Initialized FiLM (`W=0, b=0`) hooked across all 18 decoder layers (`1,589,184` trainable params = `0.59%` of base).
- **Data & Hyperparameters:** `Vezora/Tested-143k-Python-Alpaca` (`2,500` train / `150` val AST-parsed functions), `max_seq_len=768`, `epochs=2`, `batch_size=4`, `grad_accum=4` (eff. batch `16`), `lr=1e-3`, cosine schedule with `warmup_ratio=0.08`, `weight_decay=0.01`.

### 1. Training & Internal Diagnostics

- **Identity Init Check:** Step 0 max logit difference vs. frozen base = `0.00000000`; exact text match = `True`.
- **Loss Curve (no overfitting):**
  - Step 0 Val Loss: `1.2170`
  - Epoch 1 (`526.1s`): Train Loss = `0.7215` | Val Loss = `0.6806` (`-44.1%`)
  - Epoch 2 (`523.5s`): Train Loss = `0.6335` | Val Loss = `0.6415` (`-47.3%` total; train-val gap `0.0080`)
- **Gradient Flow:** Step 0–1 showed `Encoder norm=0.000000` (expected: `warmup_steps=25` kept Step 0 LR at `0.0`, delaying non-zero `W_l` until Step 1 update and encoder gradients until Step 2).
- **Control Vector (`z`) Diversity (`Q01–Q18`):** Pairwise cosine similarity `mean=0.7801`, `min=0.5303`, `max=0.9077` (no representation collapse).
- **FiLM Steering Magnitudes:** `max|γ|=0.2093 (mean=0.0413)`, `max|β|=0.2840 (mean=0.0587)` (healthy bounded scale; no activation explosion).

### 2. Benchmark Results (`Q01–Q18` Coding Only)

| Version | Coding Score | `2` (Full) | `1` (Partial) | `0` (Fail) | Extra Prose | Missing Func Name | Avg Speed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v0.4` Base | `2 / 36` | 1 | 0 | 17 | 7 / 18 | 6 / 18 | `25.95 tok/s` (Kaggle) |
| **`v1.0` FiLM** | **`3 / 36`** | **1** | **1** | **16** | **0 / 12** *(exec)* | **2 / 18** | `21.04 tok/s` (Colab) |

- **By Difficulty:** Easy `3/12` (`Q01=2, Q06=1`), Medium `0/12`, Hard `0/12`.
- **Artifact Saved:** `results/v1_film_coding/v1_film_coding_raw.jsonl`

### 3. Delta & Error Audit (vs. `v0.4`)

- **Wins:**
  - Eliminated unrequested prose completely across all executed outputs (`7/18 -> 0/12`); mean output length dropped `-60.4%` (`885.8 -> 350.6` chars).
  - Reduced wrong function names from `6/18` down to `2/18` (`Q09, Q18` only; fixed `Q04, Q08, Q12, Q16`).
  - `Q01` (`0 -> 2`, passed 5/5 core+edge tests) and `Q06` (`0 -> 1`, passed 5/6 tests; missed empty-string edge case due to `wanted in marks[i]`).
- **Regressions & Bugs:**
  - **`Q05` Regression (`2 -> 0`):** Omitted empty-row guard (`[row[0] for row in rows]`), raising `IndexError` on empty inner lists.
  - **`Q09` Logic Loss:** Replaced `v0.4`'s working frequency-count algorithm with `if len(labels) == 1:`.
  - **Evaluation Harness Bug (`Q03`):** Top-level `print(...)` in `Q03` polluted `subprocess` `stdout`, causing a false `timeout_or_crash` (actual score when stdout redirected: `2/7` tests passed, still `0`).
  - **Repetition Loop (`Q12`):** Generated repeated `1, 1, 1...` until hitting the 512-token cap without closing the code fence.

### 4. Root Cause & Decision

- **Root Cause:** Most of the `47.3%` validation loss drop came from learning concise Markdown code formatting rather than algorithmic edge-case handling. `Tested-143k-Python-Alpaca` contains top-level `print()` scripts and trivial one-liners that biased the model away from defensive guards (`if row`), while Layer-0 token-embedding pooling lacks multi-token contextual awareness.
- **Decision:** **Do not advance to `v2` yet.** Run **`v1.1`** in the same notebook with four targeted fixes:
  1. Redirect `stdout/stderr` inside `SUBPROCESS_RUNNER`.
  2. Pool contextual representations from **Layer 2** (`POOL_LAYER=2`, modulating layers `2..17`, `1.42M` params = `0.53%`) and cache target `dtype/device` during prefill.
  3. Switch to strict pure-function training data (`MBPP` train + AST-filtered Alpaca requiring `return`, control flow, and zero top-level `print`/`input`).
  4. Train for `3` epochs at `lr=5e-4` with light L2 steering regularization (`1e-4`).

---

## [v1.1] — Layer-2 Context Pooling & Pure-Function Data (Coding)

- **Git Tag / Branch:** `v1.1-film-layer2` (`exp/v1-film-coding`)
- **Base Model:** `google/gemma-3-270m-it` (`268,098,176` frozen params)
- **Architecture Change:** Shifted pooling from Layer 0 to **Layer 2** (`POOL_LAYER=2`, modulating layers `2..17`, `1,422,784` trainable params = `0.53%` of base), `SiLU` activation in Query Encoder, prefill `dtype/device` caching, and L2 steering regularization (`REG_WEIGHT=1e-4`).
- **Data & Hyperparameters:** `363` pure functions from `MBPP` train + `2,587` strict AST-filtered `Tested-143k-Python-Alpaca` functions (`2,500` train / `150` val encoded, `max_seq_len=768`), `epochs=3`, `batch_size=4`, `grad_accum=4` (eff. batch `16`), `lr=5e-4`, cosine schedule with `warmup_ratio=0.03` (`14` warmup steps), `weight_decay=0.01`, trained on Lightning AI CUDA (`~22 GiB` VRAM).

### 1. Training & Internal Diagnostics

- **Identity Init Check:** Step 0 max logit difference vs. frozen base = `0.00000000`; exact text match = `True`.
- **Loss Curve (overfitting by Epoch 3):**
  - Step 0 Val CE: `1.2283`
  - Epoch 1 (`89.3s`): Train CE = `0.6205` | Val CE = `0.6157` (`-49.9%`, gap `-0.0048`)
  - Epoch 2 (`88.7s`): Train CE = `0.5545` | Val CE = `0.6110` (`-50.3%` total, **best checkpoint saved**, gap `+0.0565`)
  - Epoch 3 (`89.3s`): Train CE = `0.5461` | Val CE = `0.6204` (val loss rose; clear overfitting, gap `+0.0743`)
- **Gradient Flow:** Step 0–1 `Encoder norm=0.000000` (expected with warmup LR=0 at Step 0), then `Step 2 Encoder norm=0.111516`, `FiLM Heads norm=2.710952`.
- **Memory Note:** Logged 3 non-fatal `CUDACachingAllocator` OOM retry warnings (`2.47–2.97 GiB` allocs) during Epoch 1 from Gemma-3's `262k`-vocab logits at `batch_size=4`; recovered automatically without crash.
- **Control Vector (`z`) Diversity (`Q01–Q18`):** Pairwise cosine similarity `mean=0.9983`, `min=0.9897`, `max=0.9999` (**near-total representation collapse** vs. `0.7801` in `v1.0`).

### 2. Benchmark Results (`Q01–Q18` Coding Only)

| Version | Coding Score | `2` (Full) | `1` (Partial) | `0` (Fail) | Extra Prose | Missing Func Name | Syntax / Loop Err | Avg Speed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v0.4` Base | `2 / 36` | 1 | 0 | 17 | 7 / 18 | 6 / 18 | 0 / 18 | `25.95 tok/s` (Kaggle) |
| `v1.0` Layer-0 FiLM | `3 / 36` | 1 | 1 | 16 | 0 / 12 *(exec)* | 2 / 18 | 4 / 18 | `21.04 tok/s` (Colab) |
| **`v1.1` Layer-2 FiLM** | **`1 / 36`** | **0** | **1** | **17** | **0 / 16** *(exec)* | **1 / 18** | **1 / 18** | **`37.68 tok/s`** (Lightning AI) |

- **By Difficulty:** Easy `1/12` (`Q06=1`), Medium `0/12`, Hard `0/12`.
- **Artifact Saved:** `results/v1_1_film_coding/v1_1_film_coding_raw.jsonl`

### 3. Delta & Error Audit (vs. `v0.4` & `v1.0`)

- **Wins:**
  - Function-name adherence reached `17/18` (`missing_func` dropped `6 -> 2 -> 1`, only `Q12` renamed to `run_length`).
  - Zero unrequested prose (`0/16` executed); mean output length compressed to `290.5` chars (vs. `885.8` in `v0.4` and `350.6` in `v1.0`).
  - Clean `stdout`-redirected subprocess runner worked properly; only 1 syntax error (`Q02`, unclosed fence after 512-token repetition loop).
- **Regressions & Persistent Failures:**
  - **`Q01` Regression (`2 -> 0`):** Compared loop index instead of element value (`for i in range(1, len(readings)): if i < cutoff:`).
  - **`Q05` Regression (`score=0`):** Still dropped the empty-row guard (`row_heads.append(row[0])`).
  - **Template Hardcoding (`Q08, Q12, Q18`):** Collapsed into rigid `if target == 1 ... if target == 12` branches.

### 4. Root Cause & Decision

- **Root Cause:** Pooling Layer-2 hidden states across the full chat-templated prompt (which includes `<bos>` and `<start_of_turn>user\n` attention-sink tokens) under a single-task coding objective caused **near-total representation collapse (`cosine sim = 0.9983`)**. Instead of query-conditioned steering, the modulator collapsed into a static ultra-short formatting bias that degraded simple reasoning (`Q01, Q05`) below both `v0.4` and `v1.0`.
- **Decision:** Lock `v1.1` as a controlled negative ablation proving naive Layer-2 Mean Pooling collapses, and advance directly to **`v2.0` (Multi-Task FiLM vs. Standard LoRA `r=8`)**:
  1. Train jointly on **Coding + Math + Writing** to force genuine task-dependent variation in `z`.
  2. Eliminate attention-sink collapse by masking out `<bos>`/chat-template tokens (content-only pooling) or using healthy Layer-0 pooling, verified by cross-domain `z` cosine similarity.
  3. Benchmark **Frozen Base vs. Multi-Task FiLM vs. Matched-Data LoRA (`r=8`)** across all 60 questions in `test_set_60.jsonl` (using `batch_size=2, grad_accum=8` to avoid allocator retries).