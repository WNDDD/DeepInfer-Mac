# M1 Pro prefill replay

[Implementation](https://github.com/WNDDD/DeepInfer-Mac/commit/125c234fbd7740d1ec4c94156cede2bf55df9a6f) · [Issue #12](https://github.com/haoruilee/DeepInfer-Mac/issues/12) · [Capture provenance](../night18/captures/README.md)

On the largest Layer 2 input, the opt-in reduced median indexer time by **26.9% and 26.4%** in two fresh processes. Peak extra MLX allocation fell to **390.7 MiB** in run A. This measures the indexer on captured tensors. End-to-end token throughput, process RSS and other GPU models were not measured.

## How to reproduce

On Apple M1 Pro with the repository dependencies, start at the root of the evidence branch. No model download, device spoofing or external services are used. Unset all `DEEPINFER_*` overrides before each invocation.

```sh
export PYTHONPATH=.
python -m pytest -q tests/test_m1_pro_fragments.py
python experiments/m1_pro_fragments_ab.py > forward.jsonl
python experiments/m1_pro_fragments_ab.py --reverse > reverse.jsonl
python paper/logs/m1-pro-fragments/scoring_ab.py > layout.jsonl
```

The measured device was a 14-GPU-core M1 Pro with 16 GiB on macOS 26.5.2. A and B used Python 3.12.14, MLX 0.32.4 and NumPy 2.5.4. C used Python 3.11.15, MLX 0.33.0 and NumPy 2.4.6, with `--cycles 1`. All three used code at `125c234`. The 128 MiB MLX cache limit applies to every mode.

## Full indexer

Each warm run follows the normal `run_flash_indexer` dispatch through completion of `mx.eval(ids)`. Timings include both packing passes, scoring, the original MLX remainder and selection. The harness drains the preceding work before resetting the peak. Extra bytes mean peak MLX allocation minus active allocation just before the call. The table uses the largest extra allocation and the median wall time for each input and mode. Native kernel compilation is outside the measured samples.

A pair of unmeasured rounds precedes all six mode permutations. A and B repeat this cycle twice for 12 timings per mode, with both sample and permutation order reversed in B. C uses six timings. The same pass index within each mode identifies matched timings. On 256-row inputs the new path won 96/96 against stock in A and B and 24/24 in C.

| Prefix | Run | Stock ms | Pairs ms | Fragments ms | Time saved vs stock | Stock MiB | Pairs MiB | Fragments MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | A | 25.31 | 25.27 | 13.65 | 46.1% | 274.6 | 274.6 | 30.7 |
| 32,768 | B | 24.69 | 24.19 | 13.19 | 46.6% | 274.6 | 274.6 | 30.7 |
| 32,768 | C | 25.17 | 25.51 | 13.43 | 46.7% | 274.6 | 274.6 | 30.7 |
| 262,144 | A | 130.05 | 141.44 | 95.89 | 26.3% | 2178.6 | 576.0 | 198.7 |
| 262,144 | B | 129.53 | 132.76 | 95.38 | 26.4% | 2178.6 | 576.0 | 198.7 |
| 262,144 | C | 130.68 | 133.54 | 96.91 | 25.8% | 2178.6 | 576.0 | 198.7 |
| 393,216 | A | 192.61 | 194.62 | 140.58 | 27.0% | 3162.1 | 608.0 | 294.7 |
| 393,216 | B | 189.67 | 193.90 | 142.01 | 25.1% | 3162.1 | 608.0 | 294.7 |
| 393,216 | C | 205.84 | 212.65 | 152.56 | 25.9% | 3162.1 | 608.0 | 294.7 |
| 393,216 × 16 | A | 13.03 | 12.92 | 12.95 | control | 204.1 | 204.1 | 204.1 |
| 393,216 × 16 | B | 12.83 | 13.31 | 12.84 | control | 204.1 | 204.1 | 204.1 |
| 393,216 × 16 | C | 14.59 | 13.80 | 14.29 | control | 204.1 | 204.1 | 204.1 |
| 524,288 | A | 251.58 | 334.03 | 183.82 | 26.9% | 4186.1 | 640.0 | 390.7 |
| 524,288 | B | 249.33 | 334.31 | 183.50 | 26.4% | 4184.1 | 640.0 | 390.7 |
| 524,288 | C | 271.11 | 350.79 | 199.66 | 26.4% | 4184.1 | 640.0 | 390.7 |

Stock uses automatic dispatch. Pairs sets only `DEEPINFER_M1_PRO_PAIRS=1` (#24), which stays on the stock path below 131,072 keys. Fragments sets only `DEEPINFER_M1_PRO_FRAGMENTS=1`. The 16-row coherent capture cannot take either M1 Pro path. Its differences reflect run-to-run variation.

- [A, forward](final-forward.jsonl) · [B, reverse](final-reverse.jsonl) · [C, MLX 0.33.0](modern-forward.jsonl)
- Each process checked all 155,320,320 BF16 score words on the four eligible shapes against the stock computation in original tile sizes, including invisible positions. All matched. The separate score comparison is outside the timed loop.
- Every measured call matched the stored Top-512 indices in order, including the control. A, B and C together cover **450 calls and 47,923,200 ID comparisons**. These include repeated checks of the same inputs.
- For completeness, [earlier forward](forward.jsonl) and [earlier reverse](reverse.jsonl) runs preceded the final Python input assertion, comment changes and test refinement. They are excluded from the table and counts above.

## What changes inside the scorer

The prepack kernel uses Metal's own 8×8 fragment loads, transposing K during packing. It stores each lane's pair as FP32 in consumption order. The 32-key kernel reuses those pairs across query rows and key tiles. The extra full-width K buffer costs 128 MiB for the largest input. Keeping the original tail avoids changing the reduction performed by MLX on an incomplete 16,384-key tile.

The [separate scorer trial](layout.jsonl) uses [this driver](scoring_ab.py), 256 rows and full 16,384-key tiles only. It compares the existing 32-key scorer and its packed-Q option with the new load path, including packing, without changing the device identity. It excludes the final 128 keys and Top-K selection. The same two warmups and two cycles over all six orders were used. Every score bit matched the original 32-key scorer. This trial used MLX 0.32.4 before the final shape assertion was added.

| Complete keys | Original dense32 ms | Packed Q ms | Both operands ms |
|---:|---:|---:|---:|
| 16,384 | 17.22 | 16.15 | 12.06 |
| 131,072 | 135.59 | 124.76 | 93.10 |
| 196,608 | 203.42 | 188.80 | 147.42 |
| 262,144 | 270.38 | 249.28 | 190.14 |

## Regression checks

- At the submitted source revision, `python -m pytest -q -rs tests/` returned 658 passed and 17 skipped in the pinned Python 3.12 environment. The skipped tests require base M4, M2 Max or base M5. One PyTorch warning concerned constructing a tensor in the existing vision test.
- The full suite used the [official reference code and tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) on small test fixtures. No 338 GiB checkpoint was loaded.
- The six new tests passed three consecutive runs, including cancellation at the 512th position, a 32-aligned tail, repeated keys and dispatch exclusions. The additional MLX 0.33.0 run covering the new file, M2 Max query packing, FP4 cutoffs and M4 Max tiles passed 22 and skipped three M2 Max cases.

Implementation and verification were performed with OpenAI Codex.
