# DMI Architecture: Native 1.58-Bit Reasoning Core (`W1.58A8-FP8`), Three-Stage Predictor Loop, and Persistent Pre-RoPE NVMe KV Cache

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25579314.svg)](https://doi.org/10.5281/zenodo.25579314)
[![Organization](https://img.shields.io/badge/QGO_Labs-Architecture_Research-0c0c0e)](https://qgo.one/research/)
[![Languages](https://img.shields.io/badge/Editions-22_Languages-0071e3)](#multilingual-pdf-editions-22-languages)
[![Document License](https://img.shields.io/badge/Report_License-CC_BY--ND_4.0-4b5563)](./LICENSE)

Official technical report repository by **QGO Labs** ([`https://qgo.one/research/`](https://qgo.one/research/) · Permanent CERN Zenodo DOI: [`10.5281/zenodo.25579314`](https://doi.org/10.5281/zenodo.25579314)).

> **Scope & Proprietary Notice:** This repository contains the architectural specification whitepaper (in 22 languages) and open model benchmark reference data (`data/benchmarks-2.1.json`). DMI, QGO B.R.O., QGO Liquid, and QGO Ultra are proprietary closed-contour technologies of QGO Labs; model weights, training pipelines, and proprietary inference runtime source code are not distributed.

---

## Abstract

Classical monolithic Transformer models trained in FP16/BF16 precision conflate two competing objectives within a single weight array—storing a static corpus of facts and performing multi-step logical inference—while keeping the entire active KV cache resident in scarce GPU HBM. This paper formalizes the target **DMI** architecture developed by **QGO Labs**. It rests on four co-designed principles:

1. **Native 1.58-bit training of a ternary reasoning core from scratch (`W1.58A8-FP8`):** Discrete ternary weights $\{-1, 0, +1\}$ in 2-bit aligned hardware packing combined with FP8 activations and extended-precision (FP16/BF16/FP32) signed accumulation—shrinking linear projection weight matrices by up to **8×** versus FP16/BF16 (~3–5× total footprint on compact cores, ~6–7.5× on larger models), eliminating weight multiplications in linear projections during HBM-bound decoding, and establishing an information-theoretic separation between logical inference ($\log_2 3 \approx 1.585$ bits/param) and static encyclopedia memorization.
2. **Mandatory dual-tier search substrate & in-core distillation:** An internal low-latency deterministic tier and an external parallel live tier supply raw fragments ($F_{\mathrm{raw}}$) to the 1.58-bit core for distillation ($F_{\mathrm{dist}}$) while forwarding independent reference facts ($F_{\mathrm{ref}}$) directly to output verification.
3. **Three-stage closed-loop predictor system (`P1 → P2 → P3`):**
   - **Predictor 1 (Input Planner & Single-Pass KV Selector):** Runs once before prefill to establish budget $B_{\max}$, dispatch search sub-queries, and select top-$k$ historical token blocks ($\le K_{\max}$) over a zero-standing-HBM NVMe descriptor index.
   - **Predictor 2 (Asynchronous Lagged Verifier):** Monitors binary entropy $H(j)$ and top-candidate margin $M(j)$ asynchronously with verification lag $\delta$ inside the unemitted buffer (selective fast-path on `QGO B.R.O. Native DMI` and `QGO Liquid`; **continuous at every step** on `QGO Ultra`), isolating faulty spans via tail freezing and local bidirectional FIM regeneration within $b + \Delta b \le B_{\max}$.
   - **Predictor 3 (Sliding Output Buffer):** Cross-checks segments against plan $\Pi$ and independent facts $F_{\mathrm{ref}}$ prior to user emission, discarding erroneous drafts and executing a joint local re-prefill upon edits.
4. **Persistent cross-chat hierarchical Pre-RoPE NVMe KV cache (not RAG):** Retains a user's long-term state across conversations without resetting on new chats via strict prefill/decode phase separation (single-pass prefill load $V_{\mathrm{load}}$ in milliseconds; 100% HBM3e autoregression), two-tier quantization (`warm FP8` / `cold asym-INT4`), per-layer 4 KiB alignment, multi-accelerator NVMe striping, Lookahead DMA ($l \to l + \Delta \le L$), on-the-fly RoPE position re-anchoring, and *Boundary Fusion* across seam tokens $h^{(0)}_{\mathrm{seam}}$.

---

## Architectural Paradigm Comparison (Table 1)

| Architectural Class | Weight & Activation Precision | Fact–Weight Separation | Inference Control | KV-Cache Storage & Selection | RoPE Coherence & Memory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Monolithic Transformer** *(All-HBM)* | FP16 / BF16 / FP8 (dense or MoE) | No: encyclopedia and reasoning share weights | Open forward pass without rollback | Full context in costly HBM (VRAM ceiling) | Native within a single session |
| **Static SSD Table Offload** *(n-gram / mmap)* | BF16 / PTQ + static SSD table | Partial: frozen knowledge table offloaded | Deterministic n-gram hash lookup | Hybrid linear & sparse attention in VRAM | Standard within one session window |
| **External Agentic RAG** *(atop standard LLM)* | FP16 / BF16 / FP8 | Partial: external text retrieval | External tool loop around the model | Text injection → repeated prefill of retrieved snippets | Prefill recomputed on injected text; reset on new chat |
| **NVMe KV-Offload Engines** *(cache managers)* | Standard FP16 / FP8 weights | No: optimizes cache, not weights | Layer-wise cache manager without verification | Paged KV offload to CPU DRAM / NVMe | Intra-session or exact prefix matching |
| **QGO DMI Architecture** *(closed contour / R&D)* | **Native 1.58-bit from scratch + FP8 act. (`W1.58A8-FP8`, up to 8× linear weights)** | **Yes: 1.58-bit reasoning core + 2-tier search & distillation** | **P1 (1× select) + async P2 (lag, freeze / cont. Ultra) + P3 (sliding buffer + re-prefill)** | **Persistent NVMe: 4 KiB, `warm FP8 / cold asym-INT4` + NVMe descriptors + Lookahead DMA** | **Perpetual cross-chat memory: Pre-RoPE $K_{\mathrm{pre}}$ + re-anchoring + *Boundary Fusion* ($h^{(0)}_{\mathrm{seam}}$)** |

---

## Multilingual PDF Editions (22 Languages)

Every edition contains the complete mathematical formulation (Equations 1–10), Algorithm 1, Tables 1–2, and localized vector diagrams (Figures 1–3):

| Code | Language | PDF Technical Report | Canonical Web Edition |
| :--- | :--- | :--- | :--- |
| `en` | **English** | [`papers/DMI-Architecture-Technical-Report-en.pdf`](./papers/DMI-Architecture-Technical-Report-en.pdf) | [qgo.one/research/](https://qgo.one/research/) |
| `ru` | **Русский** | [`papers/DMI-Architecture-Technical-Report-ru.pdf`](./papers/DMI-Architecture-Technical-Report-ru.pdf) | [qgo.one/ru/research/](https://qgo.one/ru/research/) |
| `zh-Hans` | **简体中文** | [`papers/DMI-Architecture-Technical-Report-zh-Hans.pdf`](./papers/DMI-Architecture-Technical-Report-zh-Hans.pdf) | [qgo.one/zh-Hans/research/](https://qgo.one/zh-Hans/research/) |
| `zh-Hant` | **繁體中文** | [`papers/DMI-Architecture-Technical-Report-zh-Hant.pdf`](./papers/DMI-Architecture-Technical-Report-zh-Hant.pdf) | [qgo.one/zh-Hant/research/](https://qgo.one/zh-Hant/research/) |
| `es` | **Español** | [`papers/DMI-Architecture-Technical-Report-es.pdf`](./papers/DMI-Architecture-Technical-Report-es.pdf) | [qgo.one/es/research/](https://qgo.one/es/research/) |
| `ar` | **العربية** | [`papers/DMI-Architecture-Technical-Report-ar.pdf`](./papers/DMI-Architecture-Technical-Report-ar.pdf) | [qgo.one/ar/research/](https://qgo.one/ar/research/) |
| `pt` | **Português** | [`papers/DMI-Architecture-Technical-Report-pt.pdf`](./papers/DMI-Architecture-Technical-Report-pt.pdf) | [qgo.one/pt/research/](https://qgo.one/pt/research/) |
| `hi` | **हिन्दी** | [`papers/DMI-Architecture-Technical-Report-hi.pdf`](./papers/DMI-Architecture-Technical-Report-hi.pdf) | [qgo.one/hi/research/](https://qgo.one/hi/research/) |
| `id` | **Bahasa Indonesia** | [`papers/DMI-Architecture-Technical-Report-id.pdf`](./papers/DMI-Architecture-Technical-Report-id.pdf) | [qgo.one/id/research/](https://qgo.one/id/research/) |
| `fr` | **Français** | [`papers/DMI-Architecture-Technical-Report-fr.pdf`](./papers/DMI-Architecture-Technical-Report-fr.pdf) | [qgo.one/fr/research/](https://qgo.one/fr/research/) |
| `ja` | **日本語** | [`papers/DMI-Architecture-Technical-Report-ja.pdf`](./papers/DMI-Architecture-Technical-Report-ja.pdf) | [qgo.one/ja/research/](https://qgo.one/ja/research/) |
| `de` | **Deutsch** | [`papers/DMI-Architecture-Technical-Report-de.pdf`](./papers/DMI-Architecture-Technical-Report-de.pdf) | [qgo.one/de/research/](https://qgo.one/de/research/) |
| `ko` | **한국어** | [`papers/DMI-Architecture-Technical-Report-ko.pdf`](./papers/DMI-Architecture-Technical-Report-ko.pdf) | [qgo.one/ko/research/](https://qgo.one/ko/research/) |
| `tr` | **Türkçe** | [`papers/DMI-Architecture-Technical-Report-tr.pdf`](./papers/DMI-Architecture-Technical-Report-tr.pdf) | [qgo.one/tr/research/](https://qgo.one/tr/research/) |
| `it` | **Italiano** | [`papers/DMI-Architecture-Technical-Report-it.pdf`](./papers/DMI-Architecture-Technical-Report-it.pdf) | [qgo.one/it/research/](https://qgo.one/it/research/) |
| `vi` | **Tiếng Việt** | [`papers/DMI-Architecture-Technical-Report-vi.pdf`](./papers/DMI-Architecture-Technical-Report-vi.pdf) | [qgo.one/vi/research/](https://qgo.one/vi/research/) |
| `pl` | **Polski** | [`papers/DMI-Architecture-Technical-Report-pl.pdf`](./papers/DMI-Architecture-Technical-Report-pl.pdf) | [qgo.one/pl/research/](https://qgo.one/pl/research/) |
| `uk` | **Українська** | [`papers/DMI-Architecture-Technical-Report-uk.pdf`](./papers/DMI-Architecture-Technical-Report-uk.pdf) | [qgo.one/uk/research/](https://qgo.one/uk/research/) |
| `nl` | **Nederlands** | [`papers/DMI-Architecture-Technical-Report-nl.pdf`](./papers/DMI-Architecture-Technical-Report-nl.pdf) | [qgo.one/nl/research/](https://qgo.one/nl/research/) |
| `th` | **ไทย** | [`papers/DMI-Architecture-Technical-Report-th.pdf`](./papers/DMI-Architecture-Technical-Report-th.pdf) | [qgo.one/th/research/](https://qgo.one/th/research/) |
| `fa` | **فارسی** | [`papers/DMI-Architecture-Technical-Report-fa.pdf`](./papers/DMI-Architecture-Technical-Report-fa.pdf) | [qgo.one/fa/research/](https://qgo.one/fa/research/) |
| `he` | **עברית** | [`papers/DMI-Architecture-Technical-Report-he.pdf`](./papers/DMI-Architecture-Technical-Report-he.pdf) | [qgo.one/he/research/](https://qgo.one/he/research/) |

---

## Open Evaluation Dataset (`data/benchmarks-2.1.json`)

Alongside the DMI architecture report on [`https://qgo.one/research/`](https://qgo.one/research/), QGO Labs publishes machine-readable evaluation figures across three model weight classes (`QGO B.R.O.`, `QGO Liquid`, `QGO Ultra`) in [`data/benchmarks-2.1.json`](./data/benchmarks-2.1.json) (live mirror: [`https://qgo.one/benchmarks.json`](https://qgo.one/benchmarks.json)), including evaluation methodology, agent harnesses, confidence intervals, `pass@1` rules, and third-party leaderboard references (`Artificial Analysis v5.0.2`, `SWE-bench Pro`, `Terminal-Bench 4.1`). Models not submitted to a given benchmark are explicitly recorded as `not_submitted` rather than substituted with different model versions.

---

## Citation

```bibtex
@techreport{qgolabs2026dmi,
  title       = {{DMI} Architecture: Native 1.58-Bit Reasoning Core ({W1.58A8-FP8}), Three-Stage Predictor Loop, and Persistent Pre-{RoPE} {NVMe} {KV} Cache},
  author      = {{QGO Labs Research}},
  institution = {QGO Labs},
  year        = {2026},
  month       = dec,
  doi         = {10.5281/zenodo.25579314},
  url         = {https://doi.org/10.5281/zenodo.25579314}
}
```

---

## License & Intellectual Property

The technical report text, mathematical formulations, diagrams, and benchmark summary tables in this repository are licensed under **Creative Commons Attribution-NoDerivatives 4.0 International ([CC BY-ND 4.0](./LICENSE))**. No patent license, model weights, training recipes, or proprietary software license is granted. `QGO`, `QGO Labs`, `B.R.O.`, `QGO Liquid`, `QGO Ultra`, `QGO Work`, `QGO Image`, and `DMI` are trademarks and proprietary technologies of **QGO Labs**.
