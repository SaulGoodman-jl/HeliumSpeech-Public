# HeliumSpeech: Dual-Mode Zero-Target-Transcript Recovery for Deep-Saturation Heliox Speech Recognition

Official code and anonymized evaluation artifacts for:

> **Narrowing the Normal-Air Gap in Deep Saturation Diving: Dual-Mode Zero-Target-Transcript Recovery for Heliox Speech Recognition**  
> Long Ji¹, Jin Li¹, and Shibing Zhang²*  
> ¹ College of Xubeihong Art, Shanghai Institute of Commerce & Foreign Languages, Shanghai 201399, China  
> ² School of Information Science and Technology, Nantong University, Nantong 226019, China  
> *Correspondence: `zhangshb@ntu.edu.cn`

---

## Data Confidentiality Notice

> **Important:** The operational **HeliumSpeech** deep-saturation diving audio recordings (`83–120 msw`, `0.93–1.30 MPa`, 12 divers `H01–H12`), reference transcripts, frozen splits, and per-utterance ASR/GEC outputs are subject to commercial diving-team confidentiality and are **NOT redistributed** in this repository.
>
> This repository distributes:
> 1. **Complete source code** for Stage 1 physical STFT unwarping (`OrigPhase` / `WarmGL-8` / `RandGL-32`), Mode I strictly causal audio-encoder test-time adaptation (detached symmetric-KL anchoring and entropy-minimization baselines), AISHELL-1 piecewise-STFT synthetic pre-distillation falsification, Mode II decoupled multi-view ROVER + opaque-ID local generative error correction (GEC) + deterministic fuzzy-pinyin gating + nine-code IMCA equipment lexicon, safety entity auditing, and speaker-clustered statistical inference.
> 2. **Strictly anonymized aggregated evaluation JSONs** (`results/exp/**`, zero audio, zero transcripts, zero per-utterance decoding strings, zero real diver names) so every headline metric and Figures 2–8 can be verified and regenerated directly without the private audio corpus.

For authorized academic data-access inquiries regarding the HeliumSpeech corpus, please contact the corresponding author (`zhangshb@ntu.edu.cn`).

---

## Quick Start (Works Without the Private Corpus)

Verify all headline manuscript metrics, run the automated privacy audit, and regenerate Figures 2–8 (600 DPI PNG + vector PDF) in one command:

```bash
python3 -m pip install -r requirements.txt
bash reproduce.sh
```

What `reproduce.sh` runs:
1. `python3 scripts/verify_public_bundle.py` — cross-checks headline metrics across Stage 1, Mode I, Mode II, IMCA equipment lexicon, safety auditing, and runtime profiling against `results/exp/**`, and verifies repository cleanliness.
2. `python3 scripts/make_electronics_figures.py` — regenerates **Figures 2–8** into `figures/` directly from the anonymized aggregated JSONs. (Figure 1 requires the paired raw audio waveforms and is skipped gracefully when confidential audio is absent.)

---

## Repository Structure & Paper-to-Artifact Map

| Component / Paper Section | Script(s) | Anonymized Result Artifact(s) |
|---|---|---|
| Text normalization & Levenshtein CER scorer | `text_normalize.py`, `scripts/common.py` | — |
| Stage 1 STFT unwarping (`OrigPhase`, `WarmGL-8`, `RandGL-32`) & α sweep (Sec. 3.3, 4.1; Table 2, Fig. 3) | `scripts/p3_common.py`, `scripts/p3_e1.py`, `scripts/exp_a1_zeroshot_newbase.py`, `scripts/exp_a1_alpha_sweep_qwen3.py`, `scripts/exp_b0_initgl_and_rover.py` | `results/exp/a1/alpha_sweep_qwen3.json`, `results/exp/b_mbr/fusion_summary.json`, `results/exp/oe_frontend_ablation.json`, `results/exp/electronics/e0_uniform_frontend_bench.json` |
| Paired spectral fidelity & label-free cross-model α̂ estimator (Sec. 4.1.1, 4.1.2) | `scripts/exp_electronics_e1_acoustic_and_alpha.py` | `results/exp/oe_acoustic_profile.json`, `results/exp/electronics/e1_acoustic_and_unsupervised_alpha.json` |
| Mode I detached symmetric-KL audio-encoder TTA & live BS = 1 latency/VRAM (Sec. 3.4, 4.2; Table 3, Figs. 4–5) | `scripts/exp_a2_qwen3_ccft.py`, `scripts/exp_b1_qwen3_tta.py`, `scripts/exp_oe_bs1_latency.py` | `results/exp/b_tta/metrics_*.json`, `results/exp/oe_bs1_and_fe_asr.json`, `results/exp/electronics/fig4_cal_minutes.json` |
| Continual entropy-minimization TTA baselines (`Tent-LN`, `EntMin-LoRA`) (Sec. 4.2.2; Table 3, Fig. 5b) | `scripts/exp_electronics_e2_entropy_tta.py` | `results/exp/electronics/e2_entropy_tta_baselines.json` |
| AISHELL-1 piecewise-STFT synthetic pre-distillation falsification (Sec. 4.2.3; Fig. 5a) | `scripts/exp_c1_aishell_predistill.py` | `results/exp/c1/train_c1_v1_r1.json`, `results/exp/c1/metrics_c1_v1_r1_*.json` |
| Mode II decoupled multi-view ROVER + opaque-ID local GEC + fuzzy-pinyin gate (Sec. 3.5, 4.3; Tables 4–5, Figs. 6, 8) | `scripts/exp_oe_prep_controls.py`, `scripts/exp_d2_pinyin_gec.py` | `results/exp/d2_clean/metrics_*.json`, `results/exp/oe_rover_controls_and_timing.json`, `results/exp/electronics/fig6_paired_summary.json` |
| Strictly causal end-to-end Mode II verification (`1,295` unseen utterances) (Sec. 4.3.2; Fig. 7a) | `scripts/exp_electronics_e3_causal_mode2.py` | `results/exp/electronics/e3_causal_mode2_summary.json`, `results/exp/electronics/metrics_causal_tta17_zs_alts_unseen1295.json` |
| Open-vocabulary 9-code IMCA equipment lexicon & safety/MNAR audit (Sec. 4.4; Tables 6–7, Fig. 7b) | `scripts/exp_oe_safety_audit.py`, `scripts/exp_electronics_e4_imca_lexicon.py` | `results/exp/oe_safety_and_mnar_audit.json`, `results/exp/electronics/e4_imca_lexicon_audit.json`, `results/exp/electronics/metrics_hybrid_imca_lexicon_*.json` |
| Speaker-clustered bootstrap, Wilcoxon, BH-FDR & Pareto frontier (Sec. 3.6, 4.5; Table 8, Fig. 8) | `scripts/exp_oe_stats_and_pareto.py`, `scripts/exp_oe_stats_v2.py` | `results/exp/oe_stats_and_pareto.json`, `results/exp/oe_stats_v2.json` |
| Publication figures & bundle self-audit | `scripts/make_electronics_figures.py`, `scripts/verify_public_bundle.py` | `figures/fig2_*.{png,pdf}` … `figures/fig8_*.{png,pdf}` |

---

## Running the Full Pipeline (Authorized Corpus Users)

To run the GPU training/inference stages with authorized access to the HeliumSpeech recordings (and/or the public [AISHELL-1](https://www.openslr.org/33/) corpus for synthetic pre-distillation), install the full dependency stack:

```bash
python3 -m pip install -r requirements-full.txt
```

Set environment variables to point to your local model/data caches:

```bash
export QWEN3_ASR_MODEL="Qwen/Qwen3-ASR-1.7B"   # or local HF/ModelScope snapshot path
export AISHELL_ROOT="/path/to/data_aishell"     # optional, for exp_c1_aishell_predistill.py
```

Place authorized private data under the gitignored paths expected by `scripts/common.py`:

```text
helium/
├── metadata.jsonl        # anonymized metadata: id, speaker_id (H01-H12), depth_m, duration, text
└── wav/<id>.wav          # 16 kHz mono heliox recordings
normal_paired/
├── pairing.jsonl         # exact speaker- & text-matched normal-air pairings
└── wav/<id>.wav          # 16 kHz mono normal-air recordings
```

Example stage invocations:

```bash
# 1. Stage 1 physical unwarping & multi-view zero-shot ROVER
python3 scripts/exp_a1_zeroshot_newbase.py --help
python3 scripts/exp_b0_initgl_and_rover.py --help

# 2. Mode I strictly causal Chamber-50/50 TTA & entropy-minimization baselines
python3 scripts/exp_b1_qwen3_tta.py --help
python3 scripts/exp_electronics_e2_entropy_tta.py --help

# 3. Mode II opaque-ID local GEC (requires local Ollama server on http://127.0.0.1:11434/v1)
#    Models used: qwen4:35b-a3b (Q4_K_M) and qwen3.8:27b (Q4_K_M)
python3 scripts/exp_d2_pinyin_gec.py --help
python3 scripts/exp_electronics_e3_causal_mode2.py --help
python3 scripts/exp_electronics_e4_imca_lexicon.py --help

# 4. Statistical inference & figure regeneration (including Fig. 1 when audio is present)
python3 scripts/exp_oe_stats_v2.py
python3 scripts/make_electronics_figures.py
```

---

## Key Quantitative Summary

| Deployment Tier / Configuration | Full Micro CER | Full Macro CER | Paired Micro / Macro CER | Runtime (RTF) |
|---|---:|---:|---:|---:|
| Zero-Shot Raw Heliox (`Qwen3-ASR-1.7B`) | 58.67% | 63.08% | — | 0.0309 |
| Zero-Shot `WarmGL-8` ($\alpha = 1.90$) | 13.73% | 16.01% | — | 0.0330 |
| **Mode I Live**: Causal Chamber-50/50 TTA (`OrigPhase`, merged LoRA, BS = 1) | 12.59%* | 16.74%* | −2.20 pp causal macro ($p_{\mathrm{cl}} = 0.0002$) | 0.0310 (128.7 ms GPU, 3.85 GiB) |
| **Mode II Offline**: Decoupled Hybrid (`TTA17 + ZS Alts + Qwen4`, zero lexicon) | 8.88% | 11.30% | 7.97% / 10.37% | 0.1742 (amortized) |
| **Mode II Strictly Causal** (unseen `1,295` utterances, zero lookahead) | 9.86%* | 12.94%* | 8.85% / 11.96%* | 0.1742 (amortized) |
| **Mode II + 9-Code IMCA Lexicon + Safety Guard** | **8.53%** | **10.88%** | **7.63% / 9.92%** | **0.1711** (amortized) |
| Normal-Air Zero-Shot Target (`Qwen3-ASR-1.7B`, paired `2,269`) | — | — | 8.11% / 11.13% | 0.0309 |

*\*Evaluated strictly on the chronological unseen second half (`1,295` utterances).*

---

## License

- **Source code and anonymized aggregated JSON artifacts:** [MIT License](LICENSE).
- **Operational audio corpus:** Not redistributed (confidential commercial saturation-diving recordings).
