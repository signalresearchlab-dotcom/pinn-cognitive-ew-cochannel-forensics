# Physics-Informed Neural Network (PINN) & Subspace Cognitive EW CCo-Channel Forensics Engine

> **Parseval Energy Conservation, MUSIC Subspace Jammer Excision & Physics-Constrained Neural Emitter Recovery**

[![CI](https://github.com/signalresearchlab-dotcom/pinn-cognitive-ew-cochannel-forensics/actions/workflows/ci.yml/badge.svg)](https://github.com/signalresearchlab-dotcom/pinn-cognitive-ew-cochannel-forensics/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Key Verified Performance
- **Parseval Energy Conservation:** Deterministic time-frequency energy conservation verified to `< 1e-12` relative error.
- **Subspace MUSIC Jammer Excision:** Localizes co-channel jammers within `< 2500 Hz` and suppresses interference before blind separation.
- **Physics-Informed Neural Recovery:** Restores constellation integrity and emitter classification posteriors under severe co-channel jamming.

## Diagnostic Plots

| oC-Channel PSD & MUSIC Jammer Excision | Blind Separation Constellations |
| :---: | :---: |
| ![Co-channel PSD and MUSIC](plots/01_cochannel_psd_and_music.png) | ![Blind Separation Constellations](plots/02_blind_separation_constellations.png) |

# Physics-Constrained PINN Convergence | Cognitive EW Posteriors (Pre vs Post) |
| :---: | :---: |
| ![PINN Loss Convergence](plots/03_pinn_physics_convergence.png) | ![Cognitive EW Posteriors](plots/04_cognitive_ew_posteriors.png) |

## CLI Commands & Usage Playbook

```bash
# 1. Run full PINN EW self-test & generate 4 diagnostic plots + JSON audit report
python3 pinn_ew_engine.py --self-test --epochs 12 --outdir /tmp/pinn_out

# 2. Run automated pytest verification suite
pytest -v
```

## Consulting, Custom R&D & Research Collaboration

![Signal Research Lab — Consulting & Collaboration](SIGNAL_RESEARCH_LAB_SERVICES.png)

---

## Author & License
- **Author:** Shahnawaz Khurram — Principal RF & DSP Systems Architect
- **Organization:** [Signal Research Lab](https://signalresearchlab-dotcom.github.io/signalresearchlab-dotcom/)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)
