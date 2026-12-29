from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
import numpy as np

def generate_forensic_plots(out_dir, raw_iq, excised_iq, fs, subspace_res, pinn_before, pinn_after):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plots_dir = out_dir / 'plots'; plots_dir.mkdir(parents=True, exist_ok=True); saved = {}
    nfft = 4096; win = np.hanning(nfft); freqs_khz = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs)) / 1e3
    psd_raw = 10.0 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(raw_iq[:nfft] * win))) ** 2 + 1e-18)
    psd_exc = 10.0 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(excised_iq[:nfft] * win))) ** 2 + 1e-18)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.5))
    ax[0].plot(freqs_khz, psd_raw, label='Raw Mixture', alpha=0.85); ax[0].plot(freqs_khz, psd_exc, label='After Excision', alpha=0.9)
    ax[0].set_ylabel('PSD (dB)'); ax[0].set_title('Co-Channel PSD & Jammer Excision'); ax[0].legend(); ax[0].grid(True, alpha=0.3)
    ax[1].plot(np.asarray(subspace_res['music_freqs_hz']) / 1e3, subspace_res['music_psd_db'], color='crimson')
    ax[1].axvline(subspace_res['detected_jammer_hz'] / 1e3, color='black', linestyle='--', label=f"Detected: {subspace_res['detected_jammer_hz']/1e3:.1f} kHz")
    ax[1].set_xlabel('Freq (kHz)'); ax[1].set_ylabel('MUSIC (dB)'); ax[1].set_title('MUSIC Localization'); ax[1].legend(); ax[1].grid(True, alpha=0.3)
    fig.tight_layout(); p1 = plots_dir / '01_cochannel_psd_and_music.png'; fig.savefig(p1, dpi=150); plt.close(fig); saved['psd_music'] = str(p1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.8))
    r_sub = raw_iq[:2048] / (np.sqrt(np.mean(np.abs(raw_iq[:2048]) ** 2)) + 1e-12)
    e_sub = excised_iq[:2048] / (np.sqrt(np.mean(np.abs(excised_iq[:2048]) ** 2)) + 1e-12)
    ax[0].scatter(r_sub.real, r_sub.imag, s=6, alpha=0.45, color='tab:orange'); ax[0].set_title('Before'); ax[0].set_xlabel('I'); ax[0].set_ylabel('Q'); ax[0].set_aspect('equal', 'box'); ax[0].grid(True, alpha=0.3)
    ax[1].scatter(e_sub.real, e_sub.imag, s=6, alpha=0.45, color='tab:blue'); ax[1].set_title(f'After (-{subspace_res["jammer_suppression_db"]:.1f} dB)'); ax[1].set_xlabel('I'); ax[1].set_ylabel('Q'); ax[1].set_aspect('equal', 'box'); ax[1].grid(True, alpha=0.3)
    fig.tight_layout(); p2 = plots_dir / '02_blind_separation_constellations.png'; fig.savefig(p2, dpi=150); plt.close(fig); saved['constellations'] = str(p2)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2)); epochs_x = np.arange(1, len(pinn_after['loss_history']) + 1)
    ax[0].plot(epochs_x, pinn_after['loss_history'], marker='o', color='tab:purple'); ax[0].set_title('Total PINN Loss'); ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Loss'); ax[0].grid(True, alpha=0.3)
    ax[1].plot(epochs_x, pinn_after['physics_loss_history'], marker='s', color='tab:green'); ax[1].set_title('Parseval Loss'); ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('MSE'); ax[1].grid(True, alpha=0.3)
    fig.tight_layout(); p3 = plots_dir / '03_pinn_physics_convergence.png'; fig.savefig(p3, dpi=150); plt.close(fig); saved['pinn_loss'] = str(p3)
    labels = list(pinn_after['probabilities'].keys()); p_b = [pinn_before['probabilities'][k] for k in labels]; p_a = [pinn_after['probabilities'][k] for k in labels]
    x_idx = np.arange(len(labels)); fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x_idx - 0.18, p_b, width=0.35, label='Pre-Excision', color='tab:gray'); ax.bar(x_idx + 0.18, p_a, width=0.35, label='Post-Excision', color='tab:blue')
    ax.set_xticks(x_idx); ax.set_xticklabels(labels, rotation=20, ha='right'); ax.set_ylim(0, 1.1); ax.set_ylabel('Probability'); ax.set_title('AI Classification Pre vs Post'); ax.legend(); ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout(); p4 = plots_dir / '04_cognitive_ew_posteriors.png'; fig.savefig(p4, dpi=150); plt.close(fig); saved['posteriors'] = str(p4)
    return saved
