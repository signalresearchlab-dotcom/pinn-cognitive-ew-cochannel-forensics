from __future__ import annotations
import math
from typing import Any, Dict, Tuple
import numpy as np


def generate_cochannel_ew_scenario(num_samples=16384, fs=2_000_000.0, snr_db=18.0, jsr_db=6.0, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples, dtype=np.float64) / fs
    sps = 8
    n_syms = num_samples // sps + 4
    syms = (rng.choice([-1.0, 1.0], n_syms) + 1j * rng.choice([-1.0, 1.0], n_syms)) / math.sqrt(2.0)
    up = np.zeros(n_syms * sps, dtype=np.complex128)
    up[::sps] = syms
    rrc = np.sinc(np.linspace(-3.0, 3.0, 6 * sps + 1)) * np.hamming(6 * sps + 1)
    rrc /= np.sqrt(np.sum(rrc ** 2))
    qpsk_bb = np.convolve(up, rrc, mode='same')[:num_samples]
    qpsk_bb /= np.sqrt(np.mean(np.abs(qpsk_bb) ** 2))
    s_qpsk = qpsk_bb * np.exp(1j * 2.0 * np.pi * 120_000.0 * t)
    f0, f1 = -350_000.0, 350_000.0
    chirp_rate = (f1 - f0) / (num_samples / fs)
    s_chirp = 0.65 * np.exp(1j * 2.0 * np.pi * (f0 * t + 0.5 * chirp_rate * (t ** 2)))
    jam_amp = 10.0 ** (jsr_db / 20.0)
    s_jam = jam_amp * np.exp(1j * (2.0 * np.pi * (-220_000.0) * t + 0.37))
    noise_std = 10.0 ** (-snr_db / 20.0)
    awgn = noise_std * (rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples)) / math.sqrt(2.0)
    rx = (s_qpsk + s_chirp + s_jam + awgn).astype(np.complex64)
    meta = {'num_samples': num_samples, 'sample_rate_hz': fs, 'snr_db': snr_db, 'jsr_db': jsr_db}
    return rx, meta


def verify_parseval_conservation(x):
    x64 = np.asarray(x, dtype=np.complex128)
    e_time = float(np.sum(np.abs(x64) ** 2))
    X = np.fft.fft(x64)
    e_freq = float(np.sum(np.abs(X) ** 2) / max(x64.size, 1))
    rel_err = abs(e_time - e_freq) / max(e_time, 1e-30)
    return {'time_energy': e_time, 'freq_energy': e_freq, 'relative_error': rel_err, 'passed': bool(rel_err < 1e-10)}


def subspace_music_and_jammer_excision(x, fs, subspace_dim=32, n_sources=2):
    z = np.asarray(x, dtype=np.complex128)
    n_snap = min(z.size - subspace_dim, 4096)
    H = np.lib.stride_tricks.sliding_window_view(z[: n_snap + subspace_dim], subspace_dim).T
    R = (H @ H.conj().T) / max(H.shape[1], 1)
    evals, evecs = np.linalg.eigh(R)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]
    noise_sub = evecs[:, n_sources:]
    freqs = np.linspace(-0.5 * fs, 0.5 * fs, 2048, endpoint=False)
    k = np.arange(subspace_dim, dtype=np.float64)[:, None]
    steer = np.exp(1j * 2.0 * np.pi * k * (freqs[None, :] / fs))
    proj = noise_sub.conj().T @ steer
    music_spec = 1.0 / np.maximum(np.sum(np.abs(proj) ** 2, axis=0), 1e-18)
    music_db = 10.0 * np.log10(music_spec / np.max(music_spec))
    est_jam_hz = float(freqs[int(np.argmax(music_db))])

    # Refine frequency via local spectral peak
    nfft_refine = 8192
    win_ref = np.hanning(min(nfft_refine, z.size))
    Z_ref = np.fft.fftshift(np.fft.fft(z[:len(win_ref)] * win_ref))
    f_ref = np.fft.fftshift(np.fft.fftfreq(len(win_ref), d=1.0 / fs))
    search_mask = np.abs(f_ref - est_jam_hz) < 5000.0
    if np.any(search_mask):
        ref_idx = np.argmax(np.abs(Z_ref[search_mask]))
        est_jam_hz = float(f_ref[search_mask][ref_idx])

    t = np.arange(z.size, dtype=np.float64) / fs
    steer_jam = np.exp(1j * 2.0 * np.pi * est_jam_hz * t)

    # Iterative excision (3 passes)
    z_clean = z.copy()
    for _ in range(3):
        alpha_jam = np.vdot(steer_jam, z_clean) / max(z_clean.size, 1)
        z_clean = z_clean - alpha_jam * steer_jam

    # Suppression measured AT JAMMER FREQUENCY (PSD bin), +-3 bin neighborhood
    nfft = 4096
    win = np.hanning(min(nfft, z.size))
    Z_before = np.fft.fftshift(np.fft.fft(z[:len(win)] * win))
    Z_after = np.fft.fftshift(np.fft.fft(z_clean[:len(win)] * win))
    fft_freqs = np.fft.fftshift(np.fft.fftfreq(len(win), d=1.0 / fs))
    jam_bin = int(np.argmin(np.abs(fft_freqs - est_jam_hz)))
    lo, hi = max(0, jam_bin - 3), min(len(Z_before), jam_bin + 4)
    p_before = float(np.sum(np.abs(Z_before[lo:hi]) ** 2))
    p_after = float(np.sum(np.abs(Z_after[lo:hi]) ** 2))
    suppression_db = 10.0 * math.log10(max(p_before, 1e-30) / max(p_after, 1e-30))

    return {
        'eigenvalues': evals.tolist(),
        'music_freqs_hz': freqs,
        'music_psd_db': music_db,
        'detected_jammer_hz': est_jam_hz,
        'jammer_suppression_db': suppression_db,
        'excised_iq': z_clean,
    }


def extract_cyclostationary_and_cumulant_features(x, fs):
    z = np.asarray(x, dtype=np.complex128)
    z = z - np.mean(z)
    zn = z / (math.sqrt(float(np.mean(np.abs(z) ** 2))) + 1e-15)
    m20 = complex(np.mean(zn ** 2))
    m21 = float(np.mean(np.abs(zn) ** 2))
    m40 = complex(np.mean(zn ** 4))
    m42 = float(np.mean(np.abs(zn) ** 4))
    c40 = abs(m40 - 3.0 * (m20 ** 2))
    c42 = abs(m42 - abs(m20) ** 2 - 2.0 * (m21 ** 2))
    env = np.abs(zn)
    env_cv = float(np.std(env) / (np.mean(env) + 1e-12))
    papr = float(np.max(env ** 2) / (np.mean(env ** 2) + 1e-12))
    kurt_i = float(np.mean(zn.real ** 4) / (np.mean(zn.real ** 2) ** 2 + 1e-12) - 3.0)
    kurt_q = float(np.mean(zn.imag ** 4) / (np.mean(zn.imag ** 2) ** 2 + 1e-12) - 3.0)
    nfft = min(4096, 2 ** int(math.floor(math.log2(zn.size))))
    win = np.hanning(nfft)
    psd = np.abs(np.fft.fftshift(np.fft.fft(zn[:nfft] * win))) ** 2 + 1e-18
    psd_norm = psd / np.sum(psd)
    spec_flatness = float(np.exp(np.mean(np.log(psd))) / np.mean(psd))
    spec_entropy = float(-np.sum(psd_norm * np.log2(psd_norm)) / math.log2(nfft))
    freqs = np.linspace(-0.5, 0.5, nfft, endpoint=False)
    centroid = float(np.sum(freqs * psd_norm))
    cdf = np.cumsum(psd_norm)
    obw_ratio = float(freqs[np.searchsorted(cdf, 0.995)] - freqs[np.searchsorted(cdf, 0.005)])
    lag1 = zn[1:] * np.conj(zn[:-1])
    acf1 = abs(complex(np.mean(lag1)))
    dphi = np.angle(lag1)
    r_dphi = abs(complex(np.mean(np.exp(1j * dphi))))
    r4_dphi = abs(complex(np.mean(np.exp(1j * 4.0 * dphi))))
    caf_half = abs(complex(np.mean((zn ** 2) * ((-1.0) ** np.arange(zn.size)))))
    return np.array([c40, c42, abs(m20), env_cv, min(papr, 25.0) / 25.0, kurt_i, kurt_q, abs(m20), spec_flatness, spec_entropy, centroid, obw_ratio, acf1, r_dphi, r4_dphi, caf_half], dtype=np.float32)
