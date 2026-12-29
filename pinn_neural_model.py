from __future__ import annotations
import math
from typing import Any, Dict, List, Tuple
import numpy as np
from core_physics_bss import extract_cyclostationary_and_cumulant_features

CLASSES = ['QPSK_TELEMETRY', 'BPSK_BURST', '16QAM_LINK', 'LFM_CHIRP_RADAR', 'CW_JAMMER', 'COCHANNEL_MIX']

def build_synthetic_training_batch(samples_per_class=70, seq_len=512, seed=123):
    rng = np.random.default_rng(seed)
    X_iq, X_phys, Y = [], [], []
    fs = 2_000_000.0; t = np.arange(seq_len, dtype=np.float64) / fs
    for cls_idx, cname in enumerate(CLASSES):
        for _ in range(samples_per_class):
            snr = rng.uniform(6.0, 26.0); cfo = rng.uniform(-40_000.0, 40_000.0); phase0 = rng.uniform(0.0, 2.0 * np.pi)
            if cname == 'QPSK_TELEMETRY':
                syms = (rng.choice([-1.0, 1.0], seq_len // 4) + 1j * rng.choice([-1.0, 1.0], seq_len // 4)) / math.sqrt(2.0); sig = np.repeat(syms, 4)[:seq_len]
            elif cname == 'BPSK_BURST':
                syms = rng.choice([-1.0, 1.0], seq_len // 4).astype(np.complex128); sig = np.repeat(syms, 4)[:seq_len]
            elif cname == '16QAM_LINK':
                lv = np.array([-3.0, -1.0, 1.0, 3.0]); syms = (rng.choice(lv, seq_len // 4) + 1j * rng.choice(lv, seq_len // 4)) / math.sqrt(10.0); sig = np.repeat(syms, 4)[:seq_len]
            elif cname == 'LFM_CHIRP_RADAR':
                sweep = rng.uniform(250_000.0, 750_000.0); sig = np.exp(1j * np.pi * (sweep / (seq_len / fs)) * (t ** 2))
            elif cname == 'CW_JAMMER':
                sig = np.exp(1j * (2.0 * np.pi * cfo * t + phase0)); cfo = 0.0
            else:
                syms = (rng.choice([-1.0, 1.0], seq_len // 4) + 1j * rng.choice([-1.0, 1.0], seq_len // 4)) / math.sqrt(2.0); s1 = np.repeat(syms, 4)[:seq_len]
                s2 = 1.4 * np.exp(1j * (2.0 * np.pi * rng.uniform(-300_000, 300_000) * t + phase0)); sig = s1 + s2
            sig = sig * np.exp(1j * (2.0 * np.pi * cfo * t + phase0)); sig /= np.sqrt(np.mean(np.abs(sig) ** 2)) + 1e-12
            noise = (10.0 ** (-snr / 20.0)) * (rng.standard_normal(seq_len) + 1j * rng.standard_normal(seq_len)) / math.sqrt(2.0)
            rx = sig + noise; rx /= np.sqrt(np.mean(np.abs(rx) ** 2)) + 1e-12
            X_iq.append(np.stack([rx.real, rx.imag], axis=0).astype(np.float32))
            X_phys.append(extract_cyclostationary_and_cumulant_features(rx, fs)); Y.append(cls_idx)
    return np.asarray(X_iq), np.asarray(X_phys), np.asarray(Y, dtype=np.int64)

def train_and_evaluate_pinn(iq_window, fs, epochs=12, seed=42):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(seed)
    class PhysicsInformedEWNet(nn.Module):
        def __init__(self, n_phys=16, n_classes=len(CLASSES)):
            super().__init__()
            self.conv1 = nn.Conv1d(2, 24, kernel_size=7, padding=3); self.conv2 = nn.Conv1d(24, 48, kernel_size=5, stride=2, padding=2)
            self.conv3 = nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1); self.phys_fc = nn.Linear(n_phys, 32)
            self.head = nn.Linear(64 + 32, n_classes); self.recon_fc = nn.Linear(64, 2 * 64)
        def forward(self, x_iq, x_phys):
            h = F.gelu(self.conv1(x_iq)); h = F.gelu(self.conv2(h)); h = F.gelu(self.conv3(h))
            emb = torch.mean(h, dim=-1); p_emb = F.gelu(self.phys_fc(x_phys))
            logits = self.head(torch.cat([emb, p_emb], dim=-1)); recon = self.recon_fc(emb).view(-1, 2, 64)
            return logits, recon
    X_iq, X_phys, Y = build_synthetic_training_batch(samples_per_class=70, seq_len=512, seed=seed)
    t_iq = torch.from_numpy(X_iq); t_phys = torch.from_numpy(X_phys); t_y = torch.from_numpy(Y)
    model = PhysicsInformedEWNet(); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_history, phys_loss_history = [], []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(t_iq.size(0)); ep_loss = ep_phys = 0.0; batches = 0
        for i in range(0, t_iq.size(0), 64):
            idx = perm[i:i+64]; b_iq, b_phys, b_y = t_iq[idx], t_phys[idx], t_y[idx]
            opt.zero_grad(); logits, recon = model(b_iq, b_phys)
            ce_loss = F.cross_entropy(logits, b_y)
            e_in = torch.mean(b_iq[:, 0, :] ** 2 + b_iq[:, 1, :] ** 2, dim=-1)
            e_rec = torch.mean(recon[:, 0, :] ** 2 + recon[:, 1, :] ** 2, dim=-1)
            parseval_loss = torch.mean((e_rec - e_in) ** 2)
            total_loss = ce_loss + 0.25 * parseval_loss
            total_loss.backward(); opt.step()
            ep_loss += float(total_loss.item()); ep_phys += float(parseval_loss.item()); batches += 1
        loss_history.append(ep_loss / max(batches, 1)); phys_loss_history.append(ep_phys / max(batches, 1))
    model.eval(); z = np.asarray(iq_window, dtype=np.complex128); z = z - np.mean(z); z /= np.sqrt(np.mean(np.abs(z) ** 2)) + 1e-12
    n_win = min(16, max(1, z.size // 512)); probs_accum = np.zeros(len(CLASSES), dtype=np.float64)
    with torch.no_grad():
        for w_i in range(n_win):
            seg = z[w_i * 512:(w_i + 1) * 512]
            if seg.size < 512: seg = np.pad(seg, (0, 512 - seg.size))
            seg /= np.sqrt(np.mean(np.abs(seg) ** 2)) + 1e-12
            in_iq = torch.from_numpy(np.stack([seg.real, seg.imag], axis=0)[None, :, :].astype(np.float32))
            in_phys = torch.from_numpy(extract_cyclostationary_and_cumulant_features(seg, fs)[None, :])
            logits, _ = model(in_iq, in_phys); probs_accum += F.softmax(logits, dim=-1).numpy()[0]
    probs = probs_accum / n_win; pred_idx = int(np.argmax(probs))
    entropy_bits = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
    return {'predicted_class': CLASSES[pred_idx], 'confidence': float(probs[pred_idx]), 'entropy_bits': entropy_bits, 'probabilities': {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}, 'loss_history': loss_history, 'physics_loss_history': phys_loss_history}
