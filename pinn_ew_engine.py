#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, json, sys
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
from core_physics_bss import generate_cochannel_ew_scenario, subspace_music_and_jammer_excision, verify_parseval_conservation
from pinn_neural_model import train_and_evaluate_pinn
from plots_engine import generate_forensic_plots
VERSION = '1.0.0'
def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()
def build_parser():
    p = argparse.ArgumentParser(prog='pinn_ew_engine.py', description='PINN Cognitive EW Engine')
    p.add_argument('--input', '-i', type=Path, default=None)
    p.add_argument('--fs', type=float, default=2_000_000.0)
    p.add_argument('--fc', type=float, default=0.0)
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--outdir', type=Path, default=Path('ew_audit_out'))
    p.add_argument('--no-plots', action='store_true')
    p.add_argument('--generate-scenario', type=Path, default=None)
    p.add_argument('--snr', type=float, default=18.0)
    p.add_argument('--jsr', type=float, default=6.0)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--show-equations', action='store_true')
    p.add_argument('--version', action='version', version=f'SRL PINN-EW Engine v{VERSION}')
    return p
def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.show_equations:
        print('1. Parseval: sum(|x[n]|^2) == (1/N) * sum(|X[k]|^2)')
        print('2. MUSIC: P_MUSIC(f) = 1 / || E_n^H a(f) ||_2^2')
        print('3. PINN: L = L_CE + lambda * (||x_rec||^2 - ||x_in||^2)^2')
        return 0
    if args.generate_scenario is not None:
        args.generate_scenario.parent.mkdir(parents=True, exist_ok=True)
        iq, meta = generate_cochannel_ew_scenario(fs=args.fs, snr_db=args.snr, jsr_db=args.jsr, seed=args.seed)
        iq.view('<f4').tofile(args.generate_scenario)
        args.generate_scenario.with_suffix('.truth.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        print(f'[GENERATED] {args.generate_scenario} ({iq.size} samples)')
        return 0
    if not args.self_test and args.input is None:
        print('Error: Provide --input or --self-test', file=sys.stderr)
        return 2
    args.outdir.mkdir(parents=True, exist_ok=True)
    input_sha_before = None
    if args.self_test:
        raw_iq, scenario_meta = generate_cochannel_ew_scenario(fs=args.fs, snr_db=args.snr, jsr_db=args.jsr, seed=args.seed)
        source_label = 'SYNTHETIC_COCHANNEL_EW_BENCHMARK'
    else:
        if not args.input.exists():
            print(f'Error: {args.input} not found', file=sys.stderr)
            return 2
        input_sha_before = sha256_file(args.input)
        raw_iq = np.fromfile(args.input, dtype=np.complex64)
        scenario_meta = {'source': str(args.input.resolve())}
        source_label = str(args.input.resolve())
    parseval = verify_parseval_conservation(raw_iq)
    subspace_res = subspace_music_and_jammer_excision(raw_iq, fs=args.fs)
    pinn_before = train_and_evaluate_pinn(raw_iq, fs=args.fs, epochs=args.epochs, seed=args.seed)
    pinn_after = train_and_evaluate_pinn(subspace_res['excised_iq'], fs=args.fs, epochs=args.epochs, seed=args.seed + 1)
    plot_paths = {} if args.no_plots else generate_forensic_plots(args.outdir, raw_iq, subspace_res['excised_iq'], args.fs, subspace_res, pinn_before, pinn_after)
    input_sha_after = sha256_file(args.input) if args.input is not None else None
    immut_ok = (input_sha_before == input_sha_after)
    report = {
        'engine': 'SRL_PINN_COGNITIVE_EW',
        'version': VERSION,
        'timestamp_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'source': source_label,
        'input_unchanged': immut_ok,
        'parseval_audit': parseval,
        'subspace_ew': {
            'detected_jammer_hz': subspace_res['detected_jammer_hz'],
            'jammer_suppression_db': subspace_res['jammer_suppression_db'],
        },
        'pinn_pre_excision': {
            'predicted_class': pinn_before['predicted_class'],
            'confidence': pinn_before['confidence'],
        },
        'pinn_post_excision': {
            'predicted_class': pinn_after['predicted_class'],
            'confidence': pinn_after['confidence'],
            'entropy_bits': pinn_after['entropy_bits'],
        },
        'plots': plot_paths,
        'scenario_meta': scenario_meta,
    }
    (args.outdir / 'pinn_ew_audit_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (args.outdir / 'pinn_ew_metrics.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['metric', 'value'])
        w.writerow(['parseval_rel_error', parseval['relative_error']])
        w.writerow(['detected_jammer_hz', subspace_res['detected_jammer_hz']])
        w.writerow(['jammer_suppression_db', subspace_res['jammer_suppression_db']])
        w.writerow(['pre_excision_class', pinn_before['predicted_class']])
        w.writerow(['post_excision_class', pinn_after['predicted_class']])
        w.writerow(['post_excision_confidence', pinn_after['confidence']])
    summary_lines = [
        '=' * 70,
        f'  SRL PINN-EW REPORT (v{VERSION})',
        '=' * 70,
        f'Source             : {source_label}',
        f'Parseval Passed    : {parseval["passed"]} (RelErr={parseval["relative_error"]:.2e})',
        f'Detected Jammer    : {subspace_res["detected_jammer_hz"]/1e3:+.2f} kHz',
        f'Jammer Suppression : {subspace_res["jammer_suppression_db"]:.2f} dB',
        f'AI Pre-Excision    : {pinn_before["predicted_class"]} ({pinn_before["confidence"]*100:.1f}%)',
        f'AI Post-Excision   : {pinn_after["predicted_class"]} ({pinn_after["confidence"]*100:.1f}%)',
        f'Plots Generated    : {len(plot_paths)} files',
        '=' * 70,
    ]
    summary_txt = chr(10).join(summary_lines)
    (args.outdir / 'pinn_ew_audit_report.txt').write_text(summary_txt + chr(10), encoding='utf-8')
    print(summary_txt)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
