import subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core_physics_bss import generate_cochannel_ew_scenario, subspace_music_and_jammer_excision, verify_parseval_conservation
def test_parseval_energy_theorem_exact():
    iq, _ = generate_cochannel_ew_scenario(num_samples=8192, seed=7)
    res = verify_parseval_conservation(iq)
    assert res['passed'] is True; assert res['relative_error'] < 1e-12
def test_music_jammer_localization_and_excision():
    iq, _ = generate_cochannel_ew_scenario(num_samples=16384, fs=2_000_000.0, jsr_db=10.0, seed=11)
    sub = subspace_music_and_jammer_excision(iq, fs=2_000_000.0)
    assert abs(sub['detected_jammer_hz'] - (-220_000.0)) < 2500.0; assert sub['jammer_suppression_db'] > 4.5
def test_cli_self_test_and_plot_generation(tmp_path):
    out_dir = tmp_path / 'ew_selftest'
    proc = subprocess.run([sys.executable, 'pinn_ew_engine.py', '--self-test', '--epochs', '6', '--outdir', str(out_dir)], capture_output=True, text=True, check=True)
    assert 'Parseval Passed    : True' in proc.stdout
    assert (out_dir / 'pinn_ew_audit_report.json').exists()
    assert (out_dir / 'plots' / '01_cochannel_psd_and_music.png').exists()
    assert (out_dir / 'plots' / '02_blind_separation_constellations.png').exists()
    assert (out_dir / 'plots' / '03_pinn_physics_convergence.png').exists()
    assert (out_dir / 'plots' / '04_cognitive_ew_posteriors.png').exists()
