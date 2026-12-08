from pathlib import Path
import pytest

from pmf_engine import (
    MassIndex,
    ProteinRecord,
    compute_mh_mz,
    digest_trypsin,
    load_monoisotopic_table,
    parse_observed_peaks,
    rank_candidates,
    search_exhaustive,
)

MASS_TABLE = load_monoisotopic_table(Path(__file__).parent / "amino_acid_masses.csv")


def test_digestion_kp_and_terminal_kr():
    prot = ProteinRecord(accession="TEST1", name="Test", sequence="AKPQRK")
    peps = digest_trypsin(prot, MASS_TABLE, max_missed_cleavages=0)
    assert [(p.sequence, p.start, p.end) for p in peps] == [
        ("AKPQR", 0, 5),
        ("K", 5, 6),
    ]


def test_theoretical_mass_vhltpeek():
    mz = compute_mh_mz("VHLTPEEK", MASS_TABLE)
    assert abs(mz - 952.5098) < 1e-3


def test_invalid_peaks_and_duplicates():
    with pytest.raises(ValueError):
        parse_observed_peaks("748.31, -10.5")
    with pytest.raises(ValueError):
        parse_observed_peaks("748.31, abc")
    with pytest.raises(ValueError):
        parse_observed_peaks("NaN")

    peaks, dups = parse_observed_peaks("748.31, 842.51 748.31\n910.51")
    assert peaks == [748.31, 842.51, 910.51]
    assert dups == 1


def test_empty_window_and_repeated_peptides():
    prot = ProteinRecord(accession="REP", name="Repeat", sequence="AKAK")
    peps = digest_trypsin(prot, MASS_TABLE, max_missed_cleavages=0)
    assert len(peps) == 2
    assert peps[0].start == 0 and peps[1].start == 2

    idx = MassIndex(peps)
    assert idx.query_window(5000.0, 0.5) == []


def test_overlapping_coverage_not_double_counted():
    prot = ProteinRecord(accession="OVL", name="Overlap", sequence="AKR")
    peps = digest_trypsin(prot, MASS_TABLE, max_missed_cleavages=1)
    # Match both AK (0..2) and AKR (0..3) to two peaks
    obs = [peps[0].theoretical_mz, peps[2].theoretical_mz]
    matches = search_exhaustive(obs, peps, tolerance_da=0.01)
    rankings, _ = rank_candidates([prot], obs, matches)
    assert rankings[0].covered_residue_count == 3
    assert rankings[0].coverage_pct == pytest.approx(100.0)