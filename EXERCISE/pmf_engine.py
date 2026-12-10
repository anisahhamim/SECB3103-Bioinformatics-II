from __future__ import annotations

import bisect
import csv
import math
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

WATER_MONO_MASS = 18.010565
PROTON_MONO_MASS = 1.007276

TEACHING_ACCESSIONS = [
    "P02144",  # Human myoglobin
    "P68871",  # Human haemoglobin beta
    "P69905",  # Human haemoglobin alpha
    "P01308",  # Human preproinsulin
    "P00698",  # Chicken lysozyme C precursor
    "P99999",  # Human cytochrome c
]


@dataclass(frozen=True)
class TheoreticalPeptide:
    accession: str
    protein_name: str
    sequence: str
    start: int  # 0-based inclusive
    end: int    # 0-based exclusive
    missed_cleavages: int
    theoretical_mz: float


@dataclass
class ProteinRecord:
    accession: str
    name: str
    sequence: str
    version: Optional[str] = None
    retrieved_at: Optional[str] = None


@dataclass
class PeakMatch:
    peak_index: int
    observed_mz: float
    peptide: TheoreticalPeptide
    signed_error: float  # observed - predicted


@dataclass
class CandidateRanking:
    accession: str
    name: str
    sequence: str
    matched_peak_count: int
    total_peaks: int
    peak_match_pct: float
    covered_residue_count: int
    sequence_length: int
    coverage_pct: float
    covered_indices: set[int] = field(default_factory=set)
    matches: List[PeakMatch] = field(default_factory=list)
    has_ambiguous_assignments: bool = False
    tie_note: str = ""


def load_monoisotopic_table(csv_path: str | Path) -> Dict[str, float]:
    """Read the 20 standard monoisotopic residue masses from CSV."""
    table: Dict[str, float] = {}
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            code = row["residue"].strip().upper()
            mass = float(row["mass_da"].strip())
            if len(code) != 1 or not math.isfinite(mass) or mass <= 0:
                raise ValueError(f"Invalid residue table entry: {row}")
            table[code] = mass
    if len(table) != 20:
        raise ValueError(f"Expected 20 standard residues, found {len(table)}.")
    return table


def validate_protein_sequence(seq: str, mass_table: Dict[str, float]) -> str:
    """Normalize whitespace and validate every residue against the 20-residue table."""
    cleaned = re.sub(r"\s+", "", seq).upper()
    if not cleaned:
        raise ValueError("Protein sequence cannot be empty.")
    invalid = sorted({aa for aa in cleaned if aa not in mass_table})
    if invalid:
        raise ValueError(f"Unsupported amino acid symbol(s): {', '.join(invalid)}")
    return cleaned


def parse_observed_peaks(raw_text: str) -> Tuple[List[float], int]:
    """Parse spaces/commas/newlines, reject invalid numbers, and deduplicate exact peaks."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Please provide at least one observed m/z peak.")

    tokens = [tok for tok in re.split(r"[\s,;]+", raw_text.strip()) if tok]
    valid_peaks: List[float] = []
    seen: set[float] = set()
    duplicate_count = 0

    for tok in tokens:
        try:
            val = float(tok)
        except ValueError as exc:
            raise ValueError(f"Non-numeric peak value rejected: '{tok}'") from exc

        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"Peak m/z must be a finite positive number, got: '{tok}'")

        if val in seen:
            duplicate_count += 1
        else:
            seen.add(val)
            valid_peaks.append(val)

    if not valid_peaks:
        raise ValueError("No valid positive m/z peaks remained after parsing.")

    return valid_peaks, duplicate_count


def compute_mh_mz(peptide_seq: str, mass_table: Dict[str, float]) -> float:
    """Calculate theoretical [M+H]+ m/z keeping full internal float precision."""
    residue_sum = sum(mass_table[aa] for aa in peptide_seq)
    return residue_sum + WATER_MONO_MASS + PROTON_MONO_MASS


def digest_trypsin(
    protein: ProteinRecord,
    mass_table: Dict[str, float],
    max_missed_cleavages: int = 1,
) -> List[TheoreticalPeptide]:
    """In-silico trypsin digestion: cleave after K/R unless followed by P."""
    if max_missed_cleavages not in (0, 1):
        raise ValueError("max_missed_cleavages must be 0 or 1.")

    seq = validate_protein_sequence(protein.sequence, mass_table)
    n = len(seq)
    zero_missed: List[TheoreticalPeptide] = []

    seg_start = 0
    for idx in range(n):
        aa = seq[idx]
        next_aa = seq[idx + 1] if idx + 1 < n else ""
        if aa in ("K", "R") and next_aa != "P":
            subseq = seq[seg_start : idx + 1]
            zero_missed.append(
                TheoreticalPeptide(
                    accession=protein.accession,
                    protein_name=protein.name,
                    sequence=subseq,
                    start=seg_start,
                    end=idx + 1,
                    missed_cleavages=0,
                    theoretical_mz=compute_mh_mz(subseq, mass_table),
                )
            )
            seg_start = idx + 1

    # Emit final trailing segment if sequence does not end on a cleavage site
    if seg_start < n:
        subseq = seq[seg_start:n]
        zero_missed.append(
            TheoreticalPeptide(
                accession=protein.accession,
                protein_name=protein.name,
                sequence=subseq,
                start=seg_start,
                end=n,
                missed_cleavages=0,
                theoretical_mz=compute_mh_mz(subseq, mass_table),
            )
        )

    all_peptides = list(zero_missed)

    # Join adjacent fully cleaved peptides for 1 missed cleavage
    if max_missed_cleavages == 1 and len(zero_missed) > 1:
        for i in range(len(zero_missed) - 1):
            left = zero_missed[i]
            right = zero_missed[i + 1]
            joined_seq = left.sequence + right.sequence
            all_peptides.append(
                TheoreticalPeptide(
                    accession=protein.accession,
                    protein_name=protein.name,
                    sequence=joined_seq,
                    start=left.start,
                    end=right.end,
                    missed_cleavages=1,
                    theoretical_mz=compute_mh_mz(joined_seq, mass_table),
                )
            )

    return all_peptides


def search_exhaustive(
    observed_peaks: Sequence[float],
    peptides: Sequence[TheoreticalPeptide],
    tolerance_da: float,
) -> List[PeakMatch]:
    """Compare every observed peak against every theoretical peptide."""
    if tolerance_da < 0:
        raise ValueError("Tolerance must be non-negative.")

    hits: List[PeakMatch] = []
    for p_idx, obs in enumerate(observed_peaks, start=1):
        for pep in peptides:
            diff = obs - pep.theoretical_mz
            if abs(diff) <= tolerance_da:
                hits.append(
                    PeakMatch(
                        peak_index=p_idx,
                        observed_mz=obs,
                        peptide=pep,
                        signed_error=diff,
                    )
                )
    return hits


class MassIndex:
    """Sorted mass index supporting binary search range queries."""

    def __init__(self, peptides: Iterable[TheoreticalPeptide]) -> None:
        self._sorted_peptides: List[TheoreticalPeptide] = sorted(
            peptides, key=lambda p: p.theoretical_mz
        )
        self._keys: List[float] = [p.theoretical_mz for p in self._sorted_peptides]

    def query_window(self, target_mz: float, tolerance_da: float) -> List[TheoreticalPeptide]:
        low = target_mz - tolerance_da
        high = target_mz + tolerance_da
        left_idx = bisect.bisect_left(self._keys, low)
        right_idx = bisect.bisect_right(self._keys, high)
        return self._sorted_peptides[left_idx:right_idx]

    def search_peaks(
        self, observed_peaks: Sequence[float], tolerance_da: float
    ) -> List[PeakMatch]:
        if tolerance_da < 0:
            raise ValueError("Tolerance must be non-negative.")

        hits: List[PeakMatch] = []
        for p_idx, obs in enumerate(observed_peaks, start=1):
            for pep in self.query_window(obs, tolerance_da):
                hits.append(
                    PeakMatch(
                        peak_index=p_idx,
                        observed_mz=obs,
                        peptide=pep,
                        signed_error=obs - pep.theoretical_mz,
                    )
                )
        return hits


def rank_candidates(
    proteins: Sequence[ProteinRecord],
    observed_peaks: Sequence[float],
    matches: Sequence[PeakMatch],
) -> Tuple[List[CandidateRanking], List[Tuple[int, float]]]:
    """Summarize distinct matched peaks, non-overlapping coverage, ties, and unmatched peaks."""
    total_peaks = len(observed_peaks)
    matches_by_acc: Dict[str, List[PeakMatch]] = {p.accession: [] for p in proteins}
    peak_to_peptides: Dict[int, List[PeakMatch]] = {}

    for m in matches:
        matches_by_acc.setdefault(m.peptide.accession, []).append(m)
        peak_to_peptides.setdefault(m.peak_index, []).append(m)

    matched_peak_ids = set(peak_to_peptides.keys())
    unmatched_peaks = [
        (idx, mz)
        for idx, mz in enumerate(observed_peaks, start=1)
        if idx not in matched_peak_ids
    ]

    rankings: List[CandidateRanking] = []
    for prot in proteins:
        prot_matches = matches_by_acc.get(prot.accession, [])
        distinct_peaks = {m.peak_index for m in prot_matches}
        covered_positions: set[int] = set()
        ambiguous = False

        for m in prot_matches:
            covered_positions.update(range(m.peptide.start, m.peptide.end))
            if len(peak_to_peptides.get(m.peak_index, [])) > 1:
                ambiguous = True

        seq_len = len(prot.sequence)
        peak_pct = (len(distinct_peaks) / total_peaks * 100.0) if total_peaks else 0.0
        cov_pct = (len(covered_positions) / seq_len * 100.0) if seq_len else 0.0

        rankings.append(
            CandidateRanking(
                accession=prot.accession,
                name=prot.name,
                sequence=prot.sequence,
                matched_peak_count=len(distinct_peaks),
                total_peaks=total_peaks,
                peak_match_pct=peak_pct,
                covered_residue_count=len(covered_positions),
                sequence_length=seq_len,
                coverage_pct=cov_pct,
                covered_indices=covered_positions,
                matches=prot_matches,
                has_ambiguous_assignments=ambiguous,
            )
        )

    rankings.sort(
        key=lambda r: (-r.matched_peak_count, -round(r.coverage_pct, 6), r.accession)
    )

    # Detect ranking ties
    for i in range(len(rankings)):
        ties = [
            rankings[j].accession
            for j in range(len(rankings))
            if i != j
            and rankings[i].matched_peak_count == rankings[j].matched_peak_count
            and round(rankings[i].coverage_pct, 4) == round(rankings[j].coverage_pct, 4)
        ]
        if ties:
            rankings[i].tie_note = f"Tied with {', '.join(ties)}"

    return rankings, unmatched_peaks


def parse_fasta_content(
    fasta_text: str,
    mass_table: Dict[str, float],
    retrieved_at: Optional[str] = None,
) -> List[ProteinRecord]:
    """Parse one or more FASTA entries and validate sequences."""
    records: List[ProteinRecord] = []
    current_header: Optional[str] = None
    seq_chunks: List[str] = []

    def finalize_entry(header: str, chunks: List[str]) -> ProteinRecord:
        seq = validate_protein_sequence("".join(chunks), mass_table)
        parts = header.split("|")
        if len(parts) >= 3:
            acc = parts[1].strip()
            rest = parts[2].strip()
            name = rest.split(" OS=")[0].strip()
        else:
            tokens = header.split(maxsplit=1)
            acc = tokens[0].strip()
            name = tokens[1].strip() if len(tokens) > 1 else acc

        ver_match = re.search(r"\bSV=(\d+)\b", header)
        version = ver_match.group(1) if ver_match else None
        return ProteinRecord(
            accession=acc,
            name=name,
            sequence=seq,
            version=version,
            retrieved_at=retrieved_at,
        )

    for raw_line in fasta_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_header is not None:
                records.append(finalize_entry(current_header, seq_chunks))
            current_header = line[1:].strip()
            seq_chunks = []
        else:
            if current_header is None:
                raise ValueError("FASTA format error: sequence found before '>' header.")
            seq_chunks.append(line)

    if current_header is not None:
        records.append(finalize_entry(current_header, seq_chunks))

    if not records:
        raise ValueError("No valid FASTA records found.")
    return records


def fetch_uniprot_records(
    accessions: Sequence[str], mass_table: Dict[str, float]
) -> Tuple[List[ProteinRecord], List[str]]:
    """Fetch canonical FASTA records from UniProt REST API with error handling."""
    fetched: List[ProteinRecord] = []
    errors: List[str] = []
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    for raw_acc in accessions:
        acc = raw_acc.strip().upper()
        if not acc:
            continue
        url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                text = resp.read().decode("utf-8")
            parsed = parse_fasta_content(text, mass_table, retrieved_at=timestamp)
            fetched.extend(parsed)
        except urllib.error.HTTPError as exc:
            errors.append(f"{acc}: UniProt HTTP {exc.code} (check accession ID).")
        except urllib.error.URLError as exc:
            errors.append(f"{acc}: Network connection error ({exc.reason}).")
        except Exception as exc:
            errors.append(f"{acc}: {exc}")

    return fetched, errors


def build_fasta_string(proteins: Sequence[ProteinRecord]) -> str:
    """Serialize ProteinRecords back into FASTA format including retrieval metadata."""
    blocks: List[str] = []
    for p in proteins:
        meta = []
        if p.version:
            meta.append(f"SV={p.version}")
        if p.retrieved_at:
            meta.append(f"Retrieved={p.retrieved_at}")
        meta_str = f" [{' | '.join(meta)}]" if meta else ""
        wrapped_seq = "\n".join(p.sequence[i : i + 60] for i in range(0, len(p.sequence), 60))
        blocks.append(f">{p.accession} {p.name}{meta_str}\n{wrapped_seq}")
    return "\n".join(blocks) + "\n"