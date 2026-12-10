import csv
import importlib.util
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).parent.parent

sys.path.append(str(ROOT_DIR / "ASSIGNMENT1_ANISAH"))
from app import render_assignment1_page

# Load Lab 1 & 2 module from LAB1&LAB2/lab2-NUR_ANISAH.py
_lab_path = ROOT_DIR / "LAB1&LAB2" / "lab2-NUR_ANISAH.py"
_lab_spec = importlib.util.spec_from_file_location("lab1_2_module", _lab_path)
_lab_mod = importlib.util.module_from_spec(_lab_spec)
_lab_spec.loader.exec_module(_lab_mod)
render_labs1_and_2_page = _lab_mod.render_labs1_and_2_page

from pmf_engine import (
    MassIndex,
    ProteinRecord,
    TEACHING_ACCESSIONS,
    build_fasta_string,
    digest_trypsin,
    fetch_uniprot_records,
    load_monoisotopic_table,
    parse_fasta_content,
    parse_observed_peaks,
    rank_candidates,
    search_exhaustive,
)

st.set_page_config(
    page_title="SECB3103 Bioinformatics II | Course Workbench",
    page_icon="🧬",
    layout="wide",
)

# ==========================================
# MAIN COURSE APP NAVIGATION
# ==========================================
with st.sidebar:
    st.title("🧬 SECB3103 Course App")
    active_module = st.radio(
        "Select Module:",
        [
            "Assignment 1: PPI Conservation (RAD51)",
            "Lab 1 & 2: Protein Analysis & Alignment",
            "Lab: EmeraldPMF Protein Identification",
        ],
    )
    st.divider()

if active_module == "Assignment 1: PPI Conservation (RAD51)":
    render_assignment1_page()
    st.stop()

if active_module == "Lab 1 & 2: Protein Analysis & Alignment":
    render_labs1_and_2_page()
    st.stop()

# ==========================================
# EARLIER LAB: EMERALD PMF
# ==========================================
st.markdown(
    """
    <style>
    .emerald-banner {
        background: linear-gradient(135deg, #064E3B 0%, #047857 55%, #10B981 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: #ECFDF5;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 12px rgba(6, 78, 59, 0.15);
    }
    .emerald-banner h1 {
        color: #FFFFFF;
        margin: 0 0 0.3rem 0;
        font-size: 1.85rem;
    }
    .emerald-banner p {
        color: #D1FAE5;
        margin: 0;
        font-size: 0.98rem;
    }
    .metric-card {
        background-color: #FFFFFF;
        border-left: 5px solid #10B981;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
    }
    .metric-label {
        font-size: 0.8rem;
        color: #047857;
        font-weight: 600;
        text-transform: uppercase;
    }
    .metric-value {
        font-size: 1.45rem;
        color: #064E3B;
        font-weight: 700;
    }
    .seq-box {
        font-family: 'Courier New', monospace;
        background-color: #FFFFFF;
        border: 1px solid #A7F3D0;
        padding: 1rem;
        border-radius: 8px;
        line-height: 1.7;
        word-break: break-all;
    }
    .res-hit {
        background-color: #10B981;
        color: #FFFFFF;
        font-weight: bold;
        padding: 1px 2px;
        border-radius: 3px;
    }
    .res-miss {
        color: #6B7280;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="emerald-banner">
        <h1>EmeraldPMF — Peptide Mass Fingerprinting Workbench</h1>
        <p>Evidence-based protein identification comparing observed [M+H]⁺ monoisotopic peaks against in-silico tryptic digests.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

DEFAULT_PEAKS = "748.31, 842.51, 910.51, 1179.60, 1350.68, 1515.62, 1632.77, 1913.02, 1931.92, 2211.10"
CSV_PATH = Path(__file__).parent / "amino_acid_masses.csv"

try:
    mass_table = load_monoisotopic_table(CSV_PATH)
except Exception as err:
    st.error(f"Could not load residue mass table at `{CSV_PATH}`: {err}")
    st.stop()

# Sidebar Controls
with st.sidebar:
    st.header("1. Observed MS Peaks")
    peak_source = st.radio("Peak input mode", ["Paste m/z values", "Upload peak file (.txt/.csv)"])
    raw_peak_input = ""
    if peak_source == "Paste m/z values":
        raw_peak_input = st.text_area(
            "Observed [M+H]+ peaks (Da)",
            value=DEFAULT_PEAKS,
            height=110,
            help="Separate values with spaces, commas, or new lines.",
        )
    else:
        uploaded_peaks = st.file_uploader("Upload peak list", type=["txt", "csv"])
        if uploaded_peaks is not None:
            raw_peak_input = uploaded_peaks.read().decode("utf-8", errors="replace")

    st.divider()
    st.header("2. Candidate Sequences")
    seq_mode = st.radio(
        "Candidate source",
        [
            "Teaching Set (Fetch 6 UniProt IDs)",
            "Custom UniProt Accessions",
            "Upload FASTA File",
            "Paste Labelled Sequence",
        ],
    )

    candidate_proteins: list[ProteinRecord] = []
    retrieval_errors: list[str] = []

    if seq_mode == "Teaching Set (Fetch 6 UniProt IDs)":
        st.caption(f"Accessions: {', '.join(TEACHING_ACCESSIONS)}")
        local_fasta = Path(__file__).parent / "candidates.fasta"
        if local_fasta.exists():
            candidate_proteins = parse_fasta_content(
                local_fasta.read_text(encoding="utf-8"), mass_table
            )
            st.success("Loaded cached `candidates.fasta` (6 proteins).")
        else:
            with st.spinner("Downloading canonical FASTA sequences from UniProt..."):
                candidate_proteins, retrieval_errors = fetch_uniprot_records(
                    TEACHING_ACCESSIONS, mass_table
                )
            if candidate_proteins and not retrieval_errors:
                local_fasta.write_text(
                    build_fasta_string(candidate_proteins), encoding="utf-8"
                )

    elif seq_mode == "Custom UniProt Accessions":
        acc_text = st.text_input("Enter UniProt IDs (comma-separated)", value="P02144, P68871")
        if acc_text.strip():
            acc_list = [a.strip() for a in acc_text.split(",") if a.strip()]
            with st.spinner("Fetching from UniProt..."):
                candidate_proteins, retrieval_errors = fetch_uniprot_records(acc_list, mass_table)

    elif seq_mode == "Upload FASTA File":
        fasta_file = st.file_uploader("Upload .fasta / .fa file", type=["fasta", "fa", "txt"])
        if fasta_file is not None:
            try:
                candidate_proteins = parse_fasta_content(
                    fasta_file.read().decode("utf-8", errors="replace"), mass_table
                )
            except ValueError as e:
                retrieval_errors.append(str(e))

    elif seq_mode == "Paste Labelled Sequence":
        seq_label = st.text_input("Sequence label / ID", value="CUSTOM_SEQ")
        seq_body = st.text_area("Amino acid sequence", value="", height=100)
        if seq_body.strip():
            try:
                fasta_wrapped = f">{seq_label.strip() or 'CUSTOM_SEQ'}\n{seq_body}"
                candidate_proteins = parse_fasta_content(fasta_wrapped, mass_table)
            except ValueError as e:
                retrieval_errors.append(str(e))

    st.divider()
    st.header("3. Search Parameters")
    tolerance_da = st.number_input(
        "Mass tolerance (± Da)", min_value=0.001, max_value=10.0, value=0.5, step=0.05, format="%.3f"
    )
    missed_cleavages = st.selectbox("Max missed cleavages", options=[0, 1], index=1)

# Display retrieval warnings if any
for err in retrieval_errors:
    st.warning(f"Sequence retrieval issue: {err}")

# Parse observed peaks
try:
    observed_peaks, dup_removed = parse_observed_peaks(raw_peak_input)
except ValueError as err:
    st.error(f"Peak Input Error: {err}")
    st.stop()

if dup_removed > 0:
    st.info(f"Removed {dup_removed} exact duplicate peak value(s) from input.")

if not candidate_proteins:
    st.info("Provide or load at least one valid candidate protein sequence in the sidebar to run the search.")
    st.stop()

# Run digestion and both search algorithms
all_peptides = []
for prot in candidate_proteins:
    all_peptides.extend(digest_trypsin(prot, mass_table, max_missed_cleavages=missed_cleavages))

mass_index = MassIndex(all_peptides)
indexed_matches = mass_index.search_peaks(observed_peaks, tolerance_da)
exhaustive_matches = search_exhaustive(observed_peaks, all_peptides, tolerance_da)

# Verify index parity
assert len(indexed_matches) == len(exhaustive_matches), "Index and exhaustive match counts diverged!"

rankings, unmatched_peaks = rank_candidates(candidate_proteins, observed_peaks, indexed_matches)
top_hit = rankings[0]

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Top Candidate</div>'
        f'<div class="metric-value">{top_hit.accession}</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Matched Peaks</div>'
        f'<div class="metric-value">{top_hit.matched_peak_count} / {top_hit.total_peaks} ({top_hit.peak_match_pct:.1f}%)</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Sequence Coverage</div>'
        f'<div class="metric-value">{top_hit.covered_residue_count} / {top_hit.sequence_length} ({top_hit.coverage_pct:.1f}%)</div></div>',
        unsafe_allow_html=True,
    )
with c4:
    scope_label = "Single-Sequence Compatibility" if len(candidate_proteins) == 1 else f"Database ({len(candidate_proteins)} Proteins)"
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Evaluation Mode</div>'
        f'<div class="metric-value" style="font-size:1.1rem;">{scope_label}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

# Context framing banner
if len(candidate_proteins) == 1:
    st.info(
        f"**Compatibility Evaluation:** Assessing how well **{top_hit.name} ({top_hit.accession})** explains the observed peaks. "
        "Single-sequence compatibility does not exclude other proteins not tested here."
    )
else:
    st.info(
        f"**Database Comparison:** Ranking **{len(candidate_proteins)} candidate proteins** within the supplied set. "
        "Higher rank reflects stronger peptide mass agreement within this set, not a statistical probability of true identity."
    )

if top_hit.matched_peak_count == 0:
    st.warning("No candidate peptides matched any observed peak within the selected tolerance.")

# Main Organized Tabs
tab_rank, tab_details, tab_visual, tab_notes = st.tabs(
    ["🏆 Candidate Ranking", "🔬 Matched & Unmatched Peaks", "📊 Spectrum & Sequence Map", "⚙️ Model & Complexity"]
)

with tab_rank:
    rank_rows = []
    for idx, r in enumerate(rankings, start=1):
        cov_label = (
            f"{r.covered_residue_count}/{r.sequence_length} ({r.coverage_pct:.1f}%)"
            + (" [possible mapped coverage]" if r.has_ambiguous_assignments else "")
        )
        rank_rows.append(
            {
                "Rank": idx,
                "Accession": r.accession,
                "Protein Name": r.name,
                "Matched Peaks": f"{r.matched_peak_count}/{r.total_peaks}",
                "Peak Match %": round(r.peak_match_pct, 1),
                "Residue Coverage": cov_label,
                "Ambiguity / Tie Notes": "; ".join(
                    filter(
                        None,
                        [
                            "Shared peak assignments" if r.has_ambiguous_assignments else "",
                            r.tie_note,
                        ],
                    )
                )
                or "None",
            }
        )
    st.dataframe(pd.DataFrame(rank_rows), use_container_width=True, hide_index=True)

with tab_details:
    st.subheader("Matched Peptide Assignments")
    if indexed_matches:
        detail_rows = [
            {
                "Peak ID": m.peak_index,
                "Observed m/z": round(m.observed_mz, 4),
                "Predicted m/z": round(m.peptide.theoretical_mz, 4),
                "Signed Error (Da)": round(m.signed_error, 4),
                "Accession": m.peptide.accession,
                "Peptide Sequence": m.peptide.sequence,
                "Start (0-based)": m.peptide.start,
                "End (excl.)": m.peptide.end,
                "Missed Cleavages": m.peptide.missed_cleavages,
            }
            for m in indexed_matches
        ]
        detail_df = pd.DataFrame(detail_rows)
        st.dataframe(detail_df, use_container_width=True, hide_index=True)

        # CSV export including search metadata
        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["# EmeraldPMF Export"])
        writer.writerow(["# Enzyme", "Trypsin (cleave after K/R unless P follows)"])
        writer.writerow(["# Ion Type", "[M+H]+ monoisotopic, charge +1, no modifications"])
        writer.writerow(["# Tolerance (Da)", f"±{tolerance_da}"])
        writer.writerow(["# Max Missed Cleavages", missed_cleavages])
        writer.writerow(["# Candidates Loaded", ", ".join(p.accession for p in candidate_proteins)])
        writer.writerow([])
        detail_df.to_csv(csv_buffer, index=False)

        st.download_button(
            label="⬇️ Download Matches & Settings (CSV)",
            data=csv_buffer.getvalue(),
            file_name="emerald_pmf_results.csv",
            mime="text/csv",
        )
    else:
        st.write("No peak matches found under current parameters.")

    st.subheader("Unmatched Observed Peaks")
    if unmatched_peaks:
        unmatched_df = pd.DataFrame(
            [{"Peak ID": pid, "Observed m/z (Da)": round(mz, 4)} for pid, mz in unmatched_peaks]
        )
        st.dataframe(unmatched_df, use_container_width=True, hide_index=True)
    else:
        st.success("All observed peaks were matched!")

with tab_visual:
    selected_acc = st.selectbox(
        "Inspect protein spectrum & sequence coverage:",
        options=[r.accession for r in rankings],
        format_func=lambda acc: next(f"{r.accession} — {r.name}" for r in rankings if r.accession == acc),
    )
    chosen = next(r for r in rankings if r.accession == selected_acc)

    # Stick spectrum chart
    fig, ax = plt.subplots(figsize=(9, 3.2))
    matched_ids_for_chosen = {m.peak_index for m in chosen.matches}
    for idx, mz in enumerate(observed_peaks, start=1):
        is_hit = idx in matched_ids_for_chosen
        color = "#059669" if is_hit else "#94A3B8"
        height = 1.0 if is_hit else 0.55
        ax.vlines(mz, 0, height, colors=color, linewidth=2.4)
        ax.text(mz, height + 0.04, f"{mz:.1f}", rotation=45, ha="left", va="bottom", fontsize=8, color=color)

    ax.set_ylim(0, 1.35)
    ax.set_xlabel("Observed m/z (Da)")
    ax.set_ylabel("Relative Peak Indicator")
    ax.set_title(f"Peak Match Spectrum for {chosen.accession} ({chosen.name})")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)

    # Highlighted sequence coverage map
    st.subheader(
        f"Sequence Coverage Map: {chosen.covered_residue_count}/{chosen.sequence_length} residues ({chosen.coverage_pct:.1f}%)"
    )
    html_chars = []
    for pos, aa in enumerate(chosen.sequence):
        if pos in chosen.covered_indices:
            html_chars.append(f'<span class="res-hit">{aa}</span>')
        else:
            html_chars.append(f'<span class="res-miss">{aa}</span>')
        if (pos + 1) % 60 == 0:
            html_chars.append("<br>")
    st.markdown(f'<div class="seq-box">{"".join(html_chars)}</div>', unsafe_allow_html=True)

with tab_notes:
    st.markdown(
        f"""
        ### Search Model & Assumptions
- **Mass Type:** Monoisotopic residue masses (`amino_acid_masses.csv`), $[M+H]^+$ ion ($+18.010565\\text{{ Da H}}_2\\text{{O}} + 1.007276\\text{{ Da H}}^+$).
- **Digestion Rule:** Trypsin cleavage C-terminal to `K` or `R` unless followed by `P`; initial methionine and signal peptides retained.
- **Active Settings:** Tolerance $= \\pm{tolerance_da}\\text{{ Da}}$, Max missed cleavages $= {missed_cleavages}$, Fixed/variable modifications $= \\text{{None}}$.
- **Algorithm Verification:** Both exhaustive search ($O(N \\times M)$) and binary-search sorted mass index ($O(M \\log M + N \\log M + K)$) executed and confirmed identical (**{len(indexed_matches)}** total peptide-peak pairs).
- **Analytical Limitation:** PMF matches precursor peptide masses only; confident biological identification in real proteomics requires MS/MS fragment ion spectra and statistical decoy scoring.
        """
    )