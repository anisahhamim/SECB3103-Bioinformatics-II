from Bio import Entrez, SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import numpy as np
import pandas as pd
import streamlit as st


def retrieve_data(id):
    Entrez.email = "nuranisahsolehah@graduate.utm.my"
    try:
        handle = Entrez.efetch(
            db="protein", id=id, rettype="fasta", retmode="text"
        )
        record = SeqIO.read(handle, "fasta")
        handle.close()
        return record
    except Exception:
        return None


def get_basic_analysis(sequence):
    length = len(sequence)
    seq_analysis = ProteinAnalysis(str(sequence))

    aa_comp = seq_analysis.count_amino_acids()
    mw = seq_analysis.molecular_weight()
    pi = seq_analysis.isoelectric_point()

    return length, aa_comp, mw, pi


def pairwise_alignment(seq1, seq2, match, mismatch, gap, mode="Global"):
    n, m = len(seq1), len(seq2)
    matrix = np.zeros((n + 1, m + 1), dtype=int)

    if mode == "Global":
        for i in range(1, n + 1):
            matrix[i][0] = i * gap
        for j in range(1, m + 1):
            matrix[0][j] = j * gap

    max_score = 0
    max_pos = (0, 0)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = matrix[i - 1][j - 1] + (match if seq1[i - 1] == seq2[j - 1] else mismatch)
            up = matrix[i - 1][j] + gap
            left = matrix[i][j - 1] + gap

            if mode == "Global":
                matrix[i][j] = max(diag, up, left)
            else:
                matrix[i][j] = max(0, diag, up, left)
                if matrix[i][j] >= max_score:
                    max_score = matrix[i][j]
                    max_pos = (i, j)

    aligned1, aligned2 = [], []
    backtrace_path = []

    if mode == "Global":
        i, j = n, m
        final_score = matrix[n][m]

        while i > 0 or j > 0:
            backtrace_path.append((i, j))
            current = matrix[i][j]
            score_diag = match if (i > 0 and j > 0 and seq1[i - 1] == seq2[j - 1]) else mismatch

            if i > 0 and j > 0 and current == matrix[i - 1][j - 1] + score_diag:
                aligned1.append(seq1[i - 1])
                aligned2.append(seq2[j - 1])
                i -= 1
                j -= 1
            elif i > 0 and current == matrix[i - 1][j] + gap:
                aligned1.append(seq1[i - 1])
                aligned2.append("-")
                i -= 1
            else:
                aligned1.append("-")
                aligned2.append(seq2[j - 1])
                j -= 1
        backtrace_path.append((0, 0))

    else:
        i, j = max_pos
        final_score = max_score

        while i > 0 and j > 0 and matrix[i][j] > 0:
            backtrace_path.append((i, j))
            current = matrix[i][j]
            score_diag = match if seq1[i - 1] == seq2[j - 1] else mismatch

            if current == matrix[i - 1][j - 1] + score_diag:
                aligned1.append(seq1[i - 1])
                aligned2.append(seq2[j - 1])
                i -= 1
                j -= 1
            elif current == matrix[i - 1][j] + gap:
                aligned1.append(seq1[i - 1])
                aligned2.append("-")
                i -= 1
            else:
                aligned1.append("-")
                aligned2.append(seq2[j - 1])
                j -= 1
        backtrace_path.append((i, j))

    return (
        final_score,
        "".join(reversed(aligned1)),
        "".join(reversed(aligned2)),
        matrix,
        set(backtrace_path),
    )


def render_labs1_and_2_page():
    st.title("Bioinformatics Lab 1 & 2: Protein Analysis & Pairwise Alignment")

    if "saved_seq_1" not in st.session_state:
        st.session_state["saved_seq_1"] = "MEEPQSDPSV"
    if "saved_seq_2" not in st.session_state:
        st.session_state["saved_seq_2"] = "MEESQSDISV"

    tab1, tab2 = st.tabs(
        ["Lab 1: Protein Retrieval & Analysis", "Lab 2: Pairwise Sequence Alignment"]
    )

    with tab1:
        st.markdown(
            "Retrieve protein records from NCBI Entrez and analyze their physicochemical properties."
        )

        col_in, col_btn = st.columns([3, 1])
        with col_in:
            protein_id = st.text_input(
                "Enter UniProt / Accession ID", value="P04637", key="lab1_prot_id"
            )
        with col_btn:
            st.write("")
            st.write("")
            retrieve = st.button(
                "Retrieve & Analyze",
                type="primary",
                use_container_width=True,
                key="lab1_retrieve_btn",
            )

        if retrieve:
            if protein_id.strip() != "":
                with st.spinner("Fetching data from NCBI..."):
                    record = retrieve_data(protein_id.strip())

                if record:
                    seq_str = str(record.seq)
                    st.session_state["last_fetched_seq"] = seq_str
                    st.session_state["last_fetched_id"] = record.id

                    length, aa_comp, mw, pi = get_basic_analysis(seq_str)
                    st.success(f"Successfully retrieved record for **{protein_id}**")

                    st.header("1. Protein Information")
                    st.markdown(f"**ID:** `{record.id}`")
                    st.markdown(f"**Name:** `{record.name}`")
                    st.markdown(f"**Description:** {record.description}")

                    st.header("2. Basic Analysis Overview")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Sequence Length", f"{length} aa")
                    col2.metric("Molecular Weight", f"{mw:.2f} Da")
                    col3.metric("Isoelectric Point (pI)", f"{pi:.2f}")

                    with st.expander("View FASTA Sequence", expanded=False):
                        st.code(seq_str, language="text")

                    st.header("3. Amino Acid Composition")
                    df_aa = pd.DataFrame(
                        list(aa_comp.items()), columns=["Amino Acid", "Count"]
                    )
                    df_aa["Percentage (%)"] = (df_aa["Count"] / length) * 100

                    col_table, col_chart = st.columns([1, 2])
                    with col_table:
                        st.dataframe(df_aa, height=400, use_container_width=True)
                    with col_chart:
                        st.bar_chart(df_aa.set_index("Amino Acid")["Count"])
                else:
                    st.error(
                        f"Failed to retrieve protein record for ID '{protein_id}'. Please check the ID and try again."
                    )
            else:
                st.warning("Please enter a valid UniProt / Accession ID.")

        if "last_fetched_seq" in st.session_state:
            st.divider()
            st.subheader("Send Fetched Sequence to Lab 2 Alignment")
            slice_len = st.slider(
                "Select number of residues to send:",
                min_value=5,
                max_value=min(100, len(st.session_state["last_fetched_seq"])),
                value=min(15, len(st.session_state["last_fetched_seq"])),
                key="lab1_slice_slider",
            )
            c1, c2 = st.columns(2)
            if c1.button(
                f"Load into Sequence 1 ({st.session_state['last_fetched_id']})",
                key="lab1_load_seq1",
            ):
                st.session_state["saved_seq_1"] = st.session_state["last_fetched_seq"][:slice_len]
                st.toast("Loaded into Sequence 1 in Lab 2 tab!")
            if c2.button(
                f"Load into Sequence 2 ({st.session_state['last_fetched_id']})",
                key="lab1_load_seq2",
            ):
                st.session_state["saved_seq_2"] = st.session_state["last_fetched_seq"][:slice_len]
                st.toast("Loaded into Sequence 2 in Lab 2 tab!")

    with tab2:
        st.markdown(
            "Perform **Global (Needleman-Wunsch)** or **Local (Smith-Waterman)** pairwise sequence alignment."
        )

        st.subheader("1. Alignment Parameters")
        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        with p_col1:
            align_mode = st.selectbox(
                "Alignment Method", ["Global", "Local"], key="lab2_align_mode"
            )
        with p_col2:
            match_score = st.number_input(
                "Match Score", value=2, step=1, key="lab2_match"
            )
        with p_col3:
            mismatch_score = st.number_input(
                "Mismatch Score", value=-1, step=1, key="lab2_mismatch"
            )
        with p_col4:
            gap_score = st.number_input(
                "Gap Penalty", value=-2, step=1, key="lab2_gap"
            )

        st.subheader("2. Input Sequences")
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            seq1 = (
                st.text_input(
                    "Sequence 1",
                    value=st.session_state["saved_seq_1"],
                    key="lab2_seq1",
                )
                .upper()
                .strip()
            )
        with s_col2:
            seq2 = (
                st.text_input(
                    "Sequence 2",
                    value=st.session_state["saved_seq_2"],
                    key="lab2_seq2",
                )
                .upper()
                .strip()
            )

        if st.button("Run Alignment", type="primary", key="lab2_run_btn"):
            if seq1 and seq2:
                score, aln1, aln2, matrix, path = pairwise_alignment(
                    seq1, seq2, match_score, mismatch_score, gap_score, align_mode
                )

                st.divider()
                st.subheader("3. Alignment Results")

                st.metric(f"{align_mode} Alignment Score", score)

                match_symbols = "".join(
                    "|" if a == b else (" " if a == "-" or b == "-" else ".")
                    for a, b in zip(aln1, aln2)
                )
                st.markdown(
                    "**Aligned Sequences** (`|` = Match, `.` = Mismatch, `-` = Gap):"
                )
                st.code(
                    f"Seq 1: {aln1}\n       {match_symbols}\nSeq 2: {aln2}",
                    language="text",
                )

                st.markdown(
                    "**Scoring Matrix & Backtrace Path** (Yellow cells indicate the optimal backtrace path):"
                )

                row_labels = [
                    "0 (-)",
                    *[f"{idx+1} ({ch})" for idx, ch in enumerate(seq1)],
                ]
                col_labels = [
                    "0 (-)",
                    *[f"{idx+1} ({ch})" for idx, ch in enumerate(seq2)],
                ]
                df_matrix = pd.DataFrame(matrix, index=row_labels, columns=col_labels)

                def highlight_backtrace(data):
                    styles = pd.DataFrame("", index=data.index, columns=data.columns)
                    for r, c in path:
                        styles.iloc[r, c] = (
                            "background-color: #ffe066; color: #000000; font-weight: bold;"
                        )
                    return styles

                styled_matrix = df_matrix.style.apply(highlight_backtrace, axis=None)

                st.dataframe(styled_matrix, use_container_width=True)
            else:
                st.warning("Please provide both Sequence 1 and Sequence 2.")


if __name__ == "__main__":
    st.set_page_config(
        page_title="Lab 1 & 2 - Protein Analysis & Alignment", layout="wide"
    )
    render_labs1_and_2_page()