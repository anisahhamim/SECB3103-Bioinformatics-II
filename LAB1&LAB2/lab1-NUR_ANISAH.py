from Bio import Entrez, SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import pandas as pd
import streamlit as st

# Configure Streamlit page layout
st.set_page_config(page_title="Lab 1 - Protein Analyzer", layout="wide")


# --- CUSTOM FUNCTION 1: DATA RETRIEVAL ---
def retrieve_data(id):
    """Retrieves protein sequence data from NCBI Entrez using UniProt / Accession ID."""
    Entrez.email = "nuranisahsolehah@graduate.utm.my"  # Hard-coded email address
    try:
        handle = Entrez.efetch(
            db="protein", id=id, rettype="fasta", retmode="text"
        )
        record = SeqIO.read(handle, "fasta")
        handle.close()
        return record
    except Exception as e:
        return None


# --- CUSTOM FUNCTION 2: BASIC ANALYSIS ---
def get_basic_analysis(sequence):
    """Calculates sequence length, amino acid frequencies, MW, and pI."""
    length = len(sequence)

    # Initialize ProteinAnalysis object
    seq_analysis = ProteinAnalysis(str(sequence))

    aa_comp = seq_analysis.count_amino_acids()
    mw = seq_analysis.molecular_weight()
    pi = seq_analysis.isoelectric_point()

    return length, aa_comp, mw, pi


# --- STREAMLIT USER INTERFACE ---
st.title("Lab 1 - Protein Sequence Analyzer")
st.markdown("Retrieve protein records from NCBI Entrez and analyze their physicochemical properties.")

# Input control
st.sidebar.header("Input Control")
protein_id = st.sidebar.text_input("Enter UniProt / Accession ID", value="P04637")
retrieve = st.sidebar.button("Retrieve & Analyze", type="primary")

if retrieve:
    if protein_id.strip() != "":
        with st.spinner("Fetching data from NCBI..."):
            record = retrieve_data(protein_id.strip())

        if record:
            # Step 1: Analyze sequence
            seq_str = str(record.seq)
            length, aa_comp, mw, pi = get_basic_analysis(seq_str)

            st.success(f"Successfully retrieved record for **{protein_id}**")

            # Basic Information Section
            st.header("1. Protein Information")
            st.markdown(f"**ID:** `{record.id}`")
            st.markdown(f"**Name:** `{record.name}`")
            st.markdown(f"**Description:** {record.description}")

            # Metric Display Cards
            st.header("2. Basic Analysis Overview")
            col1, col2, col3 = st.columns(3)
            col1.metric("Sequence Length", f"{length} aa")
            col2.metric("Molecular Weight", f"{mw:.2f} Da")
            col3.metric("Isoelectric Point (pI)", f"{pi:.2f}")

            # Sequence Viewer
            with st.expander("View FASTA Sequence", expanded=False):
                st.code(seq_str, language="text")

            # Amino Acid Composition Section
            st.header("3. Amino Acid Composition")

            # Convert composition dictionary into DataFrame for visualization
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