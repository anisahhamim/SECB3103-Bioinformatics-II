import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from pipeline import (
    build_and_cache_dataset,
    generate_network,
    get_centralities,
)

SEED_MAP = {
    0: "CDK2", 1: "PCNA", 2: "KRAS", 3: "MAPK1", 4: "CASP3",
    5: "SOD1", 6: "RAC1", 7: "RAD51", 8: "BCL2", 9: "GSK3B"
}


def render_assignment1_page():
    st.title("Are Well-Connected Proteins Well Conserved?")
    st.caption("SECB3103 Assignment 1 — Matric A24CS0157 (Seed: RAD51)")

    col_seed, col_btn = st.columns([2, 1])
    with col_seed:
        selected_seed = st.selectbox(
            "Select Seed Protein (by Matric Last Digit):",
            options=list(SEED_MAP.values()),
            index=7  # Digit 7 -> RAD51
        )
    with col_btn:
        st.write("")
        st.write("")
        refresh = st.button("Re-fetch from APIs (Update Cache)")

    with st.spinner(f"Loading cached data for {selected_seed} (or fetching & aligning if first run)..."):
        data = build_and_cache_dataset(selected_seed, force_refresh=refresh)

    st.info(
        f"**Data Snapshot Date:** {data['retrieval_date']} | "
        f"**Seed Protein:** {data['seed_protein']} | "
        f"**Total Proteins:** {len(data['proteins'])}"
    )

    network_df = pd.DataFrame(data["network_records"])
    G = generate_network(network_df, all_proteins=data["proteins"])
    cent_df = get_centralities(G)

    cons_map = {p: data["msa_results"][p]["conservation_score"] for p in data["proteins"]}
    sp_map = {p: data["msa_results"][p]["sp_score"] for p in data["proteins"]}
    species_count_map = {p: len(data["msa_results"][p]["species"]) for p in data["proteins"]}

    cent_df["Conservation"] = cent_df["Protein"].map(cons_map)
    cent_df["SP_Score"] = cent_df["Protein"].map(sp_map)
    cent_df["Species_Count"] = cent_df["Protein"].map(species_count_map)

    # 1. PPI Data & Network
    st.header("1. Protein-Protein Interaction (PPI) Network")
    m1, m2, m3 = st.columns(3)
    m1.metric("Nodes (Proteins)", G.number_of_nodes())
    m2.metric("Edges (Interactions ≥ 0.7)", G.number_of_edges())
    m3.metric("Network Density", f"{nx.density(G):.3f}")

    col_tbl, col_net = st.columns([1.1, 1.2])
    with col_tbl:
        st.subheader("Interaction Table")
        display_cols = [c for c in ["preferredName_A", "preferredName_B", "score", "escore", "dscore"] if c in network_df.columns]
        st.dataframe(network_df[display_cols], height=360, use_container_width=True)

    with col_net:
        st.subheader("Interaction Network Graph")
        fig_net, ax_net = plt.subplots(figsize=(6, 5))
        pos = nx.spring_layout(G, seed=42, k=0.6)
        node_colors = ["#ff6b6b" if n == selected_seed else "#4ecdc4" for n in G.nodes()]
        node_sizes = [600 + 2500 * cent_df.loc[cent_df["Protein"] == n, "Degree"].values[0] for n in G.nodes()]

        nx.draw_networkx_edges(G, pos, alpha=0.35, edge_color="#888888", ax=ax_net)
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, edgecolors="black", ax=ax_net)
        nx.draw_networkx_labels(G, pos, font_size=8, font_weight="bold", ax=ax_net)
        ax_net.set_title(f"PPI Network (Red = Seed {selected_seed}, Size = Degree)")
        ax_net.axis("off")
        st.pyplot(fig_net)
        plt.close(fig_net)

    # 2. Centrality Measures
    st.header("2. Network Centrality Measures")
    st.markdown(
        "Higher values indicate stronger network importance: **Degree** (hubs), "
        "**Betweenness** (connectors/bridges), **Closeness** (fast signal spread), "
        "**Eigenvector** & **PageRank** (linked to other well-connected proteins)."
    )
    st.dataframe(
        cent_df.sort_values(by="Degree", ascending=False).style.background_gradient(
            subset=["Degree", "Betweenness", "Closeness", "Eigenvector", "PageRank", "Conservation"],
            cmap="Blues"
        ),
        use_container_width=True
    )

    # 3. Conservation & Alignment
    st.header("3. Multiple Sequence Alignment & Conservation")
    chosen_prot = st.selectbox("Inspect Protein Family:", options=data["proteins"])
    fam_info = data["msa_results"][chosen_prot]

    c1, c2, c3 = st.columns(3)
    c1.metric("Species Aligned", len(fam_info["species"]))
    c2.metric("Sum-of-Pairs (SP) Score", fam_info["sp_score"])
    c3.metric("Mean Conservation (bits)", f"{fam_info['conservation_score']:.4f}")

    msa_lines = [f"{sp:<22} | {seq}" for sp, seq in zip(fam_info["species"], fam_info["aligned_sequences"])]
    st.text_area("Centre-Star Multiple Sequence Alignment", "\n".join(msa_lines), height=180)

    col_scores = [s if s is not None else 0.0 for s in fam_info["per_column_conservation"]]
    fig_cons, ax_cons = plt.subplots(figsize=(10, 2.8))
    ax_cons.plot(range(1, len(col_scores) + 1), col_scores, color="#1f77b4", linewidth=1)
    ax_cons.fill_between(range(1, len(col_scores) + 1), col_scores, color="#1f77b4", alpha=0.25)
    ax_cons.set_xlabel("Alignment Column Position")
    ax_cons.set_ylabel("Conservation (bits)")
    ax_cons.set_title(f"Per-Column Sequence Conservation for {chosen_prot}")
    ax_cons.set_ylim(0, 4.5)
    st.pyplot(fig_cons)
    plt.close(fig_cons)

    # 4. Analysis & Interpretation
    st.header("4. Correlation Analysis & Biological Interpretation")
    centrality_choice = st.selectbox(
        "Choose Centrality Measure for Scatter Plot:",
        options=["Degree", "Betweenness", "Closeness", "Eigenvector", "PageRank"]
    )

    col_plot, col_corr = st.columns([1.3, 1])
    with col_plot:
        fig_sc, ax_sc = plt.subplots(figsize=(6, 4.5))
        ax_sc.scatter(cent_df[centrality_choice], cent_df["Conservation"], color="#2b5c8f", s=70, alpha=0.85)
        for _, row in cent_df.iterrows():
            ax_sc.annotate(row["Protein"], (row[centrality_choice], row["Conservation"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
        ax_sc.set_xlabel(f"{centrality_choice} Centrality")
        ax_sc.set_ylabel("Conservation Score (bits)")
        ax_sc.set_title(f"Conservation vs. {centrality_choice} Centrality")
        st.pyplot(fig_sc)
        plt.close(fig_sc)

    with col_corr:
        st.subheader("Spearman Rank Correlations")
        corr_rows = []
        for m in ["Degree", "Betweenness", "Closeness", "Eigenvector", "PageRank"]:
            rho, pval = spearmanr(cent_df[m], cent_df["Conservation"])
            corr_rows.append({"Centrality": m, "Spearman_r": round(rho, 4), "p_value": round(pval, 4)})
        st.dataframe(pd.DataFrame(corr_rows), use_container_width=True)

    st.subheader("Answer to the Biologist's Question")
    st.write(
        "Within this 21-protein RAD51 DNA-repair interaction network, higher network centrality does not show a strong "
        "universal linear relationship with sequence conservation (check the Spearman correlation coefficients and p-values above). "
        "Therefore, in this local module, well-connected proteins are not strictly the most conserved ones. "
        "\n\n**Two reasons this result may not hold in general:** "
        "1) **Local Subnetwork Sampling Bias:** Computing centrality inside a small 21-protein neighborhood around RAD51 ignores "
        "each protein's full proteome-wide interactions—a peripheral node here may act as a major hub in another pathway. "
        "2) **Localized Binding Interface Conservation:** Proteins frequently tolerate mutations in flexible disordered regions "
        "while preserving only short catalytic or binding motifs, so whole-protein mean conservation dilutes localized evolutionary constraints."
    )


if __name__ == "__main__":
    st.set_page_config(page_title="SECB3103 Assignment 1 — RAD51", page_icon="🧬", layout="wide")
    render_assignment1_page()