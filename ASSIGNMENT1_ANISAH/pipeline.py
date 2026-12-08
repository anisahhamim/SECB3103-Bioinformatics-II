import os
import json
import time
import math
from datetime import datetime
from collections import Counter
import requests
import pandas as pd
import numpy as np
import networkx as nx

TARGET_SPECIES = {
    "9606": "Human",
    "10090": "Mouse",
    "10116": "Rat",
    "9913": "Bovine",
    "9031": "Chicken",
    "8364": "African clawed frog",
    "7955": "Zebrafish",
    "7227": "Fruit fly",
}

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cached_ppi_data")
os.makedirs(DATA_DIR, exist_ok=True)


# ==========================================
# TASK 1: DATA RETRIEVAL & LOCAL CACHING
# ==========================================

def retrieve_ppi_string(target_protein: str, limit: int = 150) -> pd.DataFrame:
    """Fetches human interaction partners from STRING with combined score >= 0.7."""
    url = "https://string-db.org/api/json/interaction_partners"
    params = {
        "identifiers": target_protein,
        "species": 9606,
        "required_score": 700,
        "limit": limit,
        "caller_identity": "SECB3103_Student_App"
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(1)

    data = response.json()
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df = df.sort_values(by="score", ascending=False, kind="mergesort").reset_index(drop=True)
    return df


def fetch_uniprot_family(gene_name: str) -> dict:
    """Queries UniProt REST API for reviewed entries matching exact gene_name across 8 species."""
    tax_query = " OR ".join([f"taxonomy_id:{tid}" for tid in TARGET_SPECIES.keys()])
    query = f"(gene_exact:{gene_name}) AND (reviewed:true) AND ({tax_query})"
    url = "https://rest.uniprot.org/uniprotkb/search"
    params = {
        "query": query,
        "fields": "accession,gene_primary,organism_id,sequence",
        "format": "json",
        "size": 50
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    results = resp.json().get("results", [])

    family_seqs = {}
    for entry in results:
        tax_id = str(entry.get("organism", {}).get("taxonId", ""))
        if tax_id in TARGET_SPECIES:
            sp_name = TARGET_SPECIES[tax_id]
            seq = entry.get("sequence", {}).get("value", "")
            if sp_name not in family_seqs and seq:
                family_seqs[sp_name] = seq
    return family_seqs


def retrieve_network_among_proteins(protein_list: list) -> pd.DataFrame:
    """Fetches all STRING interactions among the 21 selected proteins (score >= 0.7)."""
    url = "https://string-db.org/api/json/network"
    query_str = (
        f"?identifiers={'%0d'.join(protein_list)}"
        f"&species=9606&required_score=700&caller_identity=SECB3103_Student_App"
    )
    resp = requests.get(url + query_str, timeout=30)
    resp.raise_for_status()
    time.sleep(1)
    data = resp.json()
    if not data:
        return pd.DataFrame(columns=["preferredName_A", "preferredName_B", "score"])
    return pd.DataFrame(data)


def build_and_cache_dataset(seed_protein: str, force_refresh: bool = False) -> dict:
    """Executes Task 1 & Task 2 and saves results with retrieval date to disk."""
    cache_file = os.path.join(DATA_DIR, f"{seed_protein}_dataset.json")
    if os.path.exists(cache_file) and not force_refresh:
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    partners_df = retrieve_ppi_string(seed_protein, limit=150)
    seed_family = fetch_uniprot_family(seed_protein)
    selected_proteins = [seed_protein]
    families = {seed_protein: seed_family}

    for _, row in partners_df.iterrows():
        if len(selected_proteins) == 21:
            break
        partner = row["preferredName_B"] if row["preferredName_A"] == seed_protein else row["preferredName_A"]
        if partner in selected_proteins:
            continue

        fam = fetch_uniprot_family(partner)
        time.sleep(0.2)

        if "Human" in fam and len(fam["Human"]) <= 1000 and len(fam) >= 3:
            selected_proteins.append(partner)
            families[partner] = fam

    network_df = retrieve_network_among_proteins(selected_proteins)
    if not network_df.empty and "preferredName_A" in network_df.columns:
        network_df = network_df[
            network_df["preferredName_A"].isin(selected_proteins) &
            network_df["preferredName_B"].isin(selected_proteins)
        ].copy()

    msa_results = {}
    for prot in selected_proteins:
        species_names = list(families[prot].keys())
        raw_seqs = [families[prot][sp] for sp in species_names]
        aligned_seqs = build_msa(raw_seqs)
        msa_results[prot] = {
            "species": species_names,
            "aligned_sequences": aligned_seqs,
            "sp_score": sp_score(aligned_seqs),
            "conservation_score": conservation_score(aligned_seqs),
            "per_column_conservation": per_column_conservation(aligned_seqs)
        }

    payload = {
        "seed_protein": seed_protein,
        "retrieval_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "proteins": selected_proteins,
        "families": families,
        "network_records": network_df.to_dict(orient="records"),
        "msa_results": msa_results
    }

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


# ==========================================
# TASK 2: CUSTOM MSA & CONSERVATION
# ==========================================

def pairwise_align(seq1: str, seq2: str, match: int = 2, mismatch: int = -1, gap: int = -2):
    """Fast custom Needleman-Wunsch global pairwise aligner."""
    n, m = len(seq1), len(seq2)
    s1 = np.frombuffer(seq1.encode("ascii"), dtype=np.uint8)
    s2 = np.frombuffer(seq2.encode("ascii"), dtype=np.uint8)

    sub = np.where(s1[:, None] == s2[None, :], match, mismatch)

    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1, dtype=np.int32) * gap
    dp[0, :] = np.arange(m + 1, dtype=np.int32) * gap

    for i in range(1, n + 1):
        diag = dp[i - 1, :-1] + sub[i - 1]
        up = dp[i - 1, 1:] + gap
        best_no_left = np.maximum(diag, up)
        row_vals = np.empty(m + 1, dtype=np.int32)
        row_vals[0] = i * gap
        cur = row_vals[0]
        for j in range(m):
            cur = max(int(best_no_left[j]), cur + gap)
            row_vals[j + 1] = cur
        dp[i] = row_vals

    aln1, aln2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + sub[i - 1, j - 1]:
            aln1.append(seq1[i - 1])
            aln2.append(seq2[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + gap:
            aln1.append(seq1[i - 1])
            aln2.append("-")
            i -= 1
        else:
            aln1.append("-")
            aln2.append(seq2[j - 1])
            j -= 1

    return "".join(reversed(aln1)), "".join(reversed(aln2)), int(dp[n, m])


def build_msa(sequences: list) -> list:
    """Centre-Star Multiple Sequence Alignment built on custom pairwise aligner."""
    k = len(sequences)
    if k == 0:
        return []
    if k == 1:
        return [sequences[0]]

    pairwise_cache = {}
    total_scores = [0] * k
    for i in range(k):
        for j in range(i + 1, k):
            a_i, a_j, sc = pairwise_align(sequences[i], sequences[j])
            pairwise_cache[(i, j)] = (a_i, a_j)
            pairwise_cache[(j, i)] = (a_j, a_i)
            total_scores[i] += sc
            total_scores[j] += sc

    center_idx = int(np.argmax(total_scores))
    center_seq = sequences[center_idx]

    msa = [center_seq]
    for idx in range(k):
        if idx == center_idx:
            continue
        aln_center, aln_other = pairwise_cache[(center_idx, idx)]

        new_msa = [[] for _ in range(len(msa) + 1)]
        p_msa = 0
        p_pair = 0
        len_msa = len(msa[0])
        len_pair = len(aln_center)

        while p_msa < len_msa or p_pair < len_pair:
            c_msa = msa[0][p_msa] if p_msa < len_msa else None
            c_pair = aln_center[p_pair] if p_pair < len_pair else None

            if c_msa == "-":
                for r in range(len(msa)):
                    new_msa[r].append(msa[r][p_msa])
                new_msa[-1].append("-")
                p_msa += 1
            elif c_pair == "-":
                for r in range(len(msa)):
                    new_msa[r].append("-")
                new_msa[-1].append(aln_other[p_pair])
                p_pair += 1
            else:
                for r in range(len(msa)):
                    new_msa[r].append(msa[r][p_msa])
                new_msa[-1].append(aln_other[p_pair])
                p_msa += 1
                p_pair += 1

        msa = ["".join(row) for row in new_msa]

    ordered_msa = [None] * k
    ordered_msa[center_idx] = msa[0]
    other_ptr = 1
    for idx in range(k):
        if idx != center_idx:
            ordered_msa[idx] = msa[other_ptr]
            other_ptr += 1

    return ordered_msa


def sp_score(alignment: list, match: int = 2, mismatch: int = -1, gap: int = -2) -> int:
    """Computes Sum-of-Pairs (SP) score of an alignment."""
    if not alignment:
        return 0
    num_seqs = len(alignment)
    aln_len = len(alignment[0])
    total = 0

    for col in range(aln_len):
        for i in range(num_seqs):
            for j in range(i + 1, num_seqs):
                c1, c2 = alignment[i][col], alignment[j][col]
                if c1 == "-" and c2 == "-":
                    continue
                elif c1 == "-" or c2 == "-":
                    total += gap
                elif c1 == c2:
                    total += match
                else:
                    total += mismatch
    return total


def column_entropy(column) -> float:
    """Computes Shannon entropy (in bits, log base 2) of a single column, ignoring gaps."""
    residues = [c for c in column if c != "-"]
    n = len(residues)
    if n == 0:
        return 0.0
    counts = Counter(residues)
    entropy = 0.0
    for count in counts.values():
        p = count / n
        entropy -= p * math.log2(p)
    return entropy


def per_column_conservation(alignment: list) -> list:
    """Returns log2(20) - entropy for each column with <= 50% gaps, else None."""
    if not alignment:
        return []
    num_seqs = len(alignment)
    aln_len = len(alignment[0])
    max_entropy = math.log2(20)
    scores = []

    for col_idx in range(aln_len):
        col = [alignment[row][col_idx] for row in range(num_seqs)]
        gap_fraction = col.count("-") / num_seqs
        if gap_fraction <= 0.5:
            scores.append(max_entropy - column_entropy(col))
        else:
            scores.append(None)
    return scores


def conservation_score(alignment: list) -> float:
    """Returns mean of (log2(20) - entropy) over columns with at most 50% gaps."""
    col_scores = [s for s in per_column_conservation(alignment) if s is not None]
    if not col_scores:
        return 0.0
    return float(np.mean(col_scores))


# ==========================================
# TASK 3: NETWORK ANALYSIS
# ==========================================

def generate_network(dataframe: pd.DataFrame, all_proteins: list = None) -> nx.Graph:
    """Builds an undirected NetworkX graph from the STRING interaction DataFrame."""
    G = nx.Graph()
    if all_proteins:
        G.add_nodes_from(all_proteins)

    if dataframe.empty or "preferredName_A" not in dataframe.columns:
        return G

    for _, row in dataframe.iterrows():
        u = row["preferredName_A"]
        v = row["preferredName_B"]
        w = float(row["score"])
        if u != v:
            if G.has_edge(u, v):
                G[u][v]["weight"] = max(G[u][v]["weight"], w)
            else:
                G.add_edge(u, v, weight=w)
    return G


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    """Computes the five centrality measures described in Appendix B for every protein."""
    deg = nx.degree_centrality(network_graph)
    btw = nx.betweenness_centrality(network_graph)
    clo = nx.closeness_centrality(network_graph)
    try:
        eig = nx.eigenvector_centrality(network_graph, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eig = nx.eigenvector_centrality_numpy(network_graph)
    pgr = nx.pagerank(network_graph)

    rows = []
    for node in network_graph.nodes():
        rows.append({
            "Protein": node,
            "Degree": deg[node],
            "Betweenness": btw[node],
            "Closeness": clo[node],
            "Eigenvector": eig[node],
            "PageRank": pgr[node],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    assert sp_score(["GA-TT", "GACTT", "GA-TA"]) == 14, "SP score check failed!"
    assert round(column_entropy(["K", "K", "V", "E"]), 4) == 1.5, "Entropy check failed!"
    print("Lecture checks passed!")