# AdaFusion-RAG cluster construction
# Extracted from the experimental notebook
# Requires the notebook's configuration and helpers
# Embedding model: BAAI/bge-small-en-v1.5
# Cluster size: 4
# Similarity threshold: 0.55

def build_clusters(vecs, m=None, min_sim=None, n_clusters=None):
    """Greedy nearest-neighbour clustering over documents."""
    m         = cfg.CLUSTER_SIZE    if m         is None else m
    min_sim   = cfg.CLUSTER_MIN_SIM if min_sim   is None else min_sim
    n_clusters= cfg.N_CLUSTERS      if n_clusters is None else n_clusters
    used, clusters = set(), []
    sim = np.round(vecs @ vecs.T, 4)
    np.fill_diagonal(sim, -1.0)
    idx = np.arange(len(sim))
    order = np.lexsort((idx, -sim.max(axis=1)))   # deterministic: ties broken by index
    for seed in order:
        if len(clusters) >= n_clusters: break
        if seed in used: continue
        cand = np.lexsort((idx, -sim[seed]))
        members = [int(seed)]
        for c in cand:
            if len(members) >= m: break
            if c in used or c == seed: continue
            if sim[seed, c] < min_sim: break
            members.append(int(c))
        if len(members) < m: continue             # skip seeds that cannot form a full cluster
        used.update(members)
        clusters.append({'members': members,
                         'cohesion': float(np.mean([sim[seed, c] for c in members[1:]]))})
    return clusters
