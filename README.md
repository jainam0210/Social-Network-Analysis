# Social Network Analysis & Link Prediction

Graph algorithms for connectivity analysis, centrality, community detection and friend recommendation, run on the Stanford SNAP **Facebook ego-network** dataset (4,039 users, 88,234 friendships).

> **Team project.** This is team project built by team **aad.js** at IIIT Hyderabad. The original commit history and authorship are preserved. See [Team](#team).

<p align="center">
  <img src="complete_facebook_network.png" alt="Complete merged Facebook graph, coloured by ego network" width="640">
  <br><em>The full merged graph (all nodes and edges, no sampling), coloured by ego network. Produced by <a href="visualize.py"><code>visualize.py</code></a>.</em>
</p>

---

## Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Architecture and workflow](#architecture-and-workflow)
- [Repository structure](#repository-structure)
- [Component navigation](#component-navigation)
- [Components explained](#components-explained)
- [Algorithms and data structures](#algorithms-and-data-structures)
- [Visualizations](#visualizations)
- [Getting started](#getting-started)
- [Concepts demonstrated](#concepts-demonstrated)
- [Known limitations](#known-limitations)
- [Team](#team)
- [Attribution and academic context](#attribution-and-academic-context)

---

## Overview

### Problem and motivation

A social network is a graph: people are nodes and friendships are edges. Many practical questions about such networks are graph questions:

- **Connectivity:** is everyone reachable from everyone else, and how far apart are they?
- **Influence:** which users are the most important, and by what definition of "important"?
- **Communities:** which groups of users are much more tightly connected to each other than to everyone else?
- **Link prediction:** which two users who are not yet friends are most likely to become friends? This is the idea behind "People You May Know".

### Objectives

The team implemented the core algorithms for each question in Python, mostly from scratch on top of NetworkX's graph container. They ran them on a real social network and compared them on **output quality** and **measured runtime against theoretical complexity**.

### Existing features

- Shared loader that merges the 10 SNAP ego networks into one undirected NetworkX graph ([`graph.py`](graph.py)).
- Connected components via **BFS**, **DFS** and **Union-Find** (by rank and by size, both with path compression).
- Network statistics as the graph grows from 1 to 10 ego networks: density, degree, clustering, components, estimated diameter and average path length.
- **Degree, closeness, betweenness and eigenvector centrality**, plus their correlations and runtime scaling.
- **Girvan-Newman, Louvain and Leiden** community detection, with modularity, community-size and runtime comparisons.
- Friend recommendation with **Common Neighbors, Jaccard, Adamic-Adar, Resource Allocation and Preferential Attachment**. These are scored with precision, recall, F1, ROC-AUC and MAP on held-out edges.
- **Node2Vec** embeddings (the team's documented bonus component) compared against the heuristics.
- Per-component written analyses, CSV results and plots, plus a full project report.

---

## Dataset

| Property | Value |
|---|---|
| Name | Social circles: Facebook (`ego-Facebook`) |
| Source | Stanford SNAP: <https://snap.stanford.edu/data/ego-Facebook.html> |
| Citation | J. McAuley and J. Leskovec. *Learning to Discover Social Circles in Ego Networks.* NIPS, 2012. |
| Contents | 10 ego networks ([`dataset/`](dataset/)): `.edges`, `.feat`, `.egofeat`, `.featnames`, `.circles` per ego user |
| Privacy | Anonymised by SNAP (user IDs replaced; feature meanings obscured) |

An **ego network** is one user (the *ego*) plus all of their friends (*alters*) and the friendships among those friends.

**How the graph is built** ([`graph.py`](graph.py)): `create_complete_graph()` reads the `.edges` files in alphabetical filename order (`0, 107, 1684, 1912, 3437, 348, 3980, 414, 686, 698`). It adds every alter-alter edge, then links each ego to all of its alters. Its `num_files` argument loads only the first *k* files, which is how the scaling experiments grow the graph. Circles and features are loaded but no analysis uses them.

| Graph | Nodes | Edges | Notes |
|---|---|---|---|
| SNAP published statistics (combined egonets) | 4,039 | 88,234 | from the SNAP dataset page |
| Merged graph from `graph.py` (10 files) | 4,039 | 88,234 | verified by loading; matches SNAP |
| Ego network `0` only (`num_files=1`) | 348 | 2,866 | used for community detection and Node2Vec tuning |

Properties of the merged graph, as recorded in [`D_Connectivity_Analysis.csv`](3.1.1cca/results/analysis/D_Connectivity_Analysis.csv):

- Undirected, unweighted, one connected component.
- Average degree 43.69, density 0.0108, average clustering coefficient 0.6055.
- Diameter ≈ 8 and average path length ≈ 3.74. Both are estimated from sampled BFS sources.

---

## Architecture and workflow

Every component imports the same loader and is otherwise independent. No component consumes another component's output.

```mermaid
flowchart LR
    D[("dataset/<br/>10 SNAP ego networks")] --> G["graph.py<br/>create_complete_graph()"]
    G --> C1["3.1.1cca<br/>Connectivity: BFS · DFS · Union-Find"]
    G --> C2["3.1.2ca<br/>Centrality: degree · closeness · betweenness · eigenvector"]
    G --> C3["3.2cd<br/>Communities: Girvan-Newman · Louvain · Leiden"]
    G --> C4["3.4frs<br/>Link prediction: 5 heuristics + Node2Vec"]
    G --> V["visualize.py<br/>whole-network figure"]
    C1 & C2 & C3 & C4 --> R["results/ in each folder<br/>CSV · PNG · analysis.md"]
```

Each component follows the same pattern: algorithm modules (one file per algorithm, each runnable on its own), an `analysis.py` that runs the experiments and writes `results/`, and an `analysis.md` that interprets the results.

---

## Repository structure

```
.
├── readme.md                     # This overview
├── report.md / report.pdf        # Full project report (authoritative detailed write-up)
├── aad.js_2.pdf                  # Original project proposal
├── graph.py                      # Shared dataset loader → NetworkX graph
├── visualize.py                  # Whole-network visualization
├── complete_facebook_network.png # Output of visualize.py
├── requirements.txt
├── dataset/                      # SNAP Facebook ego networks (10 egos × 5 files)
├── 3.1.1cca/                     # Connectivity (BFS, DFS, Union-Find)
│   └── results/{analysis,data,plots}/
├── 3.1.2ca/                      # Centrality analysis
│   └── results/
├── 3.2cd/                        # Community detection
│   └── results/
└── 3.4frs/                       # Friend recommendation / link prediction (+ Node2Vec)
    └── results/
```

---

## Component navigation

| Component | Purpose | Techniques used | Implementation | Results |
|---|---|---|---|---|
| Graph construction | Merge ego networks into one graph | Adjacency-list graph (NetworkX), file parsing | [`graph.py`](graph.py) | [Dataset](#dataset) |
| Connectivity & network statistics | Find components; measure traversal cost and growth of network metrics | BFS, DFS, Union-Find (rank/size + path compression) | [`3.1.1cca/`](3.1.1cca/): [`bfs.py`](3.1.1cca/bfs.py), [`dfs.py`](3.1.1cca/dfs.py), [`ufa_by_rank.py`](3.1.1cca/ufa_by_rank.py), [`ufa_by_size.py`](3.1.1cca/ufa_by_size.py), [`analysis.py`](3.1.1cca/analysis.py) | [`analysis.md`](3.1.1cca/analysis.md), [`results/`](3.1.1cca/results/) |
| Centrality | Rank users by importance | Degree, closeness (BFS), betweenness (Brandes), eigenvector (power iteration) | [`3.1.2ca/`](3.1.2ca/): [`dc.py`](3.1.2ca/dc.py), [`cc.py`](3.1.2ca/cc.py), [`bc.py`](3.1.2ca/bc.py), [`ec.py`](3.1.2ca/ec.py), [`analysis.py`](3.1.2ca/analysis.py), [`scalability_analysis.py`](3.1.2ca/scalability_analysis.py) | [`analysis.md`](3.1.2ca/analysis.md), [`results/`](3.1.2ca/results/) |
| Community detection | Find tightly-knit friend groups | Girvan-Newman, Louvain, Leiden; modularity | [`3.2cd/`](3.2cd/): [`gn.py`](3.2cd/gn.py), [`lm.py`](3.2cd/lm.py), [`la.py`](3.2cd/la.py), [`analysis.py`](3.2cd/analysis.py) | [`analysis.md`](3.2cd/analysis.md), [`results/`](3.2cd/results/) |
| Friend recommendation | Predict missing friendships | Common Neighbors, Jaccard, Adamic-Adar, Resource Allocation, Preferential Attachment | [`3.4frs/`](3.4frs/): [`cm.py`](3.4frs/cm.py), [`jc.py`](3.4frs/jc.py), [`aa.py`](3.4frs/aa.py), [`ra.py`](3.4frs/ra.py), [`pa.py`](3.4frs/pa.py), [`analysis.py`](3.4frs/analysis.py) | [`analysis.md`](3.4frs/analysis.md), [`results/`](3.4frs/results/) |
| Node2Vec (bonus) | Embedding-based link prediction baseline | Biased 2nd-order random walks, alias sampling, Word2Vec skip-gram (gensim) | [`3.4frs/nv.py`](3.4frs/nv.py), [`3.4frs/nv_analysis.py`](3.4frs/nv_analysis.py) | [`nv_analysis.md`](3.4frs/nv_analysis.md), [`results/`](3.4frs/results/) |
| Network visualization | Show the whole network's structure | Spring layout, colour by ego network, size by degree | [`visualize.py`](visualize.py) | [`complete_facebook_network.png`](complete_facebook_network.png) |

---

## Components explained

The numbers below are short highlights. The linked result files and the [project report](report.md) are the authoritative sources for detailed tables and discussion.

### 1. Graph traversal and connectivity: [`3.1.1cca/`](3.1.1cca/)

**Question:** Is the network one connected piece? How expensive is it to discover that, and how do network statistics change as more ego networks are merged?

**Why it matters:** Connected components show whether information can spread between any two users. Traversal is also the building block for most other graph algorithms, including closeness, betweenness and Girvan-Newman.

**How it works:**

- [`bfs.py`](3.1.1cca/bfs.py) uses a queue (`deque`) and [`dfs.py`](3.1.1cca/dfs.py) uses an explicit stack (iterative, not recursive). Both expand from a start node and mark nodes in a `visited` set, returning that node's component.
- The Union-Find variants ([`ufa_by_rank.py`](3.1.1cca/ufa_by_rank.py), [`ufa_by_size.py`](3.1.1cca/ufa_by_size.py)) scan the edge list once and merge the sets of the two endpoints of each edge. They use union by rank or by size, plus path compression.
- [`analysis.py`](3.1.1cca/analysis.py) runs four experiments:
  - **A:** BFS/DFS time from 100 random start nodes.
  - **B:** runtime as the graph grows from 1 to 10 files.
  - **C:** original vs shuffled neighbour/edge order.
  - **D:** density, clustering, component count, giant-component coverage and estimated diameter/path length at each size.

**Findings:**

- The merged network is a single component. Only the 7-file intermediate graph has two components (98.39% giant-component coverage).
- BFS and DFS traverse the full graph in ≈19 ms (single runs). Their runtime grows roughly linearly with V + E.
- Union-Find took ≈65 ms on the full graph.
- Shuffling the input order changed BFS/DFS time by under 1 ms. Union-Find was ≈14% slower on a shuffled edge list.
- Start-node choice: BFS times varied little (coefficient of variation 5.3%); DFS varied more (34.6%).

Results: [`analysis.md`](3.1.1cca/analysis.md) · [experiment summary CSVs](3.1.1cca/results/analysis/) · [raw timing data](3.1.1cca/results/data/) · [plots](3.1.1cca/results/plots/)

### 2. Centrality analysis: [`3.1.2ca/`](3.1.2ca/)

**Question:** Who are the most important users, under four different definitions of importance?

**Why it matters:** Each centrality measure answers a different question:

- **Degree:** who has the most friends.
- **Closeness:** who can reach everyone in the fewest hops.
- **Betweenness:** who sits on the shortest paths between others, i.e. a "bridge" or broker.
- **Eigenvector:** who is connected to other well-connected users.

**How it works:**

- [`dc.py`](3.1.2ca/dc.py) computes normalised degree.
- [`cc.py`](3.1.2ca/cc.py) runs a BFS from every node and applies Wasserman-Faust normalisation for disconnected graphs.
- [`bc.py`](3.1.2ca/bc.py) implements **Brandes' algorithm**: BFS from each source, then back-propagation of dependency scores.
- [`ec.py`](3.1.2ca/ec.py) uses **power iteration** (up to 100 iterations, tolerance 1e-6).
- [`analysis.py`](3.1.2ca/analysis.py) computes all four measures on the full graph, plus their correlations and the top-20 nodes.
- [`scalability_analysis.py`](3.1.2ca/scalability_analysis.py) times each measure at 1–10 files.

**Findings:**

- Ego user **107** ranks first by degree (0.259), closeness (0.460) and betweenness (0.481). The eigenvector leader is node **1912** (≈0.095).
- Degree correlates moderately with eigenvector (0.573) and betweenness (0.452) centrality. Closeness and eigenvector centrality are essentially uncorrelated (−0.079).
- Full-graph runtime: betweenness ≈76 s, closeness ≈27 s, eigenvector ≈0.65 s, degree ≈1 ms.

Results: [`analysis.md`](3.1.2ca/analysis.md) · [`scalability_results.csv`](3.1.2ca/results/scalability_results.csv) · [plots](3.1.2ca/results/)

### 3. Community detection: [`3.2cd/`](3.2cd/)

**Question:** Can the network be split into groups whose members are densely connected to each other but sparsely connected to the rest?

**Why it matters:** Communities correspond to real social circles such as classmates, family or colleagues. They are useful for targeting, recommendation and understanding how information spreads.

**How it works:**

- **Modularity** scores a partition by comparing the number of edges inside communities with the number expected at random.
- **Girvan-Newman** ([`gn.py`](3.2cd/gn.py)) is divisive. It repeatedly computes edge betweenness and removes the highest-betweenness edge, so bridges get cut first.
- **Louvain** ([`lm.py`](3.2cd/lm.py)) is greedy. It moves nodes into the neighbouring community with the best modularity gain, then aggregates communities into super-nodes.
- **Leiden** ([`la.py`](3.2cd/la.py)) adds a refinement step that keeps communities internally connected. It uses a seeded random node order.
- [`analysis.py`](3.2cd/analysis.py) compares modularity trajectories, community sizes, a side-by-side visualization and runtime on ego network 0 (348 nodes). It also runs a runtime-vs-complexity benchmark on random Erdős–Rényi graphs.

**Findings (ego network 0):**

- **Louvain** reached the highest modularity (≈0.41, 30 communities).
- **Leiden** settled around ≈0.22 and produced many small communities.
- **Girvan-Newman**, limited to a few edge-removal iterations, mostly peeled off single nodes. Its largest group still held 94–99% of nodes.
- In this implementation, Leiden was the slowest of the three on the 348-node graph.

Results: [`analysis.md`](3.2cd/analysis.md) · [plots](3.2cd/results/)

### 4. Friend recommendation / link prediction: [`3.4frs/`](3.4frs/)

**Question:** Given the current network, which non-friends are most likely to be friends?

**Why it matters:** This is the core of friend suggestions. All five heuristics use only the graph's structure. Most are built on the idea that two people with many mutual friends are likely to know each other.

**How it works:** Each heuristic module provides a pair score and a `recommend_friends(G, node, top_k)` function. That function scores every non-neighbour of `node` and returns the top *k*. The five scores are:

| Heuristic | Score for pair (u, v) |
|---|---|
| Common Neighbors ([`cm.py`](3.4frs/cm.py)) | number of mutual friends |
| Jaccard ([`jc.py`](3.4frs/jc.py)) | mutual friends ÷ union of friends |
| Adamic-Adar ([`aa.py`](3.4frs/aa.py)) | mutual friends, each weighted by 1 / log(degree) |
| Resource Allocation ([`ra.py`](3.4frs/ra.py)) | mutual friends, each weighted by 1 / degree |
| Preferential Attachment ([`pa.py`](3.4frs/pa.py)) | degree(u) × degree(v) |

**Evaluation** ([`analysis.py`](3.4frs/analysis.py)):

- 20% of edges are hidden as the test set (random split, seed 92). An equal number of random non-edges serve as negatives.
- Top-10 recommendations are generated for 50 sampled nodes and compared with the hidden edges using precision, recall and F1.
- ROC-AUC is computed on 100 positive and 100 negative pairs. MAP is computed per sampled node.
- The whole evaluation is repeated for graphs of 1 to 10 files, with runtime and memory recorded.

**Node2Vec (bonus):** [`nv.py`](3.4frs/nv.py) generates biased random walks. The return parameter *p* and in-out parameter *q* control the walk, with alias-table sampling. The walks train a gensim Word2Vec skip-gram model, and candidates are then ranked using the learned node embeddings. [`nv_analysis.py`](3.4frs/nv_analysis.py) sweeps the hyperparameters and compares Node2Vec with the heuristics.

**Findings:**

- Averaged over the 10 graph sizes, **Resource Allocation** has the best F1 (0.0425), then Adamic-Adar (0.0418), Common Neighbors (0.0406), Jaccard (0.0382) and Preferential Attachment (0.0172).
- Mean ROC-AUC is 0.97–0.99 for the four neighbourhood methods but 0.84 for Preferential Attachment.
- Absolute F1 is low mainly because recall is measured against all held-out edges, while recommendations are made for only 50 nodes. On the full graph, precision@10 for the four neighbourhood methods is ≈0.30–0.33.
- **Node2Vec:**
  - Its best F1 in the sweep (0.160, with p=0.7, q=2.0, 20 walks of length 120) was measured on **ego network 0 only**.
  - On the full graph it scored F1 ≈0.013–0.014, slightly below the heuristics (≈0.016–0.017).
  - It took ≈150–210 s, against ≈1–2 s for the heuristics.

Results: [`analysis.md`](3.4frs/analysis.md) · [`nv_analysis.md`](3.4frs/nv_analysis.md) · [`comprehensive_analysis.csv`](3.4frs/results/comprehensive_analysis.csv) · [`nv_vs_heuristics.csv`](3.4frs/results/nv_vs_heuristics.csv) · [plots](3.4frs/results/)

---

## Algorithms and data structures

Complexities are listed where they follow directly from the implementation (V = nodes, E = edges, d = average degree).

| Algorithm | Key data structures | Time complexity |
|---|---|---|
| BFS / DFS (iterative) | adjacency lists, `deque` queue / list stack, `set` visited | O(V + E) per component |
| Union-Find (by rank / by size) | `dict` parent + rank/size, path compression | O(E · α(V)) amortised |
| Degree centrality | degree lookup | O(V) |
| Closeness centrality | BFS from every node | O(V · (V + E)) |
| Betweenness centrality (Brandes) | BFS, stack, predecessor lists, dependency accumulation | O(V · E) |
| Eigenvector centrality | power iteration over adjacency | O(k · E), k ≤ 100 iterations |
| Girvan-Newman | edge betweenness recomputed after every removal | O(V · E) per removal |
| Louvain / Leiden | node → community maps, modularity-gain updates | heuristic; see [report](report.md) |
| Link-prediction heuristics | neighbour `set` intersections/unions | O(V · d) per recommendation query (scores every candidate) |
| Node2Vec | alias tables for biased walks, Word2Vec embeddings | dominated by walk generation and Word2Vec training |

---

## Visualizations

Every figure lives next to the component that produces it:

- **Whole network:** [`complete_facebook_network.png`](complete_facebook_network.png) shows all 4,039 nodes and 88,234 edges, coloured by ego network and sized by degree.
- **Connectivity:**
  - [complexity grids and order-invariance bars](3.1.1cca/results/plots/) for each algorithm, e.g. [`bfs/B_Complexity_Grid.png`](3.1.1cca/results/plots/bfs/B_Complexity_Grid.png) and [`ufa_rank/C_Order_Invariance.png`](3.1.1cca/results/plots/ufa_rank/C_Order_Invariance.png).
  - start-node invariance plots and 10 network-metric evolution plots (`Metric_*.png`).
- **Centrality:** [correlation heatmap](3.1.2ca/results/correlation_heatmap.png), [score distributions](3.1.2ca/results/centrality_distributions.png), [top-20 nodes](3.1.2ca/results/top_nodes_comparison.png) and [scalability plots](3.1.2ca/results/scalability_vs_complexity.png).
- **Communities:** [side-by-side community structure](3.2cd/results/community_structure_visualisation.png), [size distribution](3.2cd/results/community_size_distribution.png), [modularity trajectories](3.2cd/results/modularity_scores_comparison.png), [runtime](3.2cd/results/runtime_performance_analysis.png) and [complexity benchmark](3.2cd/results/final_benchmark_plot.png).
- **Link prediction:** [metrics vs graph size](3.4frs/results/performance_metrics_vs_size.png), [scalability](3.4frs/results/scalability_analysis.png), [theoretical vs actual complexity](3.4frs/results/theoretical_vs_actual_complexity.png) and Node2Vec [vs heuristics](3.4frs/results/nv_vs_heuristics.png), [hyperparameters](3.4frs/results/nv_hyperparameter_pq.png) and [scalability](3.4frs/results/nv_scalability.png).

<p align="center">
  <img src="3.2cd/results/community_structure_visualisation.png" alt="Girvan-Newman, Louvain and Leiden communities on ego network 0" width="900">
  <br><em>Communities found on ego network 0 by each algorithm. All three panels share one layout; the 10 largest communities per algorithm are coloured and smaller ones are grey.</em>
</p>

---

## Getting started

### Prerequisites

- Python 3 with `pip`. The project does not pin a Python version or package versions.
- The figures were last regenerated with NetworkX 3.x and Matplotlib 3.x.

### Installation

```bash
git clone https://github.com/jainam0210/Social-Network-Analysis.git   # or the original: https://github.com/sanyamseac/aad
cd Social-Network-Analysis
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies (from [`requirements.txt`](requirements.txt)):

- `networkx`: graph container.
- `numpy`, `pandas`: numerical work and tables.
- `matplotlib`, `seaborn`: plots.
- `scikit-learn`: ROC-AUC.
- `gensim`: Node2Vec's Word2Vec.
- `tqdm`: progress bars.
- `questionary`: interactive prompts in the single-algorithm scripts.
- `psutil`: memory measurement.

### Dataset

The SNAP files are already included in [`dataset/`](dataset/). To fetch them again, download `facebook.tar.gz` from the [SNAP dataset page](https://snap.stanford.edu/data/ego-Facebook.html) and place the per-ego files (`<id>.edges`, `.feat`, `.egofeat`, `.featnames`, `.circles`) directly in `dataset/`.

### Running the analyses

Each component's `analysis.py` re-runs its experiments and **overwrites** that folder's `results/`. Runtimes vary by machine, so timing results will differ from the committed ones.

```bash
python 3.1.1cca/analysis.py              # connectivity: experiments A–D
python 3.1.2ca/analysis.py               # centrality on the full graph (betweenness takes ~1–2 min)
python 3.1.2ca/scalability_analysis.py   # centrality runtime vs graph size
python 3.2cd/analysis.py                 # community detection
python 3.4frs/analysis.py                # heuristic link prediction
python 3.4frs/nv_analysis.py             # Node2Vec (slow: minutes per configuration)
```

The individual algorithm files (e.g. `3.1.1cca/bfs.py`, `3.4frs/cm.py`) are interactive demos that prompt for a graph size or a node ID.

### Reproducing the visualizations

| Figure(s) | Command | Notes |
|---|---|---|
| `complete_facebook_network.png` | `python visualize.py` (from the repo root) | Deterministic layout (seed 42), ≈30 s. See [limitations](#known-limitations) about the final save step. |
| `3.1.1cca/results/plots/*/B_Complexity_Grid.png`, `*/C_Order_Invariance.png` | `python 3.1.1cca/analysis.py --replot` | Redraws from the saved CSVs in `results/analysis/` and re-runs no timing. |
| `3.2cd/results/*.png` | `python 3.2cd/analysis.py` | Re-runs the community algorithms (Leiden is seeded) and the runtime benchmarks. |
| Other figures | the component's `analysis.py` | Regenerated together with fresh experiment results. |

---

## Concepts demonstrated

- Graph representation with adjacency lists and building a graph from raw edge files.
- Traversal (BFS/DFS), and the disjoint-set structure with union by rank/size and path compression.
- All-pairs shortest-path-based measures (closeness, Brandes betweenness) and spectral importance (power iteration).
- Modularity optimisation (Louvain/Leiden) vs divisive edge-betweenness clustering (Girvan-Newman).
- Link prediction as a ranking problem: held-out edge evaluation, negative sampling, precision/recall/F1, ROC-AUC, MAP.
- Empirical complexity validation: measured runtime compared with theoretical cost as the input grows.
- Speed vs quality trade-offs, from Union-Find vs BFS through to Node2Vec vs simple heuristics.

---

## Known limitations

- **Small data:** a single small social graph (4,039 nodes). Community detection and Node2Vec tuning use only ego network 0 (348 nodes), so their conclusions may not transfer to the full graph.
- **Noisy timing:** runtimes are mostly single wall-clock runs and depend on the machine.
- **Estimated distances:** diameter and average path length are estimates from sampled BFS sources.
- **Evaluation design:**
  - Link-prediction recall and F1 compare top-10 recommendations for 50 sampled nodes against *all* held-out edges, which keeps absolute values low.
  - ROC-AUC uses 100 + 100 pairs.
- **Unused data:** circles (ground-truth social circles) and node features are loaded but not used by any analysis.
- **`visualize.py` save step:** after saving the figure, the script calls `nx.write_gpickle`, which was removed in NetworkX 3.0, so on current NetworkX it raises an error after the PNG is written.
- **Minor inconsistencies in the written analyses:**
  - [`3.1.2ca/analysis.md`](3.1.2ca/analysis.md) mentions "all positive correlations", but closeness and eigenvector centrality correlate at −0.079.
  - The [report](report.md)'s Node2Vec ROC-AUC (~0.99) refers to the full-graph runs, while its best F1 (0.1598) comes from the ego-network-0 sweep (ROC-AUC 0.84 there).
- `3.4frs/[IGNORE] csv_to_plot_hyperparam.py` is a helper script that the team marked as ignorable.

---

## Team

Team **aad.js**, as listed in the [project report](report.md#authors) and confirmed by the repository's commit history:

| Member | GitHub |
|---|---|
| Sanyam Gandhi | [@sanyamseac](https://github.com/sanyamseac) |
| Dhyey Thummar | [@dhyeythummar09](https://github.com/dhyeythummar09) |
| Jainam Modi | [@jainam0210](https://github.com/jainam0210) |
| Ayush Kanani | [@kayush1608](https://github.com/kayush1608) |
| Akshat Sharma | not linked |


---

## Attribution and academic context

- **Academic context:** an algorithms team project carried out at IIIT Hyderabad. 
- **Dataset:** Stanford SNAP *ego-Facebook*. Please cite J. McAuley and J. Leskovec, *Learning to Discover Social Circles in Ego Networks*, NIPS 2012, when using the data. SNAP's dataset page asks for this citation but does not state an explicit redistribution licence.
