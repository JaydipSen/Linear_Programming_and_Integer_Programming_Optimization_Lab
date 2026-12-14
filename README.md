# Floyd–Warshall: All-Pairs Shortest Path Lab

An interactive Streamlit teaching and decision-support demonstration of the Floyd–Warshall algorithm, using an urban logistics distribution network.

## Practical case
A logistics operator connects a central warehouse, regional hubs and delivery facilities. Each link has a generalized cost (for example, travel time in minutes). The application calculates the minimum cost between **every ordered origin–destination pair**, reconstructs selected routes, and evaluates a road-link closure scenario.

## Features
- Editable weighted network; directed and undirected modes.
- Interactive network visualization with direct-link costs.
- All-pairs shortest-distance matrix and CSV export.
- Origin–destination route reconstruction and leg breakdown.
- Iteration explorer showing the matrix after each intermediate node is introduced.
- Negative-cycle detection.
- What-if analysis for closing a network link.
- Explanations of assumptions, complexity and limitations.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from the repository.
3. Select `app.py` as the main file.
4. Deploy. Dependencies are listed in `requirements.txt`.

## Algorithm
Initialize `dist[i][j]` with direct edge costs, zero on the diagonal and infinity when no direct connection exists. Then consider each vertex `k` as an allowed intermediate vertex:

```python
for k in range(V):
    for i in range(V):
        for j in range(V):
            dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
```

Time complexity is **O(V³)** and distance-matrix space complexity is **O(V²)**. A negative diagonal entry after the algorithm indicates a negative cycle.

## Important assumptions
- Link costs are fixed and additive.
- In undirected mode, a connection has equal cost in both directions.
- Negative weights are supported mathematically, but negative cycles invalidate shortest-path interpretation.
- The sample network and costs are illustrative, not live road or traffic information.
- This is an educational decision-support prototype, not a production route-optimization system.

## Suggested GitHub topics
`floyd-warshall`, `all-pairs-shortest-path`, `shortest-path`, `graph-algorithms`, `networkx`, `streamlit`, `operations-research`, `logistics-optimization`, `network-analysis`, `python`
