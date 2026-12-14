import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go

st.set_page_config(page_title="Floyd–Warshall Network Lab", page_icon="🧭", layout="wide")

DEFAULT_EDGES = [
    ("Central Warehouse", "North Hub", 4),
    ("Central Warehouse", "East Hub", 7),
    ("Central Warehouse", "South Hub", 9),
    ("North Hub", "East Hub", 2),
    ("North Hub", "West Hub", 6),
    ("East Hub", "West Hub", 3),
    ("East Hub", "Airport Hub", 8),
    ("West Hub", "Airport Hub", 2),
    ("South Hub", "West Hub", 5),
    ("South Hub", "Airport Hub", 10),
]

def floyd_warshall(nodes, edges, directed=False, keep_steps=False):
    """Return distance matrix, next-hop matrix, and optional iteration snapshots."""
    n = len(nodes)
    idx = {name: i for i, name in enumerate(nodes)}
    dist = np.full((n, n), np.inf, dtype=float)
    nxt = [[None for _ in range(n)] for _ in range(n)]
    np.fill_diagonal(dist, 0.0)
    for u, v, w in edges:
        i, j = idx[u], idx[v]
        if w < dist[i, j]:
            dist[i, j] = float(w)
            nxt[i][j] = j
        if not directed:
            if w < dist[j, i]:
                dist[j, i] = float(w)
                nxt[j][i] = i
    snapshots = [dist.copy()] if keep_steps else []
    for k in range(n):
        for i in range(n):
            for j in range(n):
                candidate = dist[i, k] + dist[k, j]
                if candidate < dist[i, j]:
                    dist[i, j] = candidate
                    nxt[i][j] = nxt[i][k]
        if keep_steps:
            snapshots.append(dist.copy())
    negative_cycle = bool(np.any(np.diag(dist) < 0))
    return dist, nxt, snapshots, negative_cycle

def reconstruct_path(source, target, nodes, nxt):
    idx = {name: i for i, name in enumerate(nodes)}
    i, j = idx[source], idx[target]
    if nxt[i][j] is None:
        return None
    path = [source]
    limit = len(nodes) + 1
    while i != j and len(path) <= limit:
        i = nxt[i][j]
        if i is None:
            return None
        path.append(nodes[i])
    return path if i == j else None

def fmt(x):
    return "∞" if np.isinf(x) else f"{x:g}"

st.title("🧭 Floyd–Warshall: All-Pairs Shortest Path Lab")
st.markdown("**Practical case:** an urban logistics company wants the minimum travel cost between every pair of warehouses, distribution centres and delivery hubs.")
st.info("The application uses a weighted network. Edge weights represent generalized route cost (for example, travel time in minutes). The default network is illustrative, not live traffic data.")

with st.sidebar:
    st.header("Network configuration")
    directed = st.toggle("Directed network", value=False, help="Turn on for one-way roads or asymmetric route costs.")
    st.caption("Edit the road links below. Each row represents one connection.")
    default_df = pd.DataFrame(DEFAULT_EDGES, columns=["From", "To", "Cost"])
    edited = st.data_editor(default_df, num_rows="dynamic", use_container_width=True, key="edge_editor")
    st.caption("Costs must be numeric. Negative edges are allowed for algorithm demonstrations, but are not meaningful as travel times.")
    show_steps = st.checkbox("Store iteration snapshots", value=True)

valid_rows, errors = [], []
for r, row in edited.iterrows():
    u, v, w = str(row["From"]).strip(), str(row["To"]).strip(), row["Cost"]
    if not u or not v or u.lower() == "nan" or v.lower() == "nan":
        continue
    try:
        w = float(w)
        if not np.isfinite(w):
            raise ValueError()
        valid_rows.append((u, v, w))
    except Exception:
        errors.append(f"Row {r+1}: invalid cost.")
nodes = sorted({x for u, v, _ in valid_rows for x in (u, v)})
if errors:
    st.error(" ".join(errors))
if len(nodes) < 2 or not valid_rows:
    st.warning("Enter at least two locations and one valid connection.")
    st.stop()

dist, nxt, snapshots, neg_cycle = floyd_warshall(nodes, valid_rows, directed, show_steps)
if neg_cycle:
    st.error("Negative cycle detected. Shortest paths are undefined for affected pairs; interpret the distance matrix with caution.")
else:
    st.success(f"Computed shortest paths for {len(nodes)} locations ({len(nodes)**2} ordered origin–destination pairs).")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Network overview", "Distance matrix", "Route planner", "Algorithm explorer", "What-if analysis"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Locations", len(nodes))
    c2.metric("Connections", len(valid_rows))
    c3.metric("Ordered pairs", len(nodes)**2)
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(nodes)
    for u, v, w in valid_rows:
        G.add_edge(u, v, weight=w)
    pos = nx.spring_layout(G, seed=17)
    edge_x, edge_y = [], []
    for u, v in G.edges():
        edge_x += [pos[u][0], pos[v][0], None]
        edge_y += [pos[u][1], pos[v][1], None]
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1.5), hoverinfo="none")
    node_x = [pos[n][0] for n in nodes]
    node_y = [pos[n][1] for n in nodes]
    node_trace = go.Scatter(x=node_x, y=node_y, mode="markers+text", text=nodes, textposition="top center",
                            marker=dict(size=24, color="#3B82F6", line=dict(width=1, color="white")),
                            hovertemplate="%{text}<extra></extra>")
    fig = go.Figure([edge_trace, node_trace])
    labels = []
    for u, v, w in valid_rows:
        labels.append(f"{w:g}")
    # Edge-cost labels are placed at link midpoints.
    for (u, v, w) in valid_rows:
        xmid, ymid = (pos[u][0]+pos[v][0])/2, (pos[u][1]+pos[v][1])/2
        fig.add_annotation(x=xmid, y=ymid, text=f"{w:g}", showarrow=False, font=dict(size=11))
    fig.update_layout(height=520, showlegend=False, margin=dict(l=10,r=10,t=20,b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Edge labels show direct connection costs. The graph layout is for visual explanation and does not represent geographic coordinates.")

with tab2:
    matrix = pd.DataFrame([[fmt(dist[i,j]) for j in range(len(nodes))] for i in range(len(nodes))],
                          index=nodes, columns=nodes)
    st.subheader("All-pairs shortest-distance matrix")
    st.dataframe(matrix, use_container_width=True)
    st.download_button("Download distance matrix (CSV)", matrix.to_csv().encode("utf-8"),
                       file_name="all_pairs_shortest_distances.csv", mime="text/csv")
    st.caption("Rows are origins; columns are destinations. ∞ means no path exists.")

with tab3:
    left, right = st.columns(2)
    source = left.selectbox("Origin", nodes, index=0, key="route_source")
    target = right.selectbox("Destination", nodes, index=min(1, len(nodes)-1), key="route_target")
    i, j = nodes.index(source), nodes.index(target)
    if source == target:
        st.metric("Minimum cost", "0")
        st.write(f"The route begins and ends at **{source}**.")
    elif np.isinf(dist[i,j]):
        st.warning(f"No route exists from {source} to {target}.")
    else:
        path = reconstruct_path(source, target, nodes, nxt)
        st.metric("Minimum route cost", fmt(dist[i,j]))
        st.markdown(" ** → ** ".join(path) if path else "Path reconstruction unavailable.")
        legs = []
        for a, b in zip(path[:-1], path[1:]):
            candidates = [w for u,v,w in valid_rows if (u==a and v==b) or (not directed and u==b and v==a)]
            legs.append({"From": a, "To": b, "Direct cost": min(candidates) if candidates else None})
        st.dataframe(pd.DataFrame(legs), use_container_width=True)

with tab4:
    st.subheader("How the algorithm improves the matrix")
    st.write("At iteration k, the algorithm tests whether travelling from i to j through the intermediate node k is cheaper than the best route currently known.")
    if show_steps and snapshots:
        k = st.slider("Intermediate-node iteration", 0, len(nodes), 0,
                      help="0 is the initialized matrix; k=1 includes the first intermediate node.")
        snap = snapshots[k]
        snap_df = pd.DataFrame([[fmt(snap[i,j]) for j in range(len(nodes))] for i in range(len(nodes))],
                               index=nodes, columns=nodes)
        st.write(f"Matrix after allowing the first **{k}** intermediate node(s).")
        st.dataframe(snap_df, use_container_width=True)
        if k > 0:
            st.caption(f"Intermediate node introduced at the latest iteration: {nodes[k-1]}.")
    else:
        st.info("Enable 'Store iteration snapshots' in the sidebar to explore intermediate matrices.")
    st.code("for k in locations:\n    for i in locations:\n        for j in locations:\n            dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])", language="python")
    st.caption("Time complexity: O(V³). Space complexity: O(V²), excluding stored snapshots.")

with tab5:
    st.subheader("Road-link closure scenario")
    st.write("Temporarily remove one direct connection and recompute the all-pairs shortest paths.")
    options = [f"{u} ↔ {v} (cost {w:g})" for u,v,w in valid_rows]
    selected = st.selectbox("Connection to close", options)
    close_idx = options.index(selected)
    scenario_edges = valid_rows[:close_idx] + valid_rows[close_idx+1:]
    d2, n2, _, neg2 = floyd_warshall(nodes, scenario_edges, directed, False)
    base_reachable = np.isfinite(dist)
    scenario_reachable = np.isfinite(d2)
    newly_unreachable = int(np.sum(base_reachable & ~scenario_reachable))
    changed = int(np.sum(np.isfinite(dist) & np.isfinite(d2) & (d2 > dist)))
    a, b = st.columns(2)
    a.metric("Pairs newly disconnected", newly_unreachable)
    b.metric("Reachable pairs with higher cost", changed)
    scenario_df = pd.DataFrame([[fmt(d2[i,j]) for j in range(len(nodes))] for i in range(len(nodes))],
                               index=nodes, columns=nodes)
    st.dataframe(scenario_df, use_container_width=True)
    st.download_button("Download scenario matrix (CSV)", scenario_df.to_csv().encode("utf-8"),
                       file_name="road_closure_scenario.csv", mime="text/csv")

with st.expander("Interpretation, assumptions and limitations"):
    st.markdown("""
    - The model treats each connection cost as fixed and additive.
    - The undirected setting assumes equal cost in both directions; use directed mode for one-way or asymmetric links.
    - Floyd–Warshall handles negative edge weights, but a negative cycle makes shortest paths undefined.
    - The demonstration does not model congestion, time-dependent travel, vehicle capacity, or geographic distance.
    - For real operational deployment, validate the network data and use measured travel-time or monetary-cost estimates.
    """)
