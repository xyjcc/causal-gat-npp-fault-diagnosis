"""
Causal graph construction with PCMCI for NPP accident diagnosis.

This module builds accident-specific causal graphs from multivariate time-series
data of nuclear power plant (NPP) accidents. The pipeline is:

1. Load CSV samples grouped by accident type.
2. Extract an adaptive analysis window around the first anomaly (z-score based).
3. Rank variables with SHAP values from a random forest trained on
   anomaly-derived labels, and keep the top-K accident-driving variables.
4. Run PCMCI (Tigramite, ParCorr conditional-independence test) on each sample
   window and aggregate significant edges across files.
5. Keep edges that appear stably across subsamples, and plot the weighted
   causal graph (node size = SHAP importance).

This corresponds to the causal-graph construction stage of:
"Graph Attention Network for Nuclear Power Plant Fault Diagnosis Constrained
by State-Parameter Causal Graphs".

Note:
    Modify DATA_ROOT / ACCIDENT_TYPES below to point to your own dataset.
    Expected layout:
        DATA_ROOT/
            accident1/*.csv   (one CSV per transient, numeric columns only)
            accident2/*.csv
            ...

Author: Causal-GAT contributors
License: MIT
"""

import os
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestClassifier

from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr

warnings.filterwarnings('ignore')

# =====================================================================
# Configuration -- modify these to match your dataset
# =====================================================================
DATA_ROOT = r"D:\数据模型\初步诊断模型+初步诊断数据集\初步诊断模型数据"
ACCIDENT_TYPES = ["accident1", "accident2", "accident3", "accident4", "accident5"]
FILE_EXTENSION = "*.csv"
CSV_PARAMS = {'header': 0, 'encoding': 'utf-8', 'sep': ','}

# Column-name keywords (case-insensitive) recognised as time stamps;
# such columns are excluded from SHAP ranking and causal discovery.
TIME_KEYWORDS = ['time', 'timestamp', 'date', 'datetime']


def load_raw_data(data_root, accident_types, file_ext, csv_params):
    """Load all CSV samples from per-accident folders.

    Only numeric columns are retained; time columns (if numeric) are dropped
    later before SHAP / PCMCI analysis.

    Args:
        data_root: Root folder containing one sub-folder per accident type.
        accident_types: List of accident folder names; list index is the label.
        file_ext: Glob pattern for the data files (e.g. "*.csv").
        csv_params: Keyword arguments forwarded to ``pandas.read_csv``.

    Returns:
        (raw_data_list, labels, file_names):
        list of numeric DataFrames, integer labels, source file paths.
    """
    raw_data_list = []
    labels = []
    file_names = []

    print("=" * 50)
    print("Reading raw data files...")
    for label, accident_name in enumerate(accident_types):
        accident_dir = Path(data_root) / accident_name
        if not accident_dir.exists():
            print(f"Warning: folder {accident_dir} does not exist, skipped.")
            continue

        csv_files = list(accident_dir.glob(file_ext)) + list(accident_dir.glob("*.CSV"))
        csv_files = list(set(csv_files))
        if not csv_files:
            print(f"Warning: no CSV files found in {accident_name}, skipped.")
            continue

        print(f"\nProcessing accident type {label}: {accident_name} "
              f"({len(csv_files)} files found)")
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path, **csv_params)
                if df.empty:
                    print(f"  Skipped empty file: {file_path.name}")
                    continue
                # Keep numeric columns only (numeric time columns are dropped
                # later, before SHAP / causal analysis).
                df_numeric = df.select_dtypes(include=[np.number])
                if df_numeric.shape[1] == 0:
                    print(f"  File has no numeric columns, skipped: {file_path.name}")
                    continue
                raw_data_list.append(df_numeric)
                labels.append(label)
                file_names.append(str(file_path))
            except Exception as e:
                print(f"  Failed to read {file_path.name}: {e}")
                continue

    if len(raw_data_list) == 0:
        raise RuntimeError("No data were loaded; check the data path and file format.")
    print("\n" + "=" * 50)
    print(f"Loaded {len(raw_data_list)} sample files in total.")
    return raw_data_list, labels, file_names


def extract_adaptive_window(df, var_names, threshold=2.0, pre_buffer=50, post_buffer=20):
    """Extract an adaptive window around the first anomaly in a transient.

    The window starts before and ends after the z-score anomaly episode
    (|z| > 1 around the first sample with |z| > ``threshold``).

    Args:
        df: DataFrame of the transient (rows = time, columns = variables).
        var_names: Variable names (kept for API compatibility; unused).
        threshold: z-score threshold marking the first anomaly point.
        pre_buffer / post_buffer: Extra samples kept before / after the episode.

    Returns:
        DataFrame restricted to the adaptive window (first 100 rows if no
        anomaly is detected).
    """
    data = df.values
    mean = np.nanmean(data, axis=0)
    std = np.nanstd(data, axis=0)
    z_scores = (data - mean) / std

    # Locate the first anomaly point.
    anomaly_indices = np.where(np.abs(z_scores) > threshold)
    if len(anomaly_indices[0]) == 0:
        print("No obvious anomaly detected; using the default window.")
        return df.iloc[:100]

    t0 = anomaly_indices[0][0]

    # Walk backwards / forwards to the boundaries of the anomaly episode.
    start = t0
    while start > 0 and np.any(np.abs(z_scores[start]) > 1):
        start -= 1

    end = t0
    while end < len(df) - 1 and np.any(np.abs(z_scores[end]) > 1):
        end += 1

    start = max(0, start - pre_buffer)
    end = min(len(df), end + post_buffer)

    print(f"Adaptive window: [{start}, {end}]")
    return df.iloc[start:end]


def shap_feature_selection(df, top_k=10, threshold=2.0):
    """Rank variables by SHAP importance for anomaly detection.

    Anomaly labels are derived from row-wise max z-scores; a random forest is
    trained on those labels and a TreeExplainer computes SHAP values. If the
    labels are degenerate (all zero / all one), the function falls back to
    ranking by variance.

    Args:
        df: DataFrame of concatenated sample windows (numeric, no time column).
        top_k: Number of top-ranked variables to return.
        threshold: z-score threshold used to construct anomaly labels.

    Returns:
        (selected_features, importance_dict) on the SHAP branch, or just
        (selected_features) as a list on the degenerate variance branch.
        Callers must handle both return shapes.
    """
    print("\nRunning SHAP feature selection...")

    X = df.values

    # ===== Construct anomaly labels =====
    mean = np.nanmean(X, axis=0)
    std = np.nanstd(X, axis=0)
    z_scores = (X - mean) / std
    y = (np.max(np.abs(z_scores), axis=1) > threshold).astype(int)

    # Fallback when labels carry no information.
    if np.all(y == 0) or np.all(y == 1):
        print("Anomaly labels are not informative; falling back to variance ranking.")
        variances = np.var(X, axis=0)
        feature_names = df.columns.tolist()
        sorted_features = sorted(zip(feature_names, variances),
                                 key=lambda x: x[1], reverse=True)
        return [f[0] for f in sorted_features[:top_k]]

    # ===== Train surrogate model =====
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)

    # ===== SHAP explanation =====
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_array = shap_values[1]
    else:
        shap_array = shap_values

    shap_array = np.array(shap_array)

    # Normalise shapes:
    #   (n_samples, n_features)            -> as is
    #   (n_samples, n_features, n_classes) -> keep the anomaly class (1)
    if shap_array.ndim == 3:
        shap_array = shap_array[:, :, 1]

    # Now expected shape: (n_samples, n_features).
    shap_importance = np.mean(np.abs(shap_array), axis=0)
    shap_importance = np.ravel(shap_importance)

    feature_names = df.columns.tolist()
    importance_dict = dict(zip(feature_names, shap_importance))

    sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    selected_features = [f[0] for f in sorted_features[:top_k]]

    print("Selected anomaly-driving variables:", selected_features)

    return selected_features, importance_dict


def run_pcmci_analysis(raw_data_list, var_names, tau_max=3):
    """Run PCMCI on a list of sample windows and collect significant edges.

    Uses the ParCorr conditional-independence test with ``pc_alpha=0.05``.
    For each ordered variable pair (i, j), the lag in ``[1, tau_max]`` with the
    largest significant |val_matrix| is reported.

    Args:
        raw_data_list: List of DataFrames; the first one is used for analysis.
        var_names: Names of the variables (columns of the DataFrame).
        tau_max: Maximum time lag considered by PCMCI.

    Returns:
        Tigramite results dict, extended with ``causal_edges``:
        list of (cause, effect, best_lag, |val|) tuples.
    """
    print("\nRunning PCMCI causal analysis...")

    df = raw_data_list[0]
    data = df.values

    dataframe = pp.DataFrame(data, var_names=var_names)
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=ParCorr())

    results = pcmci.run_pcmci(tau_max=tau_max, pc_alpha=0.05)

    val_matrix = results['val_matrix']
    p_matrix = results['p_matrix']

    print("\nSignificant causal links (best lag):")
    causal_edges = []

    for i in range(val_matrix.shape[0]):
        for j in range(val_matrix.shape[1]):
            if i == j:
                continue
            best_tau = None
            best_val = 0

            for tau in range(1, tau_max + 1):
                if p_matrix[i, j, tau] < 0.05:
                    if abs(val_matrix[i, j, tau]) > best_val:
                        best_val = abs(val_matrix[i, j, tau])
                        best_tau = tau

            if best_tau is not None:
                edge = (var_names[j], var_names[i], best_tau, best_val)
                causal_edges.append(edge)
                print(f"{edge[0]} -> {edge[1]} (lag={edge[2]}, strength={edge[3]:.3f})")

    results['causal_edges'] = causal_edges
    return results


def plot_stable_graph(stable_edges, edge_stats=None, node_importance=None,
                      all_nodes=None, total_samples=None,
                      save_path="loca_causal_graph.png"):
    """Plot the stable causal graph with edge stability and SHAP node sizes.

    Edge width encodes how many subsamples support the edge; edges supported
    by >= 20% of subsamples are annotated with ``avg_lag/support_ratio``.
    Node size encodes SHAP importance (when available).

    Args:
        stable_edges: List of (cause, effect) node-name tuples.
        edge_stats: Optional dict (u, v) -> {"count": int, "lags": list}.
        node_importance: Optional dict node -> SHAP importance.
        all_nodes: All node names to include in the graph (required).
        total_samples: Total number of subsamples (for support ratio).
        save_path: Output PNG path.
    """
    if all_nodes is None:
        print("Missing node information; skip plotting.")
        return

    G = nx.DiGraph()

    # Add every node so isolated variables remain visible.
    for n in all_nodes:
        G.add_node(n)

    weights = []
    edge_labels = {}

    for u, v in stable_edges:
        G.add_edge(u, v)

        if edge_stats is not None:
            count = edge_stats[(u, v)]["count"]
            lags = edge_stats[(u, v)]["lags"]
            avg_lag = int(np.round(np.mean(lags)))
            ratio = count / total_samples if total_samples else 0

            weights.append(count)
            # Annotate only reasonably stable edges to reduce clutter.
            if ratio >= 0.2:
                edge_labels[(u, v)] = f"{avg_lag}/{ratio:.2f}"
        else:
            weights.append(1)

    # Edge width scales with support count.
    if len(weights) > 0:
        max_w = max(weights)
        widths = [w / max_w * 5 for w in weights]
    else:
        widths = []

    # Node size scales with SHAP importance.
    node_sizes = []
    if node_importance is not None:
        max_imp = max(node_importance.values())
        for n in G.nodes():
            val = node_importance.get(n, 0.01)
            node_sizes.append((val / max_imp) * 6000 + 300)
    else:
        node_sizes = [1500 for _ in G.nodes()]

    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(G, k=1.8, seed=42)

    nx.draw_networkx_nodes(G, pos, node_size=node_sizes,
                           node_color='lightblue', alpha=0.9)

    nx.draw_networkx_edges(
        G, pos,
        arrows=True,
        arrowstyle='-|>',
        arrowsize=30,
        width=widths,
        edge_color='black',
        connectionstyle='arc3,rad=0.15',
        node_size=node_sizes,
        min_source_margin=25,
        min_target_margin=25
    )
    nx.draw_networkx_labels(G, pos, font_size=9)
    nx.draw_networkx_edge_labels(
        G, pos,
        edge_labels=edge_labels,
        font_size=8,
        label_pos=0.6,
        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none')
    )

    plt.title("Causal Graph (edge support + SHAP node size)", fontsize=14)
    plt.axis('off')

    plt.savefig(save_path, dpi=200)
    plt.close()

    print(f"Stable causal graph saved to: {save_path}")


def analyze_accident(target_accident, raw_data_list, labels):
    """Full analysis pipeline for one accident type.

    Pipeline: global SHAP variable ranking -> per-file adaptive windows ->
    per-file PCMCI -> cross-file stability filtering -> weighted graph plot.

    Args:
        target_accident: Integer label of the accident type to analyse.
        raw_data_list: All loaded sample DataFrames (all accident types).
        labels: Integer labels aligned with ``raw_data_list``.

    Returns:
        Dict with selected variables, edge statistics and stable edges,
        or None when the accident type has no usable data.
    """
    accident_name = (ACCIDENT_TYPES[target_accident]
                     if target_accident < len(ACCIDENT_TYPES)
                     else f"accident{target_accident + 1}")

    print("\n" + "#" * 60)
    print(f"# Analysing: {accident_name} (label={target_accident})")
    print("#" * 60)

    indices = [i for i, l in enumerate(labels) if l == target_accident]
    if not indices:
        print(f"No data files found for {accident_name}, skipped.")
        return None

    dfs = [raw_data_list[i] for i in indices]

    print(f"\nCurrent accident type: {accident_name}")
    print(f"Using {len(dfs)} files (file-by-file analysis)")

    var_names = dfs[0].columns.tolist()

    # ===== Global SHAP variable ranking =====
    print("\n===== Global SHAP variable selection =====")
    sample_windows = []

    # Use up to the first 100 files for the SHAP ranking.
    for d in dfs[:100]:
        var_names_local = d.columns.tolist()
        window = extract_adaptive_window(d, var_names_local)
        if len(window) > 30:
            sample_windows.append(window)

    if len(sample_windows) == 0:
        print(f"No data available for SHAP analysis in {accident_name}, skipped.")
        return None

    combined_df = pd.concat(sample_windows, ignore_index=True)

    # Drop time columns so timestamps are never treated as causal variables.
    time_cols_to_drop = [col for col in combined_df.columns
                         if any(kw in col.lower() for kw in TIME_KEYWORDS)]
    if time_cols_to_drop:
        combined_df = combined_df.drop(columns=time_cols_to_drop)
        print(f"Removed time columns (excluded from SHAP and causal analysis): "
              f"{time_cols_to_drop}")
    else:
        print("No time column detected; continuing.")

    shap_result = shap_feature_selection(combined_df, top_k=10)

    # Handle the degenerate branch that returns only a list.
    if isinstance(shap_result, tuple):
        global_selected, importance_dict = shap_result
    else:
        global_selected = shap_result
        importance_dict = None

    print("Globally selected variables:", global_selected)

    # ===== Per-file subsamples =====
    sub_dfs = []
    for d in dfs:
        # Adaptive window, restricted to the globally selected variables.
        window = extract_adaptive_window(d, global_selected)
        window = window[global_selected].dropna()

        if len(window) > 30:
            sub_dfs.append(window)

    print(f"Number of valid subsamples (per file): {len(sub_dfs)}")

    if len(sub_dfs) == 0:
        print(f"No valid subsamples for {accident_name}; causal analysis skipped.")
        return None

    # ===== Multi-file causal analysis =====
    edge_stats = {}  # (u, v) -> {"count": int, "lags": list}

    for window_df_i in sub_dfs:
        result_i = run_pcmci_analysis([window_df_i], global_selected)
        edges = result_i.get('causal_edges', [])

        for e in edges:
            key = (e[0], e[1])
            lag = e[2]

            if key not in edge_stats:
                edge_stats[key] = {"count": 0, "lags": []}

            edge_stats[key]["count"] += 1
            edge_stats[key]["lags"].append(lag)

    # ===== Stability filtering =====
    # Keep edges supported by at least ~1/6 of the subsamples (>= 2 votes).
    threshold = max(2, len(sub_dfs) // 6)

    filtered_edges = []
    for k, v in edge_stats.items():
        if v["count"] >= threshold:
            filtered_edges.append((k, v))

    # Rank by support count and keep the top 15.
    filtered_edges = sorted(filtered_edges, key=lambda x: x[1]["count"],
                            reverse=True)[:15]

    stable_edges = [k for k, _ in filtered_edges]

    if len(stable_edges) == 0:
        print(f"{accident_name}: no stable causal links found.")
    else:
        print(f"\nFinal causal structure of {accident_name}")
        for e in stable_edges:
            print(f"{e[0]} -> {e[1]}")

        plot_stable_graph(
            stable_edges,
            edge_stats=edge_stats,
            node_importance=importance_dict,
            all_nodes=global_selected,
            total_samples=len(sub_dfs),
            save_path=f"loca_causal_graph_{accident_name}.png"
        )

    print(f"\nPCMCI causal analysis of {accident_name} completed.")

    return {
        "accident_name": accident_name,
        "global_selected": global_selected,
        "importance_dict": importance_dict,
        "edge_stats": edge_stats,
        "stable_edges": stable_edges,
        "num_sub_dfs": len(sub_dfs),
    }


def main():
    """Run the full pipeline over all configured accident types."""
    # 1. Load all raw data.
    raw_data_list, labels, file_names = load_raw_data(
        DATA_ROOT, ACCIDENT_TYPES, FILE_EXTENSION, CSV_PARAMS)

    # 2. Analyse every accident type in turn.
    all_results = []
    for target_accident in range(len(ACCIDENT_TYPES)):
        res = analyze_accident(target_accident, raw_data_list, labels)
        if res is not None:
            all_results.append(res)

    # 3. Summary.
    print("\n" + "=" * 60)
    print("All accident types analysed. Summary:")
    print("=" * 60)
    for res in all_results:
        print(f"\n[{res['accident_name']}]  valid subsamples = {res['num_sub_dfs']}")
        print(f"  Key variables: {res['global_selected']}")
        if len(res['stable_edges']) == 0:
            print("  Stable causal edges: none")
        else:
            print("  Stable causal edges:")
            for u, v in res['stable_edges']:
                cnt = res['edge_stats'][(u, v)]['count']
                print(f"    {u} -> {v}  (supported by {cnt}/{res['num_sub_dfs']} subsamples)")

    print("\nAll causal graphs saved as: "
          "loca_causal_graph_accident1.png ~ loca_causal_graph_accident5.png")


if __name__ == "__main__":
    main()
