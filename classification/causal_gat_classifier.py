"""
Causal-GAT: causal-constrained graph attention network for NPP accident diagnosis.

This module implements the full training / evaluation pipeline of the
Causal-GAT fault-diagnosis model for five typical nuclear power plant (NPP)
accidents: LOCA, SGTR, SBO, MFLB and SLB.

Key design:
- Each sample is a transient window of 24 plant parameters over ``TIME_STEPS``
  sampling points; every parameter is a graph node whose feature vector is its
  short time series.
- The message-passing topology is constrained by a *state-parameter causal
  graph* (``graph_mode='unified'``): edges are the union of accident-specific
  causal relations (see ``CausalRelations``). ``'full'`` (fully connected) and
  ``'none'`` (self-loops only) modes are provided as baselines for the
  ablation study.
- Two GAT layers + an MLP head perform 5-way accident classification.

Corresponding paper:
"Graph Attention Network for Nuclear Power Plant Fault Diagnosis Constrained
by State-Parameter Causal Graphs".

Note:
    Modify DATA_ROOT in ``train_and_save_model`` to point to your dataset.
    Expected layout:
        DATA_ROOT/
            LOCA/*.csv    (first row = steady state, next TIME_STEPS rows
            SGTR/*.csv     = accident transient; columns = 24 parameters)
            ...

Author: Causal-GAT contributors
License: MIT
"""

import os
import platform
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GATConv, global_mean_pool

warnings.filterwarnings('ignore')

# ======================== Global Settings ========================
system = platform.system()
if system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun']
elif system == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'Hiragino Sans GB']
else:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Time window length (number of sampling points per transient sample).
TIME_STEPS = 5
print(f"Time window length: {TIME_STEPS} sampling points")


# ======================== Feature and Causal Relation Definitions ========================
class NuclearFeatures:
    """Mapping between the 24 monitored NPP parameters and their CSV names.

    ``FEATURE_MAP``: feature index -> human-readable name.
    ``CSV_TO_FEATURE``: CSV column name -> feature index.
    """

    FEATURE_MAP = {
        1: 'Core total power', 2: 'Loop1 SG feedwater flow', 3: 'SG total heat transfer',
        4: 'Loop2 SG feedwater flow', 5: 'Loop1 coolant flow', 6: 'Loop1 SG feedwater temp',
        7: 'Loop2 coolant flow', 8: 'Loop2 SG feedwater temp', 9: 'Loop1 hot leg coolant temp',
        10: 'Loop1 SG steam outlet flow', 11: 'Loop2 hot leg coolant temp', 12: 'Loop2 SG steam outlet flow',
        13: 'Loop1 cold leg coolant temp', 14: 'Loop1 SG steam outlet temp', 15: 'Loop2 cold leg coolant temp',
        16: 'Loop2 SG steam outlet temp', 17: 'Loop1 SG secondary pressure', 18: 'Pressurizer pressure',
        19: 'Pressurizer level', 20: 'Loop2 SG secondary pressure', 21: 'Loop1 SG level',
        22: 'Pressurizer vapor space temp', 23: 'Loop2 SG level', 24: 'Pressurizer liquid space temp'
    }
    CSV_TO_FEATURE = {
        'core_power': 1, 'SG1FdWtFlow': 2, 'SG_power': 3, 'SG2FdWtFlow': 4,
        'SG1PriFlow': 5, 'SG1FdWtTemp': 6, 'SG2PriFlow': 7, 'SG2FdWtTemp': 8,
        'SG1PriHotTemp': 9, 'SG1VaporFlow': 10, 'SG2PriHotTemp': 11, 'SG2VaporFlow': 12,
        'SG1PriColdTemp': 13, 'SG1VaporTemp': 14, 'SG2PriColdTemp': 15, 'SG2VaporTemp': 16,
        'SG1SeP': 17, 'przP': 18, 'przLevel': 19, 'SG2SeP': 20,
        'SG1Level': 21, 'przVaporTemp': 22, 'SG2Level': 23, 'przWtTemp': 24
    }

    @classmethod
    def get_csv_name(cls, feature_num):
        """Return the CSV column name of a feature index, or None."""
        for csv_name, num in cls.CSV_TO_FEATURE.items():
            if num == feature_num:
                return csv_name
        return None

    @classmethod
    def get_feature_num(cls, csv_name):
        """Return the feature index of a CSV column name, or -1 if unknown."""
        return cls.CSV_TO_FEATURE.get(csv_name, -1)

    @classmethod
    def get_feature_name(cls, feature_num):
        """Return the human-readable name of a feature index."""
        return cls.FEATURE_MAP.get(feature_num, f"Unknown feature {feature_num}")

    @classmethod
    def print_features(cls):
        """Print the full 24-parameter feature list."""
        print("Nuclear power plant feature list:")
        for num in range(1, 25):
            print(f"{num:2d}. {cls.get_feature_name(num)}")
        print()


class CausalRelations:
    """Accident-specific causal relations over the 24-parameter graph.

    ``CAUSAL_RELATIONS`` maps each accident type to (cause, effect) pairs of
    feature indices. These relations define the 'unified' graph topology (the
    union over all accident types) used to constrain GAT message passing.
    """

    ACCIDENT_TYPES = {'LOCA': 0, 'SGTR': 1, 'SBO': 2, 'MFLB': 3, 'SLB': 4}
    CAUSAL_RELATIONS = {
        'LOCA': [(5, 3), (5, 9), (5, 13), (5, 19), (19, 18), (18, 1), (1, 9), (1, 13), (1, 3), (9, 3), (9, 13), (13, 3),
                 (3, 14), (2, 21), (2, 10), (2, 3), (10, 21), (21, 17)],
        'SGTR': [(5, 18), (5, 1), (5, 9), (18, 19), (18, 1), (1, 3), (1, 9), (9, 19), (9, 13), (9, 3), (13, 19),
                 (13, 3), (3, 14), (3, 9), (2, 3), (2, 10), (14, 21), (21, 10), (10, 17), (17, 19)],
        'SBO': [(5, 18), (5, 1), (5, 9), (18, 19), (19, 18), (1, 3), (1, 9), (9, 17), (9, 3), (2, 10), (2, 3), (17, 14),
                (3, 10), (3, 14)],
        'MFLB': [(2, 3), (2, 17), (2, 21), (2, 10), (3, 9), (3, 13), (9, 18), (9, 19), (9, 1), (13, 18), (13, 19),
                 (13, 1), (18, 19), (18, 1), (19, 18), (19, 1)],
        'SLB': [(17, 10), (17, 21), (17, 14), (10, 2), (10, 3), (10, 21), (2, 3), (3, 9), (3, 14), (9, 19), (9, 1),
                (19, 18), (18, 1)]
    }

    @classmethod
    def get_unified_causal_edges(cls, bidirectional=False):
        """Build the edge_index tensor of the unified causal graph.

        The graph is the union of all accident-specific causal edges, plus a
        self-loop for every node.

        Args:
            bidirectional: If True, also add reverse edges (undirected view).

        Returns:
            LongTensor ``edge_index`` of shape [2, num_edges] (PyG format).
        """
        all_edges = set()
        for accident_type in cls.CAUSAL_RELATIONS.keys():
            edges = cls.CAUSAL_RELATIONS[accident_type]
            for cause, effect in edges:
                all_edges.add((cause, effect))
                if bidirectional:
                    all_edges.add((effect, cause))
        source_nodes = []
        target_nodes = []
        for cause, effect in all_edges:
            source_nodes.append(cause - 1)
            target_nodes.append(effect - 1)
        for i in range(24):
            source_nodes.append(i)
            target_nodes.append(i)
        edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)
        return edge_index.contiguous()

    @classmethod
    def get_full_connections(cls):
        """Return the fully connected graph edge_index (baseline 'full' mode)."""
        source_nodes = []
        target_nodes = []
        for i in range(24):
            for j in range(24):
                source_nodes.append(i)
                target_nodes.append(j)
        edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)
        return edge_index.contiguous()

    @classmethod
    def get_no_connections(cls):
        """Return the self-loops-only graph edge_index (baseline 'none' mode)."""
        source_nodes = []
        target_nodes = []
        for i in range(24):
            source_nodes.append(i)
            target_nodes.append(i)
        edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)
        return edge_index.contiguous()

    @classmethod
    def analyze_causal_graph(cls, bidirectional=False):
        """Print summary statistics of the unified causal graph and return it."""
        edge_index = cls.get_unified_causal_edges(bidirectional=bidirectional)
        total_edges = edge_index.shape[1]
        non_self = sum(1 for i in range(total_edges) if edge_index[0, i] != edge_index[1, i])
        print("=" * 70)
        print("Unified causal graph (union of all accident causal edges)")
        print(f"  Total edges: {total_edges}")
        print(f"  Non-self edges: {non_self}")
        print(f"  Self-loop edges: {total_edges - non_self}")
        print(f"  Bidirectional: {bidirectional}")
        print("=" * 70)
        return edge_index


# ======================== Dataset Class ========================
class NuclearAccidentDataset:
    """Dataset of NPP accident transients stored as per-sample CSV files.

    Each CSV file: first row = steady state, next ``TIME_STEPS`` rows = the
    accident transient; columns are the 24 monitored parameters (see
    ``NuclearFeatures.CSV_TO_FEATURE``). Samples are grouped into one folder
    per accident type.

    Args:
        data_root: Root folder containing one sub-folder per accident type.
        add_noise: If True, add Gaussian noise to every loaded sample.
        noise_level: Relative noise level (fraction of per-feature std).
    """

    def __init__(self, data_root, add_noise=False, noise_level=0.01):
        self.data_root = data_root
        self.time_steps = TIME_STEPS
        self.add_noise = add_noise
        self.noise_level = noise_level
        self.accident_types = CausalRelations.ACCIDENT_TYPES
        self.feature_order = [
            'core_power', 'SG_power', 'SG1PriFlow', 'SG2PriFlow',
            'SG1PriHotTemp', 'SG2PriHotTemp', 'SG1PriColdTemp', 'SG2PriColdTemp',
            'SG1SeP', 'SG2SeP', 'SG1Level', 'SG2Level',
            'SG1FdWtFlow', 'SG2FdWtFlow', 'SG1FdWtTemp', 'SG2FdWtTemp',
            'SG1VaporFlow', 'SG2VaporFlow', 'SG1VaporTemp', 'SG2VaporTemp',
            'przP', 'przLevel', 'przVaporTemp', 'przWtTemp'
        ]
        print("Loading real accident data...")
        print(f"Time window length: {self.time_steps} sampling points")
        if add_noise:
            print(f"Adding noise level: {noise_level}")
        self.data, self.labels, self.file_paths, self.steady_state_data = self._load_all_data()
        self._show_statistics()

    def _load_single_csv(self, filepath):
        """Load one CSV into (transient_features, steady_state) arrays."""
        try:
            df = pd.read_csv(filepath)
            total_rows = len(df)
            if total_rows < self.time_steps + 1:
                print(f"Warning: {os.path.basename(filepath)} has only {total_rows} rows, less than required")
                return None, None
            steady_state_row = df.iloc[0]
            accident_data = df.iloc[1:1 + self.time_steps]
            missing_cols = [col for col in self.feature_order if col not in df.columns]
            if missing_cols:
                print(f"Error: {filepath} missing columns: {missing_cols}")
                return None, None
            feature_accident_data = accident_data[self.feature_order].values.T.astype(np.float32)
            feature_steady_state = steady_state_row[self.feature_order].values.astype(np.float32)
            return feature_accident_data, feature_steady_state
        except Exception as e:
            print(f"Error loading file {filepath}: {e}")
            return None, None

    def _load_all_data(self):
        """Load every CSV under ``data_root`` grouped by accident type."""
        all_data, all_labels, all_paths, all_steady_state = [], [], [], []
        for accident_name, label in self.accident_types.items():
            accident_dir = os.path.join(self.data_root, accident_name)
            if not os.path.exists(accident_dir):
                print(f"Warning: Directory {accident_dir} does not exist")
                continue
            csv_files = [f for f in os.listdir(accident_dir) if f.endswith('.csv')]
            if not csv_files:
                print(f"Warning: No CSV files in {accident_dir}")
                continue
            print(f"Loading {accident_name} accident data...")
            loaded_count, error_count = 0, 0
            for csv_file in csv_files:
                filepath = os.path.join(accident_dir, csv_file)
                sample_data, steady_state = self._load_single_csv(filepath)
                if sample_data is not None and steady_state is not None:
                    if self.add_noise:
                        sample_data = self.add_gaussian_noise(sample_data)
                    all_data.append(sample_data)
                    all_labels.append(label)
                    all_paths.append(filepath)
                    all_steady_state.append(steady_state)
                    loaded_count += 1
                else:
                    error_count += 1
            print(f"  -> Successfully loaded {loaded_count}/{len(csv_files)} samples")
            if error_count > 0:
                print(f"  -> Failed {error_count} samples")
        if len(all_data) == 0:
            raise ValueError("No data loaded")
        all_data = np.stack(all_data, axis=0)
        all_labels = np.array(all_labels)
        all_steady_state = np.stack(all_steady_state, axis=0)
        return all_data, all_labels, all_paths, all_steady_state

    def add_gaussian_noise(self, data, noise_level=None):
        """Add per-feature Gaussian noise scaled by each feature's std."""
        if noise_level is None:
            noise_level = self.noise_level
        feature_stds = np.std(data, axis=1, keepdims=True)
        noise = np.random.normal(0, noise_level * feature_stds, data.shape)
        return (data + noise).astype(np.float32)

    def _show_statistics(self):
        """Print dataset statistics (sample counts per accident type)."""
        print(f"\n{'=' * 50}")
        print(f"Total samples: {len(self.data)}")
        print(f"Data shape: {self.data.shape} (samples x features x time steps)")
        print(f"Time window length: {self.time_steps} sampling points")
        if self.add_noise:
            print(f"Noise level: {self.noise_level}")
        print("\nAccident type distribution:")
        for acc_name, acc_id in self.accident_types.items():
            count = np.sum(self.labels == acc_id)
            if count > 0:
                print(f"  {acc_name}: {count:6d} samples ({count / len(self.data) * 100:5.1f}%)")
        print(f"{'=' * 50}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.data[idx]), torch.LongTensor([self.labels[idx]])


# ======================== CausalGAT Model ========================
class CausalGAT(nn.Module):
    """Two-layer graph attention network constrained by the causal graph.

    Node features are the TIME_STEPS-long series of each parameter, encoded by
    a shared linear layer. Message passing follows ``graph_mode``:
      - 'unified': edges from ``CausalRelations`` (the proposed method);
      - 'full':    fully connected graph (baseline);
      - 'none':    self-loops only (baseline).

    Args:
        num_features: Number of graph nodes (parameters), default 24.
        num_classes: Number of accident classes, default 5.
        hidden_dim: Hidden dimension of the GAT layers.
        num_heads: Attention heads of the first GAT layer.
        dropout: Dropout rate used inside GATConv and the classifier.
        graph_mode: One of 'unified', 'full', 'none'.
        bidirectional: Whether the unified graph treats edges as undirected.
    """

    def __init__(self, num_features=24, num_classes=5,
                 hidden_dim=128, num_heads=4, dropout=0.2,
                 graph_mode='unified', bidirectional=False):
        super(CausalGAT, self).__init__()
        self.num_features = num_features
        self.time_steps = TIME_STEPS
        self.graph_mode = graph_mode
        self.bidirectional = bidirectional
        self.num_heads = num_heads

        self.node_encoder = nn.Linear(self.time_steps, hidden_dim)

        if graph_mode == 'unified':
            self.edge_index = CausalRelations.get_unified_causal_edges(bidirectional).to(device)
            print(f"Unified causal graph: edges = {self.edge_index.shape[1]}, bidirectional = {bidirectional}")
        elif graph_mode == 'full':
            self.edge_index = CausalRelations.get_full_connections().to(device)
            print(f"Fully connected graph: edges = {self.edge_index.shape[1]}")
        elif graph_mode == 'none':
            self.edge_index = CausalRelations.get_no_connections().to(device)
            print(f"No-connection graph: edges = {self.edge_index.shape[1]}")
        else:
            raise ValueError(f"Unknown graph mode: {graph_mode}, only 'unified', 'full', 'none' are supported")

        self.gat1 = GATConv(hidden_dim, hidden_dim, heads=num_heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=1, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """Forward pass.

        Args:
            x: FloatTensor of shape [batch, num_features, time_steps].

        Returns:
            Logits of shape [batch, num_classes].
        """
        batch_size, num_features, time_steps = x.shape
        x_flat = x.permute(0, 2, 1).reshape(-1, time_steps)
        node_features = self.node_encoder(x_flat)
        node_features = node_features.view(batch_size, num_features, -1)

        # Offset edge indices per graph so a batch forms a disjoint union.
        edge_indices = [self.edge_index + i * self.num_features for i in range(batch_size)]
        batch_edge_index = torch.cat(edge_indices, dim=1)

        node_features_flat = node_features.view(-1, node_features.size(-1))
        x_gat = F.elu(self.gat1(node_features_flat, batch_edge_index))
        x_gat = self.dropout(x_gat)
        x_gat = self.gat2(x_gat, batch_edge_index)

        batch_vector = torch.arange(batch_size, device=x.device).repeat_interleave(num_features)
        graph_features = global_mean_pool(x_gat, batch_vector)

        return self.classifier(graph_features)


# ======================== Simplified Diagnostic System ========================
class SimplifiedDiagnosticSystem:
    """Lightweight inference wrapper for single-sample online diagnosis."""

    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler
        self.accident_types = {
            0: 'LOCA - Loss of Coolant Accident',
            1: 'SGTR - Steam Generator Tube Rupture',
            2: 'SBO - Station Blackout',
            3: 'MFLB - Main Feedwater Line Break',
            4: 'SLB - Steam Line Break'
        }

    def diagnose(self, sample_data, steady_state_data=None):
        """Classify one transient sample and return the prediction with confidence."""
        if steady_state_data is not None:
            print("Steady-state data available for comparison")
        X_scaled = self._preprocess_data(sample_data)
        X_tensor = torch.FloatTensor(X_scaled).to(device)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            best_result = {
                'predicted_class': predicted.item(),
                'predicted_type': self.accident_types[predicted.item()],
                'confidence': confidence.item(),
                'all_probabilities': probabilities[0].cpu().numpy()
            }
        return best_result

    def _preprocess_data(self, data):
        """Apply the fitted scaler to raw data shaped [N, F, T]."""
        if data.ndim == 2:
            data = data[np.newaxis, :, :]
        N, F, T = data.shape
        data_reshaped = data.transpose(0, 2, 1).reshape(-1, F)
        data_scaled = self.scaler.transform(data_reshaped)
        data_scaled = data_scaled.reshape(N, T, F).transpose(0, 2, 1)
        return data_scaled


# ======================== Enhanced Classifier ========================
class EnhancedAccidentClassifier:
    """High-level trainer / evaluator around :class:`CausalGAT`.

    Handles standardization (fit on train only), training with early stopping
    on validation accuracy, evaluation, prediction, and model persistence.
    """

    def __init__(self, num_classes=5, num_features=24,
                 graph_mode='unified', bidirectional=False,
                 num_heads=4, hidden_dim=128):
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_features = num_features
        self.time_steps = TIME_STEPS
        self.graph_mode = graph_mode
        self.bidirectional = bidirectional
        self.model = None
        self.scaler = StandardScaler()
        self.accident_types = CausalRelations.ACCIDENT_TYPES
        self.acc_names = ['LOCA', 'SGTR', 'SBO', 'MFLB', 'SLB']

        NuclearFeatures.print_features()
        if graph_mode == 'unified':
            CausalRelations.analyze_causal_graph(bidirectional=bidirectional)
        elif graph_mode == 'full':
            print("Fully connected graph mode: all feature nodes connected")
        elif graph_mode == 'none':
            print("No-connection graph mode: only self-loops")
        else:
            raise ValueError(f"Unknown graph mode: {graph_mode}, only 'unified', 'full', 'none' are supported")
        print(f"\nTime window length: {TIME_STEPS} sampling points")
        print(f"Graph mode: {graph_mode}")
        print(f"Bidirectional: {bidirectional}")
        print(f"Hidden dimension: {hidden_dim}")
        print(f"GAT1 heads: {num_heads}")

    def preprocess_data(self, X, y=None):
        """Standardize data of shape [N, F, T] (fit on first call with y)."""
        if X.ndim == 2:
            X = X[np.newaxis, :, :]
        N, F, T = X.shape
        X_reshaped = X.transpose(0, 2, 1).reshape(-1, F)
        if y is not None and not hasattr(self.scaler, 'n_features_in_'):
            X_scaled = self.scaler.fit_transform(X_reshaped)
        elif hasattr(self.scaler, 'n_features_in_'):
            X_scaled = self.scaler.transform(X_reshaped)
        else:
            X_scaled = X_reshaped
        X_scaled = X_scaled.reshape(N, T, F).transpose(0, 2, 1)
        if y is not None:
            return X_scaled, y
        return X_scaled

    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=50, batch_size=32, learning_rate=0.001,
              patience=10, verbose=True, plot_save_path=None):
        """Train the model with optional validation-based early stopping.

        Returns:
            (train_losses, val_accuracies) -- val_accuracies is None when no
            validation set is provided.
        """
        X_train_scaled, y_train = self.preprocess_data(X_train, y_train)
        if X_val is not None and y_val is not None:
            X_val_scaled, y_val = self.preprocess_data(X_val, y_val)
            use_val = True
        else:
            use_val = False

        self.model = CausalGAT(
            num_features=self.num_features,
            num_classes=self.num_classes,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            graph_mode=self.graph_mode,
            bidirectional=self.bidirectional
        ).to(device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        train_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_train_scaled),
            torch.LongTensor(y_train)
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )

        train_losses = []
        val_accuracies = []
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None

        print(f"Training model (graph mode: {self.graph_mode}, bidirectional: {self.bidirectional})")
        print(f"Training samples: {len(X_train_scaled)}")
        print(f"Time window length: {TIME_STEPS} sampling points")

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_loss)

            if use_val:
                val_acc = self.evaluate(X_val, y_val)
                val_accuracies.append(val_acc)
                if verbose:
                    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val Acc: {val_acc:.4f}")
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0
                    best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                if patience_counter >= patience:
                    if verbose:
                        print(f"Early stopping triggered! Best validation accuracy {best_val_acc:.4f} "
                              f"at epoch {epoch+1-patience}")
                    break
            else:
                if verbose:
                    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

        if use_val and best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            self.best_val_acc = best_val_acc
        else:
            self.best_val_acc = None

        if use_val:
            final_val_acc = self.evaluate(X_val, y_val)
        else:
            final_val_acc = None

        self.plot_training_curves(train_losses, val_accuracies if use_val else None,
                                  save_path=plot_save_path)
        return train_losses, val_accuracies if use_val else None

    def evaluate(self, X_test, y_test):
        """Return test accuracy on raw (unstandardized) input arrays."""
        if self.model is None:
            raise ValueError("Model not trained")
        X_test_scaled, y_test = self.preprocess_data(X_test, y_test)
        test_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_test_scaled),
            torch.LongTensor(y_test)
        )
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32)
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = self.model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
        accuracy = correct / total
        return accuracy

    def evaluate_standardized(self, X_standardized, y):
        """Return test accuracy on already-standardized input (used for the
        noise robustness test where noise is injected after scaling)."""
        if self.model is None:
            raise ValueError("Model not trained")
        X_tensor = torch.FloatTensor(X_standardized).to(device)
        y_tensor = torch.LongTensor(y).to(device)
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(dataset, batch_size=32)
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_X, batch_y in loader:
                outputs = self.model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
        return correct / total

    def predict(self, X):
        """Predict with per-class probabilities; returns one dict or a list."""
        if self.model is None:
            raise ValueError("Model not trained")
        X_scaled = self.preprocess_data(X)
        batch_size = X_scaled.shape[0]
        self.model.eval()
        results = []
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled).to(device)
            outputs = self.model(X_tensor)
            probabilities = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            for i in range(len(predicted)):
                pred_class = predicted[i].item()
                prob = probabilities[i][pred_class].item()
                result = {
                    'predicted_class': pred_class,
                    'predicted_type': list(self.accident_types.keys())[pred_class],
                    'confidence': prob,
                    'used_causal_graph': self.graph_mode,
                    'all_probabilities': probabilities[i].cpu().numpy()
                }
                results.append(result)
        return results[0] if batch_size == 1 else results

    def save_model(self, model_path='nuclear_accident_classifier.pth'):
        """Persist model weights, the fitted scaler and the model config."""
        if self.model is None:
            raise ValueError("Model not trained, cannot save")
        torch.save(self.model.state_dict(), model_path)
        scaler_path = model_path.replace('.pth', '_scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        config = {
            'num_classes': self.num_classes,
            'time_steps': self.time_steps,
            'num_features': self.num_features,
            'graph_mode': self.graph_mode,
            'bidirectional': self.bidirectional,
            'num_heads': self.num_heads,
            'hidden_dim': self.hidden_dim,
        }
        config_path = model_path.replace('.pth', '_config.pkl')
        with open(config_path, 'wb') as f:
            pickle.dump(config, f)
        print(f"Model saved to: {model_path}")
        print(f"Scaler saved to: {scaler_path}")
        print(f"Config saved to: {config_path}")

    def load_model(self, model_path='nuclear_accident_classifier.pth'):
        """Restore model weights, scaler and config saved by ``save_model``."""
        config_path = model_path.replace('.pth', '_config.pkl')
        with open(config_path, 'rb') as f:
            config = pickle.load(f)
        self.num_classes = config['num_classes']
        self.time_steps = config['time_steps']
        self.num_features = config['num_features']
        self.graph_mode = config['graph_mode']
        self.bidirectional = config['bidirectional']
        self.num_heads = config.get('num_heads', 4)
        self.hidden_dim = config.get('hidden_dim', 64)
        self.model = CausalGAT(
            num_features=self.num_features,
            num_classes=self.num_classes,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            graph_mode=self.graph_mode,
            bidirectional=self.bidirectional
        ).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()
        scaler_path = model_path.replace('.pth', '_scaler.pkl')
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        print(f"Model loaded from {model_path}")
        return True

    def create_diagnostic_system(self):
        """Build a :class:`SimplifiedDiagnosticSystem` from the trained model."""
        if self.model is None:
            raise ValueError("Model not trained")
        return SimplifiedDiagnosticSystem(self.model, self.scaler)

    def plot_training_curves(self, train_losses, val_accuracies=None, save_path=None):
        """Plot (and optionally save) the training loss / validation accuracy curves."""
        # Short English title based on graph mode.
        if self.graph_mode == 'unified' and self.bidirectional:
            mode_name = 'Causal (Bi)'
        elif self.graph_mode == 'full':
            mode_name = 'Fully Connected'
        elif self.graph_mode == 'none':
            mode_name = 'None (Self-loops)'
        else:
            mode_name = f'{self.graph_mode}(bidir={self.bidirectional})'

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(train_losses, label='Training Loss', color='blue', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title(f'Training Loss - {mode_name}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        if val_accuracies is not None:
            ax2.plot(val_accuracies, label='Validation Accuracy', color='green', linewidth=2)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy')
            ax2.set_title(f'Validation Accuracy - {mode_name}')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_ylim([0, 1.1])

        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, dpi=300)
            plt.close()
            print(f"Training curves saved to: {save_path}")
        else:
            plt.show()


# ======================== Helper Functions ========================
def add_gaussian_noise_batch(data, noise_level):
    """Add per-feature Gaussian noise to a batch of samples [N, F, T]."""
    noisy_data = []
    for sample in data:
        feature_stds = np.std(sample, axis=1, keepdims=True)
        noise = np.random.normal(0, noise_level * feature_stds, sample.shape)
        noisy_data.append(sample + noise)
    return np.stack(noisy_data, axis=0)


# ======================== Training and Saving Function ========================
def train_and_save_model(graph_mode='unified', bidirectional=False,
                         hidden_dim=128, patience=15, epochs=50, seed=42,
                         train_noise_level=None, num_heads=4):
    """End-to-end experiment: load data, train, evaluate, save, report.

    The experiment follows a 60/20/20 stratified split, then reports
    classification metrics, confusion matrix, noise robustness (Gaussian noise
    injected after standardization) and a per-sample error analysis.

    Args:
        graph_mode: 'unified' | 'full' | 'none'.
        bidirectional: Undirected causal graph when True.
        hidden_dim / num_heads: GAT capacity hyper-parameters.
        patience: Early-stopping patience (validation epochs without gain).
        epochs: Maximum training epochs.
        seed: Global random seed for reproducibility.
        train_noise_level: Optional Gaussian noise added to training samples.

    Returns:
        (classifier, data_info, metrics) tuple.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print("=" * 70)
    print(f"Model training and saving (graph mode: {graph_mode}, bidirectional: {bidirectional}, seed: {seed})")
    print("=" * 70)

    # ===== Modify this path to your dataset root =====
    DATA_ROOT = r"D:\数据模型\初步诊断模型+初步诊断数据集\初步诊断模型数据库"
    BATCH_SIZE = 32
    MODEL_PATH = f'nuclear_accident_classifier_{graph_mode}_bidir{bidirectional}.pth'
    CURVE_SAVE_PATH = f'training_curves_{graph_mode}_bidir{bidirectional}.png'

    print("\n" + "-" * 50)
    print(f"Phase 1: Loading dataset (time window {TIME_STEPS} sampling points)")
    print("-" * 50)
    dataset = NuclearAccidentDataset(data_root=DATA_ROOT, add_noise=False)
    X = dataset.data
    y = dataset.labels
    file_paths = dataset.file_paths

    # Stratified 60/20/20 split into train / validation / test.
    indices = np.arange(len(X))
    train_idx, temp_idx = train_test_split(indices, test_size=0.4, random_state=42, stratify=y)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42, stratify=y[temp_idx])

    X_train_original = X[train_idx]
    y_train = y[train_idx]
    X_val = X[val_idx]
    y_val = y[val_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]
    test_file_paths = [file_paths[i] for i in test_idx]

    if train_noise_level is not None and train_noise_level > 0:
        X_train = add_gaussian_noise_batch(X_train_original, train_noise_level)
        print(f"Training set noise level: {train_noise_level}")
    else:
        X_train = X_train_original.copy()
        print("Training set: no noise added")
    original_train_size = len(X_train_original)

    print("\n" + "-" * 50)
    print("Phase 2: Creating and training enhanced classifier")
    print("-" * 50)

    classifier = EnhancedAccidentClassifier(
        num_classes=5,
        num_features=24,
        graph_mode=graph_mode,
        bidirectional=bidirectional,
        num_heads=num_heads,   # GAT layer-1 attention heads (default 4)
        hidden_dim=hidden_dim  # hidden dimension (default 128)
    )

    train_losses, val_accuracies = classifier.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        learning_rate=0.001,
        patience=patience,
        verbose=True,
        plot_save_path=CURVE_SAVE_PATH
    )

    print("\n" + "-" * 50)
    print("Phase 3: Evaluating model performance")
    print("-" * 50)
    train_accuracy = classifier.evaluate(X_train, y_train)
    print(f"Training accuracy (noisy data): {train_accuracy:.4f}")
    train_accuracy_original = classifier.evaluate(X_train_original, y_train)
    print(f"Training accuracy (original data): {train_accuracy_original:.4f}")
    if val_accuracies:
        final_val_accuracy = val_accuracies[-1]
        print(f"Validation accuracy: {final_val_accuracy:.4f}")
        print(f"Best validation accuracy: {max(val_accuracies):.4f}")
    else:
        final_val_accuracy = 0.0

    print("\n" + "-" * 50)
    print("Phase 4: Saving model")
    print("-" * 50)
    classifier.save_model(MODEL_PATH)

    print("\n" + "-" * 50)
    print("Phase 5: Test set performance evaluation")
    print("-" * 50)
    test_accuracy = classifier.evaluate(X_test, y_test)
    print(f"Test accuracy: {test_accuracy:.4f}")

    print("\nDetailed classification report:")
    X_test_scaled = classifier.preprocess_data(X_test)
    X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
    classifier.model.eval()
    with torch.no_grad():
        outputs = classifier.model(X_test_tensor)
        _, y_pred = torch.max(outputs.data, 1)
        y_pred = y_pred.cpu().numpy()

    y_true = y_test
    target_names = ['LOCA', 'SGTR', 'SBO', 'MFLB', 'SLB']
    print(classification_report(y_true, y_pred, target_names=target_names))
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix (counts):")
    print(cm)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names,
                cbar_kws={'label': 'Sample count'})
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix (Counts) - {graph_mode}' + (' Bidirectional' if bidirectional else ''))
    plt.tight_layout()
    cm_fname = f'confusion_matrix_{graph_mode}_bidir{bidirectional}.png'
    plt.savefig(cm_fname, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to: {cm_fname}")

    # ======================== Phase 6: Noise robustness test ========================
    print("\n" + "-" * 50)
    print("Phase 6: Noise robustness test (noise added after standardization)")
    print("-" * 50)

    X_test_scaled = classifier.preprocess_data(X_test)
    noise_levels = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5]

    print("Evaluation: standardize test set first, then add Gaussian noise "
          "(mean=0, std=noise_level) on standardized data")
    print("Noise amplitude is comparable to feature values, reflecting true robustness.\n")

    for nl in noise_levels:
        if nl == 0.0:
            acc = classifier.evaluate_standardized(X_test_scaled, y_test)
            print(f"Noise level {nl:.3f} (clean): test accuracy = {acc:.4f}")
        else:
            noise = np.random.normal(0, nl, X_test_scaled.shape)
            X_test_noisy = X_test_scaled + noise
            X_test_noisy = X_test_noisy.astype(np.float32)
            acc_noisy = classifier.evaluate_standardized(X_test_noisy, y_test)
            diff_mean = np.mean(np.abs(X_test_noisy - X_test_scaled))
            print(f"Noise level {nl:.3f}: test accuracy = {acc_noisy:.4f}  "
                  f"(mean absolute perturbation = {diff_mean:.6f})")

    # ======================== Error sample analysis ========================
    print("\n" + "-" * 50)
    print("Error sample analysis")
    print("-" * 50)
    errors = np.where(y_pred != y_true)[0]
    print(f"Total test samples: {len(y_true)}")
    print(f"Number of errors: {len(errors)}")
    if len(errors) > 0:
        for i, idx in enumerate(errors):
            orig_idx = test_idx[idx]
            fname = os.path.basename(test_file_paths[idx])
            true_name = target_names[y_true[idx]]
            pred_name = target_names[y_pred[idx]]
            print(f"{i+1}. Original index: {orig_idx}, file: {fname}")
            print(f"   True: {true_name}  ->  Predicted: {pred_name}")
    else:
        print("No errors")

    print("\n" + "=" * 70)
    print("Model performance summary")
    print("=" * 70)
    print(f"Time window length: {TIME_STEPS} sampling points")
    print(f"Graph mode: {graph_mode}")
    print(f"Bidirectional: {bidirectional}")
    print(f"Epochs: {epochs}")
    print(f"Hidden dimension: {hidden_dim}")
    print(f"GAT1 heads: {num_heads}")
    print(f"Patience: {patience}")
    print(f"Training samples: {original_train_size} "
          f"(training noise: {train_noise_level if train_noise_level else 'None'})")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Training accuracy (noisy data): {train_accuracy:.4f}")
    print(f"Training accuracy (original data): {train_accuracy_original:.4f}")
    if val_accuracies:
        print(f"Validation accuracy: {final_val_accuracy:.4f}")
        print(f"Best validation accuracy: {max(val_accuracies):.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("=" * 70)

    data_info = {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
        'test_file_paths': test_file_paths,
        'train_idx': train_idx, 'val_idx': val_idx, 'test_idx': test_idx,
        'graph_mode': graph_mode, 'bidirectional': bidirectional,
        'hidden_dim': hidden_dim, 'patience': patience,
        'epochs': epochs
    }

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    metrics = {
        'accuracy': test_accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
    data_info['metrics'] = metrics

    return classifier, data_info, metrics


# ======================== Main Entry ========================
if __name__ == "__main__":
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300

    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    print(f"Global random seed set to: {SEED}")

    HIDDEN_DIM = 128   # hidden dimension
    NUM_HEADS = 4      # GAT layer-1 attention heads
    PATIENCE = 20
    EPOCHS = 50

    # The three fair configurations compared in the paper:
    # causal-constrained (bidirectional), fully connected, and self-loops only.
    configs = [
        {'graph_mode': 'unified', 'bidirectional': True,  'desc': 'Causal (Bi)'},
        {'graph_mode': 'full',    'bidirectional': False, 'desc': 'Fully Connected'},
        {'graph_mode': 'none',    'bidirectional': False, 'desc': 'None (Self-loops)'},
    ]

    results = []

    for cfg in configs:
        print("\n\n" + "=" * 80)
        print(f"Start training: {cfg['desc']}")
        print("=" * 80)
        classifier, info, metrics = train_and_save_model(
            graph_mode=cfg['graph_mode'],
            bidirectional=cfg['bidirectional'],
            hidden_dim=HIDDEN_DIM,
            num_heads=NUM_HEADS,
            patience=PATIENCE,
            epochs=EPOCHS,
            seed=SEED,
            train_noise_level=None
        )
        results.append({
            'Config': cfg['desc'],
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1': metrics['f1']
        })
        print(f"Finished training: {cfg['desc']}\n")

    # ===== Final performance summary =====
    print("\n" + "=" * 80)
    print("Final Performance Summary (Weighted Average on Test Set)")
    print("=" * 80)
    try:
        df = pd.DataFrame(results)
        print(df.to_string(index=False))
    except ImportError:
        header = f"{'Config':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}"
        print(header)
        print("-" * 60)
        for r in results:
            print(f"{r['Config']:<20} {r['Accuracy']:.4f}     {r['Precision']:.4f}     {r['Recall']:.4f}     {r['F1']:.4f}")
    print("=" * 80)

    print("\nAll configurations training completed!")
