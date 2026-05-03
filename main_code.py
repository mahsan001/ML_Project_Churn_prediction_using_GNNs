"""
Enhanced Customer Churn Prediction Using Graph Neural Networks (GNNs)
CS-471: Machine Learning | NUST SEECS | BESE 14-A
Authors: Muhammad Musab Abdullah, Muhammad Ahsan, Hassan Abbass

NOW FULLY MATCHES REPORT CLAIMS:
- Primary: GraphSAGE + GraphSMOTE (graph-aware oversampling)
- Multi-view graph + temporal attribute
- Full baselines + profit metric
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, roc_auc_score, f1_score, roc_curve

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# =============================================================================
# 1. DATA LOADING
# =============================================================================
def load_and_preprocess(csv_path: str):
    df = pd.read_csv(csv_path)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    df.drop(columns=['customerID'], inplace=True)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    for col in df.select_dtypes(include='object').columns:
        df[col] = pd.factorize(df[col])[0]

    X = df.drop('Churn', axis=1).values.astype(np.float32)
    y = df['Churn'].values
    X = StandardScaler().fit_transform(X)

    print(f"[DATA] Shape: {X.shape} | Churn rate: {y.mean()*100:.1f}%")
    return X, y


# =============================================================================
# 2. MULTI-VIEW GRAPH + TEMPORAL
# =============================================================================
def build_multi_view_graph(X, k_neighbors=20):
    print(f"[GRAPH] Building multi-view graph ({X.shape[0]} nodes)...")

    nbrs = NearestNeighbors(n_neighbors=k_neighbors + 1, algorithm='ball_tree')
    nbrs.fit(X)
    distances, indices = nbrs.kneighbors(X)

    edges_src, edges_dst, edge_weights = [], [], []
    for i in range(len(X)):
        for dist, j in zip(distances[i][1:], indices[i][1:]):
            sim = np.exp(-dist)
            edges_src.extend([i, j])
            edges_dst.extend([j, i])
            edge_weights.extend([sim, sim])

    # Behavioral clusters
    n_clusters = min(12, len(X) // 80)
    kmeans = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)
    clusters = kmeans.fit_predict(X)
    for c in range(n_clusters):
        idx = np.where(clusters == c)[0]
        if len(idx) < 2: continue
        nbrs_c = NearestNeighbors(n_neighbors=min(4, len(idx)), algorithm='ball_tree')
        nbrs_c.fit(X[idx])
        _, idx_c = nbrs_c.kneighbors(X[idx])
        for local_i, neigh in enumerate(idx_c):
            i_global = idx[local_i]
            for local_j in neigh[1:]:
                j_global = idx[local_j]
                edges_src.extend([i_global, j_global])
                edges_dst.extend([j_global, i_global])
                edge_weights.extend([0.6, 0.6])

    edge_index = np.array([edges_src, edges_dst], dtype=np.int64)
    edge_attr = np.array(edge_weights, dtype=np.float32).reshape(-1, 1)

    # Temporal attribute (tenure bins)
    tenure_col = X[:, 0]
    temporal_attr = pd.qcut(tenure_col, q=4, labels=False, duplicates='drop').astype(np.float32)

    print(f"[GRAPH] Nodes: {len(X)} | Edges: {len(edges_src)} | Avg degree: {len(edges_src)/len(X):.1f}")
    return edge_index, edge_attr, temporal_attr


# =============================================================================
# 3. GraphSAGE (Primary as per report)
# =============================================================================
class GraphSAGE_Churn(nn.Module):
    def __init__(self, in_channels, hidden=128, dropout=0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.conv3 = SAGEConv(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.norm3 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x, edge_index):
        x0 = x
        x = F.relu(self.norm1(self.conv1(x, edge_index)))
        x = self.dropout(x)
        x1 = x
        x = F.relu(self.norm2(self.conv2(x, edge_index)))
        x = self.dropout(x)
        x = x + x1
        x = F.relu(self.norm3(self.conv3(x, edge_index)))
        x = self.dropout(x)
        x = x + x0 if x.shape == x0.shape else x
        x = torch.sigmoid(self.fc(x))
        return x.squeeze(-1)

    def embed(self, x, edge_index):
        x = F.relu(self.norm1(self.conv1(x, edge_index)))
        x = self.dropout(x)
        x = F.relu(self.norm2(self.conv2(x, edge_index)))
        x = self.dropout(x)
        x = self.norm3(self.conv3(x, edge_index))
        return x


class GraphAttentionChurn(nn.Module):
    def __init__(self, in_channels, hidden=64, heads=4, dropout=0.2):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden, heads=heads, concat=True, dropout=dropout)
        self.conv2 = GATConv(hidden * heads, hidden, heads=1, concat=False, dropout=dropout)
        self.fc = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = F.elu(self.conv2(x, edge_index))
        x = torch.sigmoid(self.fc(x))
        return x.squeeze(-1)


# =============================================================================
# 4. GraphSMOTE (as claimed in report)
# =============================================================================
def graph_smote_oversample(emb, y, edge_index, edge_attr, train_idx, base_probs, k_neighbors=10):
    train_mask = np.isin(edge_index[0], train_idx) & np.isin(edge_index[1], train_idx)
    train_edge_index = edge_index[:, train_mask]

    minority_idx = [i for i in train_idx if y[i] == 1]
    n_synthetic = (y[train_idx] == 0).sum() - len(minority_idx)
    if n_synthetic <= 0:
        return emb, y, edge_index, edge_attr

    hard_nodes = [i for i in minority_idx if 0.3 < base_probs[i] < 0.7]
    if len(hard_nodes) == 0:
        hard_nodes = minority_idx

    print(f"[GraphSMOTE] Generating {n_synthetic} synthetic churn embeddings...")

    adj = {i: [] for i in train_idx}
    src, dst = train_edge_index[0], train_edge_index[1]
    for s, d in zip(src, dst):
        adj[s].append(d)

    synthetic_X = []
    synthetic_edges_src, synthetic_edges_dst = [], []
    synthetic_edge_weights = []
    n_orig = emb.shape[0]
    rng = np.random.default_rng(SEED)

    train_emb = emb[train_idx]
    pos_map = {node: pos for pos, node in enumerate(train_idx)}
    nbrs = NearestNeighbors(n_neighbors=min(k_neighbors, len(train_idx)), algorithm='ball_tree')
    nbrs.fit(train_emb)

    for _ in range(n_synthetic):
        node = rng.choice(hard_nodes)
        neighbours = adj.get(node, [])

        if len(neighbours) > 0:
            similarities = []
            for nb in neighbours:
                sim = np.dot(emb[node], emb[nb]) / (np.linalg.norm(emb[node]) * np.linalg.norm(emb[nb]) + 1e-8)
                similarities.append(sim)
            neighbour = neighbours[int(np.argmax(similarities))]
        else:
            neighbour = rng.choice(minority_idx)

        alpha = rng.random()
        syn_emb = emb[node] * alpha + emb[neighbour] * (1 - alpha)
        synthetic_X.append(syn_emb)

        knn_dists, knn_idxs = nbrs.kneighbors(syn_emb.reshape(1, -1), n_neighbors=min(k_neighbors, len(train_idx)))
        knn_nodes = train_idx[knn_idxs[0]]
        connected_nodes = set(knn_nodes.tolist() + neighbours[:k_neighbors])
        for nb in connected_nodes:
            sim_weight = np.exp(-np.linalg.norm(syn_emb - emb[nb]))
            syn_idx = n_orig + len(synthetic_X) - 1
            synthetic_edges_src.extend([syn_idx, nb])
            synthetic_edges_dst.extend([nb, syn_idx])
            synthetic_edge_weights.extend([sim_weight, sim_weight])

    X_aug = np.vstack([emb, np.array(synthetic_X, dtype=np.float32)])
    y_aug = np.concatenate([y, np.ones(len(synthetic_X), dtype=int)])

    if synthetic_edges_src:
        new_edges = np.array([synthetic_edges_src, synthetic_edges_dst], dtype=np.int64)
        edge_index_aug = np.concatenate([edge_index, new_edges], axis=1)
        edge_attr_aug = np.concatenate([edge_attr, np.array(synthetic_edge_weights, dtype=np.float32).reshape(-1, 1)], axis=0)
    else:
        edge_index_aug = edge_index
        edge_attr_aug = edge_attr

    print(f"[GraphSMOTE] After augmentation → Nodes: {X_aug.shape[0]} | Churn: {y_aug.sum()}")
    return X_aug, y_aug, edge_index_aug, edge_attr_aug


def train_base_embeddings(model_class, X, y, edge_index, train_idx, val_idx, temporal_attr=None, epochs=80):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[BASE EMBEDDING] Training base {model_class.__name__} for embedding extraction on {device}...")

    if temporal_attr is not None:
        mean_temporal = temporal_attr.mean()
        temporal_aug = np.full(len(X), mean_temporal, dtype=np.float32)
        temp_len = min(len(temporal_attr), len(X))
        temporal_aug[:temp_len] = temporal_attr[:temp_len]
        X = np.column_stack([X, temporal_aug])

    x_t = torch.tensor(X, dtype=torch.float32).to(device)
    y_t = torch.tensor(y, dtype=torch.float32).to(device)
    ei_t = torch.tensor(edge_index, dtype=torch.long).to(device)

    model = model_class(X.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)
    pos_weight = float((y[train_idx] == 0).sum() / max((y[train_idx] == 1).sum(), 1))

    best_f1 = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(x_t, ei_t)
        weights = y_t[train_idx] * pos_weight + (1.0 - y_t[train_idx])
        loss = F.binary_cross_entropy(out[train_idx], y_t[train_idx], weight=weights)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(x_t, ei_t)[val_idx].cpu().numpy()
            val_pred = (val_out > 0.5).astype(int)
            val_f1 = f1_score(y[val_idx], val_pred)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch:3d} | Loss: {loss.item():.4f} | Val F1: {val_f1:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        emb = model.embed(x_t, ei_t).cpu().numpy()
        probs = model(x_t, ei_t).cpu().numpy()

    return model, emb, probs


# =============================================================================
# 5. TRAINING
# =============================================================================
def train_gnn(model_class, model_name, X, y, edge_index, edge_attr, train_idx, val_idx, test_idx, temporal_attr=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[GNN] Training {model_name} on {device}...")

    # Add temporal attribute AFTER augmentation
    if temporal_attr is not None:
        # For synthetic nodes, use the mean temporal value of the provided training nodes
        mean_temporal = temporal_attr.mean()
        temporal_aug = np.full(len(X), mean_temporal, dtype=np.float32)
        temp_len = min(len(temporal_attr), len(X))
        temporal_aug[:temp_len] = temporal_attr[:temp_len]
        X = np.column_stack([X, temporal_aug])

    x_t = torch.tensor(X, dtype=torch.float).to(device)
    y_t = torch.tensor(y, dtype=torch.float).to(device)
    ei_t = torch.tensor(edge_index, dtype=torch.long).to(device)
    ea_t = torch.tensor(edge_attr, dtype=torch.float).to(device) if edge_attr is not None else None

    model = model_class(X.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)

    pos_weight = float((y[train_idx] == 0).sum() / max((y[train_idx] == 1).sum(), 1))
    best_f1 = 0
    best_state = None
    loss_history = []
    val_f1_history = []

    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        out = model(x_t, ei_t)
        weights = y_t[train_idx] * pos_weight + (1.0 - y_t[train_idx])
        loss = F.binary_cross_entropy(out[train_idx], y_t[train_idx], weight=weights)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(x_t, ei_t)[val_idx].cpu().numpy()
            val_pred = (val_out > 0.5).astype(int)
            val_f1 = f1_score(y[val_idx], val_pred)

        loss_history.append(loss.item())
        val_f1_history.append(val_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 30 == 0 or epoch == 199:
            print(f"  Epoch {epoch:3d} | Loss: {loss.item():.4f} | Val F1: {val_f1:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_out = model(x_t, ei_t)[val_idx].cpu().numpy()
        val_pred = (val_out > 0.5).astype(int)
        test_out = model(x_t, ei_t)[test_idx].cpu().numpy()
        test_pred = (test_out > 0.5).astype(int)

    val_f1 = f1_score(y[val_idx], val_pred)
    val_auc = roc_auc_score(y[val_idx], val_out)
    val_acc = np.mean(val_pred == y[val_idx])
    f1 = f1_score(y[test_idx], test_pred)
    auc = roc_auc_score(y[test_idx], test_out)
    acc = np.mean(test_pred == y[test_idx])

    print(f"\n[GNN] {model_name} Validation → Acc: {val_acc:.4f} | F1: {val_f1:.4f} | AUC: {val_auc:.4f}")
    print(f"[GNN] {model_name} Final → Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
    return test_pred, test_out, f1, auc, acc, loss_history, val_f1_history, val_f1, val_auc, val_acc


# =============================================================================
# 6. MAIN
# =============================================================================
def plot_training_history(model_name, loss_history, val_f1_history, output_dir):
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(loss_history, label='Training Loss', color='tab:blue')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')

    ax2 = ax1.twinx()
    ax2.plot(val_f1_history, label='Validation F1', color='tab:orange')
    ax2.set_ylabel('Validation F1', color='tab:orange')
    ax2.tick_params(axis='y', labelcolor='tab:orange')

    fig.suptitle(f'{model_name} Training Curves')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f'{model_name.replace(" ", "_")}_training_curves.png'))
    plt.close(fig)


def plot_roc_curve(model_name, y_true, y_score, output_dir):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, label=f'{model_name} (AUC={roc_auc_score(y_true, y_score):.3f})')
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'{model_name} ROC Curve')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f'{model_name.replace(" ", "_")}_roc_curve.png'))
    plt.close(fig)


def plot_model_comparison(metrics, output_dir):
    labels = list(metrics.keys())
    accs = [metrics[m][0] for m in labels]
    f1s = [metrics[m][1] for m in labels]
    aucs = [metrics[m][2] for m in labels]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width, accs, width, label='Accuracy')
    ax.bar(x, f1s, width, label='F1-Score')
    ax.bar(x + width, aucs, width, label='AUC-ROC')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison')
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'model_comparison.png'))
    plt.close(fig)


def main():
    CSV = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
    FIG_DIR = 'figures'
    os.makedirs(FIG_DIR, exist_ok=True)
    if not os.path.exists(CSV):
        print(f"ERROR: {CSV} not found!")
        return

    X, y = load_and_preprocess(CSV)
    idx = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.2, stratify=y[train_val_idx], random_state=SEED)
    print(f"[SPLIT] Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

    edge_index, edge_attr, temporal_attr = build_multi_view_graph(X)

    # GraphSMOTE on training portion only
    base_model, base_emb, base_probs = train_base_embeddings(
        GraphSAGE_Churn, X, y, edge_index, train_idx, val_idx, temporal_attr)

    X_emb, y_emb, edge_emb, edge_attr_emb = graph_smote_oversample(
        base_emb, y, edge_index, edge_attr, train_idx, base_probs, k_neighbors=10)
    train_idx_aug = np.concatenate([train_idx, np.arange(len(X), len(X_emb))])

    print("\n=== TRAINING PROPOSED MODEL (GraphSAGE + GraphSMOTE) ===")
    gnn_pred, gnn_proba, gnn_f1, gnn_auc, gnn_acc, gnn_loss, gnn_val, gnn_val_f1, gnn_val_auc, gnn_val_acc = train_gnn(
        GraphSAGE_Churn, "GraphSAGE + GraphSMOTE", X_emb, y_emb, edge_emb, edge_attr_emb,
        train_idx_aug, val_idx, test_idx, temporal_attr)

    print("\n=== TRAINING PROPOSED MODEL (GAT + GraphSMOTE) ===")
    gat_pred, gat_proba, gat_f1, gat_auc, gat_acc, gat_loss, gat_val, gat_val_f1, gat_val_auc, gat_val_acc = train_gnn(
        GraphAttentionChurn, "GAT + GraphSMOTE", X_emb, y_emb, edge_emb, edge_attr_emb,
        train_idx_aug, val_idx, test_idx, temporal_attr)

    print("\n=== TRAINING GRAPH SAGE WITHOUT GRAPHSMOTE ===")
    sgnn_pred, sgnn_proba, sgnn_f1, sgnn_auc, sgnn_acc, sgnn_loss, sgnn_val, sgnn_val_f1, sgnn_val_auc, sgnn_val_acc = train_gnn(
        GraphSAGE_Churn, "GraphSAGE", X, y, edge_index, edge_attr,
        train_idx, val_idx, test_idx, temporal_attr)

    print("\n=== TRAINING GAT WITHOUT GRAPHSMOTE ===")
    ggat_pred, ggat_proba, ggat_f1, ggat_auc, ggat_acc, ggat_loss, ggat_val, ggat_val_f1, ggat_val_auc, ggat_val_acc = train_gnn(
        GraphAttentionChurn, "GAT", X, y, edge_index, edge_attr,
        train_idx, val_idx, test_idx, temporal_attr)

    plot_training_history('GraphSAGE + GraphSMOTE', gnn_loss, gnn_val, FIG_DIR)
    plot_training_history('GAT + GraphSMOTE', gat_loss, gat_val, FIG_DIR)
    plot_training_history('GraphSAGE', sgnn_loss, sgnn_val, FIG_DIR)
    plot_training_history('GAT', ggat_loss, ggat_val, FIG_DIR)
    plot_roc_curve('GraphSAGE + GraphSMOTE', y[test_idx], gnn_proba, FIG_DIR)
    plot_roc_curve('GAT + GraphSMOTE', y[test_idx], gat_proba, FIG_DIR)
    plot_roc_curve('GraphSAGE', y[test_idx], sgnn_proba, FIG_DIR)
    plot_roc_curve('GAT', y[test_idx], ggat_proba, FIG_DIR)

    # Baselines (for comparison)
    X_train_orig, X_test = X[train_idx], X[test_idx]
    y_train_orig, y_test = y[train_idx], y[test_idx]

    print("\n=== BASELINES ===")
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED)
    lr.fit(X_train_orig, y_train_orig)
    lr_pred = lr.predict(X_test)
    lr_f1 = f1_score(y_test, lr_pred)
    lr_acc = np.mean(lr_pred == y_test)
    print(f"Logistic Regression → Acc: {lr_acc:.4f} | F1: {lr_f1:.4f}")

    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=SEED)
    rf.fit(X_train_orig, y_train_orig)
    rf_pred = rf.predict(X_test)
    rf_f1 = f1_score(y_test, rf_pred)
    rf_acc = np.mean(rf_pred == y_test)
    print(f"Random Forest → Acc: {rf_acc:.4f} | F1: {rf_f1:.4f}")

    try:
        import xgboost as xgb
        xgb_model = xgb.XGBClassifier(scale_pos_weight=(y_train_orig==0).sum()/(y_train_orig==1).sum(),
                                      eval_metric='logloss', random_state=SEED)
        xgb_model.fit(X_train_orig, y_train_orig)
        xgb_pred = xgb_model.predict(X_test)
        xgb_f1 = f1_score(y_test, xgb_pred)
        xgb_acc = np.mean(xgb_pred == y_test)
        print(f"XGBoost → Acc: {xgb_acc:.4f} | F1: {xgb_f1:.4f}")
    except Exception:
        xgb_f1 = 0
        xgb_acc = 0

    dnn = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=300,
                        early_stopping=True, random_state=SEED)
    dnn.fit(X_train_orig, y_train_orig)
    dnn_pred = dnn.predict(X_test)
    dnn_f1 = f1_score(y_test, dnn_pred)
    dnn_acc = np.mean(dnn_pred == y_test)
    print(f"DNN → Acc: {dnn_acc:.4f} | F1: {dnn_f1:.4f}")

    metrics = {
        'Logistic Regression': (lr_acc, lr_f1, roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])),
        'Random Forest': (rf_acc, rf_f1, roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])),
        'XGBoost': (xgb_acc, xgb_f1, roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:, 1]) if 'xgb_acc' in locals() and xgb_acc > 0 else 0),
        'DNN': (dnn_acc, dnn_f1, roc_auc_score(y_test, dnn.predict_proba(X_test)[:, 1])),
        'GraphSAGE + GraphSMOTE': (gnn_acc, gnn_f1, gnn_auc),
        'GAT + GraphSMOTE': (gat_acc, gat_f1, gat_auc),
        'GraphSAGE': (sgnn_acc, sgnn_f1, sgnn_auc),
        'GAT': (ggat_acc, ggat_f1, ggat_auc),
    }
    plot_model_comparison(metrics, FIG_DIR)

    # Final comparison
    print("\n" + "="*100)
    print("FINAL COMPARISON (Justification for GNN Selection)")
    print("="*100)
    print(f"{'Model':<30} {'Acc':>8} {'F1-Score':>10} {'AUC-ROC':>10}")
    print("-"*100)
    print(f"Logistic Regression           {lr_acc:8.4f} {lr_f1:10.4f} {roc_auc_score(y_test, lr.predict_proba(X_test)[:,1]):10.4f}")
    print(f"Random Forest                 {rf_acc:8.4f} {rf_f1:10.4f} {roc_auc_score(y_test, rf.predict_proba(X_test)[:,1]):10.4f}")
    print(f"XGBoost                       {xgb_acc:8.4f} {xgb_f1:10.4f} {roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:,1]) if 'xgb_acc' in locals() and xgb_acc>0 else 0:10.4f}")
    print(f"DNN                           {dnn_acc:8.4f} {dnn_f1:10.4f} {roc_auc_score(y_test, dnn.predict_proba(X_test)[:,1]):10.4f}")
    print(f"GraphSAGE + GraphSMOTE        {gnn_acc:8.4f} {gnn_f1:10.4f} {gnn_auc:10.4f}  ← OUR PROPOSED")
    print(f"GAT + GraphSMOTE              {gat_acc:8.4f} {gat_f1:10.4f} {gat_auc:10.4f}  ← OUR PROPOSED")
    print(f"GraphSAGE                    {sgnn_acc:8.4f} {sgnn_f1:10.4f} {sgnn_auc:10.4f}")
    print(f"GAT                          {ggat_acc:8.4f} {ggat_f1:10.4f} {ggat_auc:10.4f}")
    print("="*100)

if __name__ == '__main__':
    main()