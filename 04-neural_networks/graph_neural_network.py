# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import os
import torch
os.environ['TORCH'] = torch.__version__
os.environ['PYTHONWARNINGS'] = "ignore"
# !pip install torch-scatter -f https://data.pyg.org/whl/torch-${TORCH}.html
# !pip install torch-sparse -f https://data.pyg.org/whl/torch-${TORCH}.html
# !pip install git+https://github.com/pyg-team/pytorch_geometric.git

# %%
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

dataset = Planetoid(root='data/Planetoid', name='Cora', transform=NormalizeFeatures())

print(f'Dataset: {dataset}:')
print('======================')
print(f'Number of graphs: {len(dataset)}')
print(f'Number of features: {dataset.num_features}')
print(f'Number of classes: {dataset.num_classes}')

data = dataset[0]  # first graph object.
print(data)

# %%
from torch_geometric.datasets import PPI
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.loader import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

dataset = PPI(root='data/PPI')

print(f'Dataset: {dataset}:')
print('======================')
print(f'Number of graphs: {len(dataset)}')
print(f'Number of features: {dataset.num_features}')
print(f'Number of classes: {dataset.num_classes}')

data = dataset[0]  # Get the first graph object.
print(data)

train_dataset = PPI(root="data/PPI", split="train")
val_dataset   = PPI(root="data/PPI", split="val")
test_dataset  = PPI(root="data/PPI", split="test")

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=2)
test_loader  = DataLoader(test_dataset, batch_size=2)

# %%
print(f'Class labels for the first graph: {data.y}')
data.y.shape[0]

# %%
# Model

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, BatchNorm

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=3):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()

        # input layer
        self.convs.append(GCNConv(in_channels, hidden_channels))
        self.bns.append(BatchNorm(hidden_channels))

        # hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.bns.append(BatchNorm(hidden_channels))

        # output layer
        self.convs.append(GCNConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        for conv, bn in zip(self.convs[:-1], self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=0.5, training=self.training)
        x = self.convs[-1](x, edge_index)  # logits
        return x

model = GCN(in_channels=dataset.num_features, 
            hidden_channels=256, 
            out_channels=dataset.num_classes, 
            num_layers=3)

optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
criterion = torch.nn.BCEWithLogitsLoss()

# %%
# Visualization

from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

@torch.no_grad()
def visualize(h, labels, num_points=2000):
    # pick a subset if graph is too big
    if h.size(0) > num_points:
        idx = torch.randperm(h.size(0))[:num_points]
        h, labels = h[idx], labels[idx]

    z = TSNE(n_components=2).fit_transform(h.cpu().numpy())

    # collapse multi-labels into a single class index (argmax)
    labels = labels.argmax(dim=1).cpu().numpy()

    plt.figure(figsize=(8, 8))
    plt.scatter(z[:, 0], z[:, 1], s=20, c=labels, cmap="tab20", alpha=0.7)
    plt.xticks([]); plt.yticks([])
    plt.show()



# %%
model.eval()
data = dataset[12]  # one graph
embeddings = model.convs[0](data.x, data.edge_index)  # or deeper layer
visualize(embeddings, data.y)


# %%
# Train function

def train():
    model.train()
    total_loss = 0
    for data in train_loader:
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out, data.y.float())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


# %%
# Evaluation using Micro-F1

from sklearn.metrics import f1_score

@torch.no_grad()
def evaluate(loader, model):
    model.eval()
    ys, preds = [], []
    for data in loader:
        out = model(data.x, data.edge_index)
        out = out.cpu()
        y = data.y.cpu()

        # predictions: threshold logits at 0.0
        pred = (out > 0).int()

        ys.append(y)
        preds.append(pred)
        
    if len(ys) == 0:
        raise RuntimeError("Loader is empty, nothing to evaluate")
        
    y_true = torch.cat(ys, dim=0).numpy()
    y_pred = torch.cat(preds, dim=0).numpy()

    # micro-F1
    return f1_score(y_true, y_pred, average="micro")



# %%
# Training loop

#for epoch in range(1, 26):
#    loss = train()
#    val_f1 = evaluate(val_loader, model)
#    print(f"Epoch {epoch:02d}, Loss: {loss:.4f}, Val Micro-F1: {val_f1:.4f}")

# Final test
#test_f1 = evaluate(test_loader, model)
#print(f"Test Micro-F1: {test_f1:.4f}")

best_val, best_test = 0.0, 0.0
for epoch in range(1, 26):
    loss = train_one_epoch()
    val_f1 = evaluate(val_loader)
    test_f1 = evaluate(test_loader)
    if val_f1 > best_val:
        best_val, best_test = val_f1, test_f1
    print(f"Epoch {epoch:02d} | Loss {loss:.4f} | Val F1 {val_f1:.4f} | Test F1 {test_f1:.4f}")
print(f"Best Val F1 {best_val:.4f} | Test F1 @best {best_test:.4f}")


# %%
# Visualize the output embedding of a trained model to verify the results

@torch.no_grad()
def get_embeddings(model, data):
    model.eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    # all layers except the last
    for conv, bn in zip(model.convs[:-1], model.bns):
        x = conv(x, edge_index)
        x = bn(x)
        x = F.relu(x)
    return x.cpu()  # embeddings (num_nodes, hidden_channels)

@torch.no_grad()
def visualize_embeddings(model, dataset, graph_id=22):
    data = dataset[graph_id]  # pick one graph (e.g. test graph)
    emb = get_embeddings(model, data)

    # Reduce to 2D
    z = TSNE(n_components=2).fit_transform(emb.numpy())

    # Collapse multi-labels into one class for coloring
    labels = data.y.argmax(dim=1).numpy()

    plt.figure(figsize=(8,8))
    plt.scatter(z[:,0], z[:,1], c=labels, cmap="tab20", s=15, alpha=0.7)
    plt.xticks([]); plt.yticks([])
    plt.title(f"t-SNE of node embeddings (Graph {graph_id})")
    plt.show()



# %%
visualize_embeddings(model, dataset, graph_id=19)

# %%
# GrahSAGE on PPI (multi-label node classification)

from torch_geometric.nn import SAGEConv

train_dataset = PPI(root="data/PPI", split="train")
val_dataset   = PPI(root="data/PPI", split="val")
test_dataset  = PPI(root="data/PPI", split="test")

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=2)
test_loader  = DataLoader(test_dataset, batch_size=2)

in_channels = train_dataset.num_features
out_channels = train_dataset.num_classes


# %%
# GraphSAGE model
class GraphSAGE(torch.nn.Module):
    def __init__(self, in_ch, hidden_ch, out_ch, num_layers=3, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()

        # input layer
        self.convs.append(SAGEConv(in_ch, hidden_ch, aggr="mean"))
        self.bns.append(BatchNorm(hidden_ch))

        # hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_ch, hidden_ch, aggr="mean"))
            self.bns.append(BatchNorm(hidden_ch))

        # output layer (logits)
        self.convs.append(SAGEConv(hidden_ch, out_ch, aggr="mean"))

    # returns logits; use this for BCEWithLogitsLoss
    def forward(self, x, edge_index):
        for conv, bn in zip(self.convs[:-1], self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x

    # convenient to get embeddings before logits (for visualization)
    @torch.no_grad()
    def embed(self, x, edge_index):
        self.eval()
        for conv, bn in zip(self.convs[:-1], self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
        return x

model = GraphSAGE(in_ch=in_channels, hidden_ch=256, out_ch=out_channels, num_layers=3, dropout=0.5).to(device)

# %%
# Optimizer and loss

optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=0.0)
criterion = torch.nn.BCEWithLogitsLoss()


# %%
# Train and evaluate

def train_one_epoch():
    model.train()
    total_loss = 0.0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)              # (num_nodes, out_channels)
        loss = criterion(out, data.y.float())             # multi-label BCE-with-logits
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

@torch.no_grad()
def evaluate(loader):
    model.eval()
    ys, preds = [], []
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index)              # logits
        pred = (out > 0).int()                            # threshold at 0.0 (sigmoid > 0.5)
        ys.append(data.y.cpu())
        preds.append(pred.cpu())
    y_true = torch.cat(ys, dim=0).numpy()
    y_pred = torch.cat(preds, dim=0).numpy()
    return f1_score(y_true, y_pred, average="micro")


# %%
# Training

best_val, best_test = 0.0, 0.0
for epoch in range(1, 26):
    loss = train_one_epoch()
    val_f1 = evaluate(val_loader)
    test_f1 = evaluate(test_loader)
    if val_f1 > best_val:
        best_val, best_test = val_f1, test_f1
    print(f"Epoch {epoch:02d} | Loss {loss:.4f} | Val F1 {val_f1:.4f} | Test F1 {test_f1:.4f}")
print(f"Best Val F1 {best_val:.4f} | Test F1 @best {best_test:.4f}")


# %%
@torch.no_grad()
def visualize_embeddings_on_graph(dataset_split, graph_idx=0, max_nodes=5000):
    data = dataset_split[graph_idx]
    data = data.to(device)
    emb = model.embed(data.x, data.edge_index).cpu()      # (num_nodes, hidden)
    if emb.size(0) > max_nodes:
        idx = torch.randperm(emb.size(0))[:max_nodes]
        emb = emb[idx]
        labels = data.y[idx]
    else:
        labels = data.y
    z = TSNE(n_components=2).fit_transform(emb.numpy())
    colors = labels.argmax(dim=1).numpy()                 # collapse multi-label to 1 class for plot
    plt.figure(figsize=(8,8))
    plt.scatter(z[:,0], z[:,1], s=10, c=colors, cmap="tab20", alpha=0.8)
    plt.xticks([]); plt.yticks([])
    plt.title("t-SNE of GraphSAGE node embeddings (test graph)")
    plt.show()

# visualize first test graph
visualize_embeddings_on_graph(test_dataset, graph_idx=1)

# %%
