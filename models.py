from __future__ import annotations
import torch
import os
from torch import nn
import torch.nn.functional as F
from torchvision import models
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from config import get_dataset_config, VALID_MODELS 

# Helpers
def _mlp_head(feat_dim: int, num_classes: int, fc_layers: int,
              hidden1: int = 512, hidden2: int = 256, dropout_p: float = 0.25) -> nn.Module:
    """Build a 1/2/3-FC head. Returns a torch.nn.Module with named layers."""
    fc_layers = int(fc_layers)
    if fc_layers == 1:
        return nn.Sequential(nn.Linear(feat_dim, num_classes, bias=True))
    if fc_layers == 2:
        return nn.Sequential(
            nn.Linear(feat_dim, hidden1, bias=True), nn.ReLU(inplace=True), nn.Dropout(p=dropout_p),
            nn.Linear(hidden1, num_classes, bias=True),
        )
    if fc_layers == 3:
        return nn.Sequential(
            nn.Linear(feat_dim, hidden1, bias=True), nn.ReLU(inplace=True), nn.Dropout(p=dropout_p),
            nn.Linear(hidden1, hidden2, bias=True), nn.ReLU(inplace=True), nn.Dropout(p=dropout_p),
            nn.Linear(hidden2, num_classes, bias=True),
        )
    raise ValueError(f"Unsupported fc_layers={fc_layers}. Use 1, 2, or 3.")


def _fc_taps(head: nn.Sequential, x: torch.Tensor, which: str) -> torch.Tensor:
    """
    Compute activation taps for Sequential heads created by _mlp_head.
    which ∈ {"fc1_pre","fc1_post","fc2_pre","fc2_post","fc3_pre","fc3_post"}.
    - 'pre' means pre-activation (linear output).
    - 'post' means after ReLU (or equals logits for the last linear).
    """
    modules = list(head.children())
    # Identify linear layers indices
    linear_idx = [i for i, m in enumerate(modules) if isinstance(m, nn.Linear)]

    h = x
    cache = {}

    # Step through modules while caching pre/post of each FC
    fc_count = 0
    for i, m in enumerate(modules):
        if isinstance(m, nn.Linear):
            fc_count += 1
            h_pre = m(h)  # linear pre
            cache[f"fc{fc_count}_pre"] = h_pre
            h = h_pre
        elif isinstance(m, nn.ReLU):
            h = m(h)
            # post belongs to the last FC we passed
            cache[f"fc{fc_count}_post"] = h
        else:
            # Dropout or others
            h = m(h)

    # For the last FC (classifier), define post as logits
    if linear_idx:
        last_fc = len(linear_idx)
        cache.setdefault(f"fc{last_fc}_post", cache.get(f"fc{last_fc}_pre"))

    if which not in cache:
        raise ValueError(f"Unknown tap '{which}'. Available: {sorted(cache.keys())}")
    return cache[which]

# Image model: ResNet-18
class ResNet18Classifier(nn.Module):
    """
    ResNet-18 backbone (from scratch) + 1/2/3-FC head.
    - Backbone outputs (B, 512) after avgpool+flatten.
    - Head is built by _mlp_head.
    """
    def __init__(self, num_classes: int, fc_layers: int = 3,
                 hidden1: int = 512, hidden2: int = 256, dropout_p: float = 0.25):
        super().__init__()
        backbone = models.resnet18(weights=None)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()  # expose pooled feature vector
        self.backbone = backbone
        self.head = _mlp_head(feat_dim, num_classes, fc_layers, hidden1, hidden2, dropout_p)
        self.fc_layers = int(fc_layers)

    def _backbone_feats(self, x: torch.Tensor) -> torch.Tensor:
        # same forward as torchvision resnet until avgpool+flatten
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)  # (B, 512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self._backbone_feats(x)
        return self.head(feats)

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the backbone global feature (B, 512)."""
        was_train = self.training; self.eval()
        feats = self._backbone_feats(x)
        self.train(was_train)
        return feats

    @torch.no_grad()
    def activations(self, x: torch.Tensor, which: str = "fc2_post") -> torch.Tensor:
        """
        Return FC-layer taps for connectome analysis.
        E.g., which="fc1_pre", "fc1_post", "fc2_pre", "fc2_post", "fc3_pre", "fc3_post".
        """
        was_train = self.training; self.eval()
        feats = self._backbone_feats(x)
        out = _fc_taps(self.head, feats, which)
        self.train(was_train)
        return out

# Graph models: GCN / GAT
class GCNGraphClassifier(nn.Module):
    """
    3-layer GCN trunk + 1/2/3-FC head.
    Trunk: GCN -> BN -> ReLU -> Dropout (x2) -> GCN -> BN -> ReLU -> global_mean_pool
    """
    def __init__(self, in_channels: int, hidden_channels: int, num_classes: int,
                 fc_layers: int = 2, dropout: float = 0.5, hidden2: int | None = None):
        super().__init__()
        self.dropout = float(dropout)
        self.conv1 = GCNConv(in_channels, hidden_channels, cached=False, normalize=True)
        self.bn1   = nn.BatchNorm1d(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels, cached=False, normalize=True)
        self.bn2   = nn.BatchNorm1d(hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels, cached=False, normalize=True)
        self.bn3   = nn.BatchNorm1d(hidden_channels)
        self.fc_layers = int(fc_layers)
        self.hidden2 = hidden2 or hidden_channels
        self.head = _mlp_head(hidden_channels, num_classes, fc_layers,
                              hidden1=hidden_channels, hidden2=self.hidden2, dropout_p=self.dropout)

    def _trunk(self, x, edge_index, batch):
        x = self.conv1(x, edge_index); x = self.bn1(x); x = F.relu(x); x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index); x = self.bn2(x); x = F.relu(x); x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index); x = self.bn3(x); x = F.relu(x)
        return global_mean_pool(x, batch)  # [B, hidden_channels]

    def forward(self, x, edge_index, batch):
        z = self._trunk(x, edge_index, batch)
        return self.head(z)

    @torch.no_grad()
    def extract_features(self, x, edge_index=None, batch=None):
        """Return pooled trunk vector (B, hidden_channels). Accepts either (x, edge_index, batch) or a data object."""
        if edge_index is None and batch is None and hasattr(x, "edge_index"):
            data = x; x, edge_index, batch = data.x, data.edge_index, data.batch
        was = self.training; self.eval()
        z = self._trunk(x, edge_index, batch)
        self.train(was)
        return z

    @torch.no_grad()
    def activations(self, x, edge_index=None, batch=None, which: str = "fc2_post"):
        """FC taps for connectome analysis (same keys as ResNet head)."""
        if edge_index is None and batch is None and hasattr(x, "edge_index"):
            data = x; x, edge_index, batch = data.x, data.edge_index, data.batch
        was = self.training; self.eval()
        z = self._trunk(x, edge_index, batch)
        out = _fc_taps(self.head, z, which)
        self.train(was)
        return out


class GATGraphClassifier(nn.Module):
    """
    3-layer GAT trunk (concat=False) + 1/2/3-FC head.
    """
    def __init__(self, in_channels: int, hidden_channels: int, num_classes: int,
                 fc_layers: int = 3, dropout: float = 0.5, hidden2: int | None = None,
                 heads: int = 4, attn_dropout: float = 0.6):
        super().__init__()
        self.dropout = float(dropout)
        self.heads = int(heads)
        self.attn_dropout = float(attn_dropout)

        self.conv1 = GATConv(in_channels, hidden_channels, heads=self.heads, concat=False, dropout=self.attn_dropout)
        self.bn1   = nn.BatchNorm1d(hidden_channels)
        self.conv2 = GATConv(hidden_channels, hidden_channels, heads=self.heads, concat=False, dropout=self.attn_dropout)
        self.bn2   = nn.BatchNorm1d(hidden_channels)
        self.conv3 = GATConv(hidden_channels, hidden_channels, heads=self.heads, concat=False, dropout=self.attn_dropout)
        self.bn3   = nn.BatchNorm1d(hidden_channels)

        self.fc_layers = int(fc_layers)
        self.hidden2 = hidden2 or hidden_channels
        self.head = _mlp_head(hidden_channels, num_classes, fc_layers,
                              hidden1=hidden_channels, hidden2=self.hidden2, dropout_p=self.dropout)

    def _trunk(self, x, edge_index, batch):
        x = self.conv1(x, edge_index); x = self.bn1(x); x = F.relu(x); x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index); x = self.bn2(x); x = F.relu(x); x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index); x = self.bn3(x); x = F.relu(x)
        return global_mean_pool(x, batch)

    def forward(self, x, edge_index, batch):
        z = self._trunk(x, edge_index, batch)
        return self.head(z)

    @torch.no_grad()
    def extract_features(self, x, edge_index=None, batch=None):
        if edge_index is None and batch is None and hasattr(x, "edge_index"):
            data = x; x, edge_index, batch = data.x, data.edge_index, data.batch
        was = self.training; self.eval()
        z = self._trunk(x, edge_index, batch)
        self.train(was)
        return z

    @torch.no_grad()
    def activations(self, x, edge_index=None, batch=None, which: str = "fc2_post"):
        if edge_index is None and batch is None and hasattr(x, "edge_index"):
            data = x; x, edge_index, batch = data.x, data.edge_index, data.batch
        was = self.training; self.eval()
        z = self._trunk(x, edge_index, batch)
        out = _fc_taps(self.head, z, which)
        self.train(was)
        return out


def make_model(dataset_name: str, num_classes: int, in_channels: int | None = None) -> nn.Module:
    """
    Build a model according to per-dataset config:
      - Images: "resnet18"     -> ResNet18Classifier(num_classes, fc_layers)
      - Graphs: "gcn" / "gat"  -> <GraphClassifier>(in_channels, hidden_channels, num_classes, fc_layers)
    """
    cfg = get_dataset_config(dataset_name) 
    ov_model = os.environ.get("OVERRIDE_MODEL")
    if ov_model:
        cfg["model"] = ov_model.lower()
    ov_fc = os.environ.get("OVERRIDE_FC_LAYERS")
    if ov_fc:
        try:
            cfg["fc_layers"] = int(ov_fc)
        except ValueError:
            pass
    model_name = str(cfg.get("model", "")).lower()
    if model_name not in VALID_MODELS:
        raise ValueError(f"Invalid model '{model_name}' for dataset '{dataset_name}'. "
                         f"Valid: {sorted(VALID_MODELS)}")

    fc_layers = int(cfg.get("fc_layers", 1))

    if model_name == "resnet18":
        return ResNet18Classifier(num_classes=num_classes, fc_layers=fc_layers)

    hidden = int(cfg.get("hidden_channels", 128))
    if in_channels is None:
        raise ValueError("For graph models (GCN/GAT), please provide in_channels (node feature dim).")

    if model_name == "gcn":
        return GCNGraphClassifier(in_channels=in_channels, hidden_channels=hidden,
                                  num_classes=num_classes, fc_layers=fc_layers)
    if model_name == "gat":
        return GATGraphClassifier(in_channels=in_channels, hidden_channels=hidden,
                                  num_classes=num_classes, fc_layers=fc_layers)
    raise ValueError(f"Unsupported model '{model_name}'.")
