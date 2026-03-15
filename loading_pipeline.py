from __future__ import annotations
import os
import random
from typing import Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import StratifiedShuffleSplit
# Graph data (PyG)
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch_geometric.transforms import Compose as GeoCompose
from torch_geometric.transforms import ToUndirected, AddSelfLoops, NormalizeFeatures
_HAS_PYG = True
from config import SUPPORTED_DATASETS
from datasets import load_dataset  # HuggingFace datasets

_ACCEPTED_KEYS = {d.lower().replace("-", "").replace("_", "") for d in SUPPORTED_DATASETS}

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init_fn(base_seed: int):
    def _fn(worker_id: int):
        s = base_seed + worker_id
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
    return _fn


# Image datasets
def _image_transforms(ds_key: str) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Return (train_transform, test_transform).
    Minimal, deterministic preprocessing for reproducibility and fair comparison.
    """
    k = ds_key.lower().replace("-", "").replace("_", "")

    if k in ("cifar10", "cifar100"):
        if k == "cifar10":
            mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        else:  # cifar100
            mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)

        tf = [transforms.ToTensor(), transforms.Normalize(mean, std)]
        return transforms.Compose(tf), transforms.Compose(tf)

    if k == "miniimagenet":
        # Common ResNet-18 preprocessing (224 input, ImageNet stats)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        base = [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
        return transforms.Compose(base), transforms.Compose(base)

    raise ValueError(f"Unknown image dataset for transforms: {ds_key}")


def _load_cifar(
    ds_key: str,
    root: str,
    batch_size: int,
    val_ratio: float,
    seed: int,
    num_workers: int,
):
    train_tf, test_tf = _image_transforms(ds_key)
    is_c10 = ds_key.lower().replace("-", "").replace("_", "") == "cifar10"

    if is_c10:
        train_full = datasets.CIFAR10(root=root, train=True, download=True, transform=train_tf)
        val_source = datasets.CIFAR10(root=root, train=True, download=True, transform=test_tf)
        test = datasets.CIFAR10(root=root, train=False, download=True, transform=test_tf)
        num_classes = 10
    else:
        train_full = datasets.CIFAR100(root=root, train=True, download=True, transform=train_tf)
        val_source = datasets.CIFAR100(root=root, train=True, download=True, transform=test_tf)
        test = datasets.CIFAR100(root=root, train=False, download=True, transform=test_tf)
        num_classes = 100

    # Stratified val split (CIFAR only)
    if val_ratio and val_ratio > 0.0:
        # Use native labels if available
        labels = val_source.targets if hasattr(val_source, "targets") else [y for _, y in val_source]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        train_idx, val_idx = next(sss.split(np.arange(len(labels)), labels))
        train_set = Subset(train_full, train_idx)
        val_set = Subset(val_source, val_idx)
    else:
        train_set, val_set = train_full, None

    dl_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_worker_init_fn(seed),
    )

    train_loader = DataLoader(train_set, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **dl_kwargs) if val_set is not None else None
    test_loader = DataLoader(test, shuffle=False, **dl_kwargs)

    return train_loader, val_loader, test_loader, num_classes


def _load_mini_imagenet(
    root: str,
    batch_size: int,
    seed: int,
    num_workers: int,
    use_val: bool = True,
):

    train_tf, test_tf = _image_transforms("miniimagenet")

    # timm/mini-imagenet provides train/validation/test splits
    hf_train = load_dataset("timm/mini-imagenet", split="train")
    hf_val = load_dataset("timm/mini-imagenet", split="validation")
    hf_test = load_dataset("timm/mini-imagenet", split="test")

    class HFD(torch.utils.data.Dataset):
        def __init__(self, ds, tf):
            self.ds, self.tf = ds, tf

        def __len__(self):
            return len(self.ds)

        def __getitem__(self, i):
            rec = self.ds[int(i)]
            x = rec["image"].convert("RGB")
            y = int(rec["label"])  
            return self.tf(x), y

    train_set = HFD(hf_train, train_tf)
    val_set = HFD(hf_val, test_tf) if use_val else None
    test_set = HFD(hf_test, test_tf)

    dl_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_worker_init_fn(seed),
    )
    train_loader = DataLoader(train_set, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **dl_kwargs) if val_set is not None else None
    test_loader = DataLoader(test_set, shuffle=False, **dl_kwargs)

    num_classes = 100
    return train_loader, val_loader, test_loader, num_classes


# Graph datasets (PyG / TUDataset)
def _load_tu_graph(
    ds_key: str,
    root: str,
    batch_size: int,
    seed: int,
    num_workers: int,
):
    if not _HAS_PYG:
        raise ImportError("torch_geometric is required to load TU graph datasets.")

    name_map = {"mutag": "MUTAG", "enzymes": "ENZYMES", "proteins": "PROTEINS"}
    ds_name = name_map[ds_key.lower()]

    tx = GeoCompose([ToUndirected(), AddSelfLoops(), NormalizeFeatures()])
    dataset = TUDataset(root=os.path.join(root, ds_name), name=ds_name, transform=tx)

    # Stratified: 80% train+val / 20% test; then ~0.1 val from the 0.8 split
    y = np.array([dataset[i].y.item() for i in range(len(dataset))])
    idx = np.arange(len(dataset))

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_val_idx, test_idx = next(sss1.split(idx, y))

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.111, random_state=seed)  
    train_idx, val_idx = next(sss2.split(train_val_idx, y[train_val_idx]))

    train_ds = dataset[torch.as_tensor(train_idx)]
    val_ds = dataset[torch.as_tensor(val_idx)]
    test_ds = dataset[torch.as_tensor(test_idx)]

    dl_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    train_loader = GeoDataLoader(train_ds, shuffle=True, **dl_kwargs)
    val_loader = GeoDataLoader(val_ds, shuffle=False, **dl_kwargs)
    test_loader = GeoDataLoader(test_ds, shuffle=False, **dl_kwargs)

    num_classes = dataset.num_classes
    return train_loader, val_loader, test_loader, num_classes

# Public entry
def load_dataset(
    dataset_name: str,
    data_root: str = "./data",
    batch_size: int = 128,
    val_ratio: float = 0.1,   # CIFAR only; mini-ImageNet uses its official val split
    seed: int = 42,
    num_workers: int = 4,
):
    """
    Return a 4-tuple: (train_loader, val_loader|None, test_loader, num_classes).
    """
    key = dataset_name.lower().replace("-", "").replace("_", "")
    if key not in _ACCEPTED_KEYS:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. Supported: {sorted(SUPPORTED_DATASETS)}"
        )

    _seed_everything(seed)

    if key in ("cifar10", "cifar100"):
        train_loader, val_loader, test_loader, num_classes = _load_cifar(
            ds_key=key,
            root=data_root,
            batch_size=batch_size,
            val_ratio=val_ratio,
            seed=seed,
            num_workers=num_workers,
        )
    elif key == "miniimagenet":
        train_loader, val_loader, test_loader, num_classes = _load_mini_imagenet(
            root=data_root,
            batch_size=batch_size,
            seed=seed,
            num_workers=num_workers,
            use_val=True if val_ratio and val_ratio > 0.0 else False,
        )
    elif key in ("mutag", "enzymes", "proteins"):
        train_loader, val_loader, test_loader, num_classes = _load_tu_graph(
            ds_key=key,
            root=data_root,
            batch_size=batch_size,
            seed=seed,
            num_workers=num_workers,
        )
    else:
        raise ValueError(f"Unknown dataset key parsed from '{dataset_name}'")

    return train_loader, val_loader, test_loader, num_classes
