import os
from typing import Optional, Dict, Any, Set

# Base directories  
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
LOG_DIR = os.path.join(BASE_DIR, "log")
MODEL_STATES_DIR = os.path.join(BASE_DIR, "model_states")
CORRELATION_MATRICES_DIR = os.path.join(BASE_DIR, "correlation_matrices")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

# Extras
PRINTOUT_DIR = os.path.join(BASE_DIR, "printout")
STDOUT_DIR = os.path.join(BASE_DIR, "log", "stdout")

# Global defaults  
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_INTERVAL = 10
DEFAULT_N_NETWORKS = 100
DEFAULT_BATCH_SIZE = 128

SUPPORTED_DATASETS: Set[str] = {"cifar10", "cifar100", "mini-imagenet", "mutag", "enzymes", "proteins"}

# Canonical method names  
# Baselines
BASELINE_METHODS: Set[str] = {
    "sgd-cosine",
    "sgd-step",
    "sgd-exp",
    "sgd-plateau",
    "sgd-constant", 
    "dog",          
}

# Our methods (CG-ALR with different distances)
OUR_METHODS: Set[str] = {
    "cg_alr/top",
    "cg_alr/wd",
    "cg_alr/bd",
    "cg_alr/hk",
    "cg_alr/swk",
}

def normalize_method_name(name: Optional[str]) -> str:
    """
    Enforce canonical method names and return a filesystem-safe token (slashes -> underscores).
    """
    if not name:
        return ""
    canonical = name.strip().lower()
    allowed = {m.lower() for m in (BASELINE_METHODS | OUR_METHODS)}
    if canonical not in allowed:
        raise ValueError(f"Unknown method name: {name}. Use canonical names only: {sorted(allowed)}")
    return canonical.replace("/", "_")

#   Flat per-dataset hyperparameters (FROM SCRATCH)  
DATASET_CONFIGS: Dict[str, Dict[str, Any]] = {
    # For Image Datasets
    "cifar10": {
        "epochs": 50,
        "optimizer": "sgd",
        "learning_rate": 0.01,
        "exp_gamma": 0.97,
        "weight_decay": 5e-4,
        "momentum": 0.9,
        "model": "resnet18",
        "fc_layers": 3,
        "connectome_layer": 2,
        # CG-ALR envelope
        "eta_star": 0.42, "t0": 1600, "alpha": 0.52,
        # Controller psi
        "gamma_up": 1.20, "gamma_down": 0.85, "gamma_late": 0.985,
        "cooldown": 4, "n_trigger": 6, "N_ratio": 0.88,
        # robust stats
        "robust_w": 13, "mad_k": 3.6, "K_warm": 4,
    },

    "cifar100": {
        "epochs": 90,
        "optimizer": "sgd",
        "learning_rate": 0.01,
        "exp_gamma": 0.97,
        "weight_decay": 5e-4,
        "momentum": 0.9,
        "model": "resnet18",
        "fc_layers": 3,
        "connectome_layer": 2,
        "eta_star": 0.42, "t0": 1600, "alpha": 0.52,
        "gamma_up": 1.20, "gamma_down": 0.85, "gamma_late": 0.985,
        "cooldown": 4, "n_trigger": 6, "N_ratio": 0.88,
        "robust_w": 13, "mad_k": 3.6, "K_warm": 4,
    },

    "mini-imagenet": {
        "epochs": 90,
        "optimizer": "sgd",
        "learning_rate": 0.01,
        "exp_gamma": 0.97,
        "weight_decay": 5e-4,
        "momentum": 0.9,
        "model": "resnet18",
        "fc_layers": 3,
        "connectome_layer": 2,
        # more stable initial envelope
        "eta_star": 0.038, "t0": 1600, "alpha": 0.52,
        "gamma_up": 1.20, "gamma_down": 0.85, "gamma_late": 0.985,
        "cooldown": 4, "n_trigger": 6, "N_ratio": 0.88,
        "robust_w": 13, "mad_k": 3.6, "K_warm": 4,
    },

    # For Graph Datasets
    "mutag": {
        "epochs": 300,
        "optimizer": "sgd",
        "learning_rate": 0.01,
        "exp_gamma": 0.97,
        "weight_decay": 5e-4,
        "momentum": 0.9,
        "model": "gcn",
        "fc_layers": 2, "hidden_channels": 64,
        "connectome_layer": 2,
        "eta_star": 0.42, "t0": 1600, "alpha": 0.52,
        "gamma_up": 1.20, "gamma_down": 0.85, "gamma_late": 0.985,
        "cooldown": 4, "n_trigger": 6, "N_ratio": 0.88,
        "robust_w": 13, "mad_k": 3.6, "K_warm": 4,
    },

    "proteins": {
        "epochs": 500,
        "optimizer": "sgd",
        "learning_rate": 0.01,
        "exp_gamma": 0.97,
        "weight_decay": 5e-4,
        "momentum": 0.9,
        "model": "gcn",
        "fc_layers": 3, "hidden_channels": 128,
        "connectome_layer": 2,
        "eta_star": 0.42, "t0": 1600, "alpha": 0.52,
        "gamma_up": 1.20, "gamma_down": 0.85, "gamma_late": 0.985,
        "cooldown": 4, "n_trigger": 6, "N_ratio": 0.88,
        "robust_w": 13, "mad_k": 3.6, "K_warm": 4,
    },

    "enzymes": {
        "epochs": 500,
        "optimizer": "sgd",
        "learning_rate": 0.01,
        "exp_gamma": 0.97,
        "weight_decay": 5e-4,
        "momentum": 0.9,
        "model": "gat",
        "fc_layers": 3, "hidden_channels": 128,
        "connectome_layer": 2,
        "eta_star": 0.42, "t0": 1600, "alpha": 0.52,
        "gamma_up": 1.20, "gamma_down": 0.85, "gamma_late": 0.985,
        "cooldown": 4, "n_trigger": 6, "N_ratio": 0.88,
        "robust_w": 13, "mad_k": 3.6, "K_warm": 4,
    },
}

# Directory helpers  
def _norm_token(s: Optional[str]) -> str:
    """Filesystem-safe, lowercase token."""
    if s is None:
        return ""
    return (
        str(s).strip().lower()
        .replace(" ", "_").replace("/", "_").replace(":", "_").replace("-", "_")
    )

VALID_MODELS: Set[str] = {"resnet18", "gcn", "gat"}

def modeldir_for(dataset_name: str) -> str:
    """Strict: dataset must exist and have a valid 'model' key."""
    ds = str(dataset_name).lower()
    cfg = DATASET_CONFIGS.get(ds)
    if cfg is None:
        raise KeyError(f"Unknown dataset '{ds}'. Please add it to DATASET_CONFIGS.")
    m = str(cfg.get("model", "")).lower()
    if m not in VALID_MODELS:
        raise ValueError(f"Invalid or missing model for dataset '{ds}'. Use one of {sorted(VALID_MODELS)}.")
    return _norm_token(m)

def _method_dir(method: Optional[str]) -> str:
    """Canonicalize/validate method; empty => no method folder."""
    return normalize_method_name(method) if method else ""

def ensure_directories() -> None:
    """Create base directories."""
    for d in [DATA_DIR, LOG_DIR, MODEL_STATES_DIR, CORRELATION_MATRICES_DIR, PLOTS_DIR, PRINTOUT_DIR, STDOUT_DIR]:
        os.makedirs(d, exist_ok=True)

def get_log_path(task, dataset_name, by_batches: bool = False, method: Optional[str] = None) -> str:
    """log/<task>/<dataset>/<model>/<method>[/by_batches]"""
    modeldir = modeldir_for(dataset_name)
    path = os.path.join(LOG_DIR, str(task), str(dataset_name), modeldir)
    mdir = _method_dir(method)
    if mdir:
        path = os.path.join(path, mdir)
    if by_batches:
        path = os.path.join(path, "by_batches")
    return path

def get_model_states_path(task, dataset_name, by_batches: bool = False, method: Optional[str] = None) -> str:
    """model_states/<task>/<dataset>/<model>/<method>[/by_batches]"""
    modeldir = modeldir_for(dataset_name)
    path = os.path.join(MODEL_STATES_DIR, str(task), str(dataset_name), modeldir)
    mdir = _method_dir(method)
    if mdir:
        path = os.path.join(path, mdir)
    if by_batches:
        path = os.path.join(path, "by_batches")
    return path

def get_correlation_matrices_path(task, dataset_name, by_batches: bool = False) -> str:
    """correlation_matrices/<task>/<dataset>/<model>[/by_batches] (method-agnostic)"""
    modeldir = modeldir_for(dataset_name)
    path = os.path.join(CORRELATION_MATRICES_DIR, str(task), str(dataset_name), modeldir)
    if by_batches:
        path = os.path.join(path, "by_batches")
    return path

def get_plots_path(task, dataset_name, method: Optional[str] = None) -> str:
    """plots/<task>/<dataset>/<model>/<method>"""
    modeldir = modeldir_for(dataset_name)
    path = os.path.join(PLOTS_DIR, str(task), str(dataset_name), modeldir)
    mdir = _method_dir(method)
    if mdir:
        path = os.path.join(path, mdir)
    return path

# Convenience accessor 
def get_dataset_config(dataset_name: str) -> Dict[str, Any]:
    """Return the flat per-dataset config."""
    ds = str(dataset_name).lower()
    if ds not in DATASET_CONFIGS:
        raise KeyError(f"Unknown dataset '{ds}'. Available: {sorted(DATASET_CONFIGS.keys())}")
    return DATASET_CONFIGS[ds]
