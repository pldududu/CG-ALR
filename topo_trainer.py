import os
import time
import copy
import json
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import wasserstein_distance
from typing import Optional
import config
from models import make_model  
from torch.utils.data import DataLoader, Subset
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch_geometric.data import Data, Dataset as PyGDataset
from ripser import ripser
from persim import wasserstein as persim_wasserstein, sliced_wasserstein, bottleneck, heat
from scipy.sparse.csgraph import minimum_spanning_tree

# DoG
DoG = None
CONNECTOME_TAP = os.environ.get("CONNECTOME_TAP", "fc1_pre")
from dog import DoG as _DoG
DoG = _DoG


LOG_EVERY = int(os.environ.get("LOG_EVERY", "200"))

# helpers 
@torch.no_grad()
def collect_fc_activations(model, loader, which="fc1_pre", device="cpu", max_batches=None):
    model.eval()
    feats = []
    n = 0
    for data in loader:
        if hasattr(data, "x") and hasattr(data, "edge_index"):
            x, edge_index, batch = data.x.to(device), data.edge_index.to(device), data.batch.to(device)
            z = model.activations(x, edge_index=edge_index, batch=batch, which=which)
        else:
            raise RuntimeError("Expected PyG DataBatch for graph datasets.")
        feats.append(z.detach().cpu())
        n += 1
        if max_batches is not None and n >= max_batches:
            break
    if not feats:
        return np.zeros((0, 0), dtype=np.float32)
    return torch.cat(feats, dim=0).numpy().astype(np.float32)

def robust_corr(X, rowvar=True, eps=1e-12):
    x = np.asarray(X, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 2:
        return np.zeros((x.shape[-1], x.shape[-1]), dtype=np.float64)
    if rowvar:
        x = x.T
    xm = x - np.nanmean(x, axis=1, keepdims=True)
    var = np.nanmean(xm * xm, axis=1, keepdims=True)
    std = np.sqrt(np.maximum(var, eps))
    cov = (xm @ xm.T) / max(x.shape[1], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / (std @ std.T)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.clip(corr, -1.0, 1.0)
    return np.abs(corr).astype(np.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def adj2pers(adj: np.ndarray) -> list:
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or adj.shape[0] == 0:
        return []
    inverted = 1.0 - adj
    mst_inv = minimum_spanning_tree(inverted)
    mst_mask = mst_inv.toarray() > 0
    mst_orig = adj * mst_mask
    non_mst = adj - mst_orig
    upper = np.triu(non_mst, k=1)
    cycles = upper[upper > 0]
    return sorted(cycles.tolist(), reverse=True)

def compute_persistence_diagram_from_correlation(corr_matrix):
    dist = 1.0 - np.abs(corr_matrix)
    result = ripser(dist, maxdim=1, distance_matrix=True)
    dgm_h1 = result["dgms"][1]
    return dgm_h1

def compute_l2_persistence(dgm_h1: np.ndarray) -> float:
    if dgm_h1.size == 0:
        return 0.0
    pers = dgm_h1[:, 1] - dgm_h1[:, 0]
    return float(np.linalg.norm(pers, ord=2))



def extract_features(model, data, device="cpu", batch_size=128):
    """Batched backbone features (image) Tensor on CPU."""
    model.to(device)
    model.eval()
    feats = []
    with torch.no_grad():
        n = int(data.size(0))
        for i in range(0, n, batch_size):
            xb = data[i : min(i + batch_size, n)].to(device)
            if hasattr(model, "module") and hasattr(model.module, "extract_features"):
                out = model.module.extract_features(xb)
            elif hasattr(model, "extract_features"):
                out = model.extract_features(xb)
            else:
                out = model(xb)
            feats.append(out.detach().cpu() if isinstance(out, torch.Tensor) else torch.from_numpy(np.asarray(out)))
    if not feats:
        return torch.empty((0, 0))
    return torch.cat(feats, dim=0)

def test_acc(model, test_data, test_labels, device="cpu", batch_size=512):
    if isinstance(test_data, np.ndarray):
        test_data = torch.from_numpy(test_data)
    if isinstance(test_labels, np.ndarray):
        test_labels = torch.from_numpy(test_labels)
    model.to(device)
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="mean")
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        num_samples = int(test_data.size(0))
        for i in range(0, num_samples, batch_size):
            end = min(i + batch_size, num_samples)
            bx = test_data[i:end].to(device)
            by = test_labels[i:end].to(device)
            out = model(bx)
            l = loss_fn(out, by)
            total_loss += float(l.item()) * (end - i)
            _, pred = torch.max(out, 1)
            correct += (pred == by).sum().item()
            total += (end - i)
    avg_loss = total_loss / total if total > 0 else float("nan")
    acc = correct / total if total > 0 else 0.0
    return acc, avg_loss

def test_acc_graph(model, loader, device="cpu"):
    model.to(device)
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="mean")
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            l = loss_fn(out, data.y)
            total_loss += float(l.item()) * data.y.size(0)
            _, pred = torch.max(out, dim=1)
            correct += int((pred == data.y).sum().item())
            total += int(data.y.size(0))
    if total == 0:
        return 0.0, float("inf")
    return correct / total, total_loss / total

def _is_graph_dataset(ds_or_name) -> bool:
    if isinstance(ds_or_name, str):
        ds = ds_or_name.lower().replace("-", "")
        return ds in {"mutag", "enzymes", "proteins"}
    ds = ds_or_name
    if PyGDataset is not None and isinstance(ds, PyGDataset):
        return True
    if hasattr(ds, "dataset"):
        try:
            return _is_graph_dataset(ds.dataset)
        except Exception:
            pass
    try:
        sample = ds[0] if hasattr(ds, "__getitem__") else None
        if Data is not None and sample is not None and isinstance(sample, Data):
            return True
        if sample is not None and (hasattr(sample, "x") and hasattr(sample, "edge_index")):
            return True
    except Exception:
        pass
    return False

# method canonicalization for both algorithm & directory
DIST_SHORT = {"TOP","WD","SWK","BD","HK"}
OUR_CANONICAL = {
    "cg_alr/top":"TOP",
    "cg_alr/wd":"WD",
    "cg_alr/swk":"SWK",
    "cg_alr/bd":"BD",
    "cg_alr/hk":"HK",
}
BASELINES = {"sgd-cosine","sgd-step","sgd-exp","sgd-plateau","sgd-constant","dog"}

def _algo_code_from_method(meth: str) -> str:
    """Return short code TOP/WD/SWK/BD/HK if cg_alr/*; else '' for baselines."""
    if not meth:
        return ""
    m = meth.lower()
    if m in OUR_CANONICAL:
        return OUR_CANONICAL[m]
    u = m.upper()
    if u in DIST_SHORT:
        return u
    return ""

def _method_for_dirs(meth: Optional[str]) -> Optional[str]:
    """Ensure method passed to config.* path helpers is canonical (or None)."""
    if not meth:
        return None
    m = meth.strip().lower()
    if m in BASELINES or m in OUR_CANONICAL:
        return m
    # map short codes to cg_alr/*
    short_map = {"top":"cg_alr/top","wd":"cg_alr/wd","swk":"cg_alr/swk","bd":"cg_alr/bd","hk":"cg_alr/hk"}
    if m in short_map:
        return short_map[m]
    # tolerate uppercase short inputs
    if m.upper() in DIST_SHORT:
        return short_map[m.lower()]
    # unknown -> no method folder
    return None

# Training loop
DIST_METHODS = DIST_SHORT  

def train_loops(
    dataloader,
    model,
    loss_fn,
    optimizer,
    num_epochs,
    model_idx,
    dataset_name,
    best_hyperparam,
    device="cpu",
    save_path=None,
    test_data=None,
    test_labels=None,
    task="study1",
    val_data=None,
    val_labels=None,
    train_data=None,
    train_labels=None,
    scheduler=None,
):
    model.to(device)

    # detect graph data once
    if hasattr(dataloader, "dataset"):
        is_graph = _is_graph_dataset(dataloader.dataset)
    else:
        ds_name = str(dataset_name).lower().replace("-", "")
        is_graph = ds_name in {"mutag", "enzymes", "proteins"}

    # epochs defaults
    epochs = int(best_hyperparam.get("epochs", 90))
    n_ratio = float(best_hyperparam.get("N_ratio", 0.6))
    best_hyperparam["N"] = max(1, int(n_ratio * epochs))

    # Envelope params
    t0 = float(best_hyperparam.get("t0", 1000.0))
    alpha = float(best_hyperparam.get("alpha", 0.6))

    # Parse eta* / eta0_internal
    eta0_internal = None
    eta_star = None
    eta_init_from_shell = None
    current_method = str(best_hyperparam.get("method", "")).upper()
    env_eta_init = os.environ.get("ETA0_VALUE") or os.environ.get("OVERRIDE_ETA0")

    if current_method in DIST_METHODS and env_eta_init:
        eta_star_val = float(env_eta_init)
        eta0_internal = eta_star_val * (t0 ** alpha)
        eta_star = eta_star_val
        eta_init_from_shell = float(eta_star)
        print(f"[DEBUG] Distance method {current_method}: eta_star={eta_star}, eta0_internal={eta0_internal:.6g}")
    else:
        if "eta_star" in best_hyperparam and best_hyperparam.get("eta_star") is not None:
            cand = float(best_hyperparam.get("eta_star"))
            if cand <= 1.0:
                eta_star = cand
                eta0_internal = eta_star * (t0 ** alpha)
            else:
                eta0_internal = cand
                eta_star = eta0_internal / (t0 ** alpha)
        elif "eta0" in best_hyperparam and best_hyperparam.get("eta0") is not None:
            cand = float(best_hyperparam.get("eta0"))
            if cand <= 1.0:
                eta_star = cand
                eta0_internal = eta_star * (t0 ** alpha)
            else:
                eta0_internal = cand
                eta_star = eta0_internal / (t0 ** alpha)
        elif "learning_rate" in best_hyperparam and best_hyperparam.get("learning_rate") is not None:
            cand = float(best_hyperparam.get("learning_rate"))
            if cand <= 1.0:
                eta_star = cand
                eta0_internal = eta_star * (t0 ** alpha)
            else:
                eta0_internal = cand
                eta_star = eta0_internal / (t0 ** alpha)
        else:
            eta_star = 0.1
            eta0_internal = eta_star * (t0 ** alpha)

    # write back (for downstream CSV)
    best_hyperparam["eta_star"] = float(eta_star)
    best_hyperparam["eta0"] = float(eta0_internal)
    eta_init_from_shell = float(eta_star)

    if str(best_hyperparam.get("method", "")).upper() in DIST_METHODS:
        print(
            f"[DEBUG] ADAPT/init method={best_hyperparam.get('method')} "
            f"model_idx={model_idx} eta_star={eta_star:.4g} eta0_internal={eta0_internal:.4g} "
            f"(t0={t0}, alpha={alpha})"
        )

    # Controller
    psi_min = float(best_hyperparam.get("psi_min", 0.2))
    psi_max = float(best_hyperparam.get("psi_max", 3.0))
    gamma_down  = float(best_hyperparam.get("gamma_down", 0.7))
    gamma_up    = float(best_hyperparam.get("gamma_up", 1.12))
    gamma_late  = float(best_hyperparam.get("gamma_late", 0.95))
    n_trig      = int(best_hyperparam.get("n_trigger", 2))
    K_cool      = int(best_hyperparam.get("cooldown", 2))
    N_late      = int(best_hyperparam.get("N", max(1, int(0.6 * epochs))))
    K_warm      = int(best_hyperparam.get("K_warm", 3))
    w_window    = int(best_hyperparam.get("robust_w", 5))
    mad_k       = float(best_hyperparam.get("mad_k", 1.5))
    beta = float(best_hyperparam.get("beta", 0.9))
    tau  = float(best_hyperparam.get("tau", 1e-4))
    base_eps = float(best_hyperparam.get("eps", 0.01))

    # probe policy: distance-only
    method_tag_alg = str(best_hyperparam.get("method", "unknown"))
    short_code = _algo_code_from_method(method_tag_alg)
    if short_code in DIST_METHODS:
        P = int(os.environ.get("PROBE_P", "50000"))
        print(f"[INFO] Distance method {short_code}: using probe set size P={P}")
    else:
        P = 0
        print(f"[INFO] Non-distance method {method_tag_alg}: disabling probe computation (P=0)")

    probe_batch   = int(os.environ.get("PROBE_BATCH", "128"))
    probe_workers = int(os.environ.get("PROBE_WORKERS", "4"))

    # PD 
    H_set = [1]
    lam = np.array([1.0], dtype=float)
    pd_w_p = int(best_hyperparam.get("pd_w_p", 1))
    swk_K = int(best_hyperparam.get("swk_K", 50))
    swk_p = int(best_hyperparam.get("swk_p", 1))

    #  Paths 
    method_for_dirs = _method_for_dirs(best_hyperparam.get("method", None))
    log_base = config.get_log_path(task, dataset_name, by_batches=False, method=method_for_dirs)
    os.makedirs(log_base, exist_ok=True)
    psi_fp = os.path.join(log_base, f"psi_log_{model_idx}.csv")
    lr_fp = os.path.join(log_base, f"lr_log_{model_idx}.csv")
    metrics_fp = os.path.join(log_base, f"metrics_{model_idx}.csv")

    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)

    if not os.path.exists(psi_fp):
        with open(psi_fp, "w") as f:
            f.write("epoch,W_e,psi\n")
    if not os.path.exists(lr_fp):
        with open(lr_fp, "w") as f:
            f.write("global_step,epoch,batch_idx,lr,bar_eta,psi\n")
    if not os.path.exists(metrics_fp):
        with open(metrics_fp, "w") as f:
            f.write(",".join([
                "epoch","step","train_loss","val_loss","val_acc","train_acc","test_acc",
                "eta_base","psi","eta_eff","lr","seed","dataset","model","model_idx",
                "method","lr_hparam","eta_init","wall_time_sec"
            ]) + "\n")

    # Running state
    state_dicts, epoch_losses = [], []
    start_time = time.time()
    global_step = 0
    method_display = str(best_hyperparam.get("method", "sgd-constant"))
    seed = int(best_hyperparam.get("seed", -1))

    psi = 1.0
    c_cool = 0
    c_hi = 0
    c_lo = 0
    prev_state = {"v": None, "H": None, "PD": None}
    hat_W = 0.0
    delta_history = []
    best_test_acc, best_test_epoch, best_test_loss = -float("inf"), -1, float("inf")

    probe_source = str(best_hyperparam.get("probe_source", "train")).lower()
    fixed_probe_indices = None
    if probe_source == "train" and train_data is not None:
        P_eff = min(P, len(train_data))
        if P_eff > 0:
            np.random.seed(seed if seed >= 0 else 42)
            if P_eff < len(train_data):
                fixed_probe_indices = np.random.choice(len(train_data), P_eff, replace=False)
            else:
                fixed_probe_indices = np.arange(P_eff)
            print(f"[DEBUG] Fixed probe indices generated: {len(fixed_probe_indices)} samples from training set")

    # Epoch Loop 
    for ep in range(epochs):
        model.train()
        epoch_loss_sum = 0.0
        total_samples = 0
        correct = 0
        epoch_bar_etas = []
        epoch_lr_vals = []

        # mini-batch training 
        for batch_idx, batch in enumerate(dataloader):
            if is_graph:
                data_b = batch.to(device)
                X = data_b.x
                y = data_b.y
                model_input = (X, data_b.edge_index, data_b.batch)
            else:
                X, y = batch
                X = X.to(device, non_blocking=True, memory_format=torch.channels_last)
                y = y.to(device, non_blocking=True)
                model_input = (X,)

            use_adapt = short_code in DIST_METHODS
            if use_adapt:
                bar_eta_t = float(eta0_internal / ((global_step + t0) ** alpha))
                eff_lr = bar_eta_t * psi
                for pg in optimizer.param_groups:
                    pg["lr"] = eff_lr
            else:
                curr_lr = float(optimizer.param_groups[0]["lr"])
                bar_eta_t = curr_lr
                eff_lr = curr_lr

            epoch_bar_etas.append(bar_eta_t)
            epoch_lr_vals.append(eff_lr)
            if LOG_EVERY > 0 and (global_step % LOG_EVERY == 0):
                with open(lr_fp, "a") as f:
                    f.write(f"{global_step},{ep},{batch_idx},{eff_lr:.8e},{bar_eta_t:.8e},{psi:.8e}\n")

            optimizer.zero_grad()
            out = model(*model_input)
            loss = loss_fn(out, y)
            if torch.isnan(loss).any():
                print(f"[ERROR] NaN loss @ epoch {ep} batch {batch_idx}")
                continue
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                batch_loss = float(nn.CrossEntropyLoss(reduction="mean")(out, y).item())
            epoch_loss_sum += batch_loss * y.size(0)
            _, pred = torch.max(out, 1)
            correct += (pred == y).sum().item()
            total_samples += y.size(0)
            global_step += 1

        train_loss = epoch_loss_sum / total_samples if total_samples > 0 else float("nan")
        train_acc = correct / total_samples if total_samples > 0 else float("nan")
        epoch_losses.append(train_loss)

        # Step 2: compute topological signature (distance-only)
        eval_model = model
        probe_loader = None
        W_e = float("nan")
        v_e = []
        S = None

        if P > 0 and train_data is not None:
            base_ds = dataloader.dataset
            print(f"[DEBUG] epoch {ep}: Distance method, computing probe features")
            eval_model.eval()
            with torch.no_grad():
                N_total = len(base_ds)
                P_eff = min(P, N_total)
                print(f"[DEBUG] epoch {ep}: Dataset size N_total={N_total}, P_requested={P}, P_effective={P_eff}")

                if fixed_probe_indices is None:
                    rng = np.random.default_rng(seed if seed >= 0 else 42)
                    probe_idx = rng.choice(N_total, size=P_eff, replace=False)
                else:
                    probe_idx = fixed_probe_indices

                is_graph_ds = _is_graph_dataset(base_ds)
                probe_ds = Subset(base_ds, probe_idx)
                if is_graph_ds:
                    if GeoDataLoader is None:
                        raise RuntimeError("torch_geometric not available but graph dataset detected.")
                    probe_loader = GeoDataLoader(
                        probe_ds, batch_size=probe_batch, shuffle=False,
                        num_workers=probe_workers, persistent_workers=False
                    )
                else:
                    pin_memory = torch.cuda.is_available()
                    probe_loader = DataLoader(
                        probe_ds, batch_size=probe_batch, shuffle=False,
                        num_workers=probe_workers, pin_memory=pin_memory, persistent_workers=False
                    )

            feats_list = []
            for b in probe_loader:
                if is_graph:
                    data_b = b.to(device)
                    z = eval_model.activations(
                        data_b.x, edge_index=data_b.edge_index, batch=data_b.batch,
                        which=CONNECTOME_TAP
                    )
                    feats_b = z.detach().float().cpu().numpy()
                else:
                    X_batch, _ = b
                    X_batch = X_batch.to(device, non_blocking=True)
                    out = extract_features(eval_model, X_batch, device=device, batch_size=X_batch.size(0))
                    feats_b = out.float().cpu().numpy() if isinstance(out, torch.Tensor) else np.asarray(out)
                if feats_b is not None and np.size(feats_b) > 0:
                    feats_list.append(feats_b)

            if len(feats_list) > 0:
                feats_np = np.concatenate(feats_list, axis=0)
                S = robust_corr(feats_np, rowvar=False)
                np.fill_diagonal(S, 0.0)
                v_e = adj2pers(S)
            else:
                # No probe features, skip distance computation for this epoch
                print(f"[WARN] epoch {ep}: No probe features extracted, skipping distance computation.")
                S = None
            eval_model.train()

        # ΔW/ψ update (distance-only)
        if (short_code in DIST_METHODS) and (len(v_e) > 0 or ep == 0):
            if S is None:
                # No probe features, skip distance computation for this epoch
                W_e = float("nan")
                delta_W = 0.0
            elif ep == 0:
                if short_code == "TOP":
                    prev_state["v"] = v_e
                elif short_code in {"WD","BD","SWK","HK"}:
                    Dmat = 1.0 - np.abs(S)
                    np.fill_diagonal(Dmat, 0.0)
                    dgms_full = ripser(Dmat, distance_matrix=True, maxdim=max(H_set))["dgms"]
                    prev_state["PD"] = {d: dgms_full[d] for d in H_set}
                W_e = 0.0
                hat_W = 0.0
                delta_W = 0.0
            else:
                if short_code == "TOP":
                    a = np.sort(np.asarray(v_e, dtype=float)) if len(v_e) > 0 else np.array([0.0])
                    b_prev = prev_state.get("v", None)
                    b = np.sort(np.asarray(b_prev, dtype=float)) if (b_prev is not None and len(b_prev) > 0) else np.array([0.0])
                    W_e = float(wasserstein_distance(a, b))
                    prev_state["v"] = v_e
                elif short_code in {"WD","BD","SWK","HK"}:
                    Dmat = 1.0 - np.abs(S)
                    np.fill_diagonal(Dmat, 0.0)
                    dgms_full = ripser(Dmat, distance_matrix=True, maxdim=max(H_set))["dgms"]
                    PD_curr = {d: dgms_full[d] for d in H_set}
                    PD_prev = prev_state.get("PD", None)

                    if PD_prev is None:
                        W_e = 0.0
                    else:
                        W_sum = 0.0
                        for idx, d in enumerate(H_set):
                            curr = PD_curr.get(d, np.zeros((0, 2)))
                            prev = PD_prev.get(d, np.zeros((0, 2)))
                            if short_code == "WD":
                                Wd = float(persim_wasserstein(curr, prev, p=pd_w_p))
                            elif short_code == "SWK":
                                Wd = float(sliced_wasserstein(curr, prev, M=swk_K, p=swk_p))
                            elif short_code == "BD":
                                Wd = float(bottleneck(curr, prev))
                            else:  # HK
                                Wd = float(heat(curr, prev))
                            W_sum += float(lam[idx] * Wd)
                        W_e = W_sum
                    prev_state["PD"] = PD_curr
                else:
                    a = np.sort(np.asarray(v_e, dtype=float)) if len(v_e) > 0 else np.array([0.0])
                    b_prev = prev_state.get("v", None)
                    b = np.sort(np.asarray(b_prev, dtype=float)) if (b_prev is not None and len(b_prev) > 0) else np.array([0.0])
                    W_e = float(wasserstein_distance(a, b))
                    prev_state["v"] = v_e

                if hat_W <= 0.0:
                    delta_W = 0.0
                    hat_W = W_e
                else:
                    delta_W = abs(W_e - hat_W) / (hat_W + tau)
                    hat_W = beta * hat_W + (1 - beta) * W_e

            if ep == 0:
                eps_e = base_eps
            else:
                hist = np.asarray(delta_history[-w_window:]) if w_window > 0 else np.asarray([])
                if hist.size > 0:
                    med = float(np.median(hist))
                    mad = float(np.median(np.abs(hist - med)))
                    eps_e = med + mad_k * mad
                else:
                    eps_e = base_eps

            if c_cool > 0:
                psi_raw = 1.0
                c_cool -= 1
                c_hi = 0; c_lo = 0
            elif ep < K_warm:
                psi_raw = 1.0
            else:
                if delta_W > eps_e:
                    psi_raw = gamma_down
                    c_hi += 1; c_lo = 0
                    if c_hi >= n_trig:
                        c_hi = 0
                        c_cool = K_cool
                else:
                    if (ep + 1) <= N_late:
                        psi_raw = gamma_up
                    else:
                        psi_raw = gamma_late
                    c_lo += 1; c_hi = 0
                    if c_lo >= n_trig:
                        c_lo = 0
                        c_cool = K_cool
            psi = max(psi_min, min(psi_max, psi * psi_raw))
            if ep > 0:
                delta_history.append(delta_W)
        else:
            # non-distance: skip W/psi
            print(f"epoch {ep}: Non-distance method '{method_tag_alg}', skipping W_e/ΔW_e/ψ computation")
            W_e = float("nan")
            delta_W = 0.0

        # write psi_log
        with open(psi_fp, "a") as f:
            f.write(f"{ep},{W_e if W_e is not None else float('nan')},{psi}\n")

        # val/test
        val_acc, val_loss = (float("nan"), float("nan"))
        test_acc_epoch, test_loss_epoch = (float("nan"), float("nan"))

        if is_graph and (val_data is not None) and hasattr(val_data, "__iter__"):
            val_acc, val_loss = test_acc_graph(eval_model, val_data, device=device)
        elif (val_data is not None) and (val_labels is not None):
            val_acc, val_loss = test_acc(eval_model, val_data, val_labels, device=device)

        if is_graph and (test_data is not None) and hasattr(test_data, "__iter__"):
            test_acc_epoch, test_loss_epoch = test_acc_graph(eval_model, test_data, device=device)
        elif (test_data is not None) and (test_labels is not None):
            test_acc_epoch, test_loss_epoch = test_acc(eval_model, test_data, test_labels, device=device)

        # save state_dict
        save_sd = eval_model.module.state_dict() if isinstance(eval_model, nn.DataParallel) else eval_model.state_dict()
        state_dicts.append(copy.deepcopy(save_sd))
        if save_path is not None:
            stage_dir = os.path.join(save_path, f"stage_{ep}")
            os.makedirs(stage_dir, exist_ok=True)
            torch.save(save_sd, os.path.join(stage_dir, f"{model_idx}.pth"))

        if not math.isnan(test_acc_epoch) and test_acc_epoch > best_test_acc:
            best_test_acc = test_acc_epoch
            best_test_epoch = ep
            best_test_loss = test_loss_epoch

        # write metrics
        wall_time = time.time() - start_time
        bar_eta_mean = float(np.mean(epoch_bar_etas)) if epoch_bar_etas else (eta0_internal / (t0 ** alpha))
        eta_eff_mean = float(np.mean(epoch_lr_vals)) if epoch_lr_vals else bar_eta_mean * psi
        model_name = getattr(model, "__class__", type(model)).__name__

        # lr_hparam / eta_init fields
        if short_code in DIST_METHODS:
            lr_hparam_value = ""
            eta_init_val = (
                float(eta_init_from_shell)
                if eta_init_from_shell is not None
                else (float(eta_star) if eta_star is not None else float(best_hyperparam.get("eta_star", "nan")))
            )
            if eta_init_val is None or (isinstance(eta_init_val, (int, float)) and math.isnan(float(eta_init_val))):
                eta_init_field = ""
            else:
                eta_init_field = round(float(eta_init_val), 6)
        else:
            lr_hparam_value = float(best_hyperparam.get("learning_rate", "nan"))
            eta_init_val = lr_hparam_value
            lr_hparam_value = float(lr_hparam_value) if lr_hparam_value not in ("", None) else ""
            if eta_init_val is None or (isinstance(eta_init_val, (int, float)) and math.isnan(float(eta_init_val))):
                eta_init_field = ""
            else:
                eta_init_field = round(float(eta_init_val), 6)

        row = {
            "epoch": ep,
            "step": global_step,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "train_acc": float(train_acc),
            "test_acc": float(test_acc_epoch),
            "eta_base": float(bar_eta_mean),
            "psi": float(psi),
            "eta_eff": float(eta_eff_mean),
            "lr": float(eta_eff_mean),
            "seed": int(seed),
            "dataset": dataset_name,
            "model": model_name,
            "model_idx": int(model_idx),
            "method": method_display,
            "lr_hparam": float(lr_hparam_value) if not (lr_hparam_value == "") else "",
            "eta_init": eta_init_field,
            "wall_time_sec": float(wall_time)
        }
        pd.DataFrame([row]).to_csv(metrics_fp, mode="a", header=False, index=False)

        # step scheduler (baselines only)
        if scheduler is not None and (short_code not in DIST_METHODS):
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                drive_loss = val_loss if not math.isnan(val_loss) else train_loss
                scheduler.step(drive_loss)
            else:
                scheduler.step()

    # summary
    summary_file = os.path.join(log_base, "experiment_summary.csv")
    summary_exists = os.path.exists(summary_file) and os.path.getsize(summary_file) > 0
    summary_row = {
        "model_idx": model_idx,
        "seed": int(seed),
        "dataset": dataset_name,
        "epochs": int(epochs),
        "final_train_loss": float(epoch_losses[-1]) if epoch_losses else float("nan"),
        "final_test_acc": float(test_acc_epoch) if best_test_epoch >= 0 else float("nan"),
        "final_test_loss": float(test_loss_epoch) if best_test_epoch >= 0 else float("nan"),
        "best_test_acc": float(best_test_acc) if best_test_epoch >= 0 else float("nan"),
        "best_test_epoch": int(best_test_epoch) if best_test_epoch >= 0 else -1,
        "best_test_loss": float(best_test_loss) if best_test_epoch >= 0 else float("nan"),
        "psi_mean": float(np.mean([psi])),
        "psi_std": float("nan"),
        "hyperparameters": json.dumps(best_hyperparam),
    }
    pd.DataFrame([summary_row]).to_csv(summary_file, mode="a", header=not summary_exists, index=False)
    return epoch_losses, state_dicts


def train_model(
    full_loader,
    best_hyperparam,
    index,
    dataset_name,
    task,
    device="cpu",
    save_model=True,
    test_data=None,
    test_labels=None,
    val_data=None,
    val_labels=None,
    train_data=None,
    train_labels=None,
):
    ds = dataset_name.lower().replace("-", "")
    in_ch = None
    n_cls = None

    # infer num_classes/in_channels for graph datasets
    is_graph = ds in {"mutag", "enzymes", "proteins"}
    if is_graph:
        in_ch = int(getattr(full_loader.dataset, "num_features"))
        n_cls = int(getattr(full_loader.dataset, "num_classes", 2))
    else:
        cfg = config.get_dataset_config(dataset_name)
        n_cls = int(cfg.get("num_classes", 10 if ds=="cifar10" else (100 if ds in {"cifar100","miniimagenet"} else 10)))

    model = make_model(dataset_name, num_classes=n_cls, in_channels=in_ch)
    model.to(device)
    loss = nn.CrossEntropyLoss()

    l2_lambda = best_hyperparam.get("l2_lambda", 0.0)
    optimizer_name = best_hyperparam.get("optimizer", "sgd").lower()
    method_token = str(best_hyperparam.get("method", "sgd-constant")).lower()
    learning_rate = best_hyperparam.get("learning_rate", 0.01)
    params = [p for p in model.parameters() if p.requires_grad] or list(model.parameters())

    if method_token == "dog":
        if DoG is None:
            raise ImportError("DoG optimizer not available. Please install: pip install -U dog-optimizer")
        reps_rel = float(os.environ.get("OVERRIDE_REPS_REL", str(best_hyperparam.get("reps_rel", 1e-6))))
        dog_eps  = float(os.environ.get("OVERRIDE_DOG_EPS", str(best_hyperparam.get("dog_eps", 1e-8))))
        optimizer = DoG(params, lr=1.0, weight_decay=l2_lambda, reps_rel=reps_rel, eps=dog_eps)
        print(f"[DEBUG] DoG hyperparams: reps_rel={reps_rel}, eps={dog_eps}")

    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(params, lr=learning_rate, weight_decay=l2_lambda)
    else:
        optimizer = torch.optim.SGD(params, lr=learning_rate,
                                    momentum=best_hyperparam.get("momentum", 0.9),
                                    weight_decay=l2_lambda)

    # schedulers for baselines only
    short_code = _algo_code_from_method(method_token)
    scheduler = None
    if short_code == "":  
        if method_token == "sgd-exp":
            gamma = float(best_hyperparam.get("exp_gamma", 0.97))
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
        elif method_token == "sgd-step":
            step_size = int(best_hyperparam.get("step_size", 30))
            step_gamma = float(best_hyperparam.get("step_gamma", 0.1))
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=step_gamma)
        elif method_token == "sgd-cosine":
            T_max = int(best_hyperparam.get("cosine_T_max", best_hyperparam.get("epochs", 50)))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
        elif method_token == "sgd-plateau":
            factor = float(best_hyperparam.get("plateau_factor", 0.1))
            patience = int(best_hyperparam.get("plateau_patience", 5))
            min_lr = float(best_hyperparam.get("plateau_min_lr", 0.0))
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=factor, patience=patience, min_lr=min_lr
            )

    method_for_dirs = _method_for_dirs(best_hyperparam.get("method", None))
    file_path = (config.get_model_states_path(task, dataset_name, by_batches=False, method=method_for_dirs)
                 if save_model else None)

    # Only return the final state_dict (dict), not the list
    epoch_losses, state_dicts = train_loops(full_loader, model, loss, optimizer, best_hyperparam.get("epochs", 1), index,
                       dataset_name, best_hyperparam, device=device, save_path=file_path, test_data=test_data,
                       test_labels=test_labels, task=task,
                       val_data=val_data, val_labels=val_labels, train_data=train_data, train_labels=train_labels,
                       scheduler=scheduler)
    if state_dicts:
        return state_dicts[-1]
    else:
        return None

def extract_neuron_values(dataset_name, state_dict, data, device="cpu", batch_size=128):
    """Load state_dict and return backbone features (image)."""
    if data is None:
        return np.array([[]])
    model = make_model(dataset_name, num_classes=config.get_dataset_config(dataset_name).get("num_classes", 10))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    with torch.no_grad():
        data_t = torch.from_numpy(data).float() if isinstance(data, np.ndarray) else data
        feats = extract_features(model, data_t, device=device, batch_size=batch_size)
        return feats.cpu().numpy() if isinstance(feats, torch.Tensor) else np.asarray(feats)

def train_single_network_and_save_all(
    network_idx,
    full_loader,
    best_hyperparam,
    test_data,
    test_labels,
    dataset_name,
    task,
    device="cpu",
    save_model=True,
    train_data=None,
    train_labels=None,
    val_data=None,
    val_labels=None,
):
    """Train a single network and return (test_acc, test_loss)."""
    print(f"[INFO] train_single_network_and_save_all idx={network_idx}, dataset={dataset_name}")
    final_state_dict = train_model(
        full_loader, best_hyperparam, network_idx, dataset_name, task,
        device=device, save_model=save_model, test_data=test_data, test_labels=test_labels,
        val_data=val_data, val_labels=val_labels, train_data=train_data,
        train_labels=train_labels,
    )

    final_test_acc = float("nan")
    final_test_loss = float("nan")
    if final_state_dict is not None:
        ds_name = str(dataset_name).lower().replace("-", "")
        is_graph_eval = ds_name in {"mutag", "enzymes", "proteins"}

        in_ch_eval = None
        n_cls_eval = None
        if is_graph_eval:
            in_ch_eval = int(getattr(full_loader.dataset, "num_features"))
            n_cls_eval = int(getattr(full_loader.dataset, "num_classes", 2))
        else:
            cfg = config.get_dataset_config(dataset_name)
            n_cls_eval = int(cfg.get("num_classes", 10))

        model_eval = make_model(dataset_name, num_classes=n_cls_eval, in_channels=in_ch_eval)
        model_eval.load_state_dict(final_state_dict)
        model_eval.to(device)

        if is_graph_eval:
            if hasattr(test_data, "__iter__"):
                final_test_acc, final_test_loss = test_acc_graph(model_eval, test_data, device=device)
        else:
            if hasattr(test_data, "__iter__"):
                loss_fn = nn.CrossEntropyLoss(reduction="mean")
                correct, total, total_loss = 0, 0, 0.0
                model_eval.eval()
                with torch.no_grad():
                    for xb, yb in test_data:
                        xb = xb.to(device); yb = yb.to(device)
                        out = model_eval(xb)
                        l = loss_fn(out, yb)
                        total_loss += float(l.item()) * yb.size(0)
                        pred = out.argmax(1)
                        correct += int((pred == yb).sum().item())
                        total += int(yb.size(0))
                if total > 0:
                    final_test_acc = correct / total
                    final_test_loss = total_loss / total
            elif (test_data is not None) and (test_labels is not None):
                final_test_acc, final_test_loss = test_acc(model_eval, test_data, test_labels, device=device)

    torch.cuda.empty_cache()
    print(f"[INFO] Finished idx={network_idx} test_acc={final_test_acc:.4f} test_loss={final_test_loss:.4f}")
    return final_test_acc, final_test_loss

def correlation_graph(neurons: np.ndarray) -> np.ndarray:
    if neurons is None or neurons.size == 0 or neurons.ndim != 2 or neurons.shape[0] < 2:
        return np.array([[0.0]])
    x_np = neurons.astype(np.float64)
    corr = robust_corr(x_np, rowvar=True)
    return np.abs(corr)

def compute_and_save_correlation_matrix(features, base_path, stage_or_batch_str, network_idx, device="cpu"):
    save_dir = os.path.join(base_path, stage_or_batch_str)
    os.makedirs(save_dir, exist_ok=True)
    dist = correlation_graph(features)
    storage_cm_file_path = os.path.join(save_dir, f"{network_idx}.npy")
    np.save(storage_cm_file_path, dist)
    del dist
    torch.cuda.empty_cache()

def train_n_networks(
    n_networks,
    full_loader,
    best_hyperparam,
    test_data,
    test_labels,
    dataset_name,
    task,
    device="cpu",
    save_model=True,
    train_data=None,
    train_labels=None,
    val_data=None,
    val_labels=None,
):
    for network_idx in range(n_networks):
        train_single_network_and_save_all(
            network_idx, full_loader, best_hyperparam,
            test_data, test_labels, dataset_name, task,
            device=device, save_model=save_model,
            train_data=train_data, train_labels=train_labels,
            val_data=val_data, val_labels=val_labels,
        )

def log_cv(dataset_name, best_hyperparam, accuracy, loss, notes="", filename=None):
    """Append a CV/log row into logs/cv_log.csv."""
    if filename is None:
        log_dir = "logs"
        filename = os.path.join(log_dir, "cv_log.csv")
    else:
        log_dir = os.path.dirname(filename)
    os.makedirs(log_dir, exist_ok=True)
    log = pd.DataFrame(
        {
            "Timestamp": pd.Timestamp.now(),
            "Dataset": dataset_name,
            "Hyperparameters": str(best_hyperparam),
            "Accuracy": accuracy,
            "Loss": loss,
            "Notes": notes,
        },
        index=[0],
    )
    header = not os.path.exists(filename)
    log.to_csv(filename, mode="a", header=header, index=False)
    return log