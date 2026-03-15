import os
import sys
import torch
from typing import Dict, Any, List, Tuple, Optional
import topo_trainer as tp
import config
import loading_pipeline as lp


DIST_METHODS = {"TOP", "WD", "SWK", "BD", "HK"}
methods_to_run = [
    "SGD-constant", "SGD-Plateau", "SGD-Step", "SGD-Cosine", "SGD-Exp", "DoG",
    "TOP", "WD", "SWK", "BD", "HK"
]


class TrainingConfig:
    """Configuration management class."""
    
    def __init__(self, args: List[str]):
        self.args = args
        self.device = self._get_device()
        if len(args) < 4:
            print("Usage: run.py <task> <dataset> <unique_id>")
            sys.exit(1)
        self.task = args[1]
        self.dataset = args[2].lower()
        self.model_idx = int(args[3])
        self.single_run = True  
    
    def _get_device(self) -> str:
        """Determine the best available device."""
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        return "cpu"
    def _setup_environment(self):
        pass


class HyperparameterManager:
    """Manages hyperparameter overrides and validation."""
    
    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.base_config = config.get_dataset_config(dataset_name)
    
    def get_hyperparameters(self, method: str, **overrides) -> Dict[str, Any]:
        """Get clean hyperparameters with method-specific overrides."""
        hyperparams = self.base_config.copy()
        
        # Apply epochs override
        hyperparams["epochs"] = int(os.environ.get("NUM_EPOCHS", config.DEFAULT_EPOCHS))   
        # Apply method-specific configuration
        hyperparams["method"] = method       
        # Apply overrides
        hyperparams.update(overrides)        
        # Apply environment overrides
        self._apply_environment_overrides(hyperparams)       
        return hyperparams
    
    def _apply_environment_overrides(self, hyperparams: Dict[str, Any]):
        """Apply environment variable overrides to hyperparameters."""
        # Model override
        if model_override := os.environ.get("OVERRIDE_MODEL"):
            hyperparams["model"] = model_override.lower()       
        # FC layers override
        if fc_override := os.environ.get("OVERRIDE_FC_LAYERS"):
            hyperparams["fc_layers"] = int(fc_override)
        # Seed override
        if seed_override := os.environ.get("OVERRIDE_SEED"):
            hyperparams["seed"] = int(seed_override)      
        # Force from-scratch training
        hyperparams["pretrained"] = False
        hyperparams["finetune"] = "full"


class TrainingRunner:
    def _method_for_dirs(self, meth: Optional[str]) -> Optional[str]:
        if not meth:
            return None
        m = str(meth).strip().lower()
        short_map = {"top":"cg_alr/top", "wd":"cg_alr/wd", "swk":"cg_alr/swk", "bd":"cg_alr/bd", "hk":"cg_alr/hk"}
        baselines = {"sgd-constant","sgd-plateau","sgd-step","sgd-cosine","sgd-exp","dog"}
        if m in baselines or m in short_map.values():
            return m
        if m in short_map:
            return short_map[m]
        if m.upper() in {"TOP","WD","SWK","BD","HK"}:
            return short_map[m.lower()]
        return None
  
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.hyperparam_manager = HyperparameterManager(config.dataset)
    

    def run_single_training(self, hyperparams: Dict[str, Any], model_idx: int) -> Tuple[float, float]:
        batch_size = int(os.environ.get("TRAIN_BS", "128"))
        num_workers = int(os.environ.get("NUM_WORKERS", os.environ.get("DL_NUM_WORKERS", "4")))
        val_ratio = float(os.environ.get("VAL_RATIO", "0.1"))
        train_iter, val_iter, test_iter, num_classes = lp.load_dataset(
            dataset_name=self.config.dataset,
            data_root="./data",
            batch_size=batch_size,
            val_ratio=val_ratio,
            seed=hyperparams.get("seed", 42),
            num_workers=num_workers,
        )
        test_data_arg = test_iter; test_labels_arg = None
        val_data_arg  = val_iter;  val_labels_arg  = None
        hyperparams["num_classes"] = num_classes
        fc_layers = int(hyperparams.get("fc_layers", 3))
        os.environ["CONNECTOME_TAP"] = ("fc2_pre" if fc_layers >= 3 else "fc1_pre")
        tp.CONNECTOME_TAP = os.environ["CONNECTOME_TAP"]
        print(f"[INFO] CONNECTOME_TAP={tp.CONNECTOME_TAP} (fc_layers={fc_layers})")
        print(f"\n-- Training {hyperparams.get('method','?')} on {self.config.dataset} (model_idx={model_idx}) --\n")
        test_acc, test_loss = tp.train_single_network_and_save_all(
            network_idx=model_idx,
            full_loader=train_iter,
            best_hyperparam=hyperparams,
            test_data=test_data_arg,
            test_labels=test_labels_arg,
            dataset_name=self.config.dataset,
            task=self.config.task,
            device=self.config.device,
            save_model=True,
            train_data=None, train_labels=None,
            val_data=val_data_arg, val_labels=val_labels_arg,
        )
        print(f"\n-- Finished {hyperparams.get('method','?')} on {self.config.dataset} (model_idx={model_idx}) --\n")
        return test_acc, test_loss
    
    def _placeholder_training(self, hyperparams: Dict[str, Any], model_idx: int) -> Tuple[float, float]:
        """Placeholder for actual training function."""
        print("[INFO] Training function placeholder - replace with actual training pipeline")
        print(f"[INFO] Hyperparameters: {hyperparams}")
        # Return dummy values
        return 0.85, 0.42


class GridSearchRunner:
    """Handles grid search training."""
    
    def __init__(self, config: TrainingConfig, runner: TrainingRunner):
        self.config = config
        self.runner = runner
        self.seeds = [2025, 2026, 2027]
        
        # Parse parameter grids from environment
        self.lr_grid = self._parse_grid("LR_LIST", "0.001,0.01,0.1")
        self.eta_grid = self._parse_grid("ETA_LIST", "0.001,0.01,0.1")
    
    def _parse_grid(self, env_var: str, default: str) -> List[float]:
        """Parse parameter grid from environment variable."""
        grid_str = os.environ.get(env_var, default)
        try:
            return [float(x.strip()) for x in grid_str.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            return [float(x.strip()) for x in default.split(",")]
    
    def run_grid_search(self):
        """Run comprehensive grid search over methods and parameters."""
        sgdlr_small = self.lr_grid
        wass_eta_small = self.eta_grid
        wass_eta_large = [x * 10 for x in self.eta_grid]
        seeds = self.seeds
        base_model_idx = self.config.model_idx
        dataset_name = self.config.dataset
        regularization_type = self.config.regularization_type
        hyperparameters = {dataset_name: {regularization_type: self.runner.hyperparam_manager.base_config}}

        for method in methods_to_run:
            if method == "SGD-constant":
                for lr_val in sgdlr_small:
                    for seed in seeds:
                        _hp = hyperparameters[dataset_name][regularization_type].copy()
                        _hp.update({
                            "method": "SGD-constant",
                            "learning_rate": float(lr_val),
                            "alpha": 0.0, "psi_min": 1.0, "psi_max": 1.0,
                            "seed": int(seed),
                        })
                        unique_model_idx = int(base_model_idx * 100 + seed)
                        if hasattr(lp, "set_seed"):
                            lp.set_seed(seed)
                        os.environ["OVERRIDE_METHOD"] = "SGD-constant"
                        os.environ["OVERRIDE_LR"] = str(lr_val)
                        os.environ["OVERRIDE_SEED"] = str(seed)
                        os.environ["OVERRIDE_UNIQUE_ID"] = str(unique_model_idx)
                        print(f"[SWEEP] Running SGD-constant lr={lr_val} seed={seed} model_idx={unique_model_idx}")
                        self.runner.run_single_training(_hp, unique_model_idx)

            elif method == "SGD-Plateau":
                plateau_factor = float(os.environ.get("PLATEAU_FACTOR", "0.5"))
                plateau_patience = int(os.environ.get("PLATEAU_PATIENCE", "5"))
                min_lr = float(os.environ.get("PLATEAU_MIN_LR", "1e-6"))
                for lr_val in sgdlr_small:
                    for seed in seeds:
                        _hp = hyperparameters[dataset_name][regularization_type].copy()
                        _hp.update({
                            "method": "SGD-Plateau",
                            "learning_rate": float(lr_val),
                            "alpha": 0.0, "psi_min": 1.0, "psi_max": 1.0,
                            "plateau_factor": plateau_factor,
                            "plateau_patience": plateau_patience,
                            "plateau_min_lr": min_lr,
                            "seed": int(seed),
                        })
                        unique_model_idx = int(base_model_idx * 100 + seed)
                        if hasattr(lp, "set_seed"):
                            lp.set_seed(seed)
                        os.environ["OVERRIDE_METHOD"] = "SGD-Plateau"
                        os.environ["OVERRIDE_LR"] = str(lr_val)
                        os.environ["OVERRIDE_SEED"] = str(seed)
                        os.environ["OVERRIDE_UNIQUE_ID"] = str(unique_model_idx)
                        print(f"[SWEEP] Running SGD-Plateau lr={lr_val} seed={seed} model_idx={unique_model_idx}")
                        self.runner.run_single_training(_hp, unique_model_idx)

            elif method == "SGD-Step":
                step_size = int(os.environ.get("STEP_SIZE", "30"))
                step_gamma = float(os.environ.get("STEP_GAMMA", "0.1"))
                for lr_val in sgdlr_small:
                    for seed in seeds:
                        _hp = hyperparameters[dataset_name][regularization_type].copy()
                        _hp.update({
                            "method": "SGD-Step",
                            "learning_rate": float(lr_val),
                            "alpha": 0.0, "psi_min": 1.0, "psi_max": 1.0,
                            "step_size": step_size,
                            "step_gamma": step_gamma,
                            "seed": int(seed),
                        })
                        unique_model_idx = int(base_model_idx * 100 + seed)
                        if hasattr(lp, "set_seed"):
                            lp.set_seed(seed)
                        os.environ["OVERRIDE_METHOD"] = "SGD-Step"
                        os.environ["OVERRIDE_LR"] = str(lr_val)
                        os.environ["OVERRIDE_SEED"] = str(seed)
                        os.environ["OVERRIDE_UNIQUE_ID"] = str(unique_model_idx)
                        print(f"[SWEEP] Running SGD-Step lr={lr_val} seed={seed} model_idx={unique_model_idx}")
                        self.runner.run_single_training(_hp, unique_model_idx)

            elif method == "SGD-Cosine":
                for lr_val in sgdlr_small:
                    for seed in seeds:
                        _hp = hyperparameters[dataset_name][regularization_type].copy()
                        _hp.update({
                            "method": "SGD-Cosine",
                            "learning_rate": float(lr_val),
                            "alpha": 0.0, "psi_min": 1.0, "psi_max": 1.0,
                            "cosine_T_max": int(os.environ.get("T_MAX", str(_hp.get("epochs", 200)))),
                            "seed": int(seed),
                        })
                        unique_model_idx = int(base_model_idx * 100 + seed)
                        if hasattr(lp, "set_seed"):
                            lp.set_seed(seed)
                        os.environ["OVERRIDE_METHOD"] = "SGD-Cosine"
                        os.environ["OVERRIDE_LR"] = str(lr_val)
                        os.environ["OVERRIDE_SEED"] = str(seed)
                        os.environ["OVERRIDE_UNIQUE_ID"] = str(unique_model_idx)
                        print(f"[SWEEP] Running SGD-Cosine lr={lr_val} seed={seed} model_idx={unique_model_idx}")
                        self.runner.run_single_training(_hp, unique_model_idx)

            elif method == "SGD-Exp":
                exp_gamma = float(os.environ.get("EXP_GAMMA", str(hyperparameters[dataset_name][regularization_type].get("exp_gamma", 0.97))))
                for lr_val in sgdlr_small:
                    for seed in seeds:
                        _hp = hyperparameters[dataset_name][regularization_type].copy()
                        _hp.update({
                            "method": "SGD-Exp",
                            "learning_rate": float(lr_val),
                            "alpha": 0.0, "psi_min": 1.0, "psi_max": 1.0,
                            "exp_gamma": exp_gamma,
                            "seed": int(seed),
                        })
                        unique_model_idx = int(base_model_idx * 100 + seed)
                        if hasattr(lp, "set_seed"):
                            lp.set_seed(seed)
                        os.environ["OVERRIDE_METHOD"] = "SGD-Exp"
                        os.environ["OVERRIDE_LR"] = str(lr_val)
                        os.environ["OVERRIDE_SEED"] = str(seed)
                        os.environ["OVERRIDE_UNIQUE_ID"] = str(unique_model_idx)
                        print(f"[SWEEP] Running SGD-Exp lr={lr_val} seed={seed} model_idx={unique_model_idx}")
                        self.runner.run_single_training(_hp, unique_model_idx)

            elif method in DIST_METHODS:
                eta_groups = [wass_eta_small, wass_eta_large]
                for eta_list in eta_groups:
                    for eta_star_val in eta_list:
                        for seed in seeds:
                            base_hp = hyperparameters[dataset_name][regularization_type]
                            t0_base = float(base_hp.get("t0", 1000))
                            alpha_base = float(base_hp.get("alpha", 0.6))
                            eta0_internal = float(eta_star_val) * (t0_base ** alpha_base)

                            _hp = hyperparameters[dataset_name][regularization_type].copy()
                            _hp.update({
                                "method": method,
                                "eta0": float(eta0_internal),
                                "eta_star": float(eta_star_val),
                                "seed": int(seed),
                            })

                            if hasattr(lp, "set_seed"):
                                lp.set_seed(seed)
                            unique_model_idx = int(base_model_idx * 100 + seed)
                            os.environ["OVERRIDE_METHOD"] = method
                            os.environ["OVERRIDE_SEED"] = str(seed)
                            os.environ["OVERRIDE_ETA0"] = str(float(eta_star_val))
                            os.environ["OVERRIDE_UNIQUE_ID"] = str(unique_model_idx)
                            print(f"[SWEEP] Running {method} eta_star={eta_star_val} -> eta0_internal={eta0_internal:.6g} seed={seed}")
                            self.runner.run_single_training(_hp, unique_model_idx)

            elif method == "DoG":
                for seed in seeds:
                    _hp = hyperparameters[dataset_name][regularization_type].copy()
                    _hp.update({"method": "DoG", "reps_rel": 1e-6, "dog_eps": 1e-8, "seed": int(seed)})
                    unique_model_idx = int(base_model_idx * 100 + seed)
                    if hasattr(lp, "set_seed"):
                        lp.set_seed(seed)
                    os.environ["OVERRIDE_METHOD"] = "DoG"
                    os.environ["OVERRIDE_SEED"] = str(seed)
                    os.environ["OVERRIDE_UNIQUE_ID"] = str(unique_model_idx)
                    print(f"[SWEEP] Running DoG seed={seed} model_idx={unique_model_idx}")
                    self.runner.run_single_training(_hp, unique_model_idx)
    
    
    def _set_environment_for_logging(self, method: str, config: Dict[str, Any]):
        """Set environment variables for consistent logging."""
        os.environ["OVERRIDE_METHOD"] = method
        os.environ["OVERRIDE_SEED"] = str(config["seed"])
        
        if "learning_rate" in config:
            os.environ["OVERRIDE_LR"] = str(config["learning_rate"])
        if "eta_star" in config:
            os.environ["OVERRIDE_ETA0"] = str(config["eta_star"])
        if "reps_rel" in config:
            os.environ["OVERRIDE_REPS_REL"] = str(config["reps_rel"])
        if "dog_eps" in config:
            os.environ["OVERRIDE_DOG_EPS"] = str(config["dog_eps"])


def main():
    """Main entry point."""
    training_config = TrainingConfig(sys.argv)
    if len(sys.argv) < 4:
        print("Usage: run.py <task> <dataset> <unique_id>")
        sys.exit(1)
    print(f"Using {training_config.device} device")
    print(f"\n -- Dataset {training_config.dataset} --\n")
    runner = TrainingRunner(training_config)
    method = os.environ.get("OVERRIDE_METHOD")
    if method is None:
        raise RuntimeError("OVERRIDE_METHOD must be set (e.g., TOP / WD / SWK / BD / HK / SGD-... / DoG).")
    hyperparams = runner.hyperparam_manager.get_hyperparameters(method)
    lr_override  = os.environ.get("OVERRIDE_LR")
    eta_override = os.environ.get("ETA0_VALUE")
    if lr_override:
        hyperparams["learning_rate"] = float(lr_override)
    if eta_override:
        hyperparams["eta_star"] = float(eta_override)
    if method in DIST_METHODS:
        if "eta_star" in hyperparams:
            t0 = float(runner.hyperparam_manager.base_config.get("t0", 1000))
            alpha = float(runner.hyperparam_manager.base_config.get("alpha", 0.6))
            hyperparams["eta0"] = float(hyperparams["eta_star"]) * (t0 ** alpha)
            print(f"[SINGLE] Distance {method}: eta_star={hyperparams['eta_star']} -> eta0={hyperparams['eta0']:.6g}")
    unique_id = int(os.environ.get("OVERRIDE_UNIQUE_ID", str(training_config.model_idx)))
    if hasattr(lp, "set_seed"):
        lp.set_seed(hyperparams.get("seed", 42))
    print(f"[SINGLE] Running {method} with model_idx={unique_id}")
    runner.run_single_training(hyperparams, unique_id)
    print("[SINGLE] Completed.")


if __name__ == "__main__":
    main()