## File Descriptions
- config.py
  Contains experiment configurations, including hyperparameters, paths, and model settings.

- run.py  
  Launches training, reads environment variables, and loads dataset/model configs.

- topo_trainer.py  
  Training engine. Implements the full training loop for:
  - Baselines: SGD-constant / Step / Cosine / Exp / Plateau  
  - DoG  
  - CG-ALR: TOP, WD, SWK, BD, HK  

- loading_pipeline.py  
  Handles the loading, splitting, and preprocessing of datasets.

- models.py  
  Constructs the appropriate architecture per dataset (ResNet-18 for images; GCN/GAT for graphs) with configurable FC-layer depth and the layer used for connectome extraction.

- merge_metrics.py  
  Post-processing helper. Recursively finds `metrics_*.csv` files produced by runs and merges them into a single CSV; can infer `method` and `run_id` from file paths.

- red_summary.py  
  Analysis tool for RED between CG-ALR methods and baselines. Aggregates accuracy/error from merged metrics, forms pairings (seed+init), and outputs summary CSVs with medians and bootstrap CIs.

- requirements.txt  
  Python dependencies needed to run the project.

