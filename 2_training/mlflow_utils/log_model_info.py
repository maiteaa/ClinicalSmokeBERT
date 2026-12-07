PRIMITIVES = (str, int, float, bool, type(None))

def to_json_safe(x):
    """Convert an object into something JSON can handle."""
    if isinstance(x, PRIMITIVES):
        return x
    if isinstance(x, (list, tuple)):
        return [to_json_safe(xx) for xx in x]
    if isinstance(x, dict):
        return {k: to_json_safe(v) for k, v in x.items()}
    # fallback: stringify (for things like numpy types, objects, etc.)
    return str(x)

def clean_param_grids(grids):
    """
    Accepts either a single grid dict or a list of grid dicts.
    Removes the estimator objects under 'vec' and 'clf', keeps 'vec__...' keys.
    Returns a JSON-safe list of grids.
    """
    if isinstance(grids, dict):
        grids = [grids]  # normalize to list

    cleaned = []
    for g in grids:
        # drop only the object-bearing keys; keep vec__... hyperparams
        g2 = {k: v for k, v in g.items() if k not in ("vec", "clf")}
        cleaned.append(to_json_safe(g2))
    return cleaned




# -----------------------
# Main logging function
# -----------------------


def log_model_info(model, model_name, param_grid, model_save_path):
    import os
    import pickle
    import json
    import mlflow
    
    model_path = os.path.join(model_save_path, "best_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    mlflow.log_artifact(model_path)

    pipeline_info_path = os.path.join(model_save_path, "pipeline_structure.txt")
    with open(pipeline_info_path, "w") as f:
        f.write(str(model))
    mlflow.log_artifact(pipeline_info_path)

    param_grid_path = os.path.join(model_save_path, "param_grid.json")

    # remove "vec" (the sklearn object) before saving
    safe = clean_param_grids(param_grid)  # list of cleaned grids

    with open(param_grid_path, "w") as f:
        json.dump(safe, f, indent=2)
    mlflow.log_artifact(param_grid_path)