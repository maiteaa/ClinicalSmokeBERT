def generate_experiment_name(
    project: str = "default_project",
    task: str = "classification",
    models: str = "model",
    purpose: str = "experiment",
    user: str = None,
    include_time: bool = True,
    sep: str = "_"
) -> str:
    """
    Generate a standardized MLflow experiment name.

    Parameters:
        project (str): Project or dataset name.
        task (str): Task type (e.g., classification, regression).
        models (str): Model(s) used (e.g., 'rf', 'bert', 'svm').
        user (str): Optional username or initials.
        purpose (str): Purpose of experiment (e.g., tuning, baseline, ablation).
        include_time (bool): Whether to include timestamp (default: True).
        sep (str): Separator used between components (default: '_').

    Returns:
        str: Standardized experiment name.
    """
    from datetime import datetime

    date_str = datetime.now().strftime("%d%m%y_%H%M") if include_time else ""
    components = [project, task, models]

    if include_time:
        components.append(date_str)
    components.append(purpose)    
    if user:
        components.append(user)


    return sep.join(filter(None, components))