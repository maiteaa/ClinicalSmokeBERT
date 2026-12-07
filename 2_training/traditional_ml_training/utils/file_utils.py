# for making model directories

def make_model_dirs(base_path, model_name):
    import os
    """
    Creates and returns a directory path for a given model name inside base_path.
    """
    folder_name = model_name.lower().replace(" ", "_")
    path = os.path.join(base_path, folder_name)
    os.makedirs(path, exist_ok=True)
    return path


