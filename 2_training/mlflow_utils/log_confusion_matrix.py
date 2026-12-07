def log_confusion_matrix(y_true, y_pred, labels, output_path, model_name):
    import os
    from sklearn.metrics import confusion_matrix
    import matplotlib.pyplot as plt
    import seaborn as sns
    import mlflow

    label_map = {
        0: "Unknown",
        1: "Never smoked",
        2: "Non-smoker",
        3: "Ex-smoker",
        4: "Current smoker"
    }

    mapped_labels = [label_map[l] for l in labels]
    y_true = [label_map[y] for y in y_true]
    y_pred = [label_map[y] for y in y_pred]

    cm = confusion_matrix(y_true, y_pred, labels=mapped_labels)
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=mapped_labels, yticklabels=mapped_labels, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix: {model_name}')

    file_path = os.path.join(output_path, f"{model_name}_confusion_matrix.png")
    plt.savefig(file_path)
    plt.close()

    mlflow.log_artifact(file_path)
    return file_path