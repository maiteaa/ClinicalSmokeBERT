def log_classification_report(y_true, y_pred, labels, output_path, model_name, phase):
    import os
    import pandas as pd
    import mlflow
    from sklearn.metrics import classification_report

    report = classification_report(y_true, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()

    path = os.path.join(output_path, f"classification_report_{phase}.csv")
    report_df.to_csv(path)
    mlflow.log_artifact(path)
    
    mlflow.log_metric(f"{phase}_accuracy", report.get("accuracy", 0.0))
    mlflow.log_metric(f"{phase}_f1_macro", report.get("macro avg", {}).get("f1-score", 0.0))

    for label, metrics in report.items():
        if isinstance(metrics, dict):
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"{phase}_{label}_{metric_name}".replace(" ", "_").lower(), value)

    
    return report