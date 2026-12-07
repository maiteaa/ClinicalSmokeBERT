def log_dataset_info(y_train, y_test, model_save_path):
    import pandas as pd
    import mlflow
    import os

    mlflow.log_metric("n_train_samples", len(y_train))
    mlflow.log_metric("n_test_samples", len(y_test))

    train_dist = pd.Series(y_train).value_counts().sort_index()
    test_dist = pd.Series(y_test).value_counts().sort_index()

    train_dist_path = os.path.join(model_save_path, "class_distribution_train.csv")
    test_dist_path = os.path.join(model_save_path, "class_distribution_test.csv")

    train_dist.to_csv(train_dist_path)
    test_dist.to_csv(test_dist_path)

    mlflow.log_artifact(train_dist_path)
    mlflow.log_artifact(test_dist_path)

    for label, count in train_dist.items():
        mlflow.log_metric(f"train_class_count_{label}", count)
    for label, count in test_dist.items():
        mlflow.log_metric(f"test_class_count_{label}", count)