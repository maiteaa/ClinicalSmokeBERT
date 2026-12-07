def log_mlflow_model(model, X_test, model_name):
    import mlflow
    from mlflow.models.signature import infer_signature
    import pandas as pd
    try:
        input_example = pd.DataFrame(X_test[:1])
        preds = model.predict(input_example)
        signature = infer_signature(input_example, preds)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=f"model_{model_name}",
            input_example=input_example,
            signature=signature
        )
    except Exception as e:
        print(f"MLflow model logging failed: {e}")