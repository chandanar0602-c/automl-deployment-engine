def select_best_model(results, task):
    if not results:
        raise ValueError("No model results are available.")
    if task == "classification":
        return max(results, key=lambda row: row["accuracy"])
    return max(results, key=lambda row: row["r2"])
