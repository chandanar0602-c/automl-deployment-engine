def compare_models(results):
    if not results:
        raise ValueError("No model results to compare.")
    return sorted(results, key=lambda row: row.get("accuracy", row.get("r2", float("-inf"))), reverse=True)
