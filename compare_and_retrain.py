import os
import pandas as pd
import numpy as np
import datetime
import joblib
import subprocess
import json
import shutil
from math import sqrt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

# --- CONFIG ---
MODELS_DIR = "models"
LOGS_DIR = "logs"
CASES_LOG = os.path.join(LOGS_DIR, "cases.csv")
PREDICTIONS_LOG = os.path.join(LOGS_DIR, "case_predictions.csv")
COMPARISON_LOG = os.path.join(LOGS_DIR, "prediction_comparisons.csv")
ACCURACY_LOG = os.path.join(LOGS_DIR, "model_accuracy_history.csv")
VERSION_HISTORY = os.path.join(MODELS_DIR, "GLOBAL", "version_history.json")
BASE_DATA_PATH = "casedata.csv"
TRAIN_SCRIPT = "train_model.py"
ARCHIVE_DIR = "archive"

# Fine-tuning settings (optimized for 10-15 cases/month)
FINE_TUNE_EPOCHS = 20
FINE_TUNE_LEARNING_RATE = 0.0005  # Lower than initial training
MIN_CASES_FOR_FINE_TUNE = 5  # Minimum cases before fine-tuning

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(ARCHIVE_DIR, exist_ok=True)

# Feature columns
FEATURE_COLS = {
    "Case_Type": "Case_Type",
    "Settlement_Type": "Settlement_Type",
    "Severity": "Severity",
    "Num_Complainants": "Num_Complainants",
    "Num_Respondents": "Num_Respondents",
    "Relationship": "Relationship",
    "Lockdown_Status": "Lockdown_Status",
    "Total_Hearings": "Total_Hearings",
    "Resolution_Time_Days": "Resolution_Time_Days"
}


def load_global_model():
    """Load the GLOBAL model and its artifacts"""
    global_dir = os.path.join(MODELS_DIR, "GLOBAL")
    
    required_files = ["model.keras", "encoder.pkl", "scaler.pkl", "feature_info.pkl"]
    if not os.path.isdir(global_dir) or not all(os.path.exists(os.path.join(global_dir, f)) for f in required_files):
        raise FileNotFoundError(
            f"GLOBAL model not found in {global_dir}. Please run train_model.py first."
        )
    
    model = load_model(os.path.join(global_dir, "model.keras"))
    encoder = joblib.load(os.path.join(global_dir, "encoder.pkl"))
    scaler = joblib.load(os.path.join(global_dir, "scaler.pkl"))
    feature_info = joblib.load(os.path.join(global_dir, "feature_info.pkl"))
    
    return model, encoder, scaler, feature_info


def severity_to_numeric(severity_input):
    """Convert severity string/number to numeric value"""
    severity_mapping = {
        "low": 1.0, "medium": 2.0, "high": 3.0,
        "1": 1.0, "2": 2.0, "3": 3.0,
        1: 1.0, 2: 2.0, 3: 3.0
    }
    
    if isinstance(severity_input, (int, float)):
        return float(severity_input)
    
    severity_str = str(severity_input).strip().lower()
    return severity_mapping.get(severity_str, 1.0)


def calculate_sample_weights(comparison_df):
    """
    Calculate sample weights based on prediction errors.
    Higher errors get higher weights so the model learns more from them.
    
    Error-based weight tiers:
    - High error (>30%): weight = 2.0
    - Medium error (15-30%): weight = 1.5
    - Low error (<15%): weight = 1.0
    
    Note: Severity weighting is now handled in train_model.py using
    data-driven weights calculated from actual variance per severity level.
    
    Returns:
        DataFrame with case_id and sample_weight columns
    """
    if comparison_df is None or comparison_df.empty:
        return None
    
    weights = []
    
    for _, row in comparison_df.iterrows():
        # Calculate average percentage error across both predictions
        avg_pct_error = (row.get("hearings_pct_error", 0) + row.get("days_pct_error", 0)) / 2.0
        
        # Assign weight based on error tier
        if avg_pct_error > 30:
            weight = 2.0  # High error - model needs to learn more
        elif avg_pct_error > 15:
            weight = 1.5  # Medium error
        else:
            weight = 1.0  # Low error - reinforces existing patterns
        
        weights.append({
            "case_id": row["case_id"],
            "sample_weight": weight,
            "avg_pct_error": avg_pct_error
        })
    
    weights_df = pd.DataFrame(weights)
    
    # Log weight distribution
    print(f"\n--- Sample Weight Distribution (Error-Based) ---")
    print(f"  High weight (2.0):   {len(weights_df[weights_df['sample_weight'] == 2.0])} cases (>30% error)")
    print(f"  Medium weight (1.5): {len(weights_df[weights_df['sample_weight'] == 1.5])} cases (15-30% error)")
    print(f"  Low weight (1.0):    {len(weights_df[weights_df['sample_weight'] == 1.0])} cases (<15% error)")
    
    return weights_df


# ============================================================
# MODEL VERSIONING & ROLLBACK
# ============================================================

def get_version_history():
    """Load version history or create empty one"""
    if os.path.exists(VERSION_HISTORY):
        with open(VERSION_HISTORY, 'r') as f:
            return json.load(f)
    return {"versions": [], "current_version": 0}


def save_version_history(history):
    """Save version history to JSON"""
    os.makedirs(os.path.dirname(VERSION_HISTORY), exist_ok=True)
    with open(VERSION_HISTORY, 'w') as f:
        json.dump(history, f, indent=2)


def backup_current_model():
    """Backup current model before fine-tuning, returns version number"""
    global_dir = os.path.join(MODELS_DIR, "GLOBAL")
    model_path = os.path.join(global_dir, "model.keras")
    
    if not os.path.exists(model_path):
        return None
    
    history = get_version_history()
    new_version = history["current_version"] + 1
    
    # Backup model
    backup_path = os.path.join(global_dir, f"model_v{new_version}.keras")
    shutil.copy(model_path, backup_path)
    
    print(f"  [BACKUP] Saved current model as version {new_version}")
    return new_version


def rollback_model(version=None):
    """Rollback to a previous model version"""
    global_dir = os.path.join(MODELS_DIR, "GLOBAL")
    history = get_version_history()
    
    if version is None:
        # Rollback to most recent backup
        if not history["versions"]:
            print("No backup versions available for rollback.")
            return False
        version = history["versions"][-1]["version"]
    
    backup_path = os.path.join(global_dir, f"model_v{version}.keras")
    model_path = os.path.join(global_dir, "model.keras")
    
    if not os.path.exists(backup_path):
        print(f"Backup version {version} not found.")
        return False
    
    shutil.copy(backup_path, model_path)
    print(f"  [ROLLBACK] Restored model to version {version}")
    return True


def evaluate_model_accuracy(model, encoder, scaler, feature_info):
    """Evaluate model accuracy on test data, returns accuracy percentage"""
    global_dir = os.path.join(MODELS_DIR, "GLOBAL")
    test_path = os.path.join(global_dir, "test_data.csv")
    
    if not os.path.exists(test_path):
        return None
    
    test_df = pd.read_csv(test_path)
    if test_df.empty:
        return None
    
    cat_cols = feature_info.get("categorical_columns", [])
    num_cols = feature_info.get("numeric_columns", [])
    
    # Ensure severity is numeric
    if "Severity" in test_df.columns:
        mapping = {"Low": 1, "Medium": 2, "High": 3}
        test_df["Severity"] = test_df["Severity"].map(mapping).fillna(test_df["Severity"]).astype(float)
    
    # Generate engineered features if missing
    if "Parties_Total" not in test_df.columns:
        test_df["Parties_Total"] = test_df["Num_Complainants"] + test_df["Num_Respondents"]
    if "Party_Ratio" not in test_df.columns:
        test_df["Party_Ratio"] = test_df["Num_Complainants"] / test_df["Num_Respondents"].clip(lower=1)
    if "Month" not in test_df.columns:
        test_df["Month"] = 1
    if "Quarter" not in test_df.columns:
        test_df["Quarter"] = 1
    if "Year_Normalized" not in test_df.columns:
        test_df["Year_Normalized"] = 0
    if "Case_Complexity" not in test_df.columns:
        cw = feature_info.get("complexity_weights", {"Severity": 0.558, "Parties_Total": 0.252, "Party_Ratio": 0.189})
        test_df["Case_Complexity"] = (
            test_df["Severity"].astype(float) * cw.get("Severity", 0.558) +
            test_df["Parties_Total"] * cw.get("Parties_Total", 0.252) +
            test_df["Party_Ratio"] * cw.get("Party_Ratio", 0.189)
        )
    
    try:
        Xc = encoder.transform(test_df[cat_cols])
        Xn = scaler.transform(test_df[num_cols])
        X_all = np.hstack([Xc, Xn])
        
        preds = model.predict(X_all, verbose=0)
        pred_hear = np.round(preds[0].flatten())
        pred_days = np.round(preds[1].flatten())
        
        true_hear = test_df["Total_Hearings"].values
        true_days = test_df["Resolution_Time_Days"].values
        
        # MAE-based accuracy
        h_mae = np.abs(true_hear - pred_hear).mean()
        d_mae = np.abs(true_days - pred_days).mean()
        
        h_mean = max(true_hear.mean(), 1.0)
        d_mean = max(true_days.mean(), 1.0)
        
        h_acc = max(0.0, 100.0 - (h_mae / h_mean) * 100.0)
        d_acc = max(0.0, 100.0 - (d_mae / d_mean) * 100.0)
        
        return (h_acc + d_acc) / 2.0
        
    except Exception as e:
        print(f"Error evaluating model: {e}")
        return None


def compare_predictions_with_actuals():
    """
    Compare predicted outcomes with actual outcomes for resolved cases
    Returns comparison dataframe
    """
    if not os.path.exists(CASES_LOG) or not os.path.exists(PREDICTIONS_LOG):
        print("Error: Required log files not found.")
        return None
    
    # Load data
    cases_df = pd.read_csv(CASES_LOG)
    predictions_df = pd.read_csv(PREDICTIONS_LOG)
    
    # Filter resolved cases only
    resolved_cases = cases_df[cases_df["status"] == "Resolved"].copy()
    
    if resolved_cases.empty:
        print("No resolved cases found to compare.")
        return None
    
    # Prepare comparison records
    comparison_records = []
    
    for idx, case in resolved_cases.iterrows():
        case_id = case["case_id"]
        actual_settlement = case["actual_settlement_type"]
        actual_hearings = case["actual_hearings"]
        actual_days = case["actual_days"]
        
        # Get predictions for this case and settlement type
        case_preds = predictions_df[
            (predictions_df["case_id"] == case_id) &
            (predictions_df[FEATURE_COLS["Settlement_Type"]] == actual_settlement)
        ]
        
        if case_preds.empty:
            print(f"Warning: No predictions found for case {case_id} with settlement {actual_settlement}")
            continue
        
        # Get predicted values (take the first match)
        pred_row = case_preds.iloc[0]
        pred_hearings = pred_row["predicted_hearings"]
        pred_days = pred_row["predicted_days"]
        
        # Calculate errors
        hearings_error = actual_hearings - pred_hearings
        days_error = actual_days - pred_days
        hearings_abs_error = abs(hearings_error)
        days_abs_error = abs(days_error)
        
        # Calculate percentage errors
        hearings_pct_error = (hearings_abs_error / actual_hearings * 100) if actual_hearings != 0 else 0
        days_pct_error = (days_abs_error / actual_days * 100) if actual_days != 0 else 0
        
        comparison_records.append({
            "case_id": case_id,
            "comparison_timestamp": datetime.datetime.now().isoformat(),
            FEATURE_COLS["Case_Type"]: case[FEATURE_COLS["Case_Type"]],
            FEATURE_COLS["Settlement_Type"]: actual_settlement,
            FEATURE_COLS["Severity"]: case[FEATURE_COLS["Severity"]],
            FEATURE_COLS["Relationship"]: case[FEATURE_COLS["Relationship"]],
            "predicted_hearings": pred_hearings,
            "actual_hearings": actual_hearings,
            "hearings_error": hearings_error,
            "hearings_abs_error": hearings_abs_error,
            "hearings_pct_error": hearings_pct_error,
            "predicted_days": pred_days,
            "actual_days": actual_days,
            "days_error": days_error,
            "days_abs_error": days_abs_error,
            "days_pct_error": days_pct_error
        })
    
    if not comparison_records:
        print("No valid comparisons could be made.")
        return None
    
    comparison_df = pd.DataFrame(comparison_records)
    
    # Save comparison to log
    comparison_df.to_csv(COMPARISON_LOG, index=False)
    
    return comparison_df


def calculate_accuracy_metrics(comparison_df):
    """
    Calculate overall accuracy metrics from comparison dataframe
    """
    if comparison_df is None or comparison_df.empty:
        return None
    
    # Extract predicted and actual values
    pred_hearings = comparison_df["predicted_hearings"].values
    actual_hearings = comparison_df["actual_hearings"].values
    pred_days = comparison_df["predicted_days"].values
    actual_days = comparison_df["actual_days"].values
    
    # Calculate metrics for hearings
    hearings_mae = mean_absolute_error(actual_hearings, pred_hearings)
    hearings_rmse = sqrt(mean_squared_error(actual_hearings, pred_hearings))
    hearings_r2 = r2_score(actual_hearings, pred_hearings)
    
    # Calculate metrics for days
    days_mae = mean_absolute_error(actual_days, pred_days)
    days_rmse = sqrt(mean_squared_error(actual_days, pred_days))
    days_r2 = r2_score(actual_days, pred_days)
    
    # Calculate accuracy as percentage (using R² as base)
    hearings_accuracy = max(0.0, min(100.0, hearings_r2 * 100.0))
    days_accuracy = max(0.0, min(100.0, days_r2 * 100.0))
    overall_accuracy = (hearings_accuracy + days_accuracy) / 2.0
    
    metrics = {
        "timestamp": datetime.datetime.now().isoformat(),
        "num_cases": len(comparison_df),
        "hearings_mae": hearings_mae,
        "hearings_rmse": hearings_rmse,
        "hearings_r2": hearings_r2,
        "hearings_accuracy": hearings_accuracy,
        "days_mae": days_mae,
        "days_rmse": days_rmse,
        "days_r2": days_r2,
        "days_accuracy": days_accuracy,
        "overall_accuracy": overall_accuracy
    }
    
    return metrics


def display_comparison_results(comparison_df, metrics):
    """Display comparison results and metrics"""
    if comparison_df is None or metrics is None:
        return
    
    print("\n" + "="*70)
    print("  PREDICTION vs ACTUAL COMPARISON RESULTS")
    print("="*70)
    
    print(f"\nTotal Resolved Cases Analyzed: {metrics['num_cases']}")
    
    print("\n--- HEARINGS PREDICTION ACCURACY ---")
    print(f"  Mean Absolute Error (MAE):  {metrics['hearings_mae']:.2f}")
    print(f"  Root Mean Squared Error:    {metrics['hearings_rmse']:.2f}")
    print(f"  R² Score:                   {metrics['hearings_r2']:.4f}")
    print(f"  Accuracy:                   {metrics['hearings_accuracy']:.2f}%")
    
    print("\n--- DURATION PREDICTION ACCURACY ---")
    print(f"  Mean Absolute Error (MAE):  {metrics['days_mae']:.2f} days")
    print(f"  Root Mean Squared Error:    {metrics['days_rmse']:.2f} days")
    print(f"  R² Score:                   {metrics['days_r2']:.4f}")
    print(f"  Accuracy:                   {metrics['days_accuracy']:.2f}%")
    
    print("\n--- OVERALL MODEL PERFORMANCE ---")
    print(f"  Overall Accuracy:           {metrics['overall_accuracy']:.2f}%")
    
    print("\n" + "="*70)
    
    # Show sample comparisons
    print("\nSample Case Comparisons:")
    display_cols = ["case_id", FEATURE_COLS["Settlement_Type"], 
                    "predicted_hearings", "actual_hearings", "hearings_error",
                    "predicted_days", "actual_days", "days_error"]
    print(comparison_df[display_cols].head(10).to_string(index=False))
    
    # Save metrics to accuracy history
    if not os.path.exists(ACCURACY_LOG):
        pd.DataFrame([metrics]).to_csv(ACCURACY_LOG, index=False)
    else:
        accuracy_df = pd.read_csv(ACCURACY_LOG)
        accuracy_df = pd.concat([accuracy_df, pd.DataFrame([metrics])], ignore_index=True)
        accuracy_df.to_csv(ACCURACY_LOG, index=False)
    
    print(f"\n✓ Comparison saved to: {COMPARISON_LOG}")
    print(f"✓ Accuracy metrics saved to: {ACCURACY_LOG}")


def prepare_resolved_cases_for_training():
    """
    Prepare resolved cases data for retraining.
    Includes sample weights based on prediction errors if comparison data exists.
    Returns dataframe with proper columns for training.
    """
    if not os.path.exists(CASES_LOG):
        print("Error: Cases log not found.")
        return None
    
    cases_df = pd.read_csv(CASES_LOG)
    resolved_cases = cases_df[cases_df["status"] == "Resolved"].copy()
    
    if resolved_cases.empty:
        print("No resolved cases to prepare for training.")
        return None
    
    # Convert severity to numeric if needed
    resolved_cases[FEATURE_COLS["Severity"]] = resolved_cases[FEATURE_COLS["Severity"]].apply(
        severity_to_numeric
    )
    
    # Prepare training data format (include case_id for weight merging)
    training_data = resolved_cases[[
        "case_id",  # Keep for merging with weights
        FEATURE_COLS["Case_Type"],
        "actual_settlement_type",  # This becomes Settlement_Type
        FEATURE_COLS["Severity"],
        FEATURE_COLS["Num_Complainants"],
        FEATURE_COLS["Num_Respondents"],
        FEATURE_COLS["Relationship"],
        FEATURE_COLS["Lockdown_Status"],
        "actual_hearings",  # This becomes Total_Hearings
        "actual_days"  # This becomes Resolution_Time_Days
    ]].copy()
    
    # Rename columns to match training script expectations
    training_data = training_data.rename(columns={
        "actual_settlement_type": FEATURE_COLS["Settlement_Type"],
        "actual_hearings": FEATURE_COLS["Total_Hearings"],
        "actual_days": FEATURE_COLS["Resolution_Time_Days"]
    })
    
    # Calculate and merge sample weights if comparison data exists
    if os.path.exists(COMPARISON_LOG):
        print("\n✓ Comparison data found - calculating sample weights...")
        comparison_df = pd.read_csv(COMPARISON_LOG)
        weights_df = calculate_sample_weights(comparison_df)
        
        if weights_df is not None and not weights_df.empty:
            # Merge weights with training data
            training_data = training_data.merge(
                weights_df[["case_id", "sample_weight"]],
                on="case_id",
                how="left"
            )
            # Fill missing weights with default value
            training_data["sample_weight"].fillna(1.0, inplace=True)
            print(f"✓ Sample weights assigned to {len(training_data)} training samples")
        else:
            training_data["sample_weight"] = 1.0
            print("⚠ No weight data available - using default weights (1.0)")
    else:
        training_data["sample_weight"] = 1.0
        print("⚠ No comparison log found - using default weights (1.0)")
    
    # Drop case_id before returning (not needed for training features)
    training_data = training_data.drop(columns=["case_id"])
    
    return training_data


def fine_tune_model():
    """
    Fine-tune the existing model with resolved cases (INCREMENTAL LEARNING).
    Much faster than full retrain - only updates weights with new data.
    Includes automatic rollback if new model performs worse.
    """
    print("\n" + "="*70)
    print("  FINE-TUNING MODEL WITH RESOLVED CASES")
    print("="*70)
    
    # Load current model and artifacts
    try:
        model, encoder, scaler, feature_info = load_global_model()
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        return False
    
    # Prepare resolved cases data
    training_data = prepare_resolved_cases_for_training()
    
    if training_data is None or training_data.empty:
        print("\nNo data available for fine-tuning.")
        return False
    
    if len(training_data) < MIN_CASES_FOR_FINE_TUNE:
        print(f"\nNot enough cases for fine-tuning. Have {len(training_data)}, need at least {MIN_CASES_FOR_FINE_TUNE}.")
        print("Cases will be queued until minimum is reached.")
        return False
    
    print(f"\n[OK] Prepared {len(training_data)} resolved cases for fine-tuning")
    
    # Evaluate current model accuracy (for comparison later)
    old_accuracy = evaluate_model_accuracy(model, encoder, scaler, feature_info)
    if old_accuracy:
        print(f"[INFO] Current model accuracy: {old_accuracy:.1f}%")
    
    # Backup current model
    backup_version = backup_current_model()
    
    # Prepare training features
    cat_cols = feature_info.get("categorical_columns", [])
    num_cols = feature_info.get("numeric_columns", [])
    
    # Ensure severity is numeric
    if FEATURE_COLS["Severity"] in training_data.columns:
        training_data[FEATURE_COLS["Severity"]] = training_data[FEATURE_COLS["Severity"]].apply(severity_to_numeric)
    
    # Generate engineered features
    training_data["Parties_Total"] = training_data["Num_Complainants"] + training_data["Num_Respondents"]
    training_data["Party_Ratio"] = training_data["Num_Complainants"] / training_data["Num_Respondents"].clip(lower=1)
    training_data["Month"] = 1
    training_data["Quarter"] = 1
    training_data["Year_Normalized"] = 0
    
    cw = feature_info.get("complexity_weights", {"Severity": 0.558, "Parties_Total": 0.252, "Party_Ratio": 0.189})
    training_data["Case_Complexity"] = (
        training_data["Severity"].astype(float) * cw.get("Severity", 0.558) +
        training_data["Parties_Total"] * cw.get("Parties_Total", 0.252) +
        training_data["Party_Ratio"] * cw.get("Party_Ratio", 0.189)
    )
    
    # Extract features and targets
    try:
        Xc = encoder.transform(training_data[cat_cols])
        Xn = scaler.transform(training_data[num_cols])
        X_train = np.hstack([Xc, Xn])
        
        y_hearings = training_data[FEATURE_COLS["Total_Hearings"]].astype(float).values
        y_days = training_data[FEATURE_COLS["Resolution_Time_Days"]].astype(float).values
        sample_weights = training_data["sample_weight"].values if "sample_weight" in training_data.columns else None
    except Exception as e:
        print(f"Error preparing training data: {e}")
        return False
    
    # Recompile model with lower learning rate for fine-tuning
    print(f"\n--- Fine-tuning with {len(training_data)} samples ---")
    print(f"    Learning rate: {FINE_TUNE_LEARNING_RATE}")
    print(f"    Epochs: {FINE_TUNE_EPOCHS}")
    
    model.compile(
        optimizer=Adam(learning_rate=FINE_TUNE_LEARNING_RATE),
        loss={"hearings_output": "mse", "days_output": "mse"},
        metrics={"hearings_output": "mae", "days_output": "mae"}
    )
    
    # Fine-tune model
    try:
        history = model.fit(
            X_train,
            [y_hearings, y_days],
            epochs=FINE_TUNE_EPOCHS,
            batch_size=min(32, len(training_data)),
            sample_weight=sample_weights,
            verbose=1
        )
    except Exception as e:
        print(f"\nError during fine-tuning: {e}")
        if backup_version:
            rollback_model(backup_version)
        return False
    
    # Evaluate new model accuracy
    new_accuracy = evaluate_model_accuracy(model, encoder, scaler, feature_info)
    
    if new_accuracy and old_accuracy:
        accuracy_change = new_accuracy - old_accuracy
        print(f"\n--- Accuracy Comparison ---")
        print(f"  Before fine-tuning: {old_accuracy:.1f}%")
        print(f"  After fine-tuning:  {new_accuracy:.1f}%")
        print(f"  Change: {accuracy_change:+.1f}%")
        
        # Automatic rollback if accuracy decreased significantly
        if accuracy_change < -2.0:  # More than 2% decrease
            print(f"\n[WARNING] Accuracy decreased by {abs(accuracy_change):.1f}%")
            print("[ROLLBACK] Restoring previous model...")
            rollback_model(backup_version)
            return False
    
    # Save fine-tuned model
    global_dir = os.path.join(MODELS_DIR, "GLOBAL")
    model.save(os.path.join(global_dir, "model.keras"))
    print(f"\n[OK] Fine-tuned model saved")
    
    # Update version history
    history_data = get_version_history()
    timestamp = datetime.datetime.now().isoformat()
    history_data["versions"].append({
        "version": backup_version,
        "timestamp": timestamp,
        "accuracy_before": old_accuracy,
        "accuracy_after": new_accuracy,
        "samples_used": len(training_data)
    })
    history_data["current_version"] = backup_version
    save_version_history(history_data)
    
    # Mark resolved cases as "Trained"
    cases_df = pd.read_csv(CASES_LOG)
    resolved_count = len(cases_df[cases_df["status"] == "Resolved"])
    cases_df.loc[cases_df["status"] == "Resolved", "status"] = "Trained"
    cases_df.to_csv(CASES_LOG, index=False)
    print(f"[OK] Marked {resolved_count} cases as 'Trained'")
    
    # Archive resolved cases
    archive_path = os.path.join(ARCHIVE_DIR, f"fine_tuned_cases_{timestamp.replace(':', '-')}.csv")
    training_data.to_csv(archive_path, index=False)
    print(f"[OK] Archived training data to: {archive_path}")
    
    print("\n" + "="*70)
    print("  FINE-TUNING COMPLETED SUCCESSFULLY")
    print("="*70)
    
    return True


def retrain_model_with_resolved_cases():
    """
    Retrain the GLOBAL model with resolved cases (FULL RETRAIN).
    Use fine_tune_model() for faster incremental learning.
    """
    print("\n" + "="*70)
    print("  RETRAINING MODEL WITH RESOLVED CASES")
    print("="*70)
    
    # Prepare resolved cases data
    training_data = prepare_resolved_cases_for_training()
    
    if training_data is None or training_data.empty:
        print("\nNo data available for retraining.")
        return False
    
    print(f"\n✓ Prepared {len(training_data)} resolved cases for training")
    
    # Check if base dataset exists
    if not os.path.exists(BASE_DATA_PATH):
        print(f"\nError: Base dataset not found at {BASE_DATA_PATH}")
        return False
    
    # Backup current base data
    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    backup_path = os.path.join(ARCHIVE_DIR, f"casedata_backup_{timestamp}.csv")
    
    try:
        base_df = pd.read_csv(BASE_DATA_PATH)
        base_df.to_csv(backup_path, index=False)
        print(f"✓ Backed up current dataset to: {backup_path}")
    except Exception as e:
        print(f"Error backing up base data: {e}")
        return False
    
    # Merge resolved cases with base data
    try:
        merged_df = pd.concat([base_df, training_data], ignore_index=True)
        merged_df.to_csv(BASE_DATA_PATH, index=False)
        print(f"✓ Merged {len(training_data)} new cases into training dataset")
        print(f"  Total training samples: {len(merged_df)}")
    except Exception as e:
        print(f"Error merging data: {e}")
        # Restore backup
        pd.read_csv(backup_path).to_csv(BASE_DATA_PATH, index=False)
        return False
    
    # Run training script
    print("\n--- Starting Model Retraining ---")
    print("This may take a few minutes...\n")
    
    try:
        result = subprocess.run(
            ["python", TRAIN_SCRIPT],
            check=True,
            capture_output=True,
            text=True
        )
        print(result.stdout)
        
        print("\n✓ Model retraining completed successfully!")
        
        # Archive resolved cases
        cases_df = pd.read_csv(CASES_LOG)
        resolved_cases = cases_df[cases_df["status"] == "Resolved"]
        
        archive_path = os.path.join(ARCHIVE_DIR, f"resolved_cases_used_{timestamp}.csv")
        resolved_cases.to_csv(archive_path, index=False)
        print(f"✓ Archived resolved cases to: {archive_path}")
        
        # Mark resolved cases as "Trained" to prevent retraining
        cases_df.loc[cases_df["status"] == "Resolved", "status"] = "Trained"
        cases_df.to_csv(CASES_LOG, index=False)
        print(f"✓ Marked {len(resolved_cases)} cases as 'Trained'")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error during retraining: {e}")
        print(e.stderr)
        
        # Restore backup
        print("\nRestoring original dataset...")
        pd.read_csv(backup_path).to_csv(BASE_DATA_PATH, index=False)
        print("✓ Dataset restored")
        
        return False


def view_accuracy_history():
    """View historical accuracy metrics"""
    if not os.path.exists(ACCURACY_LOG):
        print("No accuracy history available.")
        return
    
    accuracy_df = pd.read_csv(ACCURACY_LOG)
    
    if accuracy_df.empty:
        print("No accuracy history available.")
        return
    
    print("\n=== Model Accuracy History ===")
    display_cols = ["timestamp", "num_cases", "hearings_accuracy", "days_accuracy", "overall_accuracy"]
    print(accuracy_df[display_cols].to_string(index=False))


def cli():
    """Command Line Interface"""
    print("\n" + "="*70)
    print("  HEAREASE - Model Comparison and Retraining System")
    print("="*70)
    
    while True:
        print("\n=== Main Menu ===")
        print("[1] Compare Predictions with Actual Outcomes")
        print("[2] Fine-Tune Model (Recommended - Incremental Learning)")
        print("[3] Full Retrain Model (Slower - From Scratch)")
        print("[4] Compare AND Fine-Tune (Full Workflow)")
        print("[5] View Accuracy History")
        print("[6] View Model Versions")
        print("[7] Rollback to Previous Version")
        print("[8] Exit")
        
        choice = input("\nChoose an option: ").strip()
        
        if choice == "1":
            print("\n--- Comparing Predictions with Actuals ---")
            comparison_df = compare_predictions_with_actuals()
            
            if comparison_df is not None:
                metrics = calculate_accuracy_metrics(comparison_df)
                display_comparison_results(comparison_df, metrics)
        
        elif choice == "2":
            # Fine-tune (recommended)
            confirm = input("\nFine-tune model with resolved cases? (yes/no): ").strip().lower()
            if confirm in ["yes", "y"]:
                success = fine_tune_model()
                if success:
                    print("\n✓ Fine-tuning completed successfully!")
                else:
                    print("\n✗ Fine-tuning failed or was rolled back.")
        
        elif choice == "3":
            # Full retrain
            print("\n⚠ Full retrain is slower and resets all learned patterns.")
            confirm = input("Are you sure you want to FULL retrain? (yes/no): ").strip().lower()
            if confirm in ["yes", "y"]:
                success = retrain_model_with_resolved_cases()
                if success:
                    print("\n✓ Retraining completed successfully!")
                else:
                    print("\n✗ Retraining failed.")
        
        elif choice == "4":
            print("\n--- Running Full Workflow: Compare + Fine-Tune ---")
            
            # Step 1: Compare
            print("\nStep 1: Comparing predictions with actuals...")
            comparison_df = compare_predictions_with_actuals()
            
            if comparison_df is not None:
                metrics = calculate_accuracy_metrics(comparison_df)
                display_comparison_results(comparison_df, metrics)
                
                # Step 2: Fine-tune
                print("\nStep 2: Preparing to fine-tune model...")
                confirm = input("\nProceed with fine-tuning? (yes/no): ").strip().lower()
                
                if confirm in ["yes", "y"]:
                    success = fine_tune_model()
                    if success:
                        print("\n✓ Full workflow completed successfully!")
                    else:
                        print("\n✗ Fine-tuning failed or was rolled back.")
                else:
                    print("\nFine-tuning cancelled.")
            else:
                print("\nCannot proceed with fine-tuning - no comparison data.")
        
        elif choice == "5":
            view_accuracy_history()
        
        elif choice == "6":
            # View model versions
            history = get_version_history()
            if not history["versions"]:
                print("\nNo version history available yet.")
            else:
                print("\n=== Model Version History ===")
                for i, ver in enumerate(history["versions"][-10:], 1):  # Show last 10
                    print(f"\n[{i}] Version: {ver.get('version', 'N/A')}")
                    print(f"    Timestamp: {ver.get('timestamp', 'N/A')}")
                    print(f"    Cases trained: {ver.get('cases_trained', 'N/A')}")
                    print(f"    Accuracy before: {ver.get('accuracy_before', 'N/A'):.1f}%")
                    print(f"    Accuracy after: {ver.get('accuracy_after', 'N/A'):.1f}%")
                    print(f"    Action: {ver.get('action', 'N/A')}")
        
        elif choice == "7":
            # Rollback
            history = get_version_history()
            backups = [v for v in history["versions"] if v.get("backup_path")]
            
            if not backups:
                print("\nNo backups available for rollback.")
            else:
                print("\n=== Available Backups ===")
                for i, ver in enumerate(backups[-5:], 1):  # Show last 5
                    print(f"[{i}] {ver.get('version', 'N/A')} - {ver.get('timestamp', 'N/A')}")
                
                version_input = input("\nEnter version to rollback to (or 'cancel'): ").strip()
                if version_input.lower() != 'cancel':
                    success = rollback_model(version_input)
                    if success:
                        print(f"\n✓ Rolled back to version {version_input}")
                    else:
                        print("\n✗ Rollback failed.")
        
        elif choice == "8":
            print("\nExiting. Goodbye!")
            break
        
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    cli()
