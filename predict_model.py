# Suppress warnings for cleaner output
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logging
import warnings
warnings.filterwarnings('ignore')  # Suppress pandas/sklearn warnings

import joblib
import pandas as pd
import numpy as np
import datetime
import subprocess
from math import sqrt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Suppress TensorFlow verbose output
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from tensorflow.keras.models import load_model

# --- CONFIG ---
MODELS_DIR = "models"
LOGS_DIR = "logs"
PRED_LOG = os.path.join(LOGS_DIR, "predictions.csv")
RESOLVED_LOG = os.path.join(LOGS_DIR, "resolved_cases.csv")
ARCHIVE_DIR = "archive"
BASE_DATA_PATH = "casedata.csv"
TRAIN_SCRIPT = "train_model.py"

# Case Manager Integration
CASES_LOG = os.path.join(LOGS_DIR, "cases.csv")
PREDICTIONS_LOG = os.path.join(LOGS_DIR, "case_predictions.csv")

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(ARCHIVE_DIR, exist_ok=True)

MODEL_FEATURE_COLS = {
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

# Columns to be merged back into the base CSV for retraining
MERGE_COLS = [
    MODEL_FEATURE_COLS["Case_Type"],
    MODEL_FEATURE_COLS["Settlement_Type"],
    MODEL_FEATURE_COLS["Severity"],
    MODEL_FEATURE_COLS["Num_Complainants"],
    MODEL_FEATURE_COLS["Num_Respondents"],
    MODEL_FEATURE_COLS["Relationship"],
    MODEL_FEATURE_COLS["Lockdown_Status"],
    MODEL_FEATURE_COLS["Total_Hearings"],
    MODEL_FEATURE_COLS["Resolution_Time_Days"]
]


def now_ts():
    return datetime.datetime.utcnow().strftime("%Y%m%d%H%M%S")


def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

def load_global_artifacts():
    """
    Loads the single GLOBAL model and its artifacts.
    """
    folder = os.path.join(MODELS_DIR, "GLOBAL")
    required_files = ["model.keras", "encoder.pkl", "scaler.pkl", "feature_info.pkl"]
    
    # Build paths once
    model_path = os.path.join(folder, "model.keras")
    encoder_path = os.path.join(folder, "encoder.pkl")
    scaler_path = os.path.join(folder, "scaler.pkl")
    feature_info_path = os.path.join(folder, "feature_info.pkl")
    test_data_path = os.path.join(folder, "test_data.csv")
    
    # Check all required files exist
    if not os.path.isdir(folder) or not all(os.path.exists(os.path.join(folder, f)) for f in required_files):
        raise FileNotFoundError(f"GLOBAL model not found in {folder}. Please run train_model.py first.")

    # Load artifacts
    model = load_model(model_path)
    encoder = joblib.load(encoder_path)
    scaler = joblib.load(scaler_path)
    feature_info = joblib.load(feature_info_path)
    
    return folder, model, encoder, scaler, feature_info, test_data_path


def get_trained_case_types():
    """
    Loads the GLOBAL model's encoder and returns the list of trained Case_Types.
    """
    global_dir = os.path.join(MODELS_DIR, "GLOBAL")
    enc_path = os.path.join(global_dir, "encoder.pkl")
    fi_path = os.path.join(global_dir, "feature_info.pkl")

    if not os.path.exists(enc_path) or not os.path.exists(fi_path):
        return None

    try:
        encoder = joblib.load(enc_path)
        feature_info = joblib.load(fi_path)
        
        case_type_col = MODEL_FEATURE_COLS["Case_Type"]
        
        if case_type_col not in feature_info["categorical_columns"]:
            return None 

        case_type_index = feature_info["categorical_columns"].index(case_type_col)
        
        # Return the list of categories for Case_Type
        return sorted(encoder.categories_[case_type_index].tolist())

    except Exception:
        return None

# ======================================================================
# Accuracy Summary and Log Management (Rest of the script follows)
# ======================================================================

def generate_overall_accuracy_summary():
    """
    Scans the GLOBAL model folder and prints the aggregated accuracy summary.
    """
    try:
        # Reuse existing load function instead of duplicating logic
        folder, model, encoder, scaler, feature_info, test_path = load_global_artifacts()
    except FileNotFoundError:
        print("\nOverall Model Accuracy Summary:")
        print("• Error: GLOBAL model artifacts not found. Please run train_model.py first.")
        return

    try:
        test_df = pd.read_csv(test_path)
        if test_df.empty:
            print("\nOverall Model Accuracy Summary:")
            print("• Error: GLOBAL model test_data.csv is empty.")
            return
        
        cat_cols = feature_info.get("categorical_columns", [])
        num_cols = feature_info.get("numeric_columns", [])
        
        # --- MODIFIED: Ensure Severity is numeric for scaling ---
        if MODEL_FEATURE_COLS["Severity"] in test_df.columns:
            mapping = {"Low": 1, "Medium": 2, "High": 3}
            test_df[MODEL_FEATURE_COLS["Severity"]] = test_df[MODEL_FEATURE_COLS["Severity"]].map(mapping).fillna(test_df[MODEL_FEATURE_COLS["Severity"]])

        # --- MODIFIED: Generate engineered features if missing ---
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
            # Use DATA-DRIVEN weights from training
            cw = feature_info.get("complexity_weights", {"Severity": 0.558, "Parties_Total": 0.252, "Party_Ratio": 0.189})
            test_df["Case_Complexity"] = (
                test_df["Severity"].astype(float) * cw.get("Severity", 0.558) +
                test_df["Parties_Total"] * cw.get("Parties_Total", 0.252) +
                test_df["Party_Ratio"] * cw.get("Party_Ratio", 0.189)
            )

        Xc = encoder.transform(test_df[cat_cols])
        Xn = scaler.transform(test_df[num_cols])
        X_all = np.hstack([Xc, Xn])

        preds = model.predict(X_all, verbose=0)
        
        # Extract predictions (rounded to nearest integer)
        pred_hear = np.round(np.array(preds[0]).flatten())
        pred_days = np.round(np.array(preds[1]).flatten())

        # Extract ground truth
        true_hear = pd.to_numeric(test_df[MODEL_FEATURE_COLS["Total_Hearings"]], errors="coerce").values
        true_days = pd.to_numeric(test_df[MODEL_FEATURE_COLS["Resolution_Time_Days"]], errors="coerce").values
        
        # Compute MAE
        h_mae = np.abs(true_hear - pred_hear).mean()
        d_mae = np.abs(true_days - pred_days).mean()
        
        # MAE-based accuracy: 100% - (MAE / mean_of_actuals) × 100%
        h_mean = max(true_hear.mean(), 1.0)
        d_mean = max(true_days.mean(), 1.0)
        
        h_acc = max(0.0, 100.0 - (h_mae / h_mean) * 100.0)
        d_acc = max(0.0, 100.0 - (d_mae / d_mean) * 100.0)
        overall_acc = (h_acc + d_acc) / 2.0

        # Print formatted summary
        print("\n=== Overall GLOBAL Model Accuracy Summary ===")
        print(f"  Hearings: Accuracy = {h_acc:.1f}% (avg error: {h_mae:.2f} hearings)")
        print(f"  Days:     Accuracy = {d_acc:.1f}% (avg error: {d_mae:.2f} days)")
        print(f"  Overall System Accuracy: {overall_acc:.1f}%")

    except Exception as e:
        print(f"\nOverall Model Accuracy Summary:")
        print(f"• Error during computation: {e}")


def calculate_case_specific_accuracy(case_type, settlement_type, severity=None):
    """
    Calculate accuracy for similar cases in the test data.
    Returns accuracy metrics based on how well the model predicted for cases
    with matching features.
    
    Args:
        case_type: The case type to match
        settlement_type: The settlement type to match
        severity: Optional severity level to match (1, 2, or 3)
    
    Returns:
        dict with accuracy metrics, or None if no matching cases found
    """
    try:
        folder, model, encoder, scaler, feature_info, test_path = load_global_artifacts()
        test_df = pd.read_csv(test_path)
        
        if test_df.empty:
            return None
        
        cat_cols = feature_info.get("categorical_columns", [])
        num_cols = feature_info.get("numeric_columns", [])
        
        # Map severity if needed
        if MODEL_FEATURE_COLS["Severity"] in test_df.columns:
            mapping = {"Low": 1, "Medium": 2, "High": 3}
            test_df["Severity_Numeric"] = test_df[MODEL_FEATURE_COLS["Severity"]].map(mapping).fillna(
                test_df[MODEL_FEATURE_COLS["Severity"]]
            ).astype(float)
        
        # Filter for similar cases
        mask = (test_df["Case_Type"] == case_type) & (test_df["Settlement_Type"] == settlement_type)
        
        if severity is not None:
            # Convert severity input to numeric
            sev_numeric = float(severity) if isinstance(severity, (int, float)) else {
                "Low": 1.0, "Medium": 2.0, "High": 3.0, "1": 1.0, "2": 2.0, "3": 3.0
            }.get(str(severity).capitalize(), 1.0)
            mask = mask & (test_df["Severity_Numeric"] == sev_numeric)
        
        similar_cases = test_df[mask]
        
        if len(similar_cases) == 0:
            # Fall back to just case_type match
            similar_cases = test_df[test_df["Case_Type"] == case_type]
        
        if len(similar_cases) == 0:
            return None
        
        # Make a proper copy to avoid SettingWithCopyWarning
        similar_cases = similar_cases.copy()
        
        # Generate engineered features if missing
        if "Parties_Total" not in similar_cases.columns:
            similar_cases["Parties_Total"] = similar_cases["Num_Complainants"] + similar_cases["Num_Respondents"]
        if "Party_Ratio" not in similar_cases.columns:
            similar_cases["Party_Ratio"] = similar_cases["Num_Complainants"] / similar_cases["Num_Respondents"].clip(lower=1)
        if "Month" not in similar_cases.columns:
            similar_cases["Month"] = 1
        if "Quarter" not in similar_cases.columns:
            similar_cases["Quarter"] = 1
        if "Year_Normalized" not in similar_cases.columns:
            similar_cases["Year_Normalized"] = 0
        if "Case_Complexity" not in similar_cases.columns:
            cw = feature_info.get("complexity_weights", {"Severity": 0.558, "Parties_Total": 0.252, "Party_Ratio": 0.189})
            similar_cases["Case_Complexity"] = (
                similar_cases["Severity_Numeric"] * cw.get("Severity", 0.558) +
                similar_cases["Parties_Total"] * cw.get("Parties_Total", 0.252) +
                similar_cases["Party_Ratio"] * cw.get("Party_Ratio", 0.189)
            )
        
        # Make sure Severity column is numeric for scaling
        if "Severity" in num_cols:
            similar_cases["Severity"] = similar_cases["Severity_Numeric"]
        
        # Make predictions for similar cases
        Xc = encoder.transform(similar_cases[cat_cols])
        Xn = scaler.transform(similar_cases[num_cols])
        X_all = np.hstack([Xc, Xn])
        
        preds = model.predict(X_all, verbose=0)
        pred_hear = np.round(preds[0].flatten())
        pred_days = np.round(preds[1].flatten())
        
        true_hear = similar_cases["Total_Hearings"].values
        true_days = similar_cases["Resolution_Time_Days"].values
        
        # Calculate MAE
        h_mae = np.abs(true_hear - pred_hear).mean()
        d_mae = np.abs(true_days - pred_days).mean()
        
        # MAE-based accuracy: 100% - (MAE / mean_of_actuals) × 100%
        h_mean = max(true_hear.mean(), 1.0)
        d_mean = max(true_days.mean(), 1.0)
        
        h_acc = max(0.0, 100.0 - (h_mae / h_mean) * 100.0)
        d_acc = max(0.0, 100.0 - (d_mae / d_mean) * 100.0)
        
        return {
            "num_similar_cases": len(similar_cases),
            "hearings_mae": h_mae,
            "days_mae": d_mae,
            "hearings_accuracy": h_acc,
            "days_accuracy": d_acc,
            "combined_accuracy": (h_acc + d_acc) / 2.0
        }
        
    except Exception as e:
        return None


def _create_csv_if_missing(path, columns):
    """Helper to create CSV file with columns if it doesn't exist"""
    if not os.path.exists(path):
        pd.DataFrame(columns=columns).to_csv(path, index=False)


def ensure_pred_log():
    """Ensure predictions log exists"""
    _create_csv_if_missing(PRED_LOG, [
        "tracking_id", "timestamp", "barangay_case_id", 
        MODEL_FEATURE_COLS["Case_Type"], MODEL_FEATURE_COLS["Settlement_Type"],
        MODEL_FEATURE_COLS["Severity"], MODEL_FEATURE_COLS["Relationship"],
        MODEL_FEATURE_COLS["Num_Complainants"], MODEL_FEATURE_COLS["Num_Respondents"],
        MODEL_FEATURE_COLS["Lockdown_Status"],
        "pred_hearings", "pred_days", "status"
    ])


def ensure_resolved_log():
    """Ensure resolved cases log exists"""
    _create_csv_if_missing(RESOLVED_LOG, [
        "tracking_id", "barangay_case_id",
        MODEL_FEATURE_COLS["Case_Type"], MODEL_FEATURE_COLS["Settlement_Type"],
        MODEL_FEATURE_COLS["Severity"], MODEL_FEATURE_COLS["Relationship"],
        MODEL_FEATURE_COLS["Num_Complainants"], MODEL_FEATURE_COLS["Num_Respondents"],
        MODEL_FEATURE_COLS["Lockdown_Status"],
        MODEL_FEATURE_COLS["Total_Hearings"], MODEL_FEATURE_COLS["Resolution_Time_Days"], 
        "resolved_timestamp"
    ])


def ensure_case_manager_logs():
    """Initialize case manager log files if they don't exist"""
    _create_csv_if_missing(CASES_LOG, [
        "case_id", "created_timestamp", "status",
        MODEL_FEATURE_COLS["Case_Type"], MODEL_FEATURE_COLS["Severity"],
        MODEL_FEATURE_COLS["Relationship"], MODEL_FEATURE_COLS["Num_Complainants"],
        MODEL_FEATURE_COLS["Num_Respondents"], MODEL_FEATURE_COLS["Lockdown_Status"],
        "actual_settlement_type", "actual_hearings", "actual_days",
        "resolved_timestamp"
    ])
    
    _create_csv_if_missing(PREDICTIONS_LOG, [
        "case_id", "prediction_timestamp",
        MODEL_FEATURE_COLS["Settlement_Type"],
        "predicted_hearings", "predicted_days"
    ])


def normalize_prediction_log_columns():
    """
    Fix legacy logs that used 'record_id' instead of 'tracking_id'.
    """
    if not os.path.exists(PRED_LOG):
        return
    df = pd.read_csv(PRED_LOG)

    if "record_id" in df.columns:
        df = df.rename(columns={"record_id": "tracking_id"})
        df.to_csv(PRED_LOG, index=False)


# ======================================================================
# Prediction for all settlement types
# ======================================================================
def predict_for_case(barangay_case_id, case_type, severity, relationship, num_complainants, num_respondents, lockdown_status="Normal"):
    
    # --- MODIFIED: Load only the GLOBAL model ---
    folder, model, encoder, scaler, feature_info, test_data_path = load_global_artifacts()

    categorical_cols = feature_info.get("categorical_columns", [])
    numeric_cols = feature_info.get("numeric_columns", [])

    # Get settlement types from encoder (Settlement_Type is typically the 1st column, index 1)
    try:
        settlement_idx = categorical_cols.index(MODEL_FEATURE_COLS["Settlement_Type"])
        settlements = encoder.categories_[settlement_idx].tolist()
    except Exception:
        settlements = ["Amicable Settlement", "Arbitration", "Certificate to File Action", "Dismissed"]


    # Input features must be numeric for scaling 
    input_severity_str = str(severity) # Keep original severity for logging
    
    # Map severity string/number to numeric (1.0, 2.0, 3.0) for model input
    # FIX: Ensure all numeric inputs are explicitly set.
    severity_mapping = {"Low": 1.0, "Medium": 2.0, "High": 3.0, "1": 1.0, "2": 2.0, "3": 3.0}
    try:
        input_severity_numeric = severity_mapping.get(input_severity_str.capitalize())
        if input_severity_numeric is None:
            # Fallback for direct numeric input or miscapitalization
            input_severity_numeric = float(severity) 
    except Exception:
        input_severity_numeric = 1.0 # Default to low if all mapping/conversion fails
    
    input_num_complainants = float(num_complainants)
    input_num_respondents = float(num_respondents)
    
    results = {}
    ensure_pred_log()
    df_pred = pd.read_csv(PRED_LOG)

    # Predict for each settlement type
    for settlement in settlements:
        try:
            # Construct the single input row for prediction
            # MUST use exact column names that the model was trained on
            
            # Calculate engineered features (must match train_model.py)
            parties_total = float(input_num_complainants) + float(input_num_respondents)
            party_ratio = float(input_num_complainants) / max(float(input_num_respondents), 1.0)
            
            # Temporal features - use current date as proxy
            import datetime as dt
            now = dt.datetime.now()
            month = now.month
            quarter = (now.month - 1) // 3 + 1
            year_normalized = min(now.year - 2018, 10)  # Normalized 0-10 scale from 2018
            
            # Case complexity score using DATA-DRIVEN weights from training
            cw = feature_info.get("complexity_weights", {"Severity": 0.558, "Parties_Total": 0.252, "Party_Ratio": 0.189})
            case_complexity = (
                float(input_severity_numeric) * cw.get("Severity", 0.558) +
                parties_total * cw.get("Parties_Total", 0.252) +
                party_ratio * cw.get("Party_Ratio", 0.189)
            )
            
            input_row = pd.DataFrame([{
                "Case_Type": case_type,
                "Settlement_Type": settlement,
                "Severity": float(input_severity_numeric),
                "Num_Complainants": float(input_num_complainants),
                "Num_Respondents": float(input_num_respondents),
                "Relationship": relationship,
                "Lockdown_Status": lockdown_status,
                # Engineered features
                "Parties_Total": parties_total,
                "Party_Ratio": party_ratio,
                "Month": month,
                "Quarter": quarter,
                "Year_Normalized": year_normalized,
                "Case_Complexity": case_complexity
            }])
            
            # Extract features in the EXACT ORDER the model expects
            Xc = encoder.transform(input_row[categorical_cols])
            Xn = scaler.transform(input_row[numeric_cols])
            X_all = np.hstack([Xc, Xn])

            # Prediction logic
            preds = model.predict(X_all, verbose=0)
            if isinstance(preds, list) and len(preds) >= 2:
                pred_hear = float(np.round(preds[0].flatten()[0]))
                pred_days = float(np.round(preds[1].flatten()[0]))
            else:
                pred_hear = 0.0
                pred_days = 0.0

            results[settlement] = {
                "pred_hearings": pred_hear,
                "pred_days": pred_days
            }

            # Log prediction
            tracking_id = f"{barangay_case_id}-{case_type}-{settlement}-{now_ts()}"
            if tracking_id not in df_pred["tracking_id"].values:
                # --- MODIFIED: Log the original string/float inputs (input_severity_str) ---
                rec = {
                    "tracking_id": tracking_id,
                    "timestamp": datetime.datetime.utcnow().isoformat(),
                    "barangay_case_id": barangay_case_id,
                    MODEL_FEATURE_COLS["Case_Type"]: case_type,
                    MODEL_FEATURE_COLS["Settlement_Type"]: settlement,
                    MODEL_FEATURE_COLS["Severity"]: input_severity_str, # Log original string/number input
                    MODEL_FEATURE_COLS["Num_Complainants"]: input_num_complainants,
                    MODEL_FEATURE_COLS["Num_Respondents"]: input_num_respondents,
                    MODEL_FEATURE_COLS["Relationship"]: relationship,
                    MODEL_FEATURE_COLS["Lockdown_Status"]: lockdown_status,
                    "pred_hearings": pred_hear,
                    "pred_days": pred_days,
                    "status": "Pending"
                }
                # The FutureWarning is here because we are logging strings/objects, which is fine for the log.
                df_pred = pd.concat([df_pred, pd.DataFrame([rec])], ignore_index=True)
        
        except Exception as e:
            print(f"Error during prediction for settlement '{settlement}': {e}")
            continue 

    df_pred.to_csv(PRED_LOG, index=False)

    # Display predictions
    print(f"\n=== Prediction Results for {case_type} ===")
    print(f"Inputs: Severity={input_severity_str}, Relationship={relationship}, Comps={input_num_complainants}, Resps={input_num_respondents}, Lockdown={lockdown_status}\n")

    for settlement, preds in results.items():
        weeks = round(preds["pred_days"] / 7, 1)
        print(f"Settlement: {settlement:<25}")
        print(f"  > Hearings: {int(preds['pred_hearings'])}")
        print(f"  > Duration: ~{weeks} weeks ({int(preds['pred_days'])} days)")
        
        # Calculate and display case-specific accuracy
        case_acc = calculate_case_specific_accuracy(case_type, settlement, input_severity_str)
        if case_acc:
            print(f"  > Accuracy for similar cases (n={case_acc['num_similar_cases']}):")
            print(f"      Hearings: {case_acc['hearings_accuracy']:.1f}% (avg error: {case_acc['hearings_mae']:.1f})")
            print(f"      Days: {case_acc['days_accuracy']:.1f}% (avg error: {case_acc['days_mae']:.1f} days)")
        print()

    return results


def update_resolved_case():
    ensure_pred_log()
    ensure_resolved_log()
    normalize_prediction_log_columns()

    df_pred = pd.read_csv(PRED_LOG)
    if df_pred.empty:
        print("No predictions logged yet.")
        return

    print(df_pred[["tracking_id", "barangay_case_id", MODEL_FEATURE_COLS["Case_Type"], MODEL_FEATURE_COLS["Settlement_Type"], "status"]].to_string(index=False))

    tracking_id = input("Enter tracking_id to update: ").strip()
    if tracking_id not in df_pred["tracking_id"].values:
        print("tracking_id not found.")
        return

    idx = df_pred.index[df_pred["tracking_id"] == tracking_id][0]

    if str(df_pred.at[idx, "status"]).lower() == "resolved":
        print("Already resolved.")
        return

    try:
        actual_hearings = float(input(f"Actual number of hearings ({MODEL_FEATURE_COLS['Total_Hearings']}): ").strip())
        actual_days = float(input(f"Actual days to resolve ({MODEL_FEATURE_COLS['Resolution_Time_Days']}): ").strip())
    except:
        print("Invalid numeric input.")
        return

    # --- MODIFIED: Use the correct model feature columns for logging resolved case ---
    resolved_row = {
        "tracking_id": tracking_id,
        "barangay_case_id": df_pred.at[idx, "barangay_case_id"],
        MODEL_FEATURE_COLS["Case_Type"]: df_pred.at[idx, MODEL_FEATURE_COLS["Case_Type"]],
        MODEL_FEATURE_COLS["Settlement_Type"]: df_pred.at[idx, MODEL_FEATURE_COLS["Settlement_Type"]],
        MODEL_FEATURE_COLS["Severity"]: df_pred.at[idx, MODEL_FEATURE_COLS["Severity"]],
        MODEL_FEATURE_COLS["Relationship"]: df_pred.at[idx, MODEL_FEATURE_COLS["Relationship"]],
        MODEL_FEATURE_COLS["Num_Complainants"]: df_pred.at[idx, MODEL_FEATURE_COLS["Num_Complainants"]],
        MODEL_FEATURE_COLS["Num_Respondents"]: df_pred.at[idx, MODEL_FEATURE_COLS["Num_Respondents"]],
        MODEL_FEATURE_COLS["Lockdown_Status"]: df_pred.at[idx, MODEL_FEATURE_COLS["Lockdown_Status"]],
        MODEL_FEATURE_COLS["Total_Hearings"]: actual_hearings,
        MODEL_FEATURE_COLS["Resolution_Time_Days"]: actual_days,
        "resolved_timestamp": datetime.datetime.utcnow().isoformat()
    }

    res_df = pd.read_csv(RESOLVED_LOG)
    if tracking_id in res_df["tracking_id"].values:
        print("This tracking_id already exists in resolved log.")
        return

    res_df = pd.concat([res_df, pd.DataFrame([resolved_row])], ignore_index=True)
    res_df.to_csv(RESOLVED_LOG, index=False)

    df_pred.at[idx, "status"] = "Resolved"
    df_pred.to_csv(PRED_LOG, index=False)

    print("Resolved case saved.")


# ======================================================================
# Case Manager Integration Functions
# ======================================================================

def _load_cases_df():
    """Helper to load and validate cases dataframe"""
    ensure_case_manager_logs()
    if not os.path.exists(CASES_LOG):
        print("\nNo cases found. Use case_manager.py to create cases.")
        return None
    return pd.read_csv(CASES_LOG)


def list_pending_cases_cm():
    """List all pending cases from case manager"""
    cases_df = _load_cases_df()
    if cases_df is None:
        return
    
    pending = cases_df[cases_df["status"] == "Pending"]
    if pending.empty:
        print("\nNo pending cases.")
        return
    
    display_cols = ["case_id", "created_timestamp", MODEL_FEATURE_COLS["Case_Type"], 
                    MODEL_FEATURE_COLS["Severity"], MODEL_FEATURE_COLS["Relationship"]]
    print("\n=== Pending Cases (Case Manager) ===")
    print(pending[display_cols].to_string(index=False))


def list_resolved_cases_cm():
    """List all resolved cases from case manager"""
    cases_df = _load_cases_df()
    if cases_df is None:
        return
    
    resolved = cases_df[cases_df["status"].isin(["Resolved", "Trained"])]
    if resolved.empty:
        print("\nNo resolved cases.")
        return
    
    display_cols = ["case_id", MODEL_FEATURE_COLS["Case_Type"], "actual_settlement_type", 
                    "actual_hearings", "actual_days", "resolved_timestamp", "status"]
    print("\n=== Resolved Cases (Case Manager) ===")
    print(resolved[display_cols].to_string(index=False))


def get_case_predictions_cm():
    """Get all predictions for a specific case from case manager"""
    ensure_case_manager_logs()
    
    if not os.path.exists(PREDICTIONS_LOG):
        print("\nNo predictions found. Use case_manager.py to create cases.")
        return
    
    case_id = input("\nEnter Case ID: ").strip()
    if not case_id:
        return
    
    predictions_df = pd.read_csv(PREDICTIONS_LOG)
    case_predictions = predictions_df[predictions_df["case_id"] == case_id]
    
    if case_predictions.empty:
        print(f"\nNo predictions found for case '{case_id}'.")
    else:
        print(f"\n=== Predictions for Case: {case_id} ===")
        print(case_predictions.to_string(index=False))


def update_resolved_case_cm():
    """Update a resolved case from case manager"""
    cases_df = _load_cases_df()
    if cases_df is None:
        return
    
    # Show pending cases first
    pending = cases_df[cases_df["status"] == "Pending"]
    if pending.empty:
        print("\nNo pending cases to update.")
        return
    
    display_cols = ["case_id", "created_timestamp", MODEL_FEATURE_COLS["Case_Type"], 
                    MODEL_FEATURE_COLS["Severity"], MODEL_FEATURE_COLS["Relationship"]]
    print("\n=== Pending Cases ===")
    print(pending[display_cols].to_string(index=False))
    
    case_id = input("\nEnter Case ID to update: ").strip()
    if not case_id:
        return
    
    # Check if case exists
    if case_id not in cases_df["case_id"].values:
        print(f"Error: Case ID '{case_id}' not found.")
        return
    
    # Get case index
    idx = cases_df.index[cases_df["case_id"] == case_id].tolist()[0]
    
    # Check if already resolved
    current_status = str(cases_df.at[idx, "status"]).lower()
    if current_status in ["resolved", "trained"]:
        print(f"Case '{case_id}' is already {cases_df.at[idx, 'status']}.")
        return
    
    # Show predictions for this case
    if os.path.exists(PREDICTIONS_LOG):
        predictions_df = pd.read_csv(PREDICTIONS_LOG)
        case_predictions = predictions_df[predictions_df["case_id"] == case_id]
        
        if not case_predictions.empty:
            print(f"\n=== Predictions for Case: {case_id} ===")
            print(case_predictions.to_string(index=False))
    
    print("\n--- Enter Actual Resolution Information ---")
    actual_settlement = input("Actual Settlement Type: ").strip()
    
    try:
        actual_hearings = float(input("Actual Number of Hearings: ").strip())
        actual_days = float(input("Actual Resolution Time (days): ").strip())
    except ValueError:
        print("Error: Invalid numeric input for hearings or days.")
        return
    
    # Update case with actual values
    cases_df.loc[idx, ["status", "actual_settlement_type", "actual_hearings", 
                       "actual_days", "resolved_timestamp"]] = [
        "Resolved", actual_settlement, actual_hearings, actual_days, 
        datetime.datetime.utcnow().isoformat()
    ]
    
    cases_df.to_csv(CASES_LOG, index=False)
    print(f"\n✓ Case '{case_id}' updated successfully!")


# ======================================================================
# Compare and Retrain Integration
# ======================================================================
def run_compare_and_retrain():
    """Run the compare_and_retrain.py script"""
    compare_script = "compare_and_retrain.py"
    
    if not os.path.exists(compare_script):
        print(f"\nError: {compare_script} not found in current directory.")
        print("Please ensure compare_and_retrain.py exists.")
        return
    
    print("\n" + "="*70)
    print("  Launching Compare and Retrain System")
    print("="*70)
    print("\nThis will open the comparison and retraining interface...\n")
    
    try:
        subprocess.run(["python", compare_script], check=True)
    except subprocess.CalledProcessError as e:
        print(f"\nError running compare_and_retrain.py: {e}")
    except KeyboardInterrupt:
        print("\n\nReturning to main menu...")


# ======================================================================
# CLI
# ======================================================================
def cli():
    ensure_pred_log()
    ensure_resolved_log()
    normalize_prediction_log_columns()
    ensure_case_manager_logs()
    
    # --- MODIFIED: Retrieve Case Types from the GLOBAL model ---
    trained_case_types = get_trained_case_types()
    if trained_case_types is not None:
        print(f"\n--- Model Ready. Trained on {len(trained_case_types)} Case Types: ---")
        # Format the output to be readable
        print(", ".join(trained_case_types))
        print("-" * 50)
    else:
        print("\n--- WARNING: GLOBAL Model not trained. Please run train_model.py first. ---")


    while True:
        print("\n=== Barangay AI CLI (GLOBAL Model) ===")
        print("[1] Predict (New Case)")
        print("[2] Update Resolved Case")
        print("[3] Compare & Retrain Model (compare_and_retrain.py)")
        print("[4] Generate Overall Accuracy Summary")
        print("[5] View Pending Cases")
        print("[6] View Resolved Cases")
        print("[7] View Case Predictions by ID")
        print("[8] Exit")

        choice = input("Choose: ").strip()

        if choice == "1":
            # --- MODIFIED: Collect all new required inputs from the user, including lockdown status ---
            barangay_case_id = input("Barangay case ID: ").strip()
            
            # --- VALIDATION: Display and get Case Type ---
            while True:
                if trained_case_types:
                    print(f"\nAvailable Case Types: {', '.join(trained_case_types)}")
                case_type = input("Case type: ").strip()
                if trained_case_types is None or case_type in trained_case_types: 
                    break
                print(f"Error: Case Type '{case_type}' not recognized. Please enter one of the trained types.")
            
            severity = input("Severity (Low, Medium, High or 1, 2, 3): ").strip()
            relationship = input("Relationship (e.g., Neighbor): ").strip()
            num_complainants = input("Num Complainants: ").strip()
            num_respondents = input("Num Respondents: ").strip()
            lockdown_status = input("Lockdown Status (Normal/GCQ) [Default: Normal]: ").strip() or "Normal"
            
            try:
                # Severity must be mapped for logging/internal use
                severity_input = str(severity).strip().capitalize()
                
                # Check numeric inputs
                num_complainants = float(num_complainants)
                num_respondents = float(num_respondents)
                
            except ValueError:
                print("Invalid numeric input.")
                continue
            
            try:
                # Pass original severity string for internal function mapping
                predict_for_case(
                    barangay_case_id, case_type, severity_input, 
                    relationship, num_complainants, num_respondents, 
                    lockdown_status
                )
            except FileNotFoundError as e:
                print(f"Error: {e}. Run train_model.py first.")
            except Exception as e:
                print(f"Error: {e}")

        elif choice == "2":
            update_resolved_case_cm()
            
        elif choice == "3":
            run_compare_and_retrain()
                
        elif choice == "4":
             try:
                generate_overall_accuracy_summary()
             except Exception as e:
                print(f"Error generating summary: {e}")

        elif choice == "5":
            list_pending_cases_cm()
            
        elif choice == "6":
            list_resolved_cases_cm()
            
        elif choice == "7":
            get_case_predictions_cm()

        elif choice == "8":
            print("Exiting.")
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    cli()