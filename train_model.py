import os
import warnings
import joblib
import numpy as np
import pandas as pd
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, Dropout, concatenate
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")
np.random.seed(42)
tf.random.set_seed(42)

# CONFIG
DATA_PATHS = ["casedata.csv", "casedata(2).csv"]  # Load both datasets
MODELS_DIR = "models"
EPOCHS = 50
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2

# Note: Severity weights are now calculated dynamically from data variance
# See calculate_severity_weights_from_data() function

os.makedirs(MODELS_DIR, exist_ok=True)


def _ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def severity_to_numeric(df, col="Severity"):
    """Converts string severity levels (Low, Medium, High) to numerical ordinal values (1, 2, 3)."""
    mapping = {"Low": 1, "Medium": 2, "High": 3}
    if df[col].dtype.kind in "iufc":
        return df
    df[col] = df[col].map(mapping)
    return df


def harmonize_datasets(df):
    """
    Harmonize datasets by mapping 'Outcome' to 'Settlement_Type' if needed.
    This ensures both casedata.csv and casedata(2).csv can be used together.
    """
    # If 'Outcome' exists but 'Settlement_Type' doesn't, map it
    if "Outcome" in df.columns and "Settlement_Type" not in df.columns:
        df["Settlement_Type"] = df["Outcome"]
        print(f"  [OK] Mapped 'Outcome' -> 'Settlement_Type'")
    
    # If Settlement_Type has empty values, try to fill from Outcome
    if "Settlement_Type" in df.columns and "Outcome" in df.columns:
        # Fill NaN Settlement_Type with Outcome values
        mask = df["Settlement_Type"].isna() | (df["Settlement_Type"] == "")
        df.loc[mask, "Settlement_Type"] = df.loc[mask, "Outcome"]
    
    # Fill any remaining NaN with a default value
    if "Settlement_Type" in df.columns:
        df["Settlement_Type"].fillna("Amicable Settlement", inplace=True)
        # Remove rows where Settlement_Type is still empty string
        df = df[df["Settlement_Type"].str.strip() != ""]
    
    return df


def engineer_features(df, target_hear="Total_Hearings", target_days="Resolution_Time_Days"):
    """
    Create engineered features for multi-dimensional learning.
    New features capture relationships between existing features.
    Case_Complexity weights are calculated from actual correlations (DATA-DRIVEN).
    """
    # Party-based features
    df["Parties_Total"] = df["Num_Complainants"] + df["Num_Respondents"]
    df["Party_Ratio"] = df["Num_Complainants"] / df["Num_Respondents"].clip(lower=1)
    
    # Temporal features from Date_Filed (if available)
    if "Date_Filed" in df.columns:
        try:
            # Parse date with mixed formats
            df["Date_Filed_Parsed"] = pd.to_datetime(df["Date_Filed"], dayfirst=True, errors="coerce")
            df["Month"] = df["Date_Filed_Parsed"].dt.month.fillna(1).astype(int)
            df["Quarter"] = df["Date_Filed_Parsed"].dt.quarter.fillna(1).astype(int)
            df["Year"] = df["Date_Filed_Parsed"].dt.year.fillna(2020).astype(int)
            # Normalize year to a reasonable range (0-10 scale from 2018)
            df["Year_Normalized"] = (df["Year"] - 2018).clip(lower=0, upper=10)
            df.drop(columns=["Date_Filed_Parsed"], inplace=True, errors="ignore")
            print(f"  [OK] Extracted temporal features (Month, Quarter, Year)")
        except Exception as e:
            print(f"  [WARN] Could not parse dates: {e}")
            df["Month"] = 1
            df["Quarter"] = 1
            df["Year_Normalized"] = 0
    else:
        df["Month"] = 1
        df["Quarter"] = 1
        df["Year_Normalized"] = 0
    
    # Calculate DATA-DRIVEN weights for Case_Complexity based on correlations
    complexity_features = ["Severity", "Parties_Total", "Party_Ratio"]
    correlations = {}
    
    for feat in complexity_features:
        if feat in df.columns and target_hear in df.columns and target_days in df.columns:
            corr_h = abs(df[feat].corr(df[target_hear]))
            corr_d = abs(df[feat].corr(df[target_days]))
            correlations[feat] = (corr_h + corr_d) / 2
        else:
            correlations[feat] = 0.33  # Default equal weight if targets missing
    
    # Normalize correlations to sum to 1.0
    total_corr = sum(correlations.values())
    if total_corr > 0:
        complexity_weights = {feat: corr / total_corr for feat, corr in correlations.items()}
    else:
        complexity_weights = {feat: 0.33 for feat in complexity_features}
    
    # Apply data-driven weights to Case_Complexity
    df["Case_Complexity"] = (
        df["Severity"] * complexity_weights["Severity"] +
        df["Parties_Total"] * complexity_weights["Parties_Total"] +
        df["Party_Ratio"] * complexity_weights["Party_Ratio"]
    )
    
    print(f"  [DATA-DRIVEN] Case_Complexity weights from correlations:")
    for feat, w in complexity_weights.items():
        print(f"    {feat}: {w:.4f}")
    print(f"  [OK] Created engineered features: Parties_Total, Party_Ratio, Case_Complexity")
    
    # Return both df and the weights (so they can be saved for prediction)
    return df, complexity_weights


def calculate_severity_weights_from_data(df, target_hear="Total_Hearings", target_days="Resolution_Time_Days"):
    """
    Calculate severity weights dynamically based on actual target variance per severity level.
    Higher variance = harder to predict = higher weight needed.
    
    This is DATA-DRIVEN, not hardcoded!
    """
    severity_variance = {}
    
    for sev in df["Severity"].unique():
        sev_data = df[df["Severity"] == sev]
        if len(sev_data) > 0:
            # Combined variance from both targets
            h_std = sev_data[target_hear].std() if target_hear in sev_data.columns else 0
            d_std = sev_data[target_days].std() if target_days in sev_data.columns else 0
            severity_variance[sev] = h_std + d_std
    
    if not severity_variance:
        return {1: 1.0, 2: 1.0, 3: 1.0}
    
    # Normalize to minimum = 1.0
    min_var = min(severity_variance.values())
    if min_var == 0:
        min_var = 1.0
    
    weights = {sev: round(var / min_var, 3) for sev, var in severity_variance.items()}
    
    print(f"  [DATA-DRIVEN] Severity weights calculated from variance:")
    for sev, weight in sorted(weights.items()):
        print(f"    Severity {int(sev)}: weight = {weight:.3f}")
    
    return weights


def calculate_hierarchical_weights(df, target_hear="Total_Hearings", target_days="Resolution_Time_Days"):
    """
    Calculate hierarchical sample weights based on multiple dimensions:
    1. Existing sample_weight (from prediction errors)
    2. Severity-based weight (DATA-DRIVEN from variance)
    3. Rarity weight (for underrepresented case types)
    
    Final_Weight = sample_weight x severity_weight x rarity_weight
    """
    # Start with base weights
    if "sample_weight" in df.columns:
        base_weights = df["sample_weight"].values
        print(f"  [OK] Using existing sample weights as base")
    else:
        base_weights = np.ones(len(df))
        print(f"  [INFO] No existing sample weights - using default (1.0)")
    
    # Calculate DATA-DRIVEN severity weights
    severity_weight_map = calculate_severity_weights_from_data(df, target_hear, target_days)
    severity_weights = df["Severity"].map(severity_weight_map).fillna(1.0).values
    
    # Calculate DATA-DRIVEN rarity weights (inverse frequency of case types)
    case_type_counts = df["Case_Type"].value_counts()
    max_count = case_type_counts.max()
    rarity_raw = max_count / case_type_counts
    
    # Use IQR-based cap instead of hardcoded value
    q1 = rarity_raw.quantile(0.25)
    q3 = rarity_raw.quantile(0.75)
    iqr = q3 - q1
    iqr_cap = q3 + 1.5 * iqr  # Standard IQR outlier threshold
    iqr_cap = max(iqr_cap, 1.5)  # Ensure minimum reasonable cap
    
    rarity_map = rarity_raw.clip(upper=iqr_cap)
    rarity_weights = df["Case_Type"].map(rarity_map).fillna(1.0).values
    
    print(f"  [DATA-DRIVEN] Rarity cap calculated from IQR: {iqr_cap:.2f}")
    
    # Combine all weights
    final_weights = base_weights * severity_weights * rarity_weights
    
    # Normalize weights to have mean = 1.0 (prevents training instability)
    final_weights = final_weights / final_weights.mean()
    
    # Print weight distribution summary
    print(f"\n--- Hierarchical Weight Summary ---")
    print(f"  Severity weight range: {severity_weights.min():.3f} - {severity_weights.max():.3f}")
    print(f"  Rarity weight range:   {rarity_weights.min():.3f} - {rarity_weights.max():.3f}")
    print(f"  Final weight range:    {final_weights.min():.3f} - {final_weights.max():.3f}")
    
    return final_weights


def build_functional_model(input_dim):
    """
    Builds the Multi-Output Neural Network Model.
    """
    
    inp = Input(shape=(input_dim,), name="input_features")
    x = Dense(128, activation="relu", name="shared_dense_128")(inp)
    x = Dropout(0.2, name="shared_dropout")(x)
    x = Dense(64, activation="relu", name="shared_dense_64")(x)

    # Head for hearings
    h = Dense(32, activation="relu", name="hearings_dense_32")(x)
    out_hearings = Dense(1, activation="linear", name="hearings_output")(h) 

    # Head for days
    d = Dense(32, activation="relu", name="days_dense_32")(x)
    out_days = Dense(1, activation="linear", name="days_output")(d) 

    model = Model(inputs=inp, outputs=[out_hearings, out_days], name="global_case_model")
    model.compile(optimizer=Adam(), loss={"hearings_output": "mse", "days_output": "mse"},
                  metrics={"hearings_output": ["mae"], "days_output": ["mae"]})
    return model


def plot_history_multi(history, prefix):
    # Plotting logic
    import matplotlib.pyplot as plt

    if history is None:
        return

    hist = getattr(history, "history", history)
    if not isinstance(hist, dict) or len(hist) == 0:
        return

    prefix = str(prefix).rstrip("/\\")
    
    # Generic loss plot (loss + val_loss if present)
    if "loss" in hist or "val_loss" in hist:
        plt.figure(figsize=(8, 4))
        if "loss" in hist:
            plt.plot(hist["loss"], label="loss")
        if "val_loss" in hist:
            plt.plot(hist["val_loss"], label="val_loss")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        plt.title("Training / Validation Loss")
        out_path = f"{prefix}_loss.png"
        _ensure_parent_dir(out_path)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()

    # Plot all MAE-like metrics and their val_ counterparts
    mae_keys = [k for k in hist.keys() if "mae" in k.lower() or k.lower().endswith("_mae")]
    base_mae_keys = sorted({k[4:] if k.startswith("val_") else k for k in mae_keys})

    for base in base_mae_keys:
        train_key = base
        val_key = f"val_{base}"
        has_train = train_key in hist
        has_val = val_key in hist
        if not (has_train or has_val):
            continue
        plt.figure(figsize=(8, 4))
        if has_train:
            plt.plot(hist[train_key], label=f"train_{train_key}")
        if has_val:
            plt.plot(hist[val_key], label=f"val_{base}")
        plt.xlabel("epoch")
        plt.ylabel(base)
        plt.legend()
        plt.title(f"{base} (train vs val)")
        safe_base = base.replace("/", "_").replace(" ", "_")
        out_path = f"{prefix}_{safe_base}.png"
        _ensure_parent_dir(out_path)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()

    # Fallback: plot any remaining numeric series
    plotted = set(["loss", "val_loss"]) | set(mae_keys) | set(f"val_{k}" for k in base_mae_keys)
    other_keys = [k for k in hist.keys() if k not in plotted and isinstance(hist[k], (list, tuple, np.ndarray))]
    for k in other_keys:
        plt.figure(figsize=(8, 4))
        plt.plot(hist[k], label=k)
        plt.xlabel("epoch")
        plt.ylabel(k)
        plt.legend()
        plt.title(k)
        safe_k = k.replace("/", "_").replace(" ", "_")
        out_path = f"{prefix}_{safe_k}.png"
        _ensure_parent_dir(out_path)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()


def evaluate_and_save(y_true_h, y_pred_h, y_true_d, y_pred_d, out_csv, case):
    # Metric calculation and saving (Unchanged)
    h_mae = mean_absolute_error(y_true_h, y_pred_h)
    h_rmse = sqrt(mean_squared_error(y_true_h, y_pred_h))
    h_r2 = r2_score(y_true_h, y_pred_h)
    d_mae = mean_absolute_error(y_true_d, y_pred_d)
    d_rmse = sqrt(mean_squared_error(y_true_d, y_pred_d))
    d_r2 = r2_score(y_true_d, y_pred_d)
    row = {
        "case_type": case,
        "hearings_mae": h_mae, "hearings_rmse": h_rmse, "hearings_r2": h_r2,
        "days_mae": d_mae, "days_rmse": d_rmse, "days_r2": d_r2
    }
    df = pd.DataFrame([row])
    if os.path.exists(out_csv):
        df.to_csv(out_csv, mode="a", header=False, index=False)
    else:
        df.to_csv(out_csv, index=False)
    return row


def main():
    # --- MULTI-DIMENSIONAL TRAINING: Load and merge datasets ---
    print("\n" + "="*70)
    print("  MULTI-DIMENSIONAL TRAINING - Dataset Loading")
    print("="*70)
    
    all_dfs = []
    
    for path in DATA_PATHS:
        if not os.path.exists(path):
            print(f"  [WARN] Dataset not found: {path}. Skipping.")
            continue
        
        print(f"\n  Loading: {path}")
        df_part = pd.read_csv(path)
        df_part.columns = df_part.columns.str.strip()
        print(f"    Rows: {len(df_part)}, Columns: {list(df_part.columns)}")
        
        # Harmonize each dataset before concatenation
        df_part = harmonize_datasets(df_part)
        all_dfs.append(df_part)

    if not all_dfs:
        raise FileNotFoundError("No datasets were successfully loaded for training.")

    df = pd.concat(all_dfs, ignore_index=True)
    print(f"\n  [OK] Combined dataset: {len(df)} total samples")
    
    # --- FEATURE ENGINEERING ---
    print("\n" + "="*70)
    print("  MULTI-DIMENSIONAL TRAINING - Feature Engineering")
    print("="*70)
    
    # Convert severity to numeric first (needed for feature engineering)
    df = severity_to_numeric(df, col="Severity")
    
    # Apply feature engineering (returns df and complexity weights for saving)
    df, complexity_weights = engineer_features(df)
    
    # --- DEFINE FEATURES AND TARGETS ---
    cat_cols = ["Case_Type", "Settlement_Type", "Relationship", "Lockdown_Status"]
    
    # Extended numeric columns with engineered features
    num_cols = [
        "Severity", "Num_Complainants", "Num_Respondents",
        "Parties_Total", "Party_Ratio", "Month", "Quarter", 
        "Year_Normalized", "Case_Complexity"
    ]
    
    target_hear = "Total_Hearings"
    target_days = "Resolution_Time_Days"

    # Check required columns (only base required columns)
    base_required = ["Case_Type", "Settlement_Type", "Relationship", "Lockdown_Status",
                     "Severity", "Num_Complainants", "Num_Respondents", 
                     target_hear, target_days]
    
    for c in base_required:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}. Please ensure ALL loaded CSV files have these columns.")

    # Data Prep - drop rows with NaN in critical columns
    df = df.dropna(subset=["Severity", "Num_Complainants", "Num_Respondents", target_hear, target_days])

    summary_csv = os.path.join(MODELS_DIR, "training_metrics_summary.csv")
    if os.path.exists(summary_csv):
        os.remove(summary_csv)

    print(f"\n--- Training GLOBAL model on {len(df)} samples ---")
    print(f"    Categorical features: {cat_cols}")
    print(f"    Numeric features: {num_cols}")

    # --- HIERARCHICAL WEIGHT CALCULATION ---
    print("\n" + "="*70)
    print("  MULTI-DIMENSIONAL TRAINING - Hierarchical Weights")
    print("="*70)
    
    sample_weights_full = calculate_hierarchical_weights(df)

    # 1. Prepare Data for Global Model - Split into train/val/test
    # First split: train+val (80%) vs test (20%)
    train_val_df, test_df, train_val_weights, test_weights = train_test_split(
        df, sample_weights_full, test_size=0.2, random_state=42, shuffle=True
    )
    
    # Second split: train (75% of 80% = 60%) vs val (25% of 80% = 20%)
    train_df, val_df, train_weights, val_weights = train_test_split(
        train_val_df, train_val_weights, test_size=0.25, random_state=42, shuffle=True
    )

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(train_df[cat_cols])
    scaler = StandardScaler()
    scaler.fit(train_df[num_cols])

    Xc_train = encoder.transform(train_df[cat_cols])
    Xn_train = scaler.transform(train_df[num_cols])
    X_train = np.hstack([Xc_train, Xn_train])

    Xc_val = encoder.transform(val_df[cat_cols])
    Xn_val = scaler.transform(val_df[num_cols])
    X_val = np.hstack([Xc_val, Xn_val])

    Xc_test = encoder.transform(test_df[cat_cols])
    Xn_test = scaler.transform(test_df[num_cols])
    X_test = np.hstack([Xc_test, Xn_test])

    y_hear_train = train_df[target_hear].astype(float).values
    y_days_train = train_df[target_days].astype(float).values
    y_hear_val = val_df[target_hear].astype(float).values
    y_days_val = val_df[target_days].astype(float).values
    y_hear_test = test_df[target_hear].astype(float).values
    y_days_test = test_df[target_days].astype(float).values

    # 2. Build and Train Model with sample weights
    # Keras 3 requires list targets (not dict) when using sample_weight
    model = build_functional_model(X_train.shape[1])
    history = model.fit(
        X_train,
        [y_hear_train, y_days_train],  # List format for Keras 3 sample_weight compatibility
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, [y_hear_val, y_days_val]),
        sample_weight=train_weights,
        verbose=1
    )

    preds = model.predict(X_test)
    y_hear_pred = preds[0].flatten()
    y_days_pred = preds[1].flatten()

    # 3. Save Artifacts (in a single 'GLOBAL' folder)
    global_dir = os.path.join(MODELS_DIR, "GLOBAL")
    os.makedirs(global_dir, exist_ok=True)

    model.save(os.path.join(global_dir, "model.keras"))
    joblib.dump(encoder, os.path.join(global_dir, "encoder.pkl"))
    joblib.dump(scaler, os.path.join(global_dir, "scaler.pkl"))

    # Save feature info including data-driven complexity weights
    feature_info = {
        "categorical_columns": cat_cols,
        "numeric_columns": num_cols,
        "onehot_categories": [list(c) for c in encoder.categories_],
        "complexity_weights": complexity_weights  # Data-driven weights for prediction
    }
    joblib.dump(feature_info, os.path.join(global_dir, "feature_info.pkl"))
    print(f"  [OK] Saved complexity_weights in feature_info.pkl for prediction use")

    # Save the test split for the predict script's accuracy audit
    try:
        test_df.to_csv(os.path.join(global_dir, "test_data.csv"), index=False)
    except Exception:
        pass

    # 4. Evaluate and Log Metrics
    metrics = evaluate_and_save(y_hear_test, y_hear_pred, y_days_test, y_days_pred, summary_csv, "GLOBAL")
    
    # Save training metrics to the GLOBAL folder
    pd.DataFrame([{
        "case_type": "GLOBAL",
        "n_samples": len(df),
        **metrics
    }]).to_csv(os.path.join(global_dir, "training_metrics.csv"), index=False)
    
    print(f"Saved GLOBAL model and artifacts in {global_dir}")
    print(f"Test metrics (hearings MAE): {metrics['hearings_mae']:.3f}, (days MAE): {metrics['days_mae']:.3f}")

    # 5. Save training plots 
    try:
        plot_history_multi(history, os.path.join(global_dir, "GLOBAL_training"))
    except Exception:
        pass

    print("\nAll training done. Summary:", summary_csv)


if __name__ == "__main__":
    main()