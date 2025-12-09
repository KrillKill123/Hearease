"""
Quick Test Script - Test the complete ID-based case tracking workflow
This script helps verify that the new system works correctly
"""

import os
import sys
import pandas as pd

def check_prerequisites():
    """Check if required files and model exist"""
    print("="*70)
    print("  HEAREASE - System Prerequisites Check")
    print("="*70)
    
    checks = []
    
    # Check for GLOBAL model
    model_path = os.path.join("models", "GLOBAL", "model.keras")
    model_exists = os.path.exists(model_path)
    checks.append(("GLOBAL Model", model_exists))
    
    # Check for training script
    train_script = "train_model.py"
    train_exists = os.path.exists(train_script)
    checks.append(("Training Script", train_exists))
    
    # Check for base dataset
    base_data = "casedata.csv"
    data_exists = os.path.exists(base_data)
    checks.append(("Base Dataset", data_exists))
    
    # Check for new scripts
    case_manager = "case_manager.py"
    compare_script = "compare_and_retrain.py"
    checks.append(("Case Manager", os.path.exists(case_manager)))
    checks.append(("Compare & Retrain", os.path.exists(compare_script)))
    
    print("\nPrerequisite Check:")
    all_good = True
    for name, status in checks:
        symbol = "✓" if status else "✗"
        print(f"  {symbol} {name}: {'OK' if status else 'MISSING'}")
        if not status:
            all_good = False
    
    print()
    
    if not model_exists:
        print("⚠ GLOBAL model not found!")
        print("  → Run: python train_model.py")
        print()
    
    if not data_exists:
        print("⚠ Base dataset (casedata.csv) not found!")
        print("  → Ensure you have training data before proceeding")
        print()
    
    return all_good


def show_workflow_guide():
    """Display step-by-step workflow guide"""
    print("="*70)
    print("  WORKFLOW GUIDE - ID-Based Case Tracking")
    print("="*70)
    
    print("""
COMPLETE WORKFLOW:
==================

Step 1: CREATE A CASE
----------------------
Command: python case_manager.py
Action:  Choose option [1] - Create New Case and Predict Outcomes

Example Input:
  Case Type: Grave Threats
  Severity: High (or 3)
  Relationship: Neighbor
  Number of Complainants: 1
  Number of Respondents: 1
  Lockdown Status: Normal

Output:
  ✓ Case ID assigned (e.g., CASE-20251207123045)
  ✓ Predictions for ALL settlement types saved
  ✓ Case marked as "Pending"

Step 2: VIEW PENDING CASES
---------------------------
Command: python case_manager.py
Action:  Choose option [3] - View Pending Cases

Output:
  Shows all pending cases with their IDs

Step 3: UPDATE RESOLVED CASE
-----------------------------
Command: python case_manager.py
Action:  Choose option [2] - Update Resolved Case

Example Input:
  Case ID: CASE-20251207123045
  Actual Settlement Type: Amicable Settlement
  Actual Number of Hearings: 3
  Actual Resolution Time (days): 21

Output:
  ✓ Case marked as "Resolved"
  ✓ Actual values saved for comparison

Step 4: COMPARE PREDICTIONS
----------------------------
Command: python compare_and_retrain.py
Action:  Choose option [1] - Compare Predictions with Actual Outcomes

Output:
  ✓ Comparison report with MAE, RMSE, R² scores
  ✓ Accuracy percentages
  ✓ Saved to prediction_comparisons.csv

Step 5: RETRAIN MODEL
----------------------
Command: python compare_and_retrain.py
Action:  Choose option [3] - Compare AND Retrain (Full Workflow)

Process:
  1. Compares all resolved cases
  2. Shows accuracy metrics
  3. Asks for confirmation
  4. Backs up current dataset
  5. Merges resolved cases into training data
  6. Retrains GLOBAL model
  7. Archives resolved cases
  8. Marks cases as "Trained"

Output:
  ✓ Updated model with new knowledge
  ✓ Backup files created
  ✓ Archived resolved cases

LOGS CREATED:
=============
  • logs/cases.csv                    - All cases (Pending/Resolved/Trained)
  • logs/case_predictions.csv         - All predictions per case ID
  • logs/prediction_comparisons.csv   - Comparison results
  • logs/model_accuracy_history.csv   - Historical accuracy tracking
  • archive/casedata_backup_*.csv     - Dataset backups
  • archive/resolved_cases_used_*.csv - Archived resolved cases

TIPS:
=====
  • Create 5-10 test cases before retraining
  • Always check comparison metrics before retraining
  • View accuracy history to track improvement
  • Keep Case IDs for future reference
  
""")


def show_quick_commands():
    """Show quick command reference"""
    print("="*70)
    print("  QUICK COMMAND REFERENCE")
    print("="*70)
    
    print("""
CREATE CASE & PREDICT:
  python case_manager.py
  → Option [1]

UPDATE RESOLVED CASE:
  python case_manager.py
  → Option [2]

VIEW CASES:
  python case_manager.py
  → Option [3] (Pending) or [4] (Resolved)

COMPARE PREDICTIONS:
  python compare_and_retrain.py
  → Option [1]

RETRAIN MODEL:
  python compare_and_retrain.py
  → Option [3] (Recommended - includes comparison)

VIEW ACCURACY HISTORY:
  python compare_and_retrain.py
  → Option [4]

TRAIN INITIAL MODEL (if needed):
  python train_model.py
  
""")


def check_logs_status():
    """Check current status of logs"""
    print("="*70)
    print("  CURRENT LOGS STATUS")
    print("="*70)
    
    logs_dir = "logs"
    if not os.path.exists(logs_dir):
        print("\n✗ Logs directory not found (will be created on first use)")
        return
    
    # Check cases
    cases_file = os.path.join(logs_dir, "cases.csv")
    if os.path.exists(cases_file):
        cases_df = pd.read_csv(cases_file)
        pending = len(cases_df[cases_df["status"] == "Pending"])
        resolved = len(cases_df[cases_df["status"] == "Resolved"])
        trained = len(cases_df[cases_df["status"] == "Trained"])
        
        print(f"\nCases (cases.csv):")
        print(f"  • Pending:  {pending}")
        print(f"  • Resolved: {resolved}")
        print(f"  • Trained:  {trained}")
        print(f"  • Total:    {len(cases_df)}")
    else:
        print("\n✗ No cases.csv found (will be created on first use)")
    
    # Check predictions
    pred_file = os.path.join(logs_dir, "case_predictions.csv")
    if os.path.exists(pred_file):
        pred_df = pd.read_csv(pred_file)
        unique_cases = pred_df["case_id"].nunique()
        print(f"\nPredictions (case_predictions.csv):")
        print(f"  • Total predictions: {len(pred_df)}")
        print(f"  • Unique case IDs:   {unique_cases}")
    else:
        print("\n✗ No case_predictions.csv found (will be created on first use)")
    
    # Check comparisons
    comp_file = os.path.join(logs_dir, "prediction_comparisons.csv")
    if os.path.exists(comp_file):
        comp_df = pd.read_csv(comp_file)
        print(f"\nComparisons (prediction_comparisons.csv):")
        print(f"  • Total comparisons: {len(comp_df)}")
    else:
        print("\n✗ No prediction_comparisons.csv found (run comparison first)")
    
    # Check accuracy history
    acc_file = os.path.join(logs_dir, "model_accuracy_history.csv")
    if os.path.exists(acc_file):
        acc_df = pd.read_csv(acc_file)
        if not acc_df.empty:
            latest = acc_df.iloc[-1]
            print(f"\nLatest Accuracy (model_accuracy_history.csv):")
            print(f"  • Hearings Accuracy: {latest['hearings_accuracy']:.2f}%")
            print(f"  • Days Accuracy:     {latest['days_accuracy']:.2f}%")
            print(f"  • Overall Accuracy:  {latest['overall_accuracy']:.2f}%")
    else:
        print("\n✗ No accuracy history found (run comparison first)")


def main_menu():
    """Main menu for test script"""
    print("\n" + "="*70)
    print("  HEAREASE - System Test & Guide")
    print("="*70)
    
    while True:
        print("\n=== What would you like to do? ===")
        print("[1] Check System Prerequisites")
        print("[2] View Complete Workflow Guide")
        print("[3] View Quick Command Reference")
        print("[4] Check Current Logs Status")
        print("[5] Exit")
        
        choice = input("\nChoose an option: ").strip()
        
        if choice == "1":
            check_prerequisites()
        elif choice == "2":
            show_workflow_guide()
        elif choice == "3":
            show_quick_commands()
        elif choice == "4":
            check_logs_status()
        elif choice == "5":
            print("\nGoodbye!")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  HEAREASE - ID-Based Case Tracking System")
    print("  Test & Quick Start Guide")
    print("="*70)
    print("\nThis script helps you understand and test the new system.")
    
    main_menu()
