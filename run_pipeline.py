# =============================================================================
# run_pipeline.py
# PURPOSE : Orchestrate the full ML pipeline end-to-end in one command.
#
#           Order of execution
#           ───────────────────
#           1.  AutoJoinAgent       → build master_table.csv from the DB
#           2.  CleaningAgent       → remove duplicates, fill nulls, cap outliers
#           3.  FeatureEngineeringAgent → create _log, _bin, _freq, interaction cols
#           4.  DecisionEngine      → decide which columns are worth predicting
#           5.  ModelTrainingAgent  → train all candidate models for each target
#           6.  Print final leaderboard sorted by normalised score
# =============================================================================

import pandas as pd

from agents.auto_join          import AutoJoinAgent
from agents.Cleaning_Data      import CleaningAgent
from agents.Feature_Engineering import FeatureEngineeringAgent
from agents.Decision_engine    import DecisionEngine
from agents.Model_Training     import ModelTrainingAgent


def run_pipeline():

    print("\n" + "="*60)
    print(" FULLY AUTONOMOUS PIPELINE STARTED")
    print("="*60)

    # ── STEP 1 : BUILD MASTER TABLE ───────────────────────────────────
    # Joins orders + customers + payments + reviews + order_items into
    # one flat CSV at  Datas/master_table.csv
    joiner   = AutoJoinAgent()
    df_master = joiner.build_master_table()

    # ── STEP 2 : CLEAN THE DATA ───────────────────────────────────────
    # Reads master_table.csv, fixes quality issues, saves to:
    #   • CSV  : Datas/processed/cleaned_data.csv
    #   • DB   : table 'cleaned_customer_features'
    cleaner  = CleaningAgent()
    df_clean = cleaner.clean_data("Datas/master_table.csv")

    # ── STEP 3 : FEATURE ENGINEERING ─────────────────────────────────
    # Reads 'cleaned_customer_features' from DB, creates new features,
    # saves to:
    #   • CSV  : Datas/features/cleaned_customer_features_features.csv
    #   • DB   : table 'cleaned_customer_features_features'
    #
    # The table name passed in determines BOTH the DB table to read AND
    # the output filename — they must match exactly.
    FEATURE_TABLE_NAME = "cleaned_customer_features"
    FEATURE_CSV_PATH   = f"Datas/features/{FEATURE_TABLE_NAME}_features.csv"

    fe      = FeatureEngineeringAgent()
    df_feat = fe.auto_feature_engineering(FEATURE_TABLE_NAME)

    # ── STEP 4 : DECIDE WHICH COLUMNS TO PREDICT ─────────────────────
    # Returns a list of (column_name, problem_type, label) tuples.
    # Derived columns (_log, _bin, _freq, _x_) and known ID columns are
    # automatically excluded — only original business columns are targets.
    engine  = DecisionEngine()
    targets = engine.get_all_targets(df_feat)

    # ── STEP 5 : TRAIN MODELS FOR EVERY TARGET ───────────────────────
    trainer = ModelTrainingAgent()
    results = []

    for target_col, problem_type, label in targets:

        print(f"\n Training: {target_col}  ({label})")

        try:
            # IMPORTANT: pass the correct feature CSV path — this is what
            # was wrong before (it used 'master_features.csv' which doesn't exist).
            result = trainer.train(
                file_path     = FEATURE_CSV_PATH,   # ← correct path
                target_column = target_col,
            )
            results.append(result)

        except Exception as error:
            print(f" Error: {error}")

    # ── STEP 6 : PRINT FINAL LEADERBOARD ─────────────────────────────
    if results:
        results_df = pd.DataFrame(results)

        # Sort by normalized_score descending (higher = better for both
        # classification F1 and regression 1/(1+RMSE))
        leaderboard = results_df.sort_values(
            by="normalized_score", ascending=False
        )

        print("\n" + "="*60)
        print(" PIPELINE COMPLETE — FINAL LEADERBOARD")
        print("="*60)
        print(leaderboard.to_string(index=False))

        # Best overall model
        best = leaderboard.iloc[0]
        print(f"\n🏆 Best target  : {best['target']}")
        print(f"   Problem type : {best['problem']}")
        print(f"   Best model   : {best['best_model']}")
        print(f"   Score        : {best['score']:.4f}")

    else:
        print("\n No models were successfully trained. Check errors above.")
        return

    # ── STEP 6 : BUILD MODEL REGISTRY ────────────────────────────────
    # Scans models/ folder and writes model_registry.json so that
    # Inference and Scheduler pipelines know which .pkl to load.
    # Without this step the user would have to run build_registry.py manually.
    print("\n Building model registry...")
    from build_registry import build_registry
    build_registry()


# ── ENTRY POINT ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_pipeline()