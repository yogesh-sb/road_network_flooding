import pandas as pd
from sklearn.model_selection import train_test_split
from train_individual_models import train_individual_models
from train_voting_model import train_voting_model
from train_stacking_model import train_stacking_model
from plot_heatmaps import plot_model_performance_heatmaps
from explain_adaboost import explain_adaboost_model
import os

def main():
    # Define folder paths
    database_folder = "Database"
    results_tables_folder = "Results/Tables"
    results_figures_folder = "Results/Figure"

    # Create folders if they don't exist
    os.makedirs(database_folder, exist_ok=True)
    os.makedirs(results_tables_folder, exist_ok=True)
    os.makedirs(results_figures_folder, exist_ok=True)

    # Define file paths
    input_csv_path = os.path.join(database_folder, "flood.csv")
    output_csv_path = os.path.join(results_tables_folder, "model_perform_new.csv")

    # Load and preprocess data
    df = pd.read_csv(input_csv_path).dropna()
    X, y = df.iloc[:, 1:10].values, df.iloc[:, 0].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

    # Train individual models
    individual_results, trained_models = train_individual_models(X_train, X_test, y_train, y_test)

    # Train ensemble models
    voting_result = train_voting_model(X_train, X_test, y_train, y_test, trained_models)
    stacking_result = train_stacking_model(X_train, X_test, y_train, y_test, trained_models)

    # Combine results
    results = individual_results + [voting_result, stacking_result]
    results_df = pd.DataFrame(results).round(2)

    # Save results
    results_df.to_csv(output_csv_path, index=False)

    # Print results
    print("Model Performance Results:")
    print(results_df)

    # Plot heatmaps and save to Results/Figure
    plot_model_performance_heatmaps(results_df, results_figures_folder)

    # Explain AdaBoost model with SHAP
    print("Generating SHAP explanation for AdaBoost model...")
    explain_adaboost_model(trained_models['AdaBoost'], X, results_figures_folder)
    print(f"SHAP summary plot saved to {results_figures_folder}/adaboost_shap_summary.png")

if __name__ == "__main__":
    main()