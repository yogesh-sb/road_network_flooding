import shap
import pandas as pd
import matplotlib.pyplot as plt
import os

def explain_adaboost_model(model, X, output_folder):
    """Compute SHAP values for the AdaBoost model and save a summary plot."""
    # Define feature names
    feature_names = ["ELEVATION", "STREAM", "RAINFALL", "STORMWATER", "SLOPE", "ROUGHNESS", "CN"]
    X_df = pd.DataFrame(X, columns=feature_names)

    # Use KernelExplainer with the model's predict_proba
    explainer = shap.KernelExplainer(model.predict_proba, X_df)

    # Calculate SHAP values for the positive class (class 1)
    shap_values = explainer.shap_values(X_df)

    # Create violin summary plot
    plt.figure()
    shap.summary_plot(shap_values[..., 1], X_df, plot_type='violin', show=False)

    # Save the plot
    output_path = os.path.join(output_folder, "adaboost_shap_summary.png")
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()