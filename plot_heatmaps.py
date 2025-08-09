import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_model_performance_heatmaps(results_df, output_folder):
    """Create heatmaps for model performance rankings and relative improvement."""
    # Prepare DataFrame
    df = results_df.set_index('Model')
    metrics = ['Accuracy', 'Kappa score', 'Precision', 'Recall', 'F1-score', 'ROC AUC']
    df = df[metrics]

    # Define model order
    model_order = ['Stacking', 'Voting', 'RF', 'SVM', 'CatBoost', 'AdaBoost', 'Bagging', 'GBoost'] + \
                  [m for m in df.index if m not in ['Stacking', 'Voting', 'RF', 'SVM', 'CatBoost', 'AdaBoost', 'Bagging', 'GBoost']]
    df = df.loc[model_order]

    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 3), gridspec_kw={'wspace': 0.4})

    # Plot 1: Heatmap of rankings
    df_ranked = df.rank(ascending=False, method='min')
    sns.heatmap(df_ranked, annot=df, cmap="coolwarm", fmt='.2f', linewidths=1,
                cbar_kws={'label': 'Rank'}, ax=ax1)
    for _, spine in ax1.spines.items():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(2)
    ax1.set_xticklabels(ax1.get_xticklabels(), fontsize=11)
    ax1.set_yticklabels(ax1.get_yticklabels(), fontsize=11)
    ax1.set_xlabel("Metrics", fontsize=12)
    ax1.set_ylabel("Models", fontsize=12)

    # Plot 2: Heatmap of relative improvement compared to RF
    rf_row = df.loc['RF']
    relative_improvement = ((df - rf_row) / rf_row) * 100
    sns.heatmap(relative_improvement, annot=True, cmap="coolwarm", fmt='.2f', linewidths=1,
                center=0, vmin=-8, vmax=20, cbar_kws={'label': 'Relative improvement (%)'}, ax=ax2)
    for _, spine in ax2.spines.items():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(2)
    ax2.set_xticklabels(ax2.get_xticklabels(), fontsize=11)
    ax2.set_yticklabels(ax2.get_yticklabels(), fontsize=11)
    ax2.set_xlabel("Metrics", fontsize=12)
    ax2.set_ylabel("Models", fontsize=12)

    # Save the plot
    output_path = os.path.join(output_folder, "model_performance_heatmaps.png")
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()  # Close the figure to free memory