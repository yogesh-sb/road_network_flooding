import pandas as pd
from catboost import CatBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score, roc_auc_score

def train_individual_models(X_train, X_test, y_train, y_test):
    """Train and evaluate individual ML models and return results as a list of dictionaries."""
    # Define models
    models = {
        "RF": RandomForestClassifier(random_state=42),
        "CatBoost": CatBoostClassifier(verbose=0, random_state=42, auto_class_weights="Balanced"),
        "AdaBoost": AdaBoostClassifier(DecisionTreeClassifier(max_depth=6), n_estimators=100, learning_rate=0.6, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "Bagging": BaggingClassifier(DecisionTreeClassifier(random_state=42), n_estimators=500, max_samples=100, oob_score=True, n_jobs=-1, random_state=42),
        "GBoost": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, min_samples_split=10, random_state=42)
    }

    # Initialize results list
    results = []

    # Train and evaluate individual models
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        prob_predictions = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        roc_auc = roc_auc_score(y_test, prob_predictions) if prob_predictions is not None else None
        tp, fp, fn, tn = confusion_matrix(y_test, predictions).ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        kappa_score = cohen_kappa_score(y_test, predictions)
        report = classification_report(y_test, predictions, output_dict=True)['1']
        results.append({
            "Model": model_name, "Accuracy": accuracy, "Kappa score": kappa_score,
            "Precision": report['precision'], "Recall": report['recall'],
            "F1-score": report['f1-score'], "ROC AUC": roc_auc
        })

    return results, models  # Return models for use in voting/stacking