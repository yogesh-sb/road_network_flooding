from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score, roc_auc_score

def train_stacking_model(X_train, X_test, y_train, y_test, individual_models):
    """Train and evaluate the StackingClassifier."""
    # Define StackingClassifier
    stacking_model = StackingClassifier(
        estimators=[
            ('svc', individual_models['SVM']),
            ('ada', individual_models['AdaBoost']),
            ('rf', individual_models['RF'])
        ],
        final_estimator=LogisticRegression(random_state=42, penalty='l2', C=0.5),
        cv=10
    )

    # Train and evaluate
    stacking_model.fit(X_train, y_train)
    predictions = stacking_model.predict(X_test)
    prob_predictions = stacking_model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, prob_predictions)
    tp, fp, fn, tn = confusion_matrix(y_test, predictions).ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    kappa_score = cohen_kappa_score(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True)['1']

    result = {
        "Model": "Stacking", "Accuracy": accuracy, "Kappa score": kappa_score,
        "Precision": report['precision'], "Recall": report['recall'],
        "F1-score": report['f1-score'], "ROC AUC": roc_auc
    }

    return result