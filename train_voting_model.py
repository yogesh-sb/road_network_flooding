from sklearn.ensemble import VotingClassifier
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score, roc_auc_score

def train_voting_model(X_train, X_test, y_train, y_test, individual_models):
    """Train and evaluate the VotingClassifier."""
    # Define VotingClassifier
    voting_model = VotingClassifier(
        estimators=[
            ('svc', individual_models['SVM']),
            ('ct', individual_models['CatBoost']),
            ('ada', individual_models['AdaBoost']),
            ('rf', individual_models['RF'])
        ],
        voting='soft'
    )

    # Train and evaluate
    voting_model.fit(X_train, y_train)
    predictions = voting_model.predict(X_test)
    prob_predictions = voting_model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, prob_predictions)
    tp, fp, fn, tn = confusion_matrix(y_test, predictions).ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    kappa_score = cohen_kappa_score(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True)['1']

    result = {
        "Model": "Voting", "Accuracy": accuracy, "Kappa score": kappa_score,
        "Precision": report['precision'], "Recall": report['recall'],
        "F1-score": report['f1-score'], "ROC AUC": roc_auc
    }

    return result