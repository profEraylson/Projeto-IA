
import pandas as pd
from sklearn import tree
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score

print("\nÁRVORE DE DECISÃO - SMOTE + GRID SEARCH")

df_treino = pd.read_csv("data/processed/smote/train.csv")
df_teste = pd.read_csv("data/processed/smote/test.csv")

X_treino = df_treino.drop(columns="Outcome")
y_treino = df_treino["Outcome"]

X_test = df_teste.drop(columns="Outcome")
y_test = df_teste["Outcome"]


dt = tree.DecisionTreeClassifier(random_state=0)

param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 5, None],
    "min_samples_leaf": [1, 5, 10, 20, 50],
    "min_samples_split": [2, 5, 10, 20]
}

grid_search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

grid_search.fit(X_treino, y_treino)

dt = grid_search.best_estimator_

print("\nMelhores parâmetros:", grid_search.best_params_)
print("Melhor AUC na validação:", grid_search.best_score_)

print("\nTraining Accuracy:", dt.score(X_treino, y_treino))

print("Testing Accuracy:", dt.score(X_test, y_test))

X_test_prediction = dt.predict(X_test)

print("\nRelatório de classificação:")
print(classification_report(y_test, X_test_prediction, zero_division=0))

X_test_probability = dt.predict_proba(X_test)[:, 1]
print("AUC:", roc_auc_score(y_test, X_test_probability))
