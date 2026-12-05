
import pandas as pd
from sklearn import tree
from sklearn.metrics import classification_report, roc_auc_score
import shap
import matplotlib.pyplot as plt

print("\nÁRVORE DE DECISÃO - SMOTE + SHAP")

# 1. Carregar os dados
df_treino = pd.read_csv("data/processed/smote/train.csv")
df_teste = pd.read_csv("data/processed/smote/test.csv")

X_treino = df_treino.drop(columns="Outcome")
y_treino = df_treino["Outcome"]

X_test = df_teste.drop(columns="Outcome")
y_test = df_teste["Outcome"]

# 2. Criar a árvore com os melhores parâmetros do Grid Search
dt = tree.DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_leaf=20,
    min_samples_split=2,
    random_state=0
)

# 3. Treinar o modelo
dt.fit(X_treino, y_treino)

# 4. Avaliar o modelo
print("\nTraining Accuracy:", dt.score(X_treino, y_treino))
print("Testing Accuracy:", dt.score(X_test, y_test))

X_test_prediction = dt.predict(X_test)

print("\nRelatório de classificação:")
print(classification_report(y_test, X_test_prediction, zero_division=0))

X_test_probability = dt.predict_proba(X_test)[:, 1]
print("AUC:", roc_auc_score(y_test, X_test_probability))

# 5. Aplicar SHAP
explainer = shap.TreeExplainer(dt)
shap_values = explainer(X_test)

# 6. Gráficos SHAP
shap.plots.bar(shap_values[:, :, 1])
shap.plots.beeswarm(shap_values[:, :, 1])

plt.show()
