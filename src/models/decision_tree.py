
import numpy as np
import pandas as pd
from sklearn import tree
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, roc_auc_score

import pyswarms as ps
import shap
import matplotlib.pyplot as plt


print("\nÁRVORE DE DECISÃO - SMOTE + PSO AMPLIADO")


# 1. Carregar os dados
df_treino = pd.read_csv("data/processed/smote/train.csv")
df_teste = pd.read_csv("data/processed/smote/test.csv")

X_treino = df_treino.drop(columns="Outcome")
y_treino = df_treino["Outcome"]

X_test = df_teste.drop(columns="Outcome")
y_test = df_teste["Outcome"]


# 2. Opções dos critérios
criterion_options = ["gini", "entropy", "log_loss"]


# 3. Função de avaliação das partículas
def objective_function(particles):

    costs = []

    for particle in particles:

        values = np.rint(particle).astype(int)

        # Profundidade: 2 a 20 ou None
        max_depth = None if values[0] == 21 else int(values[0])

        # Demais hiperparâmetros
        min_samples_leaf = int(values[1])
        min_samples_split = int(values[2])

        # Selecionar critério
        criterion_index = int(np.clip(values[3], 0, 2))
        criterion = criterion_options[criterion_index]

        params = {
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "min_samples_split": min_samples_split,
            "criterion": criterion,
            "random_state": 0
        }

        model = tree.DecisionTreeClassifier(**params)

        # Avaliação com validação cruzada
        scores = cross_val_score(
            model,
            X_treino,
            y_treino,
            cv=5,
            scoring="roc_auc",
            n_jobs=-1
        )

        # PSO minimiza a função de custo
        costs.append(-scores.mean())

    return np.array(costs)


# 4. Configurar o PSO
np.random.seed(0)

options = {
    "c1": 0.5,
    "c2": 0.3,
    "w": 0.9
}

# Limites dos hiperparâmetros
bounds = (
    np.array([2, 1, 2, 0]),
    np.array([21, 100, 100, 2])
)

optimizer = ps.single.GlobalBestPSO(
    n_particles=10,
    dimensions=4,
    options=options,
    bounds=bounds
)


# 5. Executar a otimização
print("\nExecutando PSO...")

best_cost, best_position = optimizer.optimize(
    objective_function,
    iters=20
)


# 6. Recuperar os melhores parâmetros
best_values = np.rint(best_position).astype(int)

# Converter profundidade
max_depth = None if best_values[0] == 21 else int(best_values[0])

# Converter critério
criterion_index = int(np.clip(best_values[3], 0, 2))

best_params = {
    "max_depth": max_depth,
    "min_samples_leaf": int(best_values[1]),
    "min_samples_split": int(best_values[2]),
    "criterion": criterion_options[criterion_index]
}

print("\nMelhores parâmetros encontrados pelo PSO:")
print(best_params)

print("\nMelhor AUC na validação:", -best_cost)


# 7. Criar e treinar a Árvore de Decisão
dt = tree.DecisionTreeClassifier(
    **best_params,
    random_state=0
)

dt.fit(X_treino, y_treino)


# 8. Avaliar o modelo
print("\nTraining Accuracy:", dt.score(X_treino, y_treino))
print("Testing Accuracy:", dt.score(X_test, y_test))

X_test_prediction = dt.predict(X_test)

print("\nRelatório de classificação:")
print(classification_report(
    y_test,
    X_test_prediction,
    zero_division=0
))

X_test_probability = dt.predict_proba(X_test)[:, 1]

print("AUC:", roc_auc_score(y_test, X_test_probability))


# 9. Aplicar SHAP
explainer = shap.TreeExplainer(dt)
shap_values = explainer(X_test)


# 10. Gerar gráficos SHAP
shap.plots.bar(shap_values[:, :, 1])
shap.plots.beeswarm(shap_values[:, :, 1])

plt.show()
