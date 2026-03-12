# NextBuy - E-Commerce Data Analytics & Machine Learning

Projet Epitech d'analyse de données e-commerce et de machine learning pour prédire les comportements d'achat et optimiser les performances par département.

## Datasets

Le projet utilise 5 jeux de données :

| Fichier
|---------
| `orders.csv`
| `order_products.csv`
| `products.csv`
| `departments.csv`
| `aisles.csv`

## Questions d'analyse (Q1-Q8)

1. Top 10 des produits les plus vendus
2. Top 10 des produits les moins vendus par jour de la semaine
3. Top 10 des produits ajoutés en premier au panier
4. Top 10 des produits les plus ajoutés quand le produit le plus ajouté est dans le panier
5. Top 10 des produits les plus récommandés
6. Quand les clients commandent-ils habituellement ? (par jour)
7. Quel département propose le moins de produits ?
8. Ventes par département par jour de la semaine (heatmap)

## Modèles de Machine Learning

### Modèle 1 - Recommandation de produits

- Algorithme : **Apriori** (association rules mining)
- Métriques : Support, Confiance, Lift
- Suggère des produits complémentaires en fonction du panier

### Modèle 2 - Prédiction d'efficacité des départements

- Algorithme : **Random Forest Regressor** (300 estimators)
- Performance : R² = 0.990, MAE = 0.101, RMSE = 0.219
- Prédit la performance des départements par jour de la semaine

## Structure du projet

```
NEXTBUY/
├── datasets/                  # Données brutes (CSV)
├── cleaned_datasets/          # Données nettoyées
├── main.ipynb                 # Notebook principal (nettoyage + Q1-Q8)
├── model.ipynb                # Développement des modèles ML
├── dashboard_model1.py        # Dashboard recommandation produits
├── dashboard_model2.py        # Dashboard Streamlit efficacité départements
├── model_1.pkl                # Modèle 1 sérialisé (règles d'association)
├── model_2.pkl                # Modèle 2 sérialisé (RandomForest)
├── question_*.csv             # Données fusionnées par question
└── requirements.txt           # Dépendances Python
```

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

### Notebooks

Ouvrir `main.ipynb` pour l'analyse exploratoire et `model.ipynb` pour les modèles ML.

### Dashboard

```bash
streamlit run dashboard_model2.py
```
