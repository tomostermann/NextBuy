# NextBuy - E-Commerce Data Analytics & Machine Learning

Epitech project for e-commerce data analysis and machine learning to predict purchasing behaviors and optimize performance by department.

## Datasets

The project uses 5 datasets:

| File
|---------
| `orders.csv`
| `order_products.csv`
| `products.csv`
| `departments.csv`
| `aisles.csv`

## Analysis Questions (Q1-Q8)

1. Top 10 best-selling products
2. Top 10 least-sold products by day of the week
3. Top 10 products added first to the cart
4. Top 10 most added products when the most added product is in the cart
5. Top 10 most reordered products
6. When do customers usually order? (by day)
7. Which department offers the fewest products?
8. Sales by department by day of the week (heatmap)

## Machine Learning Models

### Model 1 - Product Recommendation

- Algorithm: **Apriori** (association rules mining)
- Metrics: Support, Confidence, Lift
- Suggests complementary products based on the cart

### Model 2 - Department Efficiency Prediction

- Algorithm: **Random Forest Regressor** (300 estimators)
- Performance: R² = 0.990, MAE = 0.101, RMSE = 0.219
- Predicts department performance by day of the week

## Project Structure

```
NEXTBUY/
├── datasets/                  # Raw data (CSV)
├── cleaned_datasets/          # Cleaned data
├── main.ipynb                 # Main notebook (cleaning + Q1-Q8)
├── model.ipynb                # ML model development
├── dashboard_model1.py        # Product recommendation dashboard
├── dashboard_model2.py        # Streamlit department efficiency dashboard
├── model_1.pkl                # Serialized Model 1 (association rules)
├── model_2.pkl                # Serialized Model 2 (RandomForest)
├── question_*.csv             # Merged data per question
└── requirements.txt           # Python dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Notebooks

Open `main.ipynb` for exploratory analysis and `model.ipynb` for ML models.

### Dashboard

```bash
streamlit run dashboard_model1.py
streamlit run dashboard_model2.py
```
