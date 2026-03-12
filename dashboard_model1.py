import streamlit as st
import pandas as pd
import joblib
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(
    page_title="Dashboard NextBuy: model 1",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        h1 { text-align: center; }
    </style>
""",
    unsafe_allow_html=True,
)

st.title("Product recommendation prediction model")


# Cache pour le modèle (objet partagé, non sérialisable)
@st.cache_resource
def load_model():
    return joblib.load("model_1.pkl")


# Cache pour les données et le calcul des règles
@st.cache_data
def load_data_and_rules():
    data = pd.read_csv("question_1_3_4_5.csv")

    top_products = data["product_name"].value_counts().head(1000).index
    data = data[data["product_name"].isin(top_products)]

    basket = (
        data.groupby(["order_id", "product_name"])["product_id"]
        .count()
        .unstack()
        .fillna(0)
    )
    basket = basket > 0

    frequent_items = apriori(basket, min_support=0.01, use_colnames=True)

    rules = association_rules(frequent_items, metric="lift", min_threshold=1)
    rules = rules.sort_values("confidence", ascending=False)

    product_name = sorted(data["product_name"].str.strip().unique())

    product_counts = (
        rules["antecedents"].apply(lambda x: list(x)).explode().value_counts()
    )
    valid_products = product_counts[product_counts > 0].index
    product_name = sorted([p for p in product_name if p in valid_products])

    return rules, product_name


# Dans ton app :
model = load_model()
rules, product_name = load_data_and_rules()

product = st.selectbox("Products", product_name, index=product_name.index("Banana"))

if st.button(f"Top 5 products to add with : {product}"):
    rec = rules[rules["antecedents"].apply(lambda x: product in x)].copy()

    # Amelioration affichage
    rec["antecedents"] = rec["antecedents"].apply(lambda x: ", ".join(list(x)))
    rec["consequents"] = rec["consequents"].apply(lambda x: ", ".join(list(x)))

    st.dataframe(
        rec.sort_values("confidence", ascending=False)[
            ["antecedents", "consequents", "support", "confidence", "lift"]
        ].head(5)
    )
