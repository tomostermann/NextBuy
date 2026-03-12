import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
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


@st.cache_resource
def load_model():
    return joblib.load("model_1.pkl")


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


model = load_model()
rules, product_name = load_data_and_rules()

product = st.selectbox("Products", product_name, index=product_name.index("Banana"))

if st.button(f"Top 5 products to add with : {product}"):
    rec = rules[rules["antecedents"].apply(lambda x: product in x)].copy()

    rec["antecedents"] = rec["antecedents"].apply(lambda x: ", ".join(list(x)))
    rec["consequents"] = rec["consequents"].apply(lambda x: ", ".join(list(x)))

    st.dataframe(
        rec.sort_values("confidence", ascending=False)[
            ["antecedents", "consequents", "support", "confidence", "lift"]
        ].head(5)
    )

    st.markdown(f"""
    **Legend :**
    - **Antecedents** : chosen product
    - **Consequents** : top most purchased products with {product}
    - **Support** : combination frequency
    - **Confidence** : probability that this product will be purchased if {product} is purchased
    - **Lift** : studies the relationship between 2 articles
    """)

    bg_color = "#0D1117"
    line_color = "#3DDC6E"

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    top5 = rec.sort_values("confidence", ascending=False).head(5)

    ax.plot(
        top5["consequents"],
        top5["confidence"],
        color=line_color,
        linewidth=2,
        marker="o",
        markersize=6,
    )

    ax.set_ylabel("Confidence", color="white")
    ax.set_xlabel("Recommended products", color="white")
    ax.set_title(
        f"Top 5 products recommended with the {product} product", color="white"
    )
    ax.tick_params(colors="white")
    ax.grid(True, color="#2a2a2a")

    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

    st.text(
        f"Here is a prediction graph representing the top products recommended with the {product} product based on the confidence."
    )
