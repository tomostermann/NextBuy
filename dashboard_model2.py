import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import joblib

st.set_page_config(
    page_title="Dashboard NextBuy: model 2",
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

st.title("Performance prediction model for each department based on the day")


@st.cache_resource
def load_model():
    return joblib.load("model_2.pkl")


@st.cache_data
def load_data_and_rules():
    data = pd.read_csv("question_8.csv")

    data["weekend"] = data["order_dow"].isin([0, 6]).astype(int)

    order_sizes = data.groupby("order_id")["product_id"].count()
    data["nb_products"] = data["order_id"].map(
        order_sizes
    )  # Number of products for each order
    data["large_order"] = (data["nb_products"] > 10).astype(int)

    data["reorder_rate"] = data.groupby("department_id")["reordered"].transform(
        "mean"
    )  # Reorder rate

    data["frequent_buyer"] = (data["days_since_prior_order"] < 7).astype(
        int
    )  # Regular customer

    return data


model = load_model()
data = load_data_and_rules()

dept_daily = (
    data.groupby(["order_dow", "department_id"])
    .agg(
        {
            "order_number": "mean",
            "aisle_id": "nunique",  # Aggregation per day and department
            "weekend": "mean",
            "large_order": "mean",
        }
    )
    .reset_index()
)

dept_daily["efficiency"] = dept_daily["order_number"]

feature_cols = ["order_dow", "order_number", "aisle_id", "weekend", "large_order"]
X = dept_daily[feature_cols]

days_name = {
    "SUNDAY": 0,
    "MONDAY": 1,
    "TUESDAY": 2,
    "WEDNESDAY": 3,
    "THURSDAY": 4,
    "FRIDAY": 5,
    "SATURDAY": 6,
}

select_day = [
    "MONDAY",
    "TUESDAY",
    "WEDNESDAY",
    "THURSDAY",
    "FRIDAY",
    "SATURDAY",
    "SUNDAY",
]

<<<<<<< HEAD
day_of_the_weeek = st.selectbox(
    "SELECT THE DAY", select_day, index=select_day.index("MONDAY")
)
selection_day = days_name[day_of_the_weeek]  # Converting day name to number

if st.button(f"Ranking of the department for {day_of_the_weeek}"):
    d = data[
        data["order_dow"] == selection_day
    ]  # Finding rows matching the selected day
=======
day_of_the_week = st.selectbox("SELECT THE DAY", select_day, index=select_day.index("MONDAY"))
selection_day = days_name[day_of_the_week]                                             # Converting day name to number

if st.button(f"Ranking of the department for {day_of_the_week}"):

    d = data[data["order_dow"] == selection_day]                            # Finding rows matching the selected day
>>>>>>> c15080e477fabdf74571cdf5d995fec705ec31aa

    if d.empty:
        st.error("No data for this day")

    else:
        dept_stats = (
            d.groupby("department_id")
            .agg(
                {
                    "order_number": "mean",
                    "aisle_id": "nunique",  # Calculation by department
                    "large_order": "mean",
                    "department": "first",
                }
            )
            .reset_index()
        )

        weekend = int(selection_day in [0, 6])
        dept_stats["order_dow"] = selection_day
        dept_stats["weekend"] = weekend

        rows = dept_stats[model.feature_names_in_]
        dept_stats["predicted_number_of_orders"] = model.predict(rows)

        ranking = dept_stats[["department", "predicted_number_of_orders"]]\
            .sort_values("predicted_number_of_orders", ascending=False)\
            .reset_index(drop=True)                                                 # Ranking by decreasing efficiency

        ranking.index += 1

        st.dataframe(ranking)

        best_dept_name = ranking.iloc[0]['department']
        best_avg_order = round(ranking.iloc[0]['predicted_number_of_orders'], 2)
        st.success(f"The best performing department this day is : {best_dept_name}, with an average number of orders of : {best_avg_order}")

        plt.style.use("default")
        bg_color = "#0D1117"
        line_color = "#3DDC6E"

        fig, ax = plt.subplots(figsize=(10,5))

        fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(bg_color)

        ax.plot(
            ranking["department"],
            ranking["predicted_number_of_orders"],
            color=line_color,
            linewidth=2
        )

        ax.set_ylabel("Prediction of the average number of orders", color="white")
        ax.set_title(f"Department ranking for {day_of_the_week}", color="white")
        ax.invert_xaxis()
        ax.tick_params(colors="white")
        ax.grid(True, color="#2a2a2a")

        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

        st.text(f"Here is a prediction graph representing the performance of each department based on the average number of orders the {day_of_the_week}")  
