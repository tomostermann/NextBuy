import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import joblib

st.set_page_config(page_title="Dashboard NextBuy", layout='centered', initial_sidebar_state='collapsed')

st.markdown("""
    <style>
        h1 { text-align: center; }
    </style>
""", unsafe_allow_html=True)

st.title("Dashboard NextBuy")


model = joblib.load("model_2.pkl")

data = pd.read_csv("question_8.csv")

data["weekend"] = data["order_dow"].isin([0, 6]).astype(int)

order_sizes = data.groupby("order_id")["product_id"].count()
data["nb_products"] = data["order_id"].map(order_sizes)                     # Number of products for each order
data["large_order"] = (data["nb_products"] > 10).astype(int)


data["reorder_rate"] = data.groupby("department_id")["reordered"].transform("mean")     # Reorder rate

data["frequent_buyer"] = (data["days_since_prior_order"] < 7).astype(int)           # Regular customer

dept_daily = data.groupby(["order_dow", "department_id"]).agg({
    "order_number": "mean",
    "aisle_id": "nunique",                                                  # Aggregation per day and department
    "weekend": "mean",
    "large_order": "mean"
}).reset_index()

dept_daily["efficiency"] = dept_daily["order_number"]

feature_cols = ["order_dow", "order_number", "aisle_id", "weekend", "large_order"]
X = dept_daily[feature_cols]

days_name = {
    "SUNDAY": 0, "MONDAY": 1, "TUESDAY": 2, "WEDNESDAY": 3,
    "THURSDAY": 4, "FRIDAY": 5, "SATURDAY": 6
}

select_day = ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"]

day_of_the_weeek = st.selectbox("SELECT THE DAY", select_day, index=select_day.index("MONDAY"))
selection_day = days_name[day_of_the_weeek]                                             # Converting day name to number

if st.button(f"Ranking of the department for {day_of_the_weeek}"):

    d = data[data["order_dow"] == selection_day]                            # Finding rows matching the selected day

    if d.empty:
        st.error("No data for this day")

    else:
        dept_stats = d.groupby("department_id").agg({
            "order_number": "mean",
            "aisle_id": "nunique",                                  # Calculation by department
            "large_order": "mean",
            "department" : "first"
        }).reset_index()

        weekend = int(selection_day in [0, 6])
        dept_stats["order_dow"] = selection_day
        dept_stats["weekend"] = weekend

        rows = dept_stats[model.feature_names_in_]
        dept_stats["predicted_efficiency"] = model.predict(rows)

        ranking = dept_stats[["department_id", "department", "predicted_efficiency"]]\
            .sort_values("predicted_efficiency", ascending=False)\
            .reset_index(drop=True)                                                 # Ranking by decreasing efficiency

        ranking.index += 1 

        st.dataframe(ranking)

        best_dept_name = ranking.iloc[0]['department']
        best_dept_id = ranking.iloc[0]['department_id']
        st.success(f"The most efficient department this day is : {best_dept_id}, {best_dept_name}")