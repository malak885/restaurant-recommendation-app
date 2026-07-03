import streamlit as st
import pandas as pd
import numpy as np
import joblib
from math import radians, sin, cos, sqrt, atan2

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Restaurant Recommendation System",
    page_icon="🍔",
    layout="wide"
)

# ---------------- LOAD CSS ----------------
with open("app.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------------- LOAD FILES ----------------
model = joblib.load("best_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")
feature_columns = joblib.load("feature_columns.pkl")
categorical_cols = joblib.load("categorical_cols.pkl")

# ---------------- LOAD DATA ----------------
excel_file = "Final Project Roaad.xlsx"

restaurants = pd.read_excel(excel_file, sheet_name="restaurants")
restaurant_cuisines = pd.read_excel(excel_file, sheet_name="restaurant_cuisines")
consumers = pd.read_excel(excel_file, sheet_name="consumers")
consumer_preferences = pd.read_excel(excel_file, sheet_name="consumer_preferences")
ratings = pd.read_excel(excel_file, sheet_name="ratings")

# ---------------- FUNCTIONS ----------------
def haversine(lat1, lon1, lat2, lon2):
    if pd.isna(lat1) or pd.isna(lon1) or pd.isna(lat2) or pd.isna(lon2):
        return np.nan

    R = 6371

    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)

    a = (
        sin(dlat / 2) ** 2
        + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    )

    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c


def calc_lifestyle(customer_info, row):
    score = 0
    total = 0

    if pd.notna(customer_info['Smoker']) and pd.notna(row['Smoking_Allowed']):
        total += 1
        smoker = str(customer_info['Smoker']).lower() in ['yes', 'true', '1']
        allowed = str(row['Smoking_Allowed']).lower() in ['yes', 'true', '1']

        if smoker == allowed or not smoker:
            score += 1

    if pd.notna(customer_info['Drink_Level']) and pd.notna(row['Alcohol_Service']):
        total += 1
        drinks = str(customer_info['Drink_Level']).lower() not in ['no', 'none', 'abstemious']
        serves = str(row['Alcohol_Service']).lower() not in ['no', 'none']

        if drinks == serves or not drinks:
            score += 1

    if total == 0:
        return 0

    return score / total


# ---------------- UI ----------------
st.title("🍔 Restaurant Recommendation System")
st.markdown("Get personalized restaurant recommendations based on customer profile.")

customer_ids = consumers["Consumer_ID"].unique().tolist()
selected_customer = st.selectbox("Select Customer ID", customer_ids)

recommend_button = st.button("Recommend Restaurants")
if recommend_button:

    customer_info = consumers[
        consumers['Consumer_ID'] == selected_customer
    ].iloc[0]

    customer_cuisines = consumer_preferences[
        consumer_preferences['Consumer_ID'] == selected_customer
    ]['Preferred_Cuisine'].tolist()

    st.subheader("Customer Profile")

    col1, col2, col3 = st.columns(3)
    col1.metric("Age", customer_info["Age"])
    col2.metric("Budget", customer_info["Budget"])
    col3.metric("Smoker", customer_info["Smoker"])

    col4, col5 = st.columns(2)
    col4.metric("Drink Level", customer_info["Drink_Level"])
    col5.write("Preferred Cuisine:")
    col5.write(", ".join(customer_cuisines))

    candidate_restaurants = restaurants.copy()
    candidate_restaurants = pd.merge(
        candidate_restaurants,
        restaurant_cuisines,
        on='Restaurant_ID',
        how='left'
    )

    candidate_restaurants['Cuisine_Match'] = (
        candidate_restaurants['Cuisine'].isin(customer_cuisines)
    ).astype(int)

    budget_rank = {'Low': 0, 'Medium': 1, 'High': 2}

    customer_budget = customer_info['Budget']
    customer_budget_rank = budget_rank.get(customer_budget, 0)

    candidate_restaurants['_price_rank'] = candidate_restaurants['Price'].map(budget_rank)

    def calc_budget_match(price_rank):
        if pd.isna(price_rank):
            return 0

        diff = customer_budget_rank - price_rank

        if diff >= 0:
            return 1
        elif diff == -1:
            return 0.5
        else:
            return 0

    candidate_restaurants['Budget_Match'] = (
        candidate_restaurants['_price_rank'].apply(calc_budget_match)
    )

    customer_lat = customer_info['Latitude']
    customer_lon = customer_info['Longitude']

    candidate_restaurants['Distance_km'] = candidate_restaurants.apply(
        lambda row: haversine(
            customer_lat,
            customer_lon,
            row['Latitude'],
            row['Longitude']
        ),
        axis=1
    )

    candidate_restaurants['Lifestyle_Score'] = (
        candidate_restaurants.apply(
            lambda row: calc_lifestyle(customer_info, row),
            axis=1
        )
    )

    # Simplified ranking score
    candidate_restaurants["Score"] = (
        candidate_restaurants["Cuisine_Match"] * 3
        + candidate_restaurants["Budget_Match"] * 2
        + candidate_restaurants["Lifestyle_Score"] * 2
        - candidate_restaurants["Distance_km"].fillna(999) * 0.01
    )

    top5 = candidate_restaurants.sort_values(
        by="Score",
        ascending=False
    )[
        [
            "Restaurant_ID",
            "Name",
            "Cuisine",
            "Distance_km",
            "Budget_Match",
            "Cuisine_Match"
        ]
    ].head(5)

    st.subheader("Top 5 Recommended Restaurants")
    st.dataframe(top5, use_container_width=True)