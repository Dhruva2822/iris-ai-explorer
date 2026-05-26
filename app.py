import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_iris

st.set_page_config(
    page_title="Iris AI Explorer",
    page_icon="🌸",
    layout="wide"
)

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = [iris.target_names[i] for i in iris.target]

st.title("🌸 Iris AI Explorer")
st.markdown("Interactive AI-powered Iris flower analytics dashboard")

st.sidebar.header("Filters")

selected_species = st.sidebar.multiselect(
    "Select Species",
    options=df["species"].unique(),
    default=df["species"].unique()
)

x_axis = st.sidebar.selectbox(
    "X-axis",
    df.columns[:-1]
)

y_axis = st.sidebar.selectbox(
    "Y-axis",
    df.columns[:-1],
    index=1
)

filtered_df = df[df["species"].isin(selected_species)]

st.subheader("Dataset Preview")
st.dataframe(filtered_df.head(20), use_container_width=True)

col1, col2, col3 = st.columns(3)

col1.metric("Total Samples", len(filtered_df))
col2.metric("Features", 4)
col3.metric("Species Selected", len(selected_species))

col4, col5 = st.columns(2)

with col4:
    fig1 = px.pie(filtered_df, names="species", title="Species Distribution")
    st.plotly_chart(fig1, use_container_width=True)

with col5:
    corr = filtered_df.iloc[:, :-1].corr()
    fig2 = px.imshow(corr, text_auto=True, title="Feature Correlation")
    st.plotly_chart(fig2, use_container_width=True)

fig3 = px.scatter(
    filtered_df,
    x=x_axis,
    y=y_axis,
    color="species",
    size="petal length (cm)",
    title="Interactive Feature Explorer"
)

st.plotly_chart(fig3, use_container_width=True)

fig4 = px.box(
    filtered_df,
    x="species",
    y="petal length (cm)",
    color="species",
    title="Petal Length Comparison"
)

st.plotly_chart(fig4, use_container_width=True)