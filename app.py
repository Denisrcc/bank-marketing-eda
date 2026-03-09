# ==========================================
# LIBRERÍAS
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ==========================================
# CONFIGURACIÓN
# ==========================================

st.set_page_config(
    page_title="Bank Marketing Analytics",
    layout="wide"
)

# ==========================================
# CLASE POO
# ==========================================

class DataAnalyzer:

    def __init__(self, df):
        self.df = df

    def numeric_columns(self):
        return self.df.select_dtypes(include=np.number).columns.tolist()

    def categorical_columns(self):
        return self.df.select_dtypes(include="object").columns.tolist()

    def null_values(self):
        return self.df.isnull().sum()

    def statistics(self):
        return self.df.describe()

    def category_count(self, column):
        return self.df[column].value_counts()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📊 Menú de Navegación")

menu = st.sidebar.radio(
    "Seleccionar módulo",
    ["Home", "Carga Dataset", "EDA", "Conclusiones"]
)

# ==========================================
# HOME
# ==========================================

if menu == "Home":

    st.title("📊 Bank Marketing Analysis Dashboard")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎯 Objetivo")
        st.write("""
        Analizar el dataset de marketing bancario para identificar factores que
        influyen en la aceptación de campañas comerciales.
        """)

    with col2:
        st.subheader("👨‍💻 Autor")
        st.write("""
        Denis Caparachin Condor  
        Especialización Python for Analytics  
        2026
        """)

    st.markdown("---")

    st.subheader("🛠 Tecnologías utilizadas")

    st.write("""
    - Python
    - Pandas
    - NumPy
    - Streamlit
    - Matplotlib
    - Seaborn
    """)

# ==========================================
# CARGA DATASET
# ==========================================

elif menu == "Carga Dataset":

    st.title("📂 Carga del Dataset")

    archivo = st.file_uploader("Subir archivo CSV", type=["csv"])

    if archivo is not None:

        df = pd.read_csv(archivo)

        st.success("Dataset cargado correctamente")

        st.session_state["data"] = df

        st.subheader("Vista previa del dataset")

        st.dataframe(df.head())

        col1, col2, col3 = st.columns(3)

        col1.metric("Registros", df.shape[0])
        col2.metric("Variables", df.shape[1])
        col3.metric("Clientes que aceptaron", df['y'].value_counts().get('yes',0))

# ==========================================
# EDA
# ==========================================

elif menu == "EDA":

    if "data" not in st.session_state:

        st.warning("Primero debes cargar el dataset")

    else:

        df = st.session_state["data"]

        analyzer = DataAnalyzer(df)

        st.title("🔎 Análisis Exploratorio de Datos")

        tabs = st.tabs([
            "Información",
            "Estadísticas",
            "Valores faltantes",
            "Distribución numérica",
            "Variables categóricas",
            "Análisis numérico vs objetivo",
            "Análisis categórico vs objetivo",
            "Correlaciones",
            "Análisis interactivo"
        ])

# TAB 1

        with tabs[0]:

            st.subheader("Información general")

            st.write(df.dtypes)

            st.subheader("Clasificación de variables")

            st.write("Variables numéricas")
            st.write(analyzer.numeric_columns())

            st.write("Variables categóricas")
            st.write(analyzer.categorical_columns())

# TAB 2

        with tabs[1]:

            st.subheader("Estadísticas descriptivas")

            st.dataframe(analyzer.statistics())

# TAB 3

        with tabs[2]:

            st.subheader("Valores faltantes")

            nulls = analyzer.null_values()

            st.write(nulls)

            fig, ax = plt.subplots()

            sns.barplot(x=nulls.values, y=nulls.index)

            st.pyplot(fig)

# TAB 4

        with tabs[3]:

            st.subheader("Distribución de variables numéricas")

            num_col = st.selectbox(
                "Seleccionar variable numérica",
                analyzer.numeric_columns()
            )

            fig, ax = plt.subplots()

            sns.histplot(df[num_col], kde=True)

            st.pyplot(fig)

# TAB 5

        with tabs[4]:

            st.subheader("Análisis de variables categóricas")

            cat_col = st.selectbox(
                "Seleccionar variable categórica",
                analyzer.categorical_columns()
            )

            conteo = analyzer.category_count(cat_col)

            fig, ax = plt.subplots()

            sns.barplot(x=conteo.values, y=conteo.index)

            st.pyplot(fig)

# TAB 6

        with tabs[5]:

            st.subheader("Variable numérica vs aceptación")

            num_col = st.selectbox(
                "Seleccionar variable numérica",
                analyzer.numeric_columns(),
                key="num_bi"
            )

            fig, ax = plt.subplots()

            sns.boxplot(
                x="y",
                y=num_col,
                data=df
            )

            st.pyplot(fig)

# TAB 7

        with tabs[6]:

            st.subheader("Variable categórica vs aceptación")

            cat_col = st.selectbox(
                "Seleccionar variable categórica",
                analyzer.categorical_columns(),
                key="cat_bi"
            )

            tabla = pd.crosstab(df[cat_col], df["y"])

            st.dataframe(tabla)

# TAB 8

        with tabs[7]:

            st.subheader("Mapa de correlación")

            corr = df.corr(numeric_only=True)

            fig, ax = plt.subplots(figsize=(10,6))

            sns.heatmap(
                corr,
                cmap="coolwarm"
            )

            st.pyplot(fig)

# TAB 9

        with tabs[8]:

            st.subheader("Análisis interactivo")

            col = st.selectbox("Seleccionar variable", df.columns)

            fig, ax = plt.subplots()

            if df[col].dtype == "object":

                conteo = df[col].value_counts()

                sns.barplot(x=conteo.values, y=conteo.index)

            else:

                sns.histplot(df[col], kde=True)

            st.pyplot(fig)

# ==========================================
# CONCLUSIONES
# ==========================================

elif menu == "Conclusiones":

    st.title("📌 Conclusiones del análisis")

    st.write("""
1. La duración del contacto es una de las variables con mayor relación con la aceptación de la campaña.

2. Clientes con contactos previos exitosos muestran mayor probabilidad de aceptar la oferta.

3. Determinados perfiles laborales presentan mayor participación en las campañas.

4. Algunos meses presentan mayor efectividad en las campañas de marketing.

5. Factores macroeconómicos como el índice euribor pueden influir en la decisión del cliente.
    """)