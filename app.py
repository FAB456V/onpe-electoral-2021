"""
Sistema de Análisis Electoral - ONPE 2021
Segunda Elección Presidencial
Dataset oficial: Plataforma Nacional de Datos Abiertos del Perú
"""
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "Resultados_2da_vuelta_Version_PCM.csv")
st.set_page_config(
    page_title="ONPE – Resultados Electorales 2021",
    page_icon="🗳️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .header-box {
        background: linear-gradient(135deg, #C8102E 0%, #8B0000 100%);
        padding: 1.5rem 2rem; border-radius: 12px; margin-bottom: 1.5rem;
        text-align: center; box-shadow: 0 4px 15px rgba(200,16,46,0.3);
    }
    .header-box h1 { color: white; font-size: 2rem; margin: 0; }
    .header-box p  { color: #FFD700; font-size: 1rem; margin: 0.3rem 0 0; }
    .parte-header {
        background: #f8f9fa; border-left: 4px solid #C8102E;
        padding: 0.6rem 1rem; border-radius: 0 8px 8px 0; margin: 1rem 0 0.5rem;
    }
    .parte-header h3 { margin: 0; color: #C8102E; font-size: 1rem; }
    .quantum-card {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: white; padding: 1.5rem; border-radius: 12px; margin: 0.5rem 0;
    }
    .quantum-card h4 { color: #7c83fd; margin-top: 0; }
    .footer {
        text-align: center; color: #888; font-size: 0.78rem;
        padding: 1.5rem 0 0; border-top: 1px solid #eee; margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header-box">
    <h1>🗳️ Resultados Electorales ONPE 2021</h1>
    <p>Oficina Nacional de Procesos Electorales — Segunda Elección Presidencial · Datos Oficiales</p>
</div>
""", unsafe_allow_html=True)

REGIONES = {
    "AMAZONAS":"NORTE","CAJAMARCA":"NORTE","LA LIBERTAD":"NORTE",
    "LAMBAYEQUE":"NORTE","PIURA":"NORTE","SAN MARTIN":"NORTE","TUMBES":"NORTE",
    "ANCASH":"CENTRO","HUANCAVELICA":"CENTRO","HUANUCO":"CENTRO","JUNIN":"CENTRO","PASCO":"CENTRO",
    "APURIMAC":"SUR","AREQUIPA":"SUR","AYACUCHO":"SUR","CUSCO":"SUR",
    "MOQUEGUA":"SUR","PUNO":"SUR","TACNA":"SUR",
    "ICA":"COSTA","LIMA":"LIMA","CALLAO":"LIMA",
    "LORETO":"ORIENTE","MADRE DE DIOS":"ORIENTE","UCAYALI":"ORIENTE",
}

@st.cache_data
def cargar_datos():
    df = pd.read_csv(
    CSV_PATH,
    sep=";",
    encoding="latin-1",
    dtype={"UBIGEO": str},
    index_col=False,
    )
    nulos_antes = df.isnull().sum().sum()
    df = df.rename(columns={
        "MESA_DE_VOTACION":"NRO_MESA","N_ELEC_HABIL":"ELECTORES_HABILES",
        "VOTOS_P1":"PEDRO_CASTILLO","VOTOS_P2":"KEIKO_FUJIMORI",
        "N_CVAS":"VOTOS_VALIDOS","VOTOS_VB":"VOTOS_BLANCOS","VOTOS_VN":"VOTOS_NULOS",
    })
    for col in ["PEDRO_CASTILLO","KEIKO_FUJIMORI","VOTOS_BLANCOS","VOTOS_NULOS"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["ELECTORES_HABILES"] = pd.to_numeric(df["ELECTORES_HABILES"], errors="coerce")
    df["ELECTORES_HABILES"] = df.groupby("DEPARTAMENTO")["ELECTORES_HABILES"].transform(
    lambda x: x.fillna(x.median()))
    df["ELECTORES_HABILES"] = df["ELECTORES_HABILES"].fillna(300).astype(int)
    df["VOTOS_VALIDOS"] = pd.to_numeric(df["VOTOS_VALIDOS"], errors="coerce")
    mask = df["VOTOS_VALIDOS"].isna() | (df["VOTOS_VALIDOS"] == 0)
    df.loc[mask,"VOTOS_VALIDOS"] = df.loc[mask,"PEDRO_CASTILLO"] + df.loc[mask,"KEIKO_FUJIMORI"]
    df["VOTOS_VALIDOS"] = df["VOTOS_VALIDOS"].fillna(0).astype(int)
    df = df[df["VOTOS_VALIDOS"] > 0].copy()
    df["TOTAL_VOTANTES"]    = df["VOTOS_VALIDOS"] + df["VOTOS_BLANCOS"] + df["VOTOS_NULOS"]
    df["PCT_CASTILLO"]      = (df["PEDRO_CASTILLO"] / df["VOTOS_VALIDOS"] * 100).round(2)
    df["PCT_FUJIMORI"]      = (df["KEIKO_FUJIMORI"] / df["VOTOS_VALIDOS"] * 100).round(2)
    df["PCT_NULOS"]         = np.where(df["TOTAL_VOTANTES"]>0, df["VOTOS_NULOS"]/df["TOTAL_VOTANTES"]*100, 0).round(2)
    df["PCT_BLANCOS"]       = np.where(df["TOTAL_VOTANTES"]>0, df["VOTOS_BLANCOS"]/df["TOTAL_VOTANTES"]*100, 0).round(2)
    df["PCT_PARTICIPACION"] = np.where(df["ELECTORES_HABILES"]>0, df["TOTAL_VOTANTES"]/df["ELECTORES_HABILES"]*100, 0).round(2)
    df["GANADOR"]           = np.where(df["PEDRO_CASTILLO"]>df["KEIKO_FUJIMORI"],"Pedro Castillo","Keiko Fujimori")
    df["REGION"]            = df["DEPARTAMENTO"].map(REGIONES).fillna("OTROS")
    df["UBIGEO"]            = df["UBIGEO"].astype(str).str.zfill(6)
    return df, nulos_antes

df, nulos_antes = cargar_datos()

with st.sidebar:
    st.markdown("## 🔎 Filtros")
    regiones = ["Todas"] + sorted(df["REGION"].unique().tolist())
    region_sel = st.selectbox("📍 Región", regiones)
    if region_sel != "Todas":
        deps_disp = ["Todos"] + sorted(df[df["REGION"]==region_sel]["DEPARTAMENTO"].unique().tolist())
    else:
        deps_disp = ["Todos"] + sorted(df["DEPARTAMENTO"].unique().tolist())
    dep_sel = st.selectbox("🗺️ Departamento", deps_disp)
    st.markdown("---")
    st.markdown("### ℹ️ Dataset Oficial")
    st.success(f"""
    📋 **{len(df):,}** mesas  
    🗺️ **{df['DEPARTAMENTO'].nunique()}** departamentos  
    🗳️ **{df['TOTAL_VOTANTES'].sum():,}** votantes  
    📂 Fuente: **datosabiertos.gob.pe**
    """)
    st.markdown("---")
    st.markdown("### 📑 Navegación")
    pagina = st.radio("Ir a:", [
        "📊 Dashboard General","🔬 Datos y Limpieza","📈 Visualizaciones",
        "🤖 Machine Learning","⚗️ Entrenamiento y Evaluación",
        "🐳 Docker y Despliegue","⚛️ Computación Cuántica","🎨 Interfaz y UX",
    ])

df_f = df.copy()
if region_sel != "Todas":
    df_f = df_f[df_f["REGION"] == region_sel]
if dep_sel != "Todos":
    df_f = df_f[df_f["DEPARTAMENTO"] == dep_sel]

# ══════════════════════════════════════════
if pagina == "📊 Dashboard General":
    st.markdown('<div class="parte-header"><h3>PARTE 1 — Git & GitHub + Streamlit · Dashboard General</h3></div>', unsafe_allow_html=True)
    vc = df_f["PEDRO_CASTILLO"].sum()
    vf = df_f["KEIKO_FUJIMORI"].sum()
    vv = df_f["VOTOS_VALIDOS"].sum()
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("🗳️ Mesas",         f"{len(df_f):,}")
    c2.metric("👥 Votos válidos", f"{vv:,}")
    c3.metric("🔴 Pedro Castillo",f"{vc/vv*100:.2f}%")
    c4.metric("🟠 Keiko Fujimori",f"{vf/vv*100:.2f}%")
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Distribución Nacional de Votos Válidos")
        fig = px.pie(values=[vc,vf], names=["Pedro Castillo","Keiko Fujimori"],
                     color_discrete_sequence=["#E53935","#FF8F00"], hole=0.4)
        fig.update_traces(textposition="outside", textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        st.subheader("Votos por Departamento")
        dv = df_f.groupby("DEPARTAMENTO")[["PEDRO_CASTILLO","KEIKO_FUJIMORI"]].sum().reset_index().sort_values("PEDRO_CASTILLO", ascending=False)
        fig2 = go.Figure()
        fig2.add_bar(x=dv["DEPARTAMENTO"], y=dv["PEDRO_CASTILLO"], name="Castillo",  marker_color="#E53935")
        fig2.add_bar(x=dv["DEPARTAMENTO"], y=dv["KEIKO_FUJIMORI"], name="Fujimori",  marker_color="#FF8F00")
        fig2.update_layout(barmode="group", xaxis_tickangle=-40, legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig2, use_container_width=True)
    st.subheader("% Castillo por Región")
    rd = df_f.groupby("REGION").agg(PCT=("PCT_CASTILLO","mean")).reset_index().sort_values("PCT", ascending=True)
    fig3 = px.bar(rd, x="PCT", y="REGION", orientation="h", color="PCT",
                  color_continuous_scale=["#FF8F00","#FFCDD2","#E53935"], range_color=[40,75],
                  text=rd["PCT"].map(lambda x: f"{x:.1f}%"))
    fig3.add_vline(x=50, line_dash="dash", line_color="gray", annotation_text="50%")
    fig3.update_traces(textposition="outside")
    st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════
elif pagina == "🔬 Datos y Limpieza":
    st.markdown('<div class="parte-header"><h3>PARTE 2 — Uso de Datos Electorales Públicos (CSV)</h3></div>', unsafe_allow_html=True)
    tab1,tab2,tab3 = st.tabs(["📁 Dataset","🧹 Limpieza","🔍 Exploración"])
    with tab1:
        st.markdown("""
        **Fuente oficial:** Plataforma Nacional de Datos Abiertos del Perú  
        **URL:** https://www.datosabiertos.gob.pe  
        **Archivo:** `Resultados_2da_vuelta_Version_PCM_.csv`  
        **Separador:** `;` · **Codificación:** latin-1
        
        | Columna original | Renombrada | Descripción |
        |---|---|---|
        | UBIGEO | UBIGEO | Código de ubicación geográfica |
        | MESA_DE_VOTACION | NRO_MESA | Número de mesa |
        | N_ELEC_HABIL | ELECTORES_HABILES | Electores habilitados |
        | VOTOS_P1 | PEDRO_CASTILLO | Votos candidato 1 |
        | VOTOS_P2 | KEIKO_FUJIMORI | Votos candidato 2 |
        | N_CVAS | VOTOS_VALIDOS | Total votos válidos |
        | VOTOS_VB | VOTOS_BLANCOS | Votos en blanco |
        | VOTOS_VN | VOTOS_NULOS | Votos nulos |
        """)
        st.dataframe(df_f[["UBIGEO","DEPARTAMENTO","PROVINCIA","DISTRITO","NRO_MESA",
                            "ELECTORES_HABILES","PEDRO_CASTILLO","KEIKO_FUJIMORI",
                            "VOTOS_VALIDOS","VOTOS_NULOS","VOTOS_BLANCOS"]].head(100), use_container_width=True)
        st.download_button("⬇️ Descargar filtrado", df_f.to_csv(index=False).encode("utf-8"), "resultados_filtrados.csv","text/csv")
    with tab2:
        c1,c2 = st.columns(2)
        with c1:
            st.error(f"**Antes:** {nulos_antes:,} valores nulos")
            st.markdown("""
            - `VOTOS_P2` (Fujimori): 27,892 nulos → rellenados con **0**
            - `VOTOS_VN` (nulos): 83,541 nulos → rellenados con **0**
            - `N_ELEC_HABIL`: 251 nulos → imputados con **mediana por departamento**
            - Mesas con votos válidos = 0 → **eliminadas**
            """)
        with c2:
            st.success(f"**Después:** {df.isnull().sum().sum()} valores nulos")
            st.markdown("""
            - Variables derivadas: `PCT_CASTILLO`, `PCT_FUJIMORI`
            - Variable objetivo: `GANADOR`
            - Columna `REGION` creada desde `DEPARTAMENTO`
            """)
        st.dataframe(df_f[["PEDRO_CASTILLO","KEIKO_FUJIMORI","VOTOS_VALIDOS","VOTOS_NULOS","PCT_CASTILLO","PCT_PARTICIPACION"]].describe().round(2), use_container_width=True)
    with tab3:
        c1,c2 = st.columns(2)
        with c1:
            fig = px.histogram(df_f, x="PCT_CASTILLO", nbins=50, color_discrete_sequence=["#E53935"],
                               title="Distribución % Castillo por mesa", labels={"PCT_CASTILLO":"% Castillo"})
            fig.add_vline(x=50, line_dash="dash", line_color="blue")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig2 = px.box(df_f, x="REGION", y="PCT_CASTILLO", color="REGION",
                          title="% Castillo por Región", labels={"PCT_CASTILLO":"% Castillo"})
            st.plotly_chart(fig2, use_container_width=True)
        cols = ["PEDRO_CASTILLO","KEIKO_FUJIMORI","VOTOS_VALIDOS","VOTOS_NULOS","PCT_PARTICIPACION"]
        fig3 = px.imshow(df_f[cols].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", title="Matriz de Correlación")
        st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════
elif pagina == "📈 Visualizaciones":
    st.markdown('<div class="parte-header"><h3>PARTE 3 — Visualización de Resultados Electorales</h3></div>', unsafe_allow_html=True)
    st.subheader("📊 Votos por Candidato por Departamento")
    dr = df_f.groupby("DEPARTAMENTO")[["PEDRO_CASTILLO","KEIKO_FUJIMORI","VOTOS_NULOS","VOTOS_BLANCOS"]].sum().reset_index().sort_values("PEDRO_CASTILLO", ascending=False)
    fig = go.Figure()
    fig.add_bar(x=dr["DEPARTAMENTO"], y=dr["PEDRO_CASTILLO"], name="Castillo",  marker_color="#E53935")
    fig.add_bar(x=dr["DEPARTAMENTO"], y=dr["KEIKO_FUJIMORI"], name="Fujimori",  marker_color="#FF8F00")
    fig.add_bar(x=dr["DEPARTAMENTO"], y=dr["VOTOS_NULOS"],    name="Nulos",     marker_color="#9E9E9E")
    fig.add_bar(x=dr["DEPARTAMENTO"], y=dr["VOTOS_BLANCOS"],  name="Blancos",   marker_color="#BDBDBD")
    fig.update_layout(barmode="group", xaxis_tickangle=-40, legend=dict(orientation="h",y=1.1), height=450)
    st.plotly_chart(fig, use_container_width=True)
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("Distribución por Región")
        rt = df_f.groupby("REGION")[["PEDRO_CASTILLO","KEIKO_FUJIMORI"]].sum().reset_index().melt("REGION",var_name="Candidato",value_name="Votos")
        fig2 = px.bar(rt, x="REGION", y="Votos", color="Candidato", barmode="stack",
                      color_discrete_map={"PEDRO_CASTILLO":"#E53935","KEIKO_FUJIMORI":"#FF8F00"})
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        st.subheader("Participación vs % Castillo")
        s = df_f[df_f["PCT_PARTICIPACION"].between(1,200)].sample(min(3000,len(df_f)))
        fig3 = px.scatter(s, x="PCT_PARTICIPACION", y="PCT_CASTILLO", color="REGION",
                          opacity=0.5, trendline="ols",
                          labels={"PCT_PARTICIPACION":"% Participación","PCT_CASTILLO":"% Castillo"})
        fig3.add_hline(y=50, line_dash="dash", line_color="gray")
        st.plotly_chart(fig3, use_container_width=True)
    st.subheader("🌳 Treemap: Votos Castillo por Región → Departamento")
    dt = df_f.groupby(["REGION","DEPARTAMENTO"]).agg(VOTOS=("PEDRO_CASTILLO","sum")).reset_index()
    fig4 = px.treemap(dt, path=["REGION","DEPARTAMENTO"], values="VOTOS",
                      color="VOTOS", color_continuous_scale=["#FFCDD2","#E53935"])
    st.plotly_chart(fig4, use_container_width=True)
    with st.expander("📝 Interpretación de Resultados"):
        c = df_f["PEDRO_CASTILLO"].sum(); f = df_f["KEIKO_FUJIMORI"].sum(); v = df_f["VOTOS_VALIDOS"].sum()
        st.markdown(f"""
        - **Pedro Castillo** obtuvo el **{c/v*100:.2f}%** de votos válidos, con mayor fuerza en regiones SUR y NORTE.
        - **Keiko Fujimori** obtuvo el **{f/v*100:.2f}%**, concentrando su apoyo en LIMA y COSTA.
        - La distribución por mesa muestra **polarización territorial clara** entre zonas rurales y urbanas.
        - Votos nulos y blancos: **{(df_f['VOTOS_NULOS'].sum()+df_f['VOTOS_BLANCOS'].sum())/df_f['TOTAL_VOTANTES'].sum()*100:.2f}%** del total.
        """)

# ══════════════════════════════════════════
elif pagina == "🤖 Machine Learning":
    st.markdown('<div class="parte-header"><h3>PARTE 4 — Fundamentos de Machine Learning Aplicado</h3></div>', unsafe_allow_html=True)
    tab_c, tab_k = st.tabs(["🏷️ Clasificación","🔵 Clustering"])
    with tab_c:
        st.info("**Tipo:** Clasificación binaria — predecir ganador por mesa")
        feats = ["PCT_PARTICIPACION","PCT_NULOS","PCT_BLANCOS","VOTOS_VALIDOS","ELECTORES_HABILES"]
        X = df[feats].fillna(df[feats].median())
        y = (df["GANADOR"] == "Pedro Castillo").astype(int)
        X_tr,X_te,y_tr,y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        sc = StandardScaler()
        X_tr_s,X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
        modelo = st.selectbox("Modelo",["Logistic Regression","Decision Tree"])
        if modelo == "Logistic Regression":
            clf = LogisticRegression(max_iter=500, random_state=42)
        else:
            d = st.slider("Profundidad",2,10,4)
            clf = DecisionTreeClassifier(max_depth=d, random_state=42)
        clf.fit(X_tr_s, y_tr)
        y_pred = clf.predict(X_te_s)
        acc = accuracy_score(y_te, y_pred)
        c1,c2,c3 = st.columns(3)
        c1.metric("Accuracy", f"{acc:.3f}"); c2.metric("Train", f"{len(X_tr):,}"); c3.metric("Test", f"{len(X_te):,}")
        col_l,col_r = st.columns(2)
        with col_l:
            cm = confusion_matrix(y_te, y_pred)
            fig_cm,ax = plt.subplots(figsize=(5,4))
            ConfusionMatrixDisplay(cm, display_labels=["Fujimori","Castillo"]).plot(ax=ax, colorbar=False, cmap="Reds")
            ax.set_title("Matriz de Confusión")
            st.pyplot(fig_cm)
        with col_r:
            imps = np.abs(clf.coef_[0]) if modelo=="Logistic Regression" else clf.feature_importances_
            imp_df = pd.DataFrame({"Feature":feats,"Importancia":imps}).sort_values("Importancia")
            fig_i = px.bar(imp_df, x="Importancia", y="Feature", orientation="h",
                           color="Importancia", color_continuous_scale="Reds", title="Importancia de Variables")
            st.plotly_chart(fig_i, use_container_width=True)
    with tab_k:
        st.info("**Tipo:** Clustering K-Means — agrupar mesas por perfil electoral")
        k = st.slider("Clusters",2,8,4)
        fc = ["PCT_CASTILLO","PCT_PARTICIPACION","PCT_NULOS"]
        Xc = df[fc].fillna(df[fc].median())
        sc2 = StandardScaler()
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(sc2.fit_transform(Xc))
        df_cl = df[fc+["DEPARTAMENTO","REGION"]].copy()
        df_cl["Cluster"] = labels.astype(str)
        fig_cl = px.scatter(df_cl.sample(min(3000,len(df_cl))),
                            x="PCT_PARTICIPACION", y="PCT_CASTILLO", color="Cluster",
                            hover_data=["DEPARTAMENTO"], title=f"K-Means — {k} clusters",
                            color_discrete_sequence=px.colors.qualitative.Set2)
        fig_cl.add_hline(y=50, line_dash="dot", line_color="gray")
        st.plotly_chart(fig_cl, use_container_width=True)
        st.dataframe(df_cl.groupby("Cluster")[fc].mean().round(2), use_container_width=True)

# ══════════════════════════════════════════
elif pagina == "⚗️ Entrenamiento y Evaluación":
    st.markdown('<div class="parte-header"><h3>PARTE 5 — Entrenamiento y Evaluación del Modelo</h3></div>', unsafe_allow_html=True)
    feats = ["PCT_PARTICIPACION","PCT_NULOS","PCT_BLANCOS","VOTOS_VALIDOS","ELECTORES_HABILES"]
    X = df[feats].fillna(df[feats].median())
    y = (df["GANADOR"] == "Pedro Castillo").astype(int)
    ts = st.slider("Tamaño prueba (%)",10,40,20)/100
    X_tr,X_te,y_tr,y_te = train_test_split(X, y, test_size=ts, random_state=42, stratify=y)
    sc = StandardScaler()
    X_tr_s,X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
    depths = range(1,15)
    tr_sc,te_sc = [],[]
    for d in depths:
        m = DecisionTreeClassifier(max_depth=d, random_state=42)
        m.fit(X_tr_s, y_tr)
        tr_sc.append(accuracy_score(y_tr, m.predict(X_tr_s)))
        te_sc.append(accuracy_score(y_te, m.predict(X_te_s)))
    fig = go.Figure()
    fig.add_scatter(x=list(depths), y=tr_sc, mode="lines+markers", name="Entrenamiento", line=dict(color="#E53935",width=2))
    fig.add_scatter(x=list(depths), y=te_sc, mode="lines+markers", name="Prueba",        line=dict(color="#1565C0",width=2))
    fig.update_layout(title="Accuracy vs Profundidad", xaxis_title="Profundidad", yaxis_title="Accuracy", yaxis_range=[0.5,1.05])
    fig.add_vrect(x0=1, x1=2, fillcolor="#FFF9C4", opacity=0.4, annotation_text="Subajuste")
    fig.add_vrect(x0=9, x1=14, fillcolor="#FFCDD2", opacity=0.4, annotation_text="Sobreajuste")
    st.plotly_chart(fig, use_container_width=True)
    best = te_sc.index(max(te_sc))+1
    st.success(f"✅ Profundidad óptima: **{best}** → Accuracy prueba: **{max(te_sc):.3f}**")
    fin = DecisionTreeClassifier(max_depth=best, random_state=42)
    fin.fit(X_tr_s, y_tr)
    c1,c2 = st.columns(2)
    atr = accuracy_score(y_tr, fin.predict(X_tr_s))
    ate = accuracy_score(y_te, fin.predict(X_te_s))
    c1.metric("Accuracy Entrenamiento", f"{atr:.3f}")
    c2.metric("Accuracy Prueba",        f"{ate:.3f}", delta=f"Gap: {atr-ate:.3f}")
    with st.expander("📌 Limitaciones del Modelo"):
        st.markdown("""
        1. **Variables faltantes:** factores socioeconómicos explicarían mejor el voto.
        2. **Sesgo temporal:** no generaliza a otras elecciones.
        3. **Falacia ecológica:** análisis a nivel mesa no implica comportamiento individual.
        4. **Clases desbalanceadas:** en regiones con mayoría clara el modelo puede ser trivialmente preciso.
        5. **Interpretabilidad:** explicar el modelo a la ciudadanía es fundamental en contexto electoral.
        """)

# ══════════════════════════════════════════
elif pagina == "🐳 Docker y Despliegue":
    st.markdown('<div class="parte-header"><h3>PARTE 6 — Docker y Despliegue del Sistema</h3></div>', unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("Dockerfile")
        st.code("""FROM python:3.11-slim
LABEL description="ONPE Electoral Analysis 2021"
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY data/ ./data/
EXPOSE 8501
ENTRYPOINT ["streamlit", "run", "app.py",
            "--server.port=8501",
            "--server.address=0.0.0.0"]""", language="dockerfile")
    with col2:
        st.subheader("Comandos Docker")
        st.code("""# Construir imagen
docker build -t onpe-electoral:latest .

# Ejecutar contenedor
docker run -d -p 8501:8501 --name onpe_app onpe-electoral:latest

# Ver que está corriendo
docker ps

# Ver logs
docker logs onpe_app

# Acceder en el navegador
# → http://localhost:8501

# Con docker-compose
docker-compose up -d""", language="bash")
    st.success("✅ La aplicación queda disponible en **http://localhost:8501**")

# ══════════════════════════════════════════
elif pagina == "⚛️ Computación Cuántica":
    st.markdown('<div class="parte-header"><h3>PARTE 7 — Computación Cuántica Aplicada</h3></div>', unsafe_allow_html=True)
    st.markdown('<div class="quantum-card"><h4>⚛️ Fundamentos de Computación Cuántica</h4><p>Paradigma computacional con potencial transformador para el análisis masivo de datos electorales.</p></div>', unsafe_allow_html=True)
    tab1,tab2,tab3 = st.tabs(["🔵 Qubits","🌊 Superposición","⚡ Paralelismo"])
    with tab1:
        st.subheader("Qubit — Unidad cuántica de información")
        st.markdown(f"""
        Un **bit clásico** es 0 ó 1. Un **qubit** es: **|ψ⟩ = α|0⟩ + β|1⟩**

        Con **n qubits** se representan **2ⁿ estados** simultáneamente.
        - Dataset ONPE: **{len(df):,} mesas** → se indexan con solo **~17 qubits** (2¹⁷ = 131,072)
        """)
        c1,c2 = st.columns(2)
        c1.metric("Mesas dataset real", f"{len(df):,}")
        c2.metric("Qubits necesarios",   "~17 qubits")
    with tab2:
        st.markdown("""
        La **superposición** permite que un qubit represente 0 y 1 simultáneamente.

        | Algoritmo | Aplicación electoral |
        |---|---|
        | **Grover** | Búsqueda en O(√N) — detectar mesas atípicas |
        | **Shor** | Criptografía para seguridad del voto electrónico |
        | **QAOA** | Optimización de asignación de mesas |

        Con **Grover**: buscar entre 86,488 mesas → **~294 operaciones** vs 86,488 clásicas.
        """)
    with tab3:
        st.markdown("""
        **Aplicaciones para ONPE:**
        1. **Detección de fraude:** analizar todas las mesas simultáneamente.
        2. **Optimización logística:** asignación óptima de recursos electorales.
        3. **Criptografía post-cuántica:** proteger integridad del voto electrónico.

        **Estado actual (2025):** Ventaja práctica estimada para **2030–2035**.
        """)
        st.warning("⚠️ Los sistemas actuales son NISQ — aún no superan a las computadoras clásicas en tareas prácticas.")

# ══════════════════════════════════════════
elif pagina == "🎨 Interfaz y UX":
    st.markdown('<div class="parte-header"><h3>PARTE 8 — Diseño de Interfaces y User Flow</h3></div>', unsafe_allow_html=True)
    tab_ui, tab_flow = st.tabs(["🖥️ Consulta por Mesa","🔄 User Flow"])
    with tab_ui:
        c1,c2,c3 = st.columns(3)
        with c1:
            reg_ui = st.selectbox("📍 Región", sorted(df["REGION"].unique()), key="r")
        with c2:
            dep_ui = st.selectbox("🗺️ Departamento", sorted(df[df["REGION"]==reg_ui]["DEPARTAMENTO"].unique()), key="d")
        with c3:
            prov_ui = st.selectbox("🏘️ Provincia", sorted(df[df["DEPARTAMENTO"]==dep_ui]["PROVINCIA"].unique()), key="p")
        mesa_sel = st.selectbox("🗳️ Mesa", df[df["PROVINCIA"]==prov_ui]["NRO_MESA"].head(50).tolist())
        row = df[df["NRO_MESA"]==mesa_sel].iloc[0]
        st.markdown("---")
        m1,m2,m3,m4,m5 = st.columns(5)
        m1.metric("Electores hábiles", f"{row['ELECTORES_HABILES']:,}")
        m2.metric("Votos válidos",     f"{row['VOTOS_VALIDOS']:,}")
        m3.metric("Pedro Castillo",    f"{row['PEDRO_CASTILLO']:,}", delta=f"{row['PCT_CASTILLO']:.1f}%")
        m4.metric("Keiko Fujimori",    f"{row['KEIKO_FUJIMORI']:,}", delta=f"{row['PCT_FUJIMORI']:.1f}%")
        m5.metric("Ganador",           row["GANADOR"])
        fig = px.bar(
            x=["Pedro Castillo","Keiko Fujimori","Nulos","Blancos"],
            y=[row["PEDRO_CASTILLO"],row["KEIKO_FUJIMORI"],row["VOTOS_NULOS"],row["VOTOS_BLANCOS"]],
            color=["Pedro Castillo","Keiko Fujimori","Nulos","Blancos"],
            color_discrete_map={"Pedro Castillo":"#E53935","Keiko Fujimori":"#FF8F00","Nulos":"#9E9E9E","Blancos":"#BDBDBD"},
            title=f"Mesa {mesa_sel} — {prov_ui}, {dep_ui}",
        )
        fig.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)
    with tab_flow:
        st.markdown("""
        ```
        INICIO
          │
          ▼
        [Pantalla principal] → KPIs nacionales + gráfico distribución
          │
          ▼
        [Paso 1] Selección de Región → Sidebar
          │
          ▼
        [Paso 2] Selección de Departamento → Sidebar filtrado
          │
          ▼
        [Paso 3] Dashboard actualizado automáticamente
          ├─ Barras por candidato
          ├─ Distribución por región
          └─ KPIs filtrados
          │
          ▼
        [Paso 4] Detalle por mesa → Pestaña Interfaz y UX
          │
          ▼
        [Paso 5] Interpretación → Sección expandible
        ```
        **Principios:** Claridad · Accesibilidad · Rendimiento (@st.cache_data) · Progresividad
        """)

st.markdown("""
<div class="footer">
    🗳️ <strong>ONPE</strong> — Oficina Nacional de Procesos Electorales |
    Segunda Elección Presidencial 2021 | Dataset: datosabiertos.gob.pe |
    Desarrollado con Streamlit · Scikit-learn · Plotly · Docker
</div>
""", unsafe_allow_html=True)