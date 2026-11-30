import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="FC Barcelona · Análisis de partidos", page_icon="⚽", layout="wide")
AZUL, GRANA = "#004D98", "#A50044"

NUM = ["dias_descanso", "posesion", "tiros", "tiros_puerta", "xg",
       "pases_pct", "km_recorridos", "goles_favor", "goles_contra"]


@st.cache_data
def cargar():
    # DuckDB lee el CSV directamente con SQL
    return duckdb.sql("SELECT * FROM read_csv_auto('barca_partidos.csv')").df()


def sql(consulta, **tablas):
    """Ejecuta SQL en DuckDB sobre DataFrames de pandas registrados como tablas."""
    con = duckdb.connect()
    for nombre, tabla in tablas.items():
        con.register(nombre, tabla)
    return con.execute(consulta).df()


def lista_sql(valores):
    return ", ".join("'" + str(v).replace("'", "''") + "'" for v in valores)


def tukey(s):
    q1, q3 = s.quantile([.25, .75])
    i = q3 - q1
    return q1 - 1.5 * i, q3 + 1.5 * i


def limpiar(df):
    out = df.copy()
    for c in NUM:                                   # 1) imputación por mediana
        out[c] = out[c].fillna(out[c].median())
    for c in ["tiros", "km_recorridos", "posesion", "pases_pct", "tiros_puerta", "xg"]:
        lo, hi = tukey(out[c])                      # 2) capping con cercas de Tukey
        out[c] = out[c].clip(lo, hi)
    return out


raw = cargar()

# ---------------- Sidebar (elementos interactivos) ----------------
st.sidebar.title("⚽ Filtros")
comp = st.sidebar.multiselect("Competición", raw.competicion.unique(), list(raw.competicion.unique()))
sede = st.sidebar.multiselect("Sede", raw.sede.unique(), list(raw.sede.unique()))
if not comp or not sede:
    st.warning("Selecciona al menos una competición y una sede.")
    st.stop()
raw_f = sql(f"SELECT * FROM partidos WHERE competicion IN ({lista_sql(comp)}) "
            f"AND sede IN ({lista_sql(sede)})", partidos=raw)
if len(raw_f) < 15:
    st.warning("Con estos filtros quedan muy pocos partidos (<15). Amplía la selección.")
    st.stop()
df = limpiar(raw_f)

st.title("FC Barcelona · ¿Rotar o no rotar?")
st.caption("Dataset simulado de 60 partidos, creado para este proyecto (INC-2505).")

tabs = st.tabs(["1 Situación", "2 Descriptiva", "3 Limpieza", "4 Inferencial",
                "5 Segmentos (K-means)", "6 Conclusión"])

# ---------------- 1. Situación ----------------
with tabs[0]:
    st.header("Situación y pregunta de decisión")
    st.markdown("""
**Rol:** analista del cuerpo técnico del FC Barcelona.

**Pregunta de decisión:** ¿conviene rotar la plantilla cuando hay pocos días de descanso entre
partidos, y qué tipo de partido genera más peligro de gol?

**Dataset:** 60 partidos simulados (una fila = un partido).
""")
    st.table(pd.DataFrame({
        "Variable": ["competicion, sede, rival_tipo", "dias_descanso, tiros, tiros_puerta, goles_favor, goles_contra",
                     "posesion, xg, pases_pct, km_recorridos"],
        "Tipo": ["Categórica nominal", "Numérica discreta", "Numérica continua"]}))
    st.markdown("""
**Fuente:** datos simulados con parámetros inspirados en estadísticas típicas de un equipo de élite;
no provienen de una base real.

**Ética y privacidad:** son datos agregados por partido, sin información personal de jugadores.
Con datos reales de seguimiento (GPS, salud) habría que proteger la identidad y el consentimiento
del jugador, usarlos solo para el fin deportivo declarado y no difundirlos.
""")
    st.dataframe(raw_f, use_container_width=True, height=250)
    st.subheader("Explora con SQL (DuckDB)")
    st.caption("La tabla se llama `partidos` y respeta los filtros de la barra lateral.")
    consulta = st.text_area("Consulta", "SELECT competicion, sede, round(avg(xg), 2) AS xg_medio, "
                            "count(*) AS partidos\nFROM partidos\nGROUP BY ALL\nORDER BY xg_medio DESC", height=110)
    try:
        st.dataframe(sql(consulta, partidos=raw_f), use_container_width=True)
    except Exception as e:
        st.error(f"Error en la consulta: {e}")

# ---------------- 2. Descriptiva ----------------
with tabs[1]:
    st.header("Estadística descriptiva y exploratoria")
    var = st.selectbox("Variable a explorar", NUM, index=NUM.index("xg"))
    consulta_desc = (f"SELECT avg({var}) AS media, median({var}) AS mediana, "
                     f"stddev_samp({var}) AS desv, max({var}) - min({var}) AS rango, "
                     f"quantile_cont({var}, 0.25) AS q1, quantile_cont({var}, 0.75) AS q3 FROM datos")
    q = sql(consulta_desc, datos=df).iloc[0]
    iqr = q.q3 - q.q1
    lo, hi = q.q1 - 1.5 * iqr, q.q3 + 1.5 * iqr
    c = st.columns(5)
    c[0].metric("Media", f"{q.media:.2f}")
    c[1].metric("Mediana", f"{q.mediana:.2f}")
    c[2].metric("Desv. estándar", f"{q.desv:.2f}")
    c[3].metric("Rango", f"{q.rango:.2f}")
    c[4].metric("Cercas Tukey", f"{lo:.1f} / {hi:.1f}")
    with st.expander("Ver la consulta SQL usada"):
        st.code(consulta_desc, language="sql")
    g1, g2 = st.columns(2)
    g1.plotly_chart(px.histogram(df, x=var, nbins=15, color_discrete_sequence=[AZUL],
                                 title=f"Histograma de {var}"), use_container_width=True)
    g2.plotly_chart(px.box(df, y=var, x="sede", color="sede",
                           color_discrete_sequence=[AZUL, GRANA],
                           title=f"Boxplot de {var} por sede"), use_container_width=True)
    # Tukey sobre datos originales (antes del capping)
    rs = raw_f[var].dropna()
    l0, h0 = tukey(rs)
    atip = raw_f[(raw_f[var] < l0) | (raw_f[var] > h0)]
    st.subheader("Valores atípicos (regla de Tukey, datos originales)")
    if atip.empty:
        st.info("Sin atípicos en esta variable.")
    else:
        st.dataframe(atip[["partido", "competicion", "rival_tipo", var]], use_container_width=True)
    st.caption("Interpretación: una media muy por encima de la mediana indica atípicos altos. "
               "Ojo: un 8-0 es una anomalía real del juego (se conserva), "
               "pero 48 tiros o 152 km son errores de captura.")

# ---------------- 3. Limpieza ----------------
with tabs[2]:
    st.header("Preparación y limpieza")
    consulta_nulos = "SELECT " + ", ".join(f"count(*) - count({c}) AS {c}" for c in NUM) + " FROM crudos"
    nulos = sql(consulta_nulos, crudos=raw_f).iloc[0]
    st.write("**Nulos por columna (se imputan con la mediana):**")
    st.dataframe(nulos[nulos > 0].rename("nulos").to_frame().T, use_container_width=True)
    v = st.selectbox("Comparar antes vs. después", ["tiros", "km_recorridos", "posesion", "pases_pct"])
    comp_df = pd.concat([raw_f[[v]].assign(version="Antes"), df[[v]].assign(version="Después")])
    st.plotly_chart(px.box(comp_df, x="version", y=v, color="version",
                           color_discrete_sequence=[GRANA, AZUL]), use_container_width=True)
    a, b = raw_f[v], df[v]
    st.write(f"Media: **{a.mean():.2f} → {b.mean():.2f}** · Desv. estándar: **{a.std():.2f} → {b.std():.2f}**")
    st.markdown("""
- **Imputación por mediana:** robusta a atípicos, no los arrastra como la media.
- **Capping (winsorización) con cercas de Tukey:** se acotan errores de captura sin perder el partido.
- **Estandarización (z-score):** se aplica en el paso de K-means, porque las variables tienen escalas distintas.
""")

# ---------------- 4. Inferencial ----------------
with tabs[3]:
    st.header("Análisis inferencial")
    st.subheader("Prueba t: ¿el descanso corto reduce el peligro (xG)?")
    corte = st.slider("Corte de descanso corto (días)", 3, 6, 4)
    corto = df[df.dias_descanso < corte].xg
    largo = df[df.dias_descanso >= corte].xg
    if len(corto) < 3 or len(largo) < 3:
        st.warning("Algún grupo tiene muy pocos partidos; cambia el corte o los filtros.")
    else:
        st.markdown(f"**H0:** el xG medio es igual con descanso < {corte} días y ≥ {corte} días. "
                    f"**H1:** son diferentes.")
        t, p = stats.ttest_ind(largo, corto, equal_var=False)
        d = largo.mean() - corto.mean()
        va, vb = largo.var(ddof=1) / len(largo), corto.var(ddof=1) / len(corto)
        se = np.sqrt(va + vb)
        gl = (va + vb) ** 2 / (va ** 2 / (len(largo) - 1) + vb ** 2 / (len(corto) - 1))
        ic = (d - stats.t.ppf(.975, gl) * se, d + stats.t.ppf(.975, gl) * se)
        m = st.columns(4)
        m[0].metric("Diferencia de medias", f"{d:.2f}")
        m[1].metric("Estadístico t", f"{t:.2f}")
        m[2].metric("Valor p", f"{p:.4f}")
        m[3].metric("IC 95%", f"[{ic[0]:.2f}, {ic[1]:.2f}]")
        st.plotly_chart(px.box(df.assign(grupo=np.where(df.dias_descanso < corte, "Descanso corto", "Descanso largo")),
                               x="grupo", y="xg", color="grupo",
                               color_discrete_sequence=[GRANA, AZUL]), use_container_width=True)
        st.info("Con p < 0.05 rechazamos H0: hay evidencia de diferencia. El IC indica qué tan grande "
                "puede ser. Se usa la prueba t de Welch (no asume varianzas iguales).")
        st.session_state["inf"] = (d, p, ic, corte)

    st.subheader("Regresión lineal simple: tiros a puerta → goles a favor")
    r = stats.linregress(df.tiros_puerta, df.goles_favor)
    m = st.columns(4)
    m[0].metric("Pearson r", f"{r.rvalue:.2f}")
    m[1].metric("R²", f"{r.rvalue ** 2:.2f}")
    m[2].metric("Pendiente", f"{r.slope:.2f}")
    m[3].metric("Valor p", f"{r.pvalue:.4f}")
    fig = px.scatter(df, x="tiros_puerta", y="goles_favor", color_discrete_sequence=[AZUL],
                     trendline="ols")
    st.plotly_chart(fig, use_container_width=True)
    sw = stats.shapiro(df.goles_favor - (r.intercept + r.slope * df.tiros_puerta))
    st.caption(f"Supuestos: Shapiro-Wilk de residuos p = {sw.pvalue:.3f}. "
               "Limitación: correlación no implica causalidad; los goles son conteos con mucho azar.")
    st.session_state["reg"] = (r.rvalue, r.slope)

# ---------------- 5. K-means ----------------
with tabs[4]:
    st.header("Segmentación de partidos con K-means")
    feats = ["posesion", "tiros", "xg", "pases_pct", "km_recorridos"]
    X = StandardScaler().fit_transform(df[feats])     # z-score
    ks = list(range(2, 8))
    sil = [silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit_predict(X)) for k in ks]
    mejor = ks[int(np.argmax(sil))]
    st.plotly_chart(px.line(x=ks, y=sil, markers=True, labels={"x": "k", "y": "Coeficiente de silueta"},
                            title="Selección de k"), use_container_width=True)
    k = st.slider("Número de segmentos (k)", 2, 7, mejor)
    st.caption(f"El k con mayor silueta es **{mejor}** (silueta = {max(sil):.2f}). Puedes moverlo y comparar.")
    km = KMeans(k, n_init=10, random_state=42).fit(X)
    d5 = df.assign(cluster=km.labels_)
    orden = d5.groupby("cluster").xg.mean().sort_values(ascending=False).index.tolist()
    nombres_base = {0: "Ataque arrollador", 1: "Control equilibrado", 2: "Partido trabado"}
    nom = {}
    for pos, cl in enumerate(orden):
        if pos == 0:
            nom[cl] = "Ataque arrollador"
        elif pos == len(orden) - 1:
            nom[cl] = "Partido trabado"
        else:
            nom[cl] = f"Control equilibrado {pos}" if k > 3 else "Control equilibrado"
    d5["segmento"] = d5.cluster.map(nom)
    st.plotly_chart(px.scatter(d5, x="posesion", y="xg", color="segmento", size="tiros",
                               hover_data=["partido", "rival_tipo"]), use_container_width=True)
    perfil = d5.groupby("segmento")[feats + ["goles_favor", "dias_descanso"]].mean().round(2)
    perfil["partidos"] = d5.segmento.value_counts()
    st.dataframe(perfil, use_container_width=True)
    st.markdown("**Acción sugerida:** *Ataque arrollador* → repetir el once y el plan; "
                "*Control equilibrado* → mejorar el último pase y la finalización; "
                "*Partido trabado* → revisar descanso y rotar frescos para sumar intensidad.")

# ---------------- 6. Conclusión ----------------
with tabs[5]:
    st.header("Conclusión y recomendación")
    if "inf" in st.session_state:
        d, p, ic, corte = st.session_state["inf"]
        st.markdown(f"""
**Hallazgo 1.** Con ≥ {corte} días de descanso el equipo genera **{d:.2f} xG más** por partido
(IC 95%: {ic[0]:.2f} a {ic[1]:.2f}; p = {p:.4f}).
""")
    if "reg" in st.session_state:
        rr, sl = st.session_state["reg"]
        st.markdown(f"**Hallazgo 2.** Cada tiro a puerta adicional se asocia con **{sl:.2f} goles más** (r = {rr:.2f}).")
    st.markdown("""
**Hallazgo 3.** Los partidos se agrupan en perfiles distintos (pestaña 5); los “trabados” coinciden
con menor volumen de tiros y xG.

### Recomendación
1. Cuando el descanso sea corto, **rotar jugadores clave** antes de partidos de menor exigencia para llegar frescos a los decisivos.
2. Trabajar la **puntería** (tiros a puerta), que es lo que más se relaciona con los goles.
3. Usar los segmentos como guía táctica para el plan de cada partido.

*Limitaciones: datos simulados, 60 partidos, correlación ≠ causalidad.*
""")
