# =============================================================
# APP MORAN / LISA - RENIPRESS + SHAPEFILE INEI 2025
# Versión Python Streamlit
# Autor base: Jose Carlos Iquise Pari
# =============================================================

import os
import re
import zipfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import streamlit as st
import folium
from streamlit_folium import st_folium
from branca.colormap import StepColormap
import plotly.express as px
import plotly.graph_objects as go

from esda.moran import Moran, Moran_Local
from libpysal.weights import Queen, Rook, KNN
from scipy.spatial import cKDTree


# -------------------------------------------------------------
# CONFIGURACIÓN
# -------------------------------------------------------------
st.set_page_config(
    page_title="Índice de Moran y LISA",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
        body { background: #f3f6f9; }
        .hero {
            background: linear-gradient(135deg, #0B7285, #15AABF);
            color: white;
            padding: 26px;
            border-radius: 22px;
            box-shadow: 0 10px 28px rgba(11,114,133,0.25);
            margin-top: 5px;
            margin-bottom: 22px;
        }
        .hero h2 { font-weight: 800; margin-top: 0; }
        .hero p { font-size: 15px; opacity: 0.95; }
        .box {
            background: white;
            padding: 18px;
            border-radius: 18px;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
            border: 1px solid #e5e7eb;
            margin-bottom: 16px;
        }
        .metric-card {
            background: white;
            padding: 20px;
            border-radius: 18px;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
            border: 1px solid #e5e7eb;
            min-height: 120px;
        }
        .metric-title { color: #64748b; font-weight: 700; font-size: 14px; }
        .metric-value { color: #0B7285; font-weight: 900; font-size: 34px; }
        .small-note { color: #64748b; font-size: 13px; line-height: 1.45; }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero">
        <h2>Aplicativo para evidenciar el Índice de Moran y LISA</h2>
        <p>Analiza autocorrelación espacial con Moran Global, diagrama de Moran y clústeres LISA.</p>
    </div>
    """,
    unsafe_allow_html=True
)


# -------------------------------------------------------------
# FUNCIONES AUXILIARES
# -------------------------------------------------------------
def normalizar_ubigeo(serie: pd.Series) -> pd.Series:
    s = serie.astype(str).str.replace(r"[^0-9]", "", regex=True)
    s = s.str.zfill(6)
    return s


def guardar_upload(uploaded_file, suffix: str):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.getbuffer())
    tmp.flush()
    tmp.close()
    return tmp.name


@st.cache_data(show_spinner=False)
def leer_csv_flexible(path: str) -> pd.DataFrame:
    with open(path, "rb") as f:
        first = f.readline().decode("utf-8", errors="ignore")
    delim = ";" if ";" in first else ","
    df = pd.read_csv(path, sep=delim, encoding="utf-8", low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    for col in ["UBIGEO", "ubigeo", "IDDIST"]:
        if col in df.columns:
            df[col] = normalizar_ubigeo(df[col])

    return df


@st.cache_data(show_spinner=False)
def leer_mapa_desde_path(path: str, original_name: str | None = None) -> gpd.GeoDataFrame:
    name = original_name or path
    ext = Path(name).suffix.lower().replace(".", "")

    if ext in ["geojson", "json", "gpkg", "shp"]:
        gdf = gpd.read_file(path)

    elif ext == "zip":
        tmpdir = tempfile.mkdtemp(prefix="shape_")
        with zipfile.ZipFile(path, "r") as z:
            z.extractall(tmpdir)
        shp_files = list(Path(tmpdir).rglob("*.shp"))
        if not shp_files:
            raise ValueError("El ZIP no contiene archivo .shp")
        gdf = gpd.read_file(shp_files[0])

    else:
        raise ValueError("Formato de mapa no soportado. Usa GeoJSON, JSON, GPKG o ZIP con Shapefile.")

    gdf.columns = [c.strip() for c in gdf.columns]
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)

    gdf["geometry"] = gdf.geometry.make_valid()

    for col in ["UBIGEO", "ubigeo", "IDDIST"]:
        if col in gdf.columns:
            gdf[col] = normalizar_ubigeo(gdf[col])

    return gdf


def crear_vecinos(gdf_utm: gpd.GeoDataFrame, tipo: str, k: int = 4):
    if tipo == "Queen":
        w = Queen.from_dataframe(gdf_utm, use_index=False)
    elif tipo == "Rook":
        w = Rook.from_dataframe(gdf_utm, use_index=False)
    else:
        w = KNN.from_dataframe(gdf_utm, k=int(k), use_index=False)

    # Reparar islas: si alguna zona no tiene vecino, se conecta con su vecino más cercano.
    islands = list(w.islands)
    if islands:
        cent = gdf_utm.geometry.centroid
        coords = np.column_stack([cent.x, cent.y])
        tree = cKDTree(coords)
        _, idx = tree.query(coords[islands], k=2)
        for pos, island_id in enumerate(islands):
            nearest = int(idx[pos][1])
            w.neighbors[island_id] = [nearest]
            w.weights[island_id] = [1.0]

    w.transform = "R"  # equivalente a style = "W" en spdep
    return w


def interpretar_moran(I: float, p: float) -> str:
    if np.isnan(I) or np.isnan(p):
        return "No se pudo interpretar el resultado por valores faltantes."
    if p < 0.05 and I > 0:
        return "Existe autocorrelación espacial positiva significativa. Las zonas con valores altos tienden a estar cerca de otras zonas con valores altos, y las zonas con valores bajos tienden a agruparse entre sí."
    if p < 0.05 and I < 0:
        return "Existe autocorrelación espacial negativa significativa. Las zonas con valores altos tienden a estar cerca de zonas con valores bajos, generando un patrón disperso."
    return "No existe evidencia estadística suficiente de autocorrelación espacial significativa. El patrón puede aproximarse a una distribución aleatoria."


def elegir_columna_nombre(gdf: gpd.GeoDataFrame, posibles: list[str]) -> str:
    for c in posibles:
        if c in gdf.columns:
            return c
    return ""


def construir_mapa(gdf_4326: gpd.GeoDataFrame, variable: str):
    colores = {
        "HH - Alto Alto": "#d7191c",
        "LL - Bajo Bajo": "#2c7bb6",
        "HL - Alto Bajo": "#fdae61",
        "LH - Bajo Alto": "#1a9850",
        "No significativo": "#bdbdbd",
    }

    centro = gdf_4326.geometry.unary_union.centroid
    m = folium.Map(location=[centro.y, centro.x], zoom_start=5, tiles="CartoDB positron")

    dept_col = elegir_columna_nombre(gdf_4326, ["DEPARTAMEN", "DEPARTAMENTO", "departamento"])
    prov_col = elegir_columna_nombre(gdf_4326, ["PROVINCIA", "provincia"])
    dist_col = elegir_columna_nombre(gdf_4326, ["DISTRITO", "distrito"])

    def style_fn(feature):
        cluster = feature["properties"].get("cluster", "No significativo")
        return {
            "fillColor": colores.get(cluster, "#bdbdbd"),
            "color": "#475569",
            "weight": 0.35,
            "fillOpacity": 0.78,
            "opacity": 1,
        }

    tooltip_fields = []
    tooltip_aliases = []
    for col, alias in [(dept_col, "Departamento"), (prov_col, "Provincia"), (dist_col, "Distrito")]:
        if col:
            tooltip_fields.append(col)
            tooltip_aliases.append(alias)
    tooltip_fields += ["cluster", "valor_analizado", "Ii", "p_val", "z", "wz"]
    tooltip_aliases += ["Cluster", variable, "Ii", "p-value", "Z", "WZ"]

    folium.GeoJson(
        gdf_4326,
        name="Cluster LISA",
        style_function=style_fn,
        highlight_function=lambda x: {"weight": 2, "color": "#0f172a", "fillOpacity": 0.95},
        tooltip=folium.GeoJsonTooltip(fields=tooltip_fields, aliases=tooltip_aliases, localize=True),
    ).add_to(m)

    colormap = StepColormap(
        colors=[colores[k] for k in colores.keys()],
        index=list(range(len(colores) + 1)),
        vmin=0,
        vmax=len(colores),
        caption="Cluster LISA: HH, LL, HL, LH y No significativo",
    )
    colormap.add_to(m)
    folium.LayerControl().add_to(m)
    return m


# -------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("### 1. Mapa espacial")
    usar_mapa_incluido = st.checkbox("Usar shapefile distrital INEI 2025 incluido", value=True)
    mapa_upload = None
    if not usar_mapa_incluido:
        mapa_upload = st.file_uploader("Subir mapa", type=["geojson", "json", "gpkg", "zip"])
    st.caption("Puedes subir un ZIP con .shp, .dbf, .shx y .prj; o usar el shapefile incluido en la carpeta data.")

    st.markdown("---")
    st.markdown("### 2. Dataset")
    usar_datos_incluidos = st.checkbox("Usar RENIPRESS distrital procesado incluido", value=True)
    datos_upload = None
    if not usar_datos_incluidos:
        datos_upload = st.file_uploader("Subir CSV", type=["csv"])
    st.caption("Para Moran por distritos, el CSV debe tener una fila por distrito. La unión recomendada es por UBIGEO.")


# -------------------------------------------------------------
# CARGA DE DATOS
# -------------------------------------------------------------
try:
    if usar_mapa_incluido:
        ruta_mapa = "data/Limite_Distrital_INEI_2025_CPV.zip"
        if not os.path.exists(ruta_mapa):
            st.error("No se encontró el shapefile incluido. Verifica: data/Limite_Distrital_INEI_2025_CPV.zip")
            st.stop()
        mapa = leer_mapa_desde_path(ruta_mapa, "Limite_Distrital_INEI_2025_CPV.zip")
    else:
        if mapa_upload is None:
            st.info("Sube un mapa para continuar.")
            st.stop()
        path_mapa = guardar_upload(mapa_upload, Path(mapa_upload.name).suffix)
        mapa = leer_mapa_desde_path(path_mapa, mapa_upload.name)

    if usar_datos_incluidos:
        ruta_datos = "data/RENIPRESS_distrital.csv"
        if not os.path.exists(ruta_datos):
            st.error("No se encontró el CSV incluido. Verifica: data/RENIPRESS_distrital.csv")
            st.stop()
        datos = leer_csv_flexible(ruta_datos)
    else:
        if datos_upload is None:
            st.info("Sube un CSV para continuar.")
            st.stop()
        path_datos = guardar_upload(datos_upload, ".csv")
        datos = leer_csv_flexible(path_datos)

except Exception as e:
    st.error(f"Error cargando archivos: {e}")
    st.stop()


# -------------------------------------------------------------
# CONTROLES DE UNIÓN Y ANÁLISIS
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("---")
    st.markdown("### 3. Unir y analizar")

    campos_mapa = [c for c in mapa.columns if c != "geometry"]
    campos_csv = list(datos.columns)

    default_mapa = "UBIGEO" if "UBIGEO" in campos_mapa else ("IDDIST" if "IDDIST" in campos_mapa else campos_mapa[0])
    default_csv = "UBIGEO" if "UBIGEO" in campos_csv else ("ubigeo" if "ubigeo" in campos_csv else campos_csv[0])

    campo_mapa = st.selectbox("Campo del mapa para unir", campos_mapa, index=campos_mapa.index(default_mapa))
    campo_datos = st.selectbox("Campo del CSV para unir", campos_csv, index=campos_csv.index(default_csv))

    vars_num = datos.select_dtypes(include=[np.number]).columns.tolist()
    for col in datos.columns:
        if col not in vars_num:
            converted = pd.to_numeric(datos[col], errors="coerce")
            if converted.notna().sum() > 0 and col not in [campo_datos, campo_mapa]:
                datos[col] = converted
                vars_num.append(col)

    if not vars_num:
        st.error("Tu CSV no tiene variables numéricas.")
        st.stop()

    preferidas = ["densidad_activa", "densidad_ipress", "active_ipress", "n_ipress"]
    variable_default = next((v for v in preferidas if v in vars_num), vars_num[0])
    variable = st.selectbox("Variable numérica", vars_num, index=vars_num.index(variable_default))

    tipo_pesos = st.selectbox("Matriz de pesos espaciales", ["Queen", "Rook", "KNN"], index=0)
    k_vecinos = 4
    if tipo_pesos == "KNN":
        k_vecinos = st.number_input("Vecinos K", min_value=1, max_value=20, value=4, step=1)

    permutations = st.selectbox("Permutaciones para p-value LISA", [99, 199, 499, 999], index=1)
    calcular = st.button("Calcular Moran y LISA", type="primary", use_container_width=True)


# -------------------------------------------------------------
# PANTALLAS
# -------------------------------------------------------------
tab_inicio, tab_mapa, tab_global, tab_scatter, tab_lisa, tab_datos, tab_interp = st.tabs(
    ["Inicio", "Mapa LISA", "Moran Global", "Scatterplot Moran", "Tabla LISA", "Datos", "Interpretación"]
)

with tab_inicio:
    st.markdown(
        """
        <div class="box">
        <h3>Uso recomendado</h3>
        <ol>
            <li>Deja marcado: usar shapefile distrital INEI 2025 incluido.</li>
            <li>Deja marcado: usar RENIPRESS distrital procesado incluido.</li>
            <li>Campo del mapa: <b>UBIGEO</b>.</li>
            <li>Campo del CSV: <b>UBIGEO</b>.</li>
            <li>Variable recomendada: <b>densidad_activa</b> o <b>densidad_ipress</b>.</li>
            <li>Matriz recomendada: <b>Queen</b>.</li>
            <li>Presiona <b>Calcular Moran y LISA</b>.</li>
        </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

if calcular:
    try:
        with st.spinner("Calculando Moran Global y LISA..."):
            mapa2 = mapa.copy()
            datos2 = datos.copy()

            mapa2[campo_mapa] = mapa2[campo_mapa].astype(str).str.replace(r"[^0-9A-Za-z]", "", regex=True)
            datos2[campo_datos] = datos2[campo_datos].astype(str).str.replace(r"[^0-9A-Za-z]", "", regex=True)

            if mapa2[campo_mapa].str.match(r"^[0-9]+$").all():
                mapa2[campo_mapa] = mapa2[campo_mapa].str.zfill(6)
            if datos2[campo_datos].str.match(r"^[0-9]+$").all():
                datos2[campo_datos] = datos2[campo_datos].str.zfill(6)

            datos2 = datos2.drop_duplicates(subset=[campo_datos])
            gdf = mapa2.merge(datos2, left_on=campo_mapa, right_on=campo_datos, how="left")

            gdf[variable] = pd.to_numeric(gdf[variable], errors="coerce")
            gdf = gdf[np.isfinite(gdf[variable])].copy()

            if len(gdf) < 4:
                st.error("Se necesitan al menos 4 unidades espaciales con datos válidos.")
                st.stop()
            if gdf[variable].nunique() <= 1:
                st.error("La variable seleccionada no puede tener un solo valor constante.")
                st.stop()

            gdf = gdf.set_geometry("geometry")
            gdf_utm = gdf.to_crs(epsg=32719)

            y = gdf_utm[variable].astype(float).to_numpy()
            w = crear_vecinos(gdf_utm, tipo_pesos, int(k_vecinos))

            moran = Moran(y, w, permutations=999)
            lisa = Moran_Local(y, w, permutations=int(permutations))

            z = (y - np.mean(y)) / np.std(y, ddof=0)
            wz = np.array(w.sparse @ z).ravel()

            gdf_utm["valor_analizado"] = y
            gdf_utm["z"] = z
            gdf_utm["wz"] = wz
            gdf_utm["Ii"] = lisa.Is
            gdf_utm["p_val"] = lisa.p_sim

            conditions = [
                gdf_utm["p_val"] >= 0.05,
                (gdf_utm["z"] > 0) & (gdf_utm["wz"] > 0),
                (gdf_utm["z"] < 0) & (gdf_utm["wz"] < 0),
                (gdf_utm["z"] > 0) & (gdf_utm["wz"] < 0),
                (gdf_utm["z"] < 0) & (gdf_utm["wz"] > 0),
            ]
            choices = [
                "No significativo",
                "HH - Alto Alto",
                "LL - Bajo Bajo",
                "HL - Alto Bajo",
                "LH - Bajo Alto",
            ]
            gdf_utm["cluster"] = np.select(conditions, choices, default="No significativo")

            st.session_state["resultados"] = {
                "gdf": gdf_utm.to_crs(epsg=4326),
                "moran_I": float(moran.I),
                "moran_p": float(moran.p_sim),
                "moran_EI": float(moran.EI),
                "variable": variable,
                "tipo_pesos": tipo_pesos,
                "z": z,
                "wz": wz,
            }
    except Exception as e:
        st.error(f"Error en el cálculo: {e}")

res = st.session_state.get("resultados")

if res:
    gdf_res = res["gdf"].copy()

    with tab_mapa:
        st_folium(construir_mapa(gdf_res, res["variable"]), width=None, height=650)

    with tab_global:
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"<div class='metric-card'><div class='metric-title'>Moran I</div><div class='metric-value'>{res['moran_I']:.4f}</div></div>", unsafe_allow_html=True)
        c2.markdown(f"<div class='metric-card'><div class='metric-title'>p-value</div><div class='metric-value'>{res['moran_p']:.6f}</div></div>", unsafe_allow_html=True)
        c3.markdown(f"<div class='metric-card'><div class='metric-title'>Matriz espacial</div><div class='metric-value'>{res['tipo_pesos']}</div></div>", unsafe_allow_html=True)
        st.markdown("### Resultado completo del test")
        st.code(f"Moran I statistic: {res['moran_I']:.8f}\nExpected I: {res['moran_EI']:.8f}\np-value permutation: {res['moran_p']:.8f}")

    with tab_scatter:
        df_plot = pd.DataFrame({"z": res["z"], "wz": res["wz"]})
        fig = px.scatter(df_plot, x="z", y="wz", title=f"Diagrama de dispersión de Moran - Variable: {res['variable']}")
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.add_vline(x=0, line_dash="dash", line_color="gray")
        fig.add_trace(go.Scatter(x=df_plot["z"], y=np.poly1d(np.polyfit(df_plot["z"], df_plot["wz"], 1))(df_plot["z"]), mode="lines", name="Tendencia"))
        fig.update_layout(height=560, xaxis_title="Variable estandarizada (z)", yaxis_title="Rezago espacial Wz")
        st.plotly_chart(fig, use_container_width=True)

    with tab_lisa:
        cols = [
            "UBIGEO", "IDDIST", "DEPARTAMEN", "DEPARTAMENTO", "PROVINCIA", "DISTRITO",
            "departamento", "provincia", "distrito", "valor_analizado", "Ii", "p_val", "z", "wz", "cluster"
        ]
        tabla = gdf_res.drop(columns="geometry")
        tabla = tabla[[c for c in cols if c in tabla.columns]]
        st.dataframe(tabla, use_container_width=True, height=520)
        st.download_button(
            "Descargar resultados CSV",
            data=tabla.to_csv(index=False).encode("utf-8"),
            file_name="resultados_moran_lisa.csv",
            mime="text/csv",
        )

    with tab_interp:
        st.markdown("### Interpretación automática")
        st.write(f"**Variable analizada:** {res['variable']}")
        st.write(f"**Moran Global I:** {res['moran_I']:.4f}")
        st.write(f"**p-value:** {res['moran_p']:.6f}")
        st.write(interpretar_moran(res["moran_I"], res["moran_p"]))
        st.markdown("### Resumen de clústeres LISA")
        conteo = gdf_res.drop(columns="geometry")["cluster"].value_counts().reset_index()
        conteo.columns = ["Cluster", "Cantidad"]
        st.dataframe(conteo, use_container_width=True)
        st.markdown("""
        **HH:** zonas con valores altos rodeadas de valores altos.  
        **LL:** zonas con valores bajos rodeadas de valores bajos.  
        **HL:** valor alto rodeado de valores bajos.  
        **LH:** valor bajo rodeado de valores altos.
        """)

else:
    with tab_mapa:
        st.info("Configura los campos y presiona Calcular Moran y LISA.")
    with tab_global:
        st.info("Aún no hay resultados.")
    with tab_scatter:
        st.info("Aún no hay resultados.")
    with tab_lisa:
        st.info("Aún no hay resultados.")
    with tab_interp:
        st.info("Aún no hay resultados.")

with tab_datos:
    st.dataframe(datos, use_container_width=True, height=560)
