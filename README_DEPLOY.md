# Despliegue del aplicativo Moran/LISA en Python + Streamlit

## Estructura recomendada

```
App_Moran_Python/
├── app.py
├── requirements.txt
├── packages.txt
└── data/
    ├── Limite_Distrital_INEI_2025_CPV.zip
    └── RENIPRESS_distrital.csv
```

## Ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Subir a GitHub

1. Crea un repositorio en GitHub.
2. Sube `app.py`, `requirements.txt`, `packages.txt` y la carpeta `data`.
3. Entra a https://share.streamlit.io o Streamlit Community Cloud.
4. Elige tu repo, rama y archivo principal: `app.py`.
5. Click en Deploy.

## Nota

Si el shapefile ZIP pesa demasiado para GitHub, usa Git LFS o deja desmarcada la opción de datos incluidos para que el usuario suba el ZIP desde la interfaz.
