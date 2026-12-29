# Pipeline MLOps — Predicción de precios inmobiliarios

Pipeline de datos y machine learning para estimar el precio de venta de viviendas en Ames, Iowa. El repositorio cubre ingesta a PostgreSQL, validación, entrenamiento con seguimiento de experimentos, conversión a ONNX y una API FastAPI con interfaz web.

**Asignatura:** Gestión de Datos para IA (ITY1101) — DuocUC  
**Dataset:** Ames Housing (`database/AmesHousing.csv`: 2930 filas, 82 columnas; precios de venta entre 12 789 y 755 000 USD)

## Resumen

| | |
|---|---|
| **Problema** | Regresión del precio de venta (`saleprice`) a partir de atributos de la propiedad |
| **Modelo publicado** | Gradient Boosting (`models/metadata.json`) |
| **Métricas reportadas** | R² = 0.8784 · MAE = 16 615 USD · RMSE = 24 653 USD |
| **Servicio** | FastAPI; runtime ONNX con respaldo a scikit-learn (`model.joblib`) |
| **Demo** | [https://entorno-para-soluciones-de-datos-e-ia.onrender.com/](https://entorno-para-soluciones-de-datos-e-ia.onrender.com/) |
| **Swagger** | [demo `/docs`](https://entorno-para-soluciones-de-datos-e-ia.onrender.com/docs) · local: `http://localhost:8000/docs` |

Las métricas anteriores son las guardadas en `models/metadata.json` y las que expone `GET /model/info`. El umbral de calidad del entrenamiento es R² ≥ 0.85 (`R2_MIN_THRESHOLD`).

### Stack tecnológico

| Área | Tecnología |
|------|------------|
| Lenguaje | Python (imagen Docker: 3.12; CI declara 3.10, 3.11 y 3.12) |
| API | FastAPI, Pydantic, Uvicorn |
| Datos | PostgreSQL 15, SQLAlchemy, pandas |
| Modelo | scikit-learn (regresión lineal, Random Forest, Gradient Boosting) |
| Experimentos | MLflow con SQLite |
| Inferencia | ONNX Runtime (`skl2onnx` + `onnxruntime`) |
| Calidad de datos | Pandera; detección de outliers y duplicados |
| Drift | PSI y Kolmogorov-Smirnov; Evidently como enriquecimiento opcional |
| Observabilidad | structlog (JSON) |
| Configuración | Pydantic Settings y `.env` |
| Contenedores | Docker y Docker Compose |
| CI/CD | GitHub Actions (`.github/workflows/ci.yml`, `.github/workflows/cd.yml`) |
| Calidad de código | Ruff, Pytest |

### Enlaces

- Repositorio: [github.com/risaavedraf/Entorno-para-soluciones-de-datos-e-IA](https://github.com/risaavedraf/Entorno-para-soluciones-de-datos-e-IA)
- Demo en Render: [entorno-para-soluciones-de-datos-e-ia.onrender.com](https://entorno-para-soluciones-de-datos-e-ia.onrender.com/)
- Estado de CI: [Actions — CI Pipeline](https://github.com/risaavedraf/Entorno-para-soluciones-de-datos-e-IA/actions/workflows/ci.yml)

[![CI Pipeline](https://github.com/risaavedraf/Entorno-para-soluciones-de-datos-e-IA/actions/workflows/ci.yml/badge.svg)](https://github.com/risaavedraf/Entorno-para-soluciones-de-datos-e-IA/actions/workflows/ci.yml)

Los workflows `CI Pipeline` y `CD - Deploy to Render` están en `.github/workflows/` y GitHub los lista como activos. El badge de CI muestra el último resultado publicado. Al revisar el repositorio, el listado público de Actions no mostraba ejecuciones y el badge figuraba como `no status`. Esta sección describe lo que declaran esos archivos.

---

## Arquitectura

```mermaid
graph TD
    A[Dataset CSV] -->|pipeline/ingesta.py| B[PostgreSQL]
    B -->|vista vw_properties_clean| C[pipeline/limpieza.py]
    C -->|Pandera| D{Validación}
    D -->|válido| E[Features]
    D -->|inválido| X[Se detiene la limpieza]
    E -->|pipeline/entrenamiento.py| F[MLflow]
    F -->|R² ≥ 0.85| G[model.joblib + metadata.json]
    G -->|pipeline/conversion.py| H[model.onnx]
    H -->|ModelManager| I[FastAPI /predict]
    I -->|structlog| J[Logs JSON]
    K[CSV/Parquet de referencia y actual] -->|pipeline/drift.py| L[Reporte PSI/KS]
```

Flujo de datos:

```
CSV → PostgreSQL → vista SQL → validación → features → entrenamiento → ONNX → API
```

La detección de drift es un paso aparte: `python -m pipeline.run drift --reference ... --current ...`.

---

## Estructura del proyecto

```
/
├── app/                      # API FastAPI
│   ├── main.py               # /, /api, /health, /model/info, /predict, /docs
│   ├── config.py             # Settings desde variables de entorno
│   ├── dependencies.py       # ModelManager (ONNX y respaldo sklearn)
│   └── logging_config.py     # Logs JSON con structlog
├── pipeline/                 # Pasos del pipeline
│   ├── ingesta.py            # CSV → PostgreSQL
│   ├── validacion.py         # Pandera, outliers, duplicados
│   ├── limpieza.py           # Features y one-hot de neighborhood
│   ├── entrenamiento.py      # Tres modelos, MLflow y gate de R²
│   ├── conversion.py         # sklearn → ONNX
│   ├── drift.py              # PSI + KS
│   └── run.py                # CLI: python -m pipeline.run {paso}
├── scripts/                  # Wrappers de ingesta, limpieza y entrenamiento
├── tests/                    # Pytest: unit, integration, model_validation, data_quality
├── database/
│   ├── schema.sql            # Tabla properties_raw y vista vw_properties_clean
│   └── AmesHousing.csv
├── models/
│   ├── model.joblib
│   ├── model.onnx
│   ├── metadata.json
│   └── model_onnx_metadata.json
├── static/index.html         # Interfaz web servida en /
├── docs/                     # Diseño, planificación y notas MLOps
├── .github/workflows/
│   ├── ci.yml
│   └── cd.yml
├── dockerfile
├── docker-compose.yml        # PostgreSQL + pgAdmin (desarrollo)
├── docker-compose.prod.yml   # PostgreSQL + API
├── requirements.txt
├── ruff.toml
└── .env.example
```

Los artefactos `models/model.joblib`, `models/model.onnx` y `models/metadata.json` están versionados para que la API pueda arrancar sin reentrenar.

---

## Pipeline

```bash
python -m pipeline.run full
```

Pasos individuales:

```bash
python -m pipeline.run ingest      # CSV → PostgreSQL
python -m pipeline.run validate    # Ejecuta la limpieza, que incluye la validación Pandera
python -m pipeline.run clean       # Lee la vista SQL, valida y genera features
python -m pipeline.run train       # Entrena, registra en MLflow y guarda el modelo
python -m pipeline.run convert     # Convierte model.joblib a model.onnx
python -m pipeline.run drift --reference REF.csv --current CUR.csv
```

`full` ejecuta ingest, clean, train y convert. El paso `drift` solo corre dentro de `full` si se pasan `--reference` y `--current`. `ingest`, `validate` y `clean` necesitan PostgreSQL y `DATABASE_URL`.

### 1. Ingesta

- Lee `database/AmesHousing.csv`
- Normaliza nombres de columnas
- Conserva 36 columnas seleccionadas y las carga en `properties_raw`
- Recrea la vista `vw_properties_clean`
- Si MLflow está disponible, registra estadísticas de filas, columnas y nulos

### 2. Limpieza SQL

La vista `vw_properties_clean` (`database/schema.sql`) deja nulos de sótano, garage y frente de lote en 0, y filtra:

- `saleprice > 0`
- `gr_liv_area < 4000`
- `saleprice < 500000`

### 3. Validación en Python

`pipeline/limpieza.py` llama a `validate_dataframe` antes de crear features. Si Pandera está instalado, valida tipos, nulabilidad y `saleprice > 0`. Si la validación falla, la limpieza se detiene.

`pipeline/validacion.py` también expone:

- `detect_duplicates`: filas exactamente repetidas
- `detect_outliers`: Z-score (`|z| > 3`, o Z modificado si hay menos de 10 filas) e IQR (`1.5 × IQR`)

Los reportes de outliers y duplicados son informativos: no eliminan filas.

### 4. Variables derivadas

| Feature | Cálculo |
|---------|---------|
| `ratio_area_banos` | `gr_liv_area / (full_bath + 1)` |
| `area_por_habitacion` | `gr_liv_area / (bedroom_abvgr + 1)` |
| `tiene_sotano` | `1` si `total_bsmt_sf > 0` |
| `tiene_garage` | `1` si `garage_cars > 0` |
| `nbh_*` | One-hot de `neighborhood` con `drop_first=True` |

La misma función `create_features()` se usa en entrenamiento y en `/predict`.

### 5. Entrenamiento

- Lee `data/processed/X.csv` y `y.csv` si existen; si no, consulta `vw_properties_clean`
- Parte train/test 80/20 con `random_state=42`
- Entrena Linear Regression, Random Forest y Gradient Boosting
- Elige el modelo con mayor R² en test
- Si R² < 0.85, lanza error y no persiste el modelo
- Registra parámetros, métricas y el modelo en MLflow (`sqlite:///mlflow.db` por defecto)
- Intenta registrar el modelo en MLflow Model Registry
- Guarda `models/model.joblib` y `models/metadata.json`

El modelo publicado en el repositorio es **Gradient Boosting**, con las métricas de la sección Resumen.

### 6. Conversión a ONNX

`pipeline/conversion.py` convierte el pipeline de sklearn a `models/model.onnx` y escribe `models/model_onnx_metadata.json`. Ese archivo registra `sklearn_version: 1.8.0`.

---

## Servicio del modelo

`ModelManager` intenta cargar `models/model.onnx` y, si falla, usa `models/model.joblib`.

`POST /predict` aplica el mismo feature engineering, alinea columnas con las del modelo y devuelve precio, nombre del modelo, R² de metadata, versión y runtime.

La demo pública y un arranque local con los artefactos del repo respondieron con `runtime_type: onnx` y `model_version: Gradient Boosting`.

---

## Detección de drift

`pipeline/drift.py` compara columnas numéricas compartidas:

| Métrica | Criterio en código |
|---------|--------------------|
| PSI | `> 0.25` marca la feature |
| KS | p-value `< 0.05` marca la feature |
| Dataset | drift si la proporción de features marcadas es `≥ DRIFT_THRESHOLD` (0.1 por defecto) |

El reporte JSON se guarda en `reports/`. Evidently se intenta como enriquecimiento; si falla, el reporte PSI/KS igual se genera.

```bash
python -m pipeline.run drift \
  --reference referencia.csv \
  --current actual.csv
```

---

## Logs estructurados

Al arrancar, la API configura structlog con salida JSON. Un evento de predicción incluye `request_id`, `latency_ms`, `model_version` y `runtime_type`.

---

## Ejecución local

### Requisitos

- Python 3.10 o superior (la imagen Docker usa 3.12)
- Docker con el plugin Compose, para PostgreSQL
- Git

### 1. Clonar e instalar

```bash
git clone https://github.com/risaavedraf/Entorno-para-soluciones-de-datos-e-IA.git
cd Entorno-para-soluciones-de-datos-e-IA
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` no fija versiones. Los modelos del repositorio se serializaron con **scikit-learn 1.8.0** (`models/model_onnx_metadata.json`). Una instalación que resuelva scikit-learn 1.10 no pudo cargar `model.joblib` (`No module named '_loss'`). Si la API no arranca, instala esa versión:

```bash
pip install 'scikit-learn==1.8.0'
```

### 2. Variables de entorno

```bash
cp .env.example .env
```

Sin `.env`, `DATABASE_URL` por defecto es `postgresql://user:pass@localhost:5432/dbname`, que no coincide con Compose. `.env.example` define:

```
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/housing_db
```

### 3. PostgreSQL

```bash
docker compose up -d
```

Compose publica PostgreSQL en `localhost:5432` y pgAdmin en `localhost:5050` (credenciales de `.env.example`: `admin@housing.com` / `admin`). El schema se monta en el init de Postgres.

### 4. Pipeline (opcional si solo quieres servir los modelos ya incluidos)

```bash
python -m pipeline.run full
```

### 5. API

Los modelos ya están en `models/`, así que la API puede levantarse sin reentrenar:

```bash
python -m uvicorn app.main:app --reload
```

- Interfaz: [http://localhost:8000/](http://localhost:8000/)
- Swagger: [http://localhost:8000/docs](http://localhost:8000/docs)

### 6. Probar `/predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "overall_qual": 7,
    "gr_liv_area": 1500,
    "total_bsmt_sf": 800,
    "full_bath": 2,
    "bedroom_abvgr": 3,
    "garage_cars": 2,
    "garage_area": 500,
    "lot_frontage": 60,
    "neighborhood": "NAmes"
  }'
```

Respuesta obtenida con los artefactos actuales del repositorio:

```json
{
  "precio_predicho": 159178.55,
  "precio_formateado": "$159,179 USD",
  "modelo_usado": "Gradient Boosting",
  "confianza_r2": 0.8784348271449818,
  "model_version": "Gradient Boosting",
  "runtime_type": "onnx"
}
```

`overall_qual` y `neighborhood` son obligatorios. El resto de campos numéricos tiene default 0.

### Docker de la API

```bash
docker build -t housing-api -f dockerfile .
docker compose -f docker-compose.prod.yml up --build
```

`docker-compose.prod.yml` exige `POSTGRES_PASSWORD`.

---

## Endpoints

| Ruta | Método | Descripción |
|------|--------|-------------|
| `/` | GET | Interfaz HTML (`static/index.html`) |
| `/api` | GET | JSON con estado, modelo y catálogo de rutas |
| `/health` | GET | `status`, `modelo_cargado`, `model_loaded`, `model_version`, `runtime_type` |
| `/model/info` | GET | Metadata del modelo (métricas, features, runtime) |
| `/predict` | POST | Predicción de precio |
| `/docs` | GET | Swagger UI |
| `/openapi.json` | GET | Esquema OpenAPI |
| `/static` | GET | Archivos estáticos |

`GET /health` con modelo cargado:

```json
{
  "status": "ok",
  "modelo_cargado": true,
  "model_loaded": true,
  "model_version": "Gradient Boosting",
  "runtime_type": "onnx"
}
```

Si el modelo no carga, `/health` responde `status: degraded` y `/predict` responde 503.

---

## Pruebas

La suite tiene **67 tests** en `tests/`. En una ejecución local con Python 3.12 y las dependencias de `requirements.txt` pasaron los 67. Algunos tests de ONNX se omiten si faltan `skl2onnx` u `onnxruntime`. El workflow de CI ejecuta la misma suite en Python 3.10, 3.11 y 3.12.

```bash
python -m pytest tests/ -v
python -m pytest tests/unit/ -v
python -m pytest tests/integration/ -v
python -m pytest tests/model_validation/ -v
python -m pytest tests/data_quality/ -v
```

`pytest-cov` no está en `requirements.txt`; el comando de cobertura requiere instalarlo aparte.

| Carpeta / archivo | Qué cubre |
|-------------------|-----------|
| `tests/unit/` | Validación, features, conversión ONNX |
| `tests/integration/` | API con runtime sklearn/ONNX |
| `tests/model_validation/` | Gate de R² sobre metadata |
| `tests/data_quality/` | Contrato de schema |
| `tests/test_api.py` | Endpoints FastAPI |
| `tests/test_pipeline_phase2.py` | Módulos del pipeline |
| `tests/test_mlops_foundation_phase1.py` | Dependencias, config, Dockerfile |
| `tests/test_cicd_phase5.py` | Contenido de los workflows y del Dockerfile |

---

## Estilo de código

```bash
python -m ruff check app/ pipeline/ scripts/ tests/
python -m ruff format --check app/ pipeline/ scripts/ tests/
python -m ruff check app/ pipeline/ scripts/ tests/ --fix
```

---

## CI/CD

### CI (`.github/workflows/ci.yml`)

Declarado para `push` y `pull_request` sobre `main`:

1. **Tests** en Python 3.10, 3.11 y 3.12: importa módulos de validación, lee R² de `models/metadata.json` (acepta `r2_score` o `r2`) y exige `≥ 0.85`, comprueba que `pipeline.conversion` se pueda importar, y ejecuta `pytest tests/`
2. **Linting**: `ruff check` y `ruff format --check`
3. **Build**: importa `app.main`. El paso `docker build` está en el YAML con `if: false`, así que **no se ejecuta**

### CD (`.github/workflows/cd.yml`)

Declarado para `push` a `main` y `workflow_dispatch`:

1. Job `test` en Python 3.12: instala dependencias, `ruff check .`, `pytest tests/` y el mismo gate de R²
2. Job `deploy`: `curl -X POST` al secreto `RENDER_DEPLOY_HOOK`

Para que el deploy dispare, el secreto tiene que existir en GitHub. El workflow no comprueba que el hook responda.

Configuración prevista del secreto:

1. Render Dashboard → servicio → Settings → Deploy Hook
2. GitHub → Settings → Secrets and variables → Actions → `RENDER_DEPLOY_HOOK`

---

## Resultados del modelo

Valores en `models/metadata.json` (también servidos por la demo):

| Modelo | R² | MAE | RMSE |
|--------|-----|-----|------|
| Gradient Boosting | 0.8784 | 16 615 USD | 24 653 USD |

El entrenamiento compara tres algoritmos y guarda en `metadata.json` solo las métricas del ganador.

Features del modelo publicado: `overall_qual`, `year_built`, `gr_liv_area`, `total_bsmt_sf`, `full_bath`, `bedroom_abvgr`, `garage_cars`, `garage_area`, `lot_frontage`, las cuatro features derivadas y las columnas `nbh_*`.

`POST /predict` no recibe `year_built`. El serving completa columnas faltantes con 0 al alinear features.

---

## Despliegue

La API declara como servidor de producción:

[https://entorno-para-soluciones-de-datos-e-ia.onrender.com/](https://entorno-para-soluciones-de-datos-e-ia.onrender.com/)

Comprobado al actualizar esta documentación: `/`, `/health`, `/docs`, `/api`, `/model/info` y `/predict` respondieron HTTP 200. Un chequeo previo había agotado el tiempo de espera; en planes gratuitos de Render el servicio puede tardar en despertar.

---

## Documentación de referencia

- [Diseño técnico](docs/diseno_tecnico.md)
- [Planificación](docs/planificacion.md)
- [MLOps Portfolio Best Practices](docs/MLOps_Portfolio_Best_Practices.md)
- [Advanced MLOps — Production-Grade Strategies](docs/Advanced_MLOps_Production_Grade_Extension.md)
