# PIPA Hostel — Motor de Clasificación y Triaje Operativo (PE2)

Prototipo funcional en Python para la gestión automatizada de consultas entrantes por WhatsApp de **Pipa Panorama Flats & Apartamentos** (Pipa, Brasil), desarrollado como parte de la **Pre-Entrega 2** del curso *Forward Deployed Engineer*.

## 1. Problema y Alcance

En la operación diaria del alojamiento (10 tipologías de unidades, atención en español, portugués e inglés), la recepción responde manualmente consultas repetitivas y cruza reglas operativas, disponibilidad y suplementos caso por caso.

Este motor implementa la capa central de estructuración y triaje (**Human-in-the-Loop**):
* Clasifica la intención de cada consulta mediante un esquema cerrado (`CategoriaConsulta`).
* Resume la solicitud del huésped y sugiere la acción siguiente usando únicamente la ficha oficial del alojamiento.
* Activa una bandera obligatoria de revisión humana (`requiere_intervencion_humana = True`) ante ambigüedades, grupos grandes (`>4` habitaciones), mascotas, cambios/reclamos o confirmaciones sensibles.
* Registra telemetría por ejecución: latencia en segundos, tokens de entrada/salida y costo estimado en USD.

## 2. Estructura del Repositorio

```text
fde-pipa-hostel/
├── src/
│   └── motor.py          # Esquemas Pydantic (entrada/salida), llamada a gpt-4o-mini y benchmark
├── .env.example          # Plantilla de variables de entorno
├── .gitignore            # Exclusión de .venv, .env y archivos temporales
├── requirements.txt      # Dependencias del proyecto (openai, pydantic, python-dotenv)
└── README.md             # Documentación del proyecto
```

## 3. Esquemas Pydantic (`src/motor.py`)

* **Entrada (`ConsultaHuespedInput`):**
  * `mensaje` (`str`, obligatorio, `min_length=1`): texto original enviado por el huésped.
  * `canal` (`Literal["whatsapp"]`, default `"whatsapp"`): canal de origen.
  * `idioma_sugerido` (`Optional[Literal["es", "pt", "en", "auto"]]`, default `"auto"`): idioma esperado o detección automática.
* **Salida (`RespuestaOperativa`):**
  * `categoria` (`Literal["cotizacion_reserva", "disponibilidad", "reglas_horarios", "excepcion_humana", "otra"]`): categoría principal.
  * `resumen` (`str`): síntesis breve y clara de la solicitud.
  * `requiere_intervencion_humana` (`bool`): indica si el caso requiere validación/respuesta de un operador humano.
  * `accion_siguiente` (`str`): borrador de respuesta o próximo paso operativo sugerido.

## 4. Instalación y Ejecución Local

### Requisitos previos
* Python 3.11 o superior.
* Una clave de API válida de OpenAI (`OPENAI_API_KEY`).

### Pasos en Windows (PowerShell)

```powershell
# 1. Crear y activar entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Configurar variables de entorno
Copy-Item .env.example .env
# Editar .env y completar OPENAI_API_KEY=sk-...

# 4. Ejecutar el motor y las 5 consultas de benchmarking
python src\motor.py
```

## 5. Resultados del Benchmark (5 Consultas)

Ejecución realizada con el modelo `gpt-4o-mini` sobre un set controlado de 5 consultas (3 estándar, 1 ambigua y 1 fuera de tema):

| # | Tipo | Categoría detectada | HITL | Latencia (s) | Tokens In | Tokens Out | Costo (USD) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `estandar_1` | `reglas_horarios` | `False` | 6.207 | 554 | 71 | 0.000126 |
| 2 | `estandar_2` | `otra` | `False` | 2.015 | 557 | 66 | 0.000123 |
| 3 | `estandar_3` | `cotizacion_reserva` | `False` | 2.078 | 561 | 74 | 0.000129 |
| 4 | `ambigua_1` | `reglas_horarios` | `True` | 2.071 | 557 | 68 | 0.000124 |
| 5 | `fuera_de_tema_1` | `otra` | `False` | 2.076 | 559 | 83 | 0.000134 |
| **Total** | **5 consultas** | — | **1 True / 4 False** | **14.447 s** | **2,788** | **362** | **0.000636** |

## 6. Versionado (Tag `pe2`)

```powershell
git add README.md src/motor.py
git commit -m "docs(pe2): agrega README y actualiza motor para Pre-Entrega 2"
git push origin main
git tag -a pe2 -m "Pre-entrega 2: Pydantic y Motor LLM"
git push origin pe2
```