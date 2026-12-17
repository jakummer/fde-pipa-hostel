# Pipa Panorama Flats & Apartamentos — Asistente Inteligente de Reservas

Repositorio del proyecto desarrollado para las Pre-Entregas del curso **FDE** (`jakummer/fde-pipa-hostel`), aplicado al caso de gestión de reservas y consultas de **Pipa Panorama Flats & Apartamentos** (Pipa, Brasil).

---

## Evolución del proyecto

| Entrega | Tag Git | Resumen |
| :--- | :--- | :--- |
| **PE2** | `pe2` | Motor base de asistencia y primera versión del flujo de atención. |
| **PE3** | `pe3` | Pipeline **RAG híbrido** con **ChromaDB**, **BM25** y control de **permisos por rol**. |
| **PE4** | `pe4` | **Agente con LangGraph**, servidor **MCP** propio (`FastMCP`), persistencia en **SQLite** y **aprobación humana** (`interrupt` / `Command`). |

---

## Pre-Entrega 2 (PE2): Base del motor de atención

* Implementación inicial del motor conversacional para consultas de **Pipa Panorama Flats & Apartamentos**.
* Primera documentación y estructura base del repositorio.

---

## Pre-Entrega 3 (PE3): Pipeline RAG Híbrido con Permisos por Rol

Implementación de un sistema de recuperación y generación aumentada (**RAG**) para responder consultas sobre políticas, servicios y operación del alojamiento:

* **Búsqueda híbrida:** combinación de búsqueda semántica vectorial (**ChromaDB**, almacenado localmente en `.chroma_db/`) y búsqueda léxica (**BM25**).
* **Control de acceso por rol:** filtrado de documentos y contexto según el perfil del usuario que realiza la consulta.

---

## Pre-Entrega 4 (PE4): Agente LangGraph + Servidor MCP + SQLite

Evolución hacia un agente conversacional con estado capaz de consultar y modificar reservas de forma controlada:

* **Persistencia local:** Base de datos **SQLite** (`.data/pipa_reservas.db`) inicializada con reservas de prueba (`RES-101`, `RES-102`, `RES-103`).
* **Servidor MCP propio:** Implementado con `FastMCP` en `src/mcp_servidor_pipa.py`, exponiendo herramientas de:
  * **Lectura:** `consultar_reserva`
  * **Escritura:** `actualizar_estado_reserva`
* **Agente con estado (`LangGraph`):** Construido en `src/agente_pipa.py`, con memoria persistente en sesión (`MemorySaver` + `thread_id`), límite de iteraciones (`MAX_PASOS = 5`) y flujo de **aprobación humana** (`interrupt` / `Command`) antes de ejecutar operaciones de escritura.

### Arquitectura y flujo del agente (PE4)

```mermaid
graph TD
    START([Inicio]) --> agente[Nodo Agente]
    agente -->|Sin tool calls| END([Fin])
    agente -->|Límite de pasos alcanzado| END
    agente -->|Lectura: consultar_reserva| tools[Nodo Tools MCP]
    agente -->|Escritura: actualizar_estado_reserva| aprobacion[Aprobación Humana - interrupt]
    aprobacion -->|Aprobado| tools
    aprobacion -->|Rechazado| rechazada[Mensaje de cancelación]
    rechazada --> agente
    tools --> agente
```

---

## Estructura de archivos principales (`src/`)

```text
.
├── .chroma_db/                 # Base vectorial local (PE3, no versionada)
├── .data/                      # Base SQLite local pipa_reservas.db (PE4, no versionada)
├── src/
│   ├── db_pipa.py              # Creación, seed y CRUD sobre SQLite (PE4)
│   ├── mcp_servidor_pipa.py    # Servidor MCP con FastMCP (PE4)
│   ├── mcp_cliente_prueba.py   # Cliente de prueba aislado para MCP (PE4)
│   ├── agente_pipa.py          # Grafo LangGraph, memoria y aprobación humana (PE4)
│   └── correr_evidencias_pe4.py# Ejecución de los 5 escenarios de prueba (PE4)
└── README.md
```

---

## Cómo ejecutar (PE4)

1. **Activar el entorno virtual** (Windows / PowerShell):
   ```powershell
   .\.venv_rag\Scripts\Activate.ps1
   ```

2. **Probar el servidor MCP de forma aislada:**
   ```powershell
   python src/mcp_cliente_prueba.py
   ```

3. **Ejecutar los 5 escenarios de evidencia del agente** (2 consultas, 1 actualización aprobada, 1 rechazada y 1 disparo de límite de pasos):
   ```powershell
   python src/correr_evidencias_pe4.py
   ```

---

## Entregables y control de versiones

* **Repositorio:** `https://github.com/jakummer/fde-pipa-hostel`
* **Tags publicados:** `pe2`, `pe3`, `pe4`
* **Documentación formal PE4:** `FDE_PE4_Kummer_Javier.docx` (exportable a PDF en 2–3 páginas con diagrama Mermaid, trazas de ejecución, bitácora y trade-offs de diseño).