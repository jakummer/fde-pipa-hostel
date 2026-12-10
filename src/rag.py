import json
import os
import re
import time
from pathlib import Path
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

load_dotenv()

ROLES_VALIDOS = ("huesped", "recepcion", "gerencia_admin")
RolUsuario = Literal["huesped", "recepcion", "gerencia_admin"]

CategoriaConsulta = Literal[
    "cotizacion_reserva",
    "disponibilidad",
    "reglas_horarios",
    "excepcion_humana",
    "otra",
]


class ConsultaHuespedInput(BaseModel):
    mensaje: str = Field(..., min_length=1, description="Consulta original del usuario")
    canal: Literal["whatsapp"] = Field(default="whatsapp")
    idioma_sugerido: Optional[Literal["es", "pt", "en", "auto"]] = Field(default="auto")
    rol: RolUsuario = Field(
        default="huesped",
        description="Rol del usuario que consulta (define permisos de acceso)",
    )


class FuenteCitada(BaseModel):
    documento: str
    fragmento_id: str
    seccion: str
    puntaje: float


class RespuestaOperativaRAG(BaseModel):
    categoria: CategoriaConsulta = Field(..., description="Categoría principal")
    resumen: str = Field(..., description="Resumen breve de la consulta")
    respuesta: str = Field(
        ...,
        description="Respuesta fundamentada únicamente en los fragmentos recuperados, citando [documento | fragmento_id]",
    )
    requiere_intervencion_humana: bool = Field(
        ...,
        description="True si no hay evidencia suficiente en documentos, es caso restringido sin acceso, o requiere gestión humana",
    )
    accion_siguiente: str = Field(..., description="Siguiente paso operativo sugerido")
    fuentes: list[FuenteCitada] = Field(
        default_factory=list,
        description="Lista de fuentes recuperadas y utilizadas para responder",
    )


class _SalidaLLM(BaseModel):
    categoria: CategoriaConsulta
    resumen: str
    respuesta: str
    requiere_intervencion_humana: bool
    accion_siguiente: str


def _parsear_frontmatter(texto_raw: str) -> tuple[dict, str]:
    """Extrae metadatos YAML simples al inicio del archivo Markdown."""
    meta = {
        "documento": "desconocido.md",
        "titulo": "Sin título",
        "roles_permitidos": ["gerencia_admin"],
    }
    if not texto_raw.startswith("---"):
        return meta, texto_raw.strip()

    partes = texto_raw.split("---", 2)
    if len(partes) < 3:
        return meta, texto_raw.strip()

    cabecera, cuerpo = partes[1], partes[2]
    for linea in cabecera.strip().splitlines():
        if ":" not in linea:
            continue
        clave, valor = linea.split(":", 1)
        clave = clave.strip()
        valor = valor.strip()
        if clave == "roles_permitidos":
            limpio = valor.strip("[]")
            meta["roles_permitidos"] = [
                r.strip() for r in limpio.split(",") if r.strip()
            ]
        else:
            meta[clave] = valor

    return meta, cuerpo.strip()


def _limpiar_texto(texto: str) -> str:
    texto = re.sub(r"\r\n", "\n", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def _fragmentar_por_secciones(
    cuerpo: str, chunk_size: int = 450, chunk_overlap: int = 80
) -> list[tuple[str, str]]:
    """Divide por encabezados ## manteniendo referencia de sección y tamaño controlado."""
    bloques = re.split(r"(?=^##\s+)", cuerpo, flags=re.MULTILINE)
    fragmentos: list[tuple[str, str]] = []

    for bloque in bloques:
        bloque = bloque.strip()
        if not bloque:
            continue
        lineas = bloque.splitlines()
        if lineas[0].startswith("## "):
            seccion = lineas[0].replace("## ", "").strip()
            contenido = "\n".join(lineas[1:]).strip() or bloque
        elif lineas[0].startswith("# "):
            seccion = lineas[0].replace("# ", "").strip()
            contenido = "\n".join(lineas[1:]).strip() or bloque
        else:
            seccion = "General"
            contenido = bloque

        if len(contenido) <= chunk_size:
            fragmentos.append((seccion, f"[{seccion}] {contenido}"))
        else:
            inicio = 0
            paso = max(1, chunk_size - chunk_overlap)
            while inicio < len(contenido):
                trozo = contenido[inicio : inicio + chunk_size].strip()
                if trozo:
                    fragmentos.append((seccion, f"[{seccion}] {trozo}"))
                inicio += paso

    return fragmentos


def _tokenizar_bm25(texto: str) -> list[str]:
    # Conserva códigos con guiones como TRF-AIRPORT, PROC-CHK-LATE, GRP-GT4-POLICY
    return re.findall(r"[a-zA-Z0-9áéíóúÁÉÍÓÚñÑüÜ_-]+", texto.lower())


def _obtener_embedding_fn():
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=api_key, model_name="text-embedding-3-small"
        )
    return embedding_functions.DefaultEmbeddingFunction()


def ingestar(
    carpeta_docs: str | Path = "docs",
    nombre_coleccion: str = "pipa_hostel_rag",
    persist_dir: Optional[str] = ".chroma_db",
    chunk_size: int = 450,
    chunk_overlap: int = 80,
):
    """Lee documentos de la carpeta, limpia, fragmenta e ingesta en ChromaDB con metadatos y permisos."""
    ruta = Path(carpeta_docs)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe la carpeta de documentos: {ruta}")

    client = (
        chromadb.PersistentClient(path=persist_dir)
        if persist_dir
        else chromadb.EphemeralClient()
    )
    emb_fn = _obtener_embedding_fn()

    try:
        client.delete_collection(name=nombre_coleccion)
    except Exception:
        pass

    coleccion = client.create_collection(
        name=nombre_coleccion,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"},
    )

    ids: list[str] = []
    documentos: list[str] = []
    metadatas: list[dict] = []

    archivos = sorted(ruta.glob("*.md"))
    for archivo in archivos:
        raw = archivo.read_text(encoding="utf-8")
        meta, cuerpo = _parsear_frontmatter(raw)
        cuerpo_limpio = _limpiar_texto(cuerpo)
        doc_nombre = meta.get("documento", archivo.name)
        roles = meta.get("roles_permitidos", ["gerencia_admin"])

        fragmentos = _fragmentar_por_secciones(
            cuerpo_limpio, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

        for idx, (seccion, texto_frag) in enumerate(fragmentos, start=1):
            frag_id = f"{archivo.stem}__frag_{idx:02d}"
            meta_frag = {
                "documento": doc_nombre,
                "fragmento_id": frag_id,
                "seccion": seccion,
                "roles_permitidos": ",".join(roles),
                # Flags booleanos planos para filtrado nativo pre-recuperación en ChromaDB
                "rol_huesped": "huesped" in roles,
                "rol_recepcion": "recepcion" in roles,
                "rol_gerencia_admin": "gerencia_admin" in roles,
            }
            ids.append(frag_id)
            documentos.append(texto_frag)
            metadatas.append(meta_frag)

    if ids:
        coleccion.add(ids=ids, documents=documentos, metadatas=metadatas)

    return coleccion


def _recuperar_permitidos_chroma(coleccion, rol: str) -> list[dict]:
    """Obtiene únicamente los registros permitidos para el rol mediante filtro where en ChromaDB."""
    if rol not in ROLES_VALIDOS:
        raise ValueError(f"Rol no válido: {rol}. Debe ser uno de {ROLES_VALIDOS}")

    res = coleccion.get(
        where={f"rol_{rol}": True},
        include=["documents", "metadatas"],
    )
    items = []
    for frag_id, doc_txt, meta in zip(
        res.get("ids", []), res.get("documents", []), res.get("metadatas", [])
    ):
        items.append(
            {
                "fragmento_id": frag_id,
                "documento": meta["documento"],
                "seccion": meta["seccion"],
                "texto": doc_txt,
                "roles_permitidos": meta["roles_permitidos"],
            }
        )
    return items


def buscar_solo_vectorial(
    consulta: str, usuario: str, k: int = 3, coleccion=None
) -> list[dict]:
    """Búsqueda únicamente vectorial (baseline para comparar contra búsqueda híbrida)."""
    if usuario not in ROLES_VALIDOS:
        raise ValueError(f"Rol no válido: {usuario}")
    if coleccion is None:
        client = chromadb.PersistentClient(path=".chroma_db")
        coleccion = client.get_collection(
            name="pipa_hostel_rag", embedding_function=_obtener_embedding_fn()
        )

    res = coleccion.query(
        query_texts=[consulta],
        n_results=k,
        where={f"rol_{usuario}": True},
        include=["documents", "metadatas", "distances"],
    )

    salida = []
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    for frag_id, txt, meta, dist in zip(ids, docs, metas, dists):
        similitud = round(max(0.0, 1.0 - float(dist)), 4)
        salida.append(
            {
                "documento": meta["documento"],
                "fragmento_id": frag_id,
                "seccion": meta["seccion"],
                "texto": txt,
                "puntaje": similitud,
            }
        )
    return salida


def buscar(
    consulta: str, usuario: str, k: int = 3, coleccion=None, rrf_k: int = 60
) -> list[dict]:
    """
    Búsqueda híbrida (Vectorial ChromaDB + BM25) con Reciprocal Rank Fusion (RRF).
    Aplica permisos por rol ANTES de recuperar cualquier candidato.
    """
    if usuario not in ROLES_VALIDOS:
        raise ValueError(f"Rol no válido: {usuario}")

    if coleccion is None:
        client = chromadb.PersistentClient(path=".chroma_db")
        coleccion = client.get_collection(
            name="pipa_hostel_rag", embedding_function=_obtener_embedding_fn()
        )

    # 1. Pre-filtro estricto de permisos en ChromaDB
    permitidos = _recuperar_permitidos_chroma(coleccion, usuario)
    if not permitidos:
        return []

    n_candidatos = len(permitidos)

    # 2. Ranking Vectorial con filtro where en ChromaDB
    res_vec = coleccion.query(
        query_texts=[consulta],
        n_results=n_candidatos,
        where={f"rol_{usuario}": True},
        include=["documents", "metadatas", "distances"],
    )
    vec_ids = res_vec.get("ids", [[]])[0]
    vec_ranks = {fid: rank for rank, fid in enumerate(vec_ids, start=1)}

    # 3. Ranking Léxico BM25 sobre el subconjunto ya filtrado por permisos
    corpus_tokens = [_tokenizar_bm25(item["texto"]) for item in permitidos]
    bm25 = BM25Okapi(corpus_tokens)
    query_tokens = _tokenizar_bm25(consulta)
    bm25_scores = bm25.get_scores(query_tokens)

    orden_bm25 = sorted(
        zip(permitidos, bm25_scores), key=lambda x: x[1], reverse=True
    )
    bm25_ranks = {
        item["fragmento_id"]: rank
        for rank, (item, sc) in enumerate(orden_bm25, start=1)
        if sc > 0
    }

    # 4. Fusión de rankings (RRF) ponderando coincidencia léxica exacta y semántica
    fusionados = []
    for item in permitidos:
        fid = item["fragmento_id"]
        r_vec = vec_ranks.get(fid, n_candidatos + 10)
        score_rrf = 1.0 / (rrf_k + r_vec)
        if fid in bm25_ranks:
            score_rrf += 1.35 / (rrf_k + bm25_ranks[fid])

        fusionados.append(
            {
                "documento": item["documento"],
                "fragmento_id": fid,
                "seccion": item["seccion"],
                "texto": item["texto"],
                "puntaje": round(score_rrf, 6),
            }
        )

    fusionados.sort(key=lambda x: x["puntaje"], reverse=True)
    return fusionados[:k]


def responder(
    entrada: ConsultaHuespedInput | dict,
    coleccion=None,
    k: int = 3,
    llm_client: Optional[OpenAI] = None,
) -> RespuestaOperativaRAG:
    """
    Recibe ConsultaHuespedInput, recupera fragmentos permitidos de forma híbrida,
    y genera una respuesta estructurada citando fuentes o escalando a humano.
    """
    modelo_in = (
        entrada
        if isinstance(entrada, ConsultaHuespedInput)
        else ConsultaHuespedInput(**entrada)
    )

    fragmentos = buscar(
        consulta=modelo_in.mensaje, usuario=modelo_in.rol, k=k, coleccion=coleccion
    )

    fuentes_obj = [
        FuenteCitada(
            documento=f["documento"],
            fragmento_id=f["fragmento_id"],
            seccion=f["seccion"],
            puntaje=f["puntaje"],
        )
        for f in fragmentos
    ]

    if not fragmentos:
        return RespuestaOperativaRAG(
            categoria="excepcion_humana",
            resumen=modelo_in.mensaje[:120],
            respuesta="No dispongo de información autorizada en los documentos para responder esta consulta.",
            requiere_intervencion_humana=True,
            accion_siguiente="Derivar consulta al equipo humano de recepción/gerencia.",
            fuentes=[],
        )

    contexto_bloques = "\n\n".join(
        [
            f"--- FUENTE: {f['documento']} | ID: {f['fragmento_id']} | SECCIÓN: {f['seccion']} ---\n{f['texto']}"
            for f in fragmentos
        ]
    )

    if llm_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Falta OPENAI_API_KEY en el entorno o .env")
        llm_client = OpenAI(api_key=api_key)

    system_prompt = (
        "Eres el asistente operativo RAG de Pipa Panorama Flats & Apartamentos.\n"
        "REGLAS ESTRICTAS:\n"
        "1. Responde ÚNICAMENTE usando la información explícita en los fragmentos del CONTEXTO.\n"
        "2. Cada afirmación debe citar su origen con el formato [documento | fragmento_id].\n"
        "3. Si el CONTEXTO no contiene evidencia suficiente para responder la pregunta del usuario "
        "(por ejemplo: desayuno, criptomonedas, disponibilidad en tiempo real, o políticas restringidas "
        "que no aparecen en el contexto), NO inventes nada: indica claramente que no consta en la "
        "documentación disponible y establece requiere_intervencion_humana = True.\n"
        "4. Si la consulta implica reservas de grupos (>4 unidades), cambios de fecha o excepciones, "
        "establece requiere_intervencion_humana = True."
    )

    user_prompt = (
        f"ROL DEL USUARIO: {modelo_in.rol}\n"
        f"CONSULTA: {modelo_in.mensaje}\n\n"
        f"CONTEXTO RECUPERADO:\n{contexto_bloques}"
    )

    completion = llm_client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=_SalidaLLM,
    )

    parsed = completion.choices[0].message.parsed
    return RespuestaOperativaRAG(
        categoria=parsed.categoria,
        resumen=parsed.resumen,
        respuesta=parsed.respuesta,
        requiere_intervencion_humana=parsed.requiere_intervencion_humana,
        accion_siguiente=parsed.accion_siguiente,
        fuentes=fuentes_obj,
    )


def evaluar_configuraciones_chunking(
    ruta_preguntas: str = "tests/preguntas_prueba.json", k: int = 3
) -> dict:
    """Evalúa Top-k sobre las preguntas con documento esperado usando 2 configuraciones de fragmentado."""
    preguntas = json.loads(Path(ruta_preguntas).read_text(encoding="utf-8"))
    evaluables = [
        p for p in preguntas if p["documento_esperado"] and p["tipo"] == "normal"
    ]
    # También evaluamos las 8 preguntas con documento asociado usando el rol autorizado correspondiente
    evaluables_todas_con_doc = [p for p in preguntas if p["documento_esperado"]]

    configs = [
        {"nombre": "Config_A_granular (size=350, overlap=60)", "size": 350, "overlap": 60},
        {"nombre": "Config_B_amplia (size=750, overlap=100)", "size": 750, "overlap": 100},
    ]

    reporte = {}
    for cfg in configs:
        col = ingestar(
            carpeta_docs="docs",
            nombre_coleccion=f"eval_{cfg['size']}",
            persist_dir=None,
            chunk_size=cfg["size"],
            chunk_overlap=cfg["overlap"],
        )
        aciertos_normales = 0
        for p in evaluables:
            res = buscar(p["pregunta"], usuario=p["rol"], k=k, coleccion=col)
            docs_top = [r["documento"] for r in res]
            if p["documento_esperado"] in docs_top:
                aciertos_normales += 1

        aciertos_8 = 0
        for p in evaluables_todas_con_doc:
            rol_eval = (
                "gerencia_admin" if p["tipo"] == "restringida" else p["rol"]
            )
            res = buscar(p["pregunta"], usuario=rol_eval, k=k, coleccion=col)
            docs_top = [r["documento"] for r in res]
            if p["documento_esperado"] in docs_top:
                aciertos_8 += 1

        reporte[cfg["nombre"]] = {
            "total_fragmentos": col.count(),
            "top_k_normales": f"{aciertos_normales}/{len(evaluables)}",
            "top_k_con_doc_autorizado": f"{aciertos_8}/{len(evaluables_todas_con_doc)}",
        }

    return reporte


if __name__ == "__main__":
    t0 = time.perf_counter()
    col = ingestar(carpeta_docs="docs", persist_dir=".chroma_db", chunk_size=450, chunk_overlap=80)
    dt = round(time.perf_counter() - t0, 3)

    print("=== 1. SALIDA DE INGESTA ===")
    print(f"Colección: {col.name} | Total fragmentos indexados: {col.count()} | Tiempo: {dt}s")
    muestra = col.get(limit=1, include=["documents", "metadatas"])
    print("Ejemplo de metadatos de un fragmento:")
    print(json.dumps(muestra["metadatas"][0], indent=2, ensure_ascii=False))
    print("Texto fragmento:", muestra["documents"][0][:160], "...\n")

    print("=== 2. COMPARATIVA: HÍBRIDA VS SOLO VECTORIAL (k=1) ===")
    consultas_exactas = [
        ("TRF-AIRPORT", "huesped"),
        ("PROC-CHK-LATE", "recepcion"),
        ("AGY-NET-2026", "gerencia_admin"),
    ]
    for q, rol in consultas_exactas:
        r_vec = buscar_solo_vectorial(q, usuario=rol, k=1, coleccion=col)[0]
        r_hib = buscar(q, usuario=rol, k=1, coleccion=col)[0]
        print(f"Query exacta: '{q}' (rol={rol})")
        print(f"  -> Solo Vectorial Top-1: {r_vec['documento']} ({r_vec['fragmento_id']}) | score={r_vec['puntaje']}")
        print(f"  -> Híbrida (RRF) Top-1:  {r_hib['documento']} ({r_hib['fragmento_id']}) | score={r_hib['puntaje']}")

    print("\n=== 3. RESPUESTA CON FUENTES (CASO NORMAL) ===")
    resp_ok = responder(
        ConsultaHuespedInput(
            mensaje="¿Cuánto sale la cama supletoria BED-EXTRA-5PLUS y cuál es el horario de silencio?",
            rol="huesped",
        ),
        coleccion=col,
        k=3,
    )
    print(resp_ok.model_dump_json(indent=2))

    print("\n=== 4. RESPUESTA SIN EVIDENCIA (requiere_intervencion_humana = True) ===")
    resp_sin = responder(
        ConsultaHuespedInput(
            mensaje="¿El desayuno buffet está incluido en la tarifa y aceptan pagos en USDT?",
            rol="huesped",
        ),
        coleccion=col,
        k=3,
    )
    print(resp_sin.model_dump_json(indent=2))

    print("\n=== 5. MEDICIÓN TOP-K (2 CONFIGURACIONES DE FRAGMENTADO) ===")
    eval_res = evaluar_configuraciones_chunking()
    print(json.dumps(eval_res, indent=2, ensure_ascii=False))
    