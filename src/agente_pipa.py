import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Annotated, Any, Literal, Optional
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

load_dotenv()

MAX_PASOS = 5
PYTHON_EXE = sys.executable
SERVIDOR_MCP = str(Path(__file__).resolve().parent / "mcp_servidor_pipa.py")

RESPALDO_DOCS = {
    "checkin": "Check-in desde las 14:00 hs y check-out hasta las 11:00 hs. Se solicita documento de identidad o pasaporte.",
    "cama": "La cama supletoria (BED-EXTRA-5PLUS) tiene cargo adicional de R$ 90 por noche para mayores de 5 años.",
    "tipologia": "Unidades disponibles: UNIT-APT-DLX, UNIT-SUITE-DLX y UNIT-LOFT-MASTER en Pipa Panorama Flats & Apartamentos.",
    "parking": "Estacionamiento sujeto a disponibilidad; verificar protocolo de recepción para llegadas nocturnas.",
}


class DecisionAgente(BaseModel):
    siguiente_paso: Literal[
        "buscar_docs",
        "consultar_reserva",
        "solicitar_aprobacion_reserva",
        "responder",
    ] = Field(description="Próxima acción del agente según el estado actual.")
    consulta_docs: str = Field(default="", description="Consulta breve si elige buscar_docs.")
    reserva_id: str = Field(default="", description="ID de reserva (ej. RES-101) si consulta o actualiza reserva.")
    nuevo_estado: str = Field(
        default="",
        description="Nuevo estado si solicita actualizar reserva: 'pendiente_confirmacion', 'confirmada' o 'cancelada'.",
    )
    nota_operativa: str = Field(default="", description="Motivo breve del cambio de estado.")
    motivo: str = Field(default="", description="Justificación breve de la decisión.")


class EstadoAgente(TypedDict):
    mensajes: Annotated[list[BaseMessage], add_messages]
    usuario: str
    pasos: int
    pendiente_aprobacion: Optional[dict[str, Any]]
    aprobacion_resuelta: Optional[str]
    plan_accion: Optional[dict[str, Any]]
    contexto_docs: str
    info_reserva: str
    resultado_accion: str
    respuesta: str


def _buscar_en_docs(consulta: str, usuario: str) -> str:
    # Intenta reutilizar buscar() de src/rag.py si existe en el proyecto
    try:
        from rag import buscar  # type: ignore

        resultados = buscar(consulta, usuario=usuario, k=2)
        if resultados:
            return "\n".join(str(r) for r in resultados)
    except Exception:
        pass

    q = consulta.lower()
    coincidencias = [texto for clave, texto in RESPALDO_DOCS.items() if clave in q]
    if coincidencia := "\n".join(coincidencias):
        return coincidencia
    return "Política general Pipa Panorama: normas de convivencia, horarios de 14:00 check-in / 11:00 check-out y servicios del complejo."


async def construir_agente():
    cliente_mcp = MultiServerMCPClient(
        {
            "pipa_reservas": {
                "command": PYTHON_EXE,
                "args": [SERVIDOR_MCP],
                "transport": "stdio",
            }
        }
    )
    tools_mcp = {t.name: t for t in await cliente_mcp.get_tools()}

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    llm_decisor = llm.with_structured_output(DecisionAgente)

    prompt_decisor = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Sos el agente operativo de Pipa Panorama Flats & Apartamentos. Rol del usuario: {usuario}.\n"
                "Decidí el próximo paso de forma concisa:\n"
                "- Usá 'buscar_docs' si faltan políticas, horarios, tarifas o normas del alojamiento.\n"
                "- Usá 'consultar_reserva' si mencionan un ID de reserva (ej. RES-101) y aún no consultaste su estado.\n"
                "- Usá 'solicitar_aprobacion_reserva' SOLO si piden cambiar el estado de una reserva ('confirmada', 'cancelada' o 'pendiente_confirmacion') y aún no fue resuelta.\n"
                "- Usá 'responder' cuando ya tenés información suficiente o cuando la acción fue rechazada y debés explicarlo.\n"
                "Estado actual:\n"
                "- Docs recuperados: {contexto_docs}\n"
                "- Info reserva: {info_reserva}\n"
                "- Resultado acción: {resultado_accion}\n"
                "- Aprobación resuelta: {aprobacion_resuelta}",
            ),
            ("human", "{consulta}"),
        ]
    )

    def _ultima_consulta(estado: EstadoAgente) -> str:
        for msg in reversed(estado["mensajes"]):
            if isinstance(msg, HumanMessage):
                return str(msg.content)
        return ""

    async def decidir(estado: EstadoAgente) -> dict[str, Any]:
        nuevo_paso = estado["pasos"] + 1
        consulta = _ultima_consulta(estado)
        decision: DecisionAgente = await (prompt_decisor | llm_decisor).ainvoke(
            {
                "usuario": estado["usuario"],
                "consulta": consulta,
                "contexto_docs": estado.get("contexto_docs") or "ninguno",
                "info_reserva": estado.get("info_reserva") or "ninguna",
                "resultado_accion": estado.get("resultado_accion") or "ninguno",
                "aprobacion_resuelta": estado.get("aprobacion_resuelta") or "no_aplica",
            }
        )

        plan: Optional[dict[str, Any]] = None
        if decision.siguiente_paso == "buscar_docs":
            plan = {"tipo": "buscar_docs", "query": decision.consulta_docs or consulta}
        elif decision.siguiente_paso == "consultar_reserva":
            plan = {"tipo": "consultar_reserva", "reserva_id": decision.reserva_id.strip().upper()}
        elif decision.siguiente_paso == "solicitar_aprobacion_reserva":
            plan = {
                "tipo": "actualizar_estado_reserva",
                "parametros": {
                    "reserva_id": decision.reserva_id.strip().upper(),
                    "nuevo_estado": decision.nuevo_estado.strip().lower(),
                    "nota_operativa": decision.nota_operativa.strip(),
                },
            }

        return {
            "pasos": nuevo_paso,
            "plan_accion": plan,
            "mensajes": [AIMessage(content=f"[paso {nuevo_paso}] {decision.siguiente_paso}: {decision.motivo}")],
        }

    def enrutar_desde_decidir(
        estado: EstadoAgente,
    ) -> Literal["ejecutar_herramienta", "pedir_aprobacion", "responder", "limite"]:
        if estado["pasos"] > MAX_PASOS:
            return "limite"
        plan = estado.get("plan_accion") or {}
        tipo = plan.get("tipo")
        if tipo in ("buscar_docs", "consultar_reserva"):
            return "ejecutar_herramienta"
        if tipo == "actualizar_estado_reserva" and estado.get("aprobacion_resuelta") is None:
            return "pedir_aprobacion"
        return "responder"

    async def ejecutar_herramienta(estado: EstadoAgente) -> dict[str, Any]:
        plan = estado.get("plan_accion") or {}
        tipo = plan.get("tipo")

        if tipo == "buscar_docs":
            texto = _buscar_en_docs(plan.get("query", ""), estado["usuario"])
            return {"contexto_docs": texto, "plan_accion": None}

        if tipo == "consultar_reserva":
            rid = plan.get("reserva_id", "")
            tool = tools_mcp.get("consultar_reserva")
            if not tool or not rid:
                return {"info_reserva": "No se pudo consultar la reserva (falta ID o tool).", "plan_accion": None}
            salida = await tool.ainvoke({"reserva_id": rid})
            texto = salida if isinstance(salida, str) else json.dumps(salida, ensure_ascii=False)
            return {"info_reserva": texto, "plan_accion": None}

        return {"plan_accion": None}

    async def pedir_aprobacion(estado: EstadoAgente) -> dict[str, Any]:
        plan = estado.get("plan_accion") or {}
        payload_pausa = {
            "accion": "actualizar_estado_reserva",
            "parametros": plan.get("parametros", {}),
            "usuario": estado["usuario"],
        }
        decision_humana = interrupt(payload_pausa)

        aprobado = str(decision_humana).strip().lower() in {"aprobar", "aprobado", "si", "sí", "yes", "true"}
        if not aprobado:
            return {
                "pendiente_aprobacion": None,
                "aprobacion_resuelta": "rechazada",
                "resultado_accion": "Acción rechazada por aprobación humana; no se modificó la base de datos.",
                "plan_accion": None,
            }

        tool = tools_mcp.get("actualizar_estado_reserva")
        params = plan.get("parametros", {})
        if tool:
            salida = await tool.ainvoke(params)
            texto = salida if isinstance(salida, str) else json.dumps(salida, ensure_ascii=False)
        else:
            texto = "Error: herramienta actualizar_estado_reserva no disponible."

        return {
            "pendiente_aprobacion": None,
            "aprobacion_resuelta": "aprobada",
            "resultado_accion": texto,
            "plan_accion": None,
        }

    async def responder(estado: EstadoAgente) -> dict[str, Any]:
        consulta = _ultima_consulta(estado)
        prompt_resp = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Respondé en español de forma clara y breve para Pipa Panorama Flats & Apartamentos.\n"
                    "Si hubo una acción rechazada, explicá claramente que no se aplicó el cambio por falta de aprobación.\n"
                    "Contexto documental: {contexto_docs}\n"
                    "Datos de reserva: {info_reserva}\n"
                    "Resultado de acción: {resultado_accion}",
                ),
                ("human", "{consulta}"),
            ]
        )
        msg = await (prompt_resp | llm).ainvoke(
            {
                "consulta": consulta,
                "contexto_docs": estado.get("contexto_docs") or "N/A",
                "info_reserva": estado.get("info_reserva") or "N/A",
                "resultado_accion": estado.get("resultado_accion") or "N/A",
            }
        )
        return {"respuesta": str(msg.content), "mensajes": [msg]}

    def limite(estado: EstadoAgente) -> dict[str, Any]:
        texto = (
            f"Se alcanzó el límite de {MAX_PASOS} pasos sin completar la resolución automática. "
            "Derivo la solicitud a recepción / gerencia para revisión manual."
        )
        return {"respuesta": texto, "mensajes": [AIMessage(content=texto)]}

    grafo = StateGraph(EstadoAgente)
    grafo.add_node("decidir", decidir)
    grafo.add_node("ejecutar_herramienta", ejecutar_herramienta)
    grafo.add_node("pedir_aprobacion", pedir_aprobacion)
    grafo.add_node("responder", responder)
    grafo.add_node("limite", limite)

    grafo.add_edge(START, "decidir")
    grafo.add_conditional_edges(
        "decidir",
        enrutar_desde_decidir,
        {
            "ejecutar_herramienta": "ejecutar_herramienta",
            "pedir_aprobacion": "pedir_aprobacion",
            "responder": "responder",
            "limite": "limite",
        },
    )
    grafo.add_edge("ejecutar_herramienta", "decidir")
    grafo.add_edge("pedir_aprobacion", "decidir")
    grafo.add_edge("responder", END)
    grafo.add_edge("limite", END)

    return grafo.compile(checkpointer=MemorySaver())


def estado_inicial(consulta: str, usuario: str = "recepcion") -> EstadoAgente:
    return {
        "mensajes": [HumanMessage(content=consulta)],
        "usuario": usuario,
        "pasos": 0,
        "pendiente_aprobacion": None,
        "aprobacion_resuelta": None,
        "plan_accion": None,
        "contexto_docs": "",
        "info_reserva": "",
        "resultado_accion": "",
        "respuesta": "",
    }


async def demo():
    app = await construir_agente()
    print("=== MERMAID ===")
    print(app.get_graph().draw_mermaid())

    cfg_aprob = {"configurable": {"thread_id": "pipa-hilo-aprob-1"}}
    r1 = await app.ainvoke(
        estado_inicial("Confirmá la reserva RES-102 porque el huésped ya avisó.", usuario="recepcion"),
        cfg_aprob,
    )
    if "__interrupt__" in r1:
        print("\n=== PAUSA APROBACIÓN ===")
        print(r1["__interrupt__"][0].value)
        r1 = await app.ainvoke(Command(resume="aprobar"), cfg_aprob)
    print("\n=== RESPUESTA APROBADA ===")
    print(r1["respuesta"])


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Aviso: configura OPENAI_API_KEY en .env para ejecutar el LLM.")
    asyncio.run(demo())