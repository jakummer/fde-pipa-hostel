import asyncio
from langgraph.types import Command

from agente_pipa import construir_agente, estado_inicial


async def correr_conversacion(app, thread_id: str, consulta: str, usuario: str, decision_humana: str | None = None):
    config = {"configurable": {"thread_id": thread_id}}
    print(f"\n==================== HILO: {thread_id} ({usuario}) ====================")
    print(f"Consulta: {consulta}")
    resultado = await app.ainvoke(estado_inicial(consulta, usuario=usuario), config)

    if "__interrupt__" in resultado:
        pausa = resultado["__interrupt__"][0].value
        print(f"[PAUSA INTERRUPT] {pausa}")
        reanudar_con = decision_humana if decision_humana is not None else "aprobar"
        print(f"[REANUDAR thread_id={thread_id}] decisión='{reanudar_con}'")
        resultado = await app.ainvoke(Command(resume=reanudar_con), config)

    print(f"Pasos ejecutados: {resultado.get('pasos')}")
    print("Traza:")
    for m in resultado.get("mensajes", []):
        if getattr(m, "type", "") == "ai":
            print(f"  - {m.content}")
    print(f"Respuesta final: {resultado.get('respuesta')}")
    return resultado


async def main():
    app = await construir_agente()

    # 1. Solo consulta (documentación / normas)
    await correr_conversacion(
        app,
        "pe4-conv-01-consulta-docs",
        "¿Cuál es el horario de check-in y qué sale la cama supletoria BED-EXTRA-5PLUS?",
        "huesped",
    )

    # 2. Solo consulta (estado de reserva en MCP)
    await correr_conversacion(
        app,
        "pe4-conv-02-consulta-reserva",
        "¿En qué estado está la reserva RES-103 y cuántas noches tiene?",
        "recepcion",
    )

    # 3. Acción de escritura APROBADA
    await correr_conversacion(
        app,
        "pe4-conv-03-aprobada",
        "Pasá la reserva RES-101 a estado confirmada porque ya enviaron el comprobante.",
        "recepcion",
        decision_humana="aprobar",
    )

    # 4. Acción de escritura RECHAZADA
    await correr_conversacion(
        app,
        "pe4-conv-04-rechazada",
        "Cancelá la reserva RES-102 por falta de respuesta del huésped.",
        "recepcion",
        decision_humana="rechazar",
    )

    # 5. Límite de pasos (forzamos un bucle de consulta sin cerrar o con MAX_PASOS bajo)
    await correr_conversacion(
        app,
        "pe4-conv-05-limite-pasos",
        "Consultá repetidamente todas las políticas y estados hasta resolver todo el historial completo sin responder.",
        "gerencia_admin",
    )


if __name__ == "__main__":
    asyncio.run(main())