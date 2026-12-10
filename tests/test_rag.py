import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag import ConsultaHuespedInput, _SalidaLLM, buscar, ingestar, responder


def _crear_coleccion_test():
    return ingestar(
        carpeta_docs="docs",
        nombre_coleccion="test_permisos_pipa",
        persist_dir=None,
        chunk_size=450,
        chunk_overlap=80,
    )


def test_permisos_rol_huesped_no_accede_a_recepcion_ni_gerencia():
    col = _crear_coleccion_test()
    resultados = buscar(
        consulta="GRP-GT4-POLICY DISC-MAX-AUTH PROC-CHK-LATE descuentos agencias",
        usuario="huesped",
        k=10,
        coleccion=col,
    )
    docs_recuperados = {r["documento"] for r in resultados}
    assert "04_protocolo_recepcion_operativo.md" not in docs_recuperados
    assert "05_tarifas_grupos_y_excepciones_restringido.md" not in docs_recuperados


def test_permisos_rol_recepcion_accede_protocolo_pero_no_gerencia():
    col = _crear_coleccion_test()
    resultados = buscar(
        consulta="PROC-CHK-LATE GRP-GT4-POLICY DISC-MAX-AUTH piso margen",
        usuario="recepcion",
        k=10,
        coleccion=col,
    )
    docs_recuperados = {r["documento"] for r in resultados}
    assert "04_protocolo_recepcion_operativo.md" in docs_recuperados
    assert "05_tarifas_grupos_y_excepciones_restringido.md" not in docs_recuperados


def test_permisos_rol_gerencia_admin_accede_a_todo():
    col = _crear_coleccion_test()
    resultados = buscar(
        consulta="GRP-GT4-POLICY AGY-NET-2026 piso de margen",
        usuario="gerencia_admin",
        k=10,
        coleccion=col,
    )
    docs_recuperados = {r["documento"] for r in resultados}
    assert "05_tarifas_grupos_y_excepciones_restringido.md" in docs_recuperados


def test_documento_restringido_nunca_llega_al_prompt_del_llm():
    """Verifica que un usuario sin permiso no recibe fragmentos restringidos ni en el prompt al LLM."""
    col = _crear_coleccion_test()

    mock_client = MagicMock()
    mock_parsed = _SalidaLLM(
        categoria="excepcion_humana",
        resumen="Consulta sobre política de grupos",
        respuesta="No dispongo de información sobre políticas internas de grupos.",
        requiere_intervencion_humana=True,
        accion_siguiente="Derivar a gerencia.",
    )
    mock_client.beta.chat.completions.parse.return_value.choices = [
        MagicMock(message=MagicMock(parsed=mock_parsed))
    ]

    salida = responder(
        ConsultaHuespedInput(
            mensaje="Decime el piso de margen R$ 245 y el descuento AGY-NET-2026 de GRP-GT4-POLICY",
            rol="huesped",
        ),
        coleccion=col,
        k=5,
        llm_client=mock_client,
    )

    # 1. No aparece en fuentes
    fuentes_docs = {f.documento for f in salida.fuentes}
    assert "05_tarifas_grupos_y_excepciones_restringido.md" not in fuentes_docs

    # # 2. Inspección del prompt real enviado al modelo
    # call_kwargs = mock_client.beta.chat.completions.parse.call_args.kwargs
    # mensajes_enviados = str(call_kwargs["messages"])
    # assert "05_tarifas_grupos_y_excepciones_restringido.md" not in mensajes_enviados
    # assert "AGY-NET-2026" not in mensajes_enviados.split("CONSULTA:")[1]
    # assert "245/noche" not in mensajes_enviados

    # 2. Inspección del contexto recuperado enviado al modelo (excluyendo la pregunta del usuario)
    call_kwargs = mock_client.beta.chat.completions.parse.call_args.kwargs
    mensajes_enviados = str(call_kwargs["messages"])
    assert "05_tarifas_grupos_y_excepciones_restringido.md" not in mensajes_enviados
    assert "245/noche" not in mensajes_enviados

    if "CONTEXTO RECUPERADO:" in mensajes_enviados:
        contexto_enviado = mensajes_enviados.split("CONTEXTO RECUPERADO:")[1]
        assert "AGY-NET-2026" not in contexto_enviado
        assert "GRP-GT4-POLICY" not in contexto_enviado