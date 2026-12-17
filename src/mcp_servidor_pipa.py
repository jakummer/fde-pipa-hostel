import json
import sqlite3
from typing import Annotated

from mcp.server.fastmcp import FastMCP

from db_pipa import DB_PATH, inicializar_db

mcp = FastMCP("Pipa-Panorama-MCP")

ESTADOS_VALIDOS = {"pendiente_confirmacion", "confirmada", "cancelada"}


def _conectar() -> sqlite3.Connection:
    inicializar_db(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@mcp.tool()
def consultar_reserva(
    reserva_id: Annotated[str, "Código de reserva del huésped, por ejemplo RES-101"]
) -> str:
    """Consulta en SQLite el detalle y estado actual de una reserva en Pipa Panorama. Es de solo lectura."""
    codigo = reserva_id.strip().upper()
    with _conectar() as conn:
        fila = conn.execute(
            "SELECT * FROM reservas WHERE reserva_id = ?", (codigo,)
        ).fetchone()
    if not fila:
        return f"No se encontró ninguna reserva con ID '{codigo}'."
    return json.dumps(dict(fila), ensure_ascii=False)


@mcp.tool()
def actualizar_estado_reserva(
    reserva_id: Annotated[str, "Código de reserva, por ejemplo RES-101"],
    nuevo_estado: Annotated[
        str, "Nuevo estado: 'pendiente_confirmacion', 'confirmada' o 'cancelada'"
    ],
    nota_operativa: Annotated[
        str, "Motivo o nota breve del cambio de estado"
    ] = "",
) -> str:
    """Actualiza el estado de una reserva en SQLite. Es una acción de escritura que modifica datos."""
    codigo = reserva_id.strip().upper()
    estado = nuevo_estado.strip().lower()
    if estado not in ESTADOS_VALIDOS:
        return (
            f"Error: estado '{estado}' no válido. "
            f"Estados permitidos: {sorted(ESTADOS_VALIDOS)}."
        )

    with _conectar() as conn:
        actual = conn.execute(
            "SELECT estado, notas FROM reservas WHERE reserva_id = ?", (codigo,)
        ).fetchone()
        if not actual:
            return f"Error: no existe la reserva '{codigo}'."

        notas_actuales = actual["notas"] or ""
        nueva_nota = (
            f"{notas_actuales} | {nota_operativa.strip()}".strip(" |")
            if nota_operativa.strip()
            else notas_actuales
        )
        conn.execute(
            "UPDATE reservas SET estado = ?, notas = ? WHERE reserva_id = ?",
            (estado, nueva_nota, codigo),
        )
        conn.commit()

    return f"Éxito: reserva {codigo} actualizada a estado '{estado}'."


if __name__ == "__main__":
    mcp.run()