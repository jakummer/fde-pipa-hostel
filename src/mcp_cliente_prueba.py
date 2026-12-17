import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PYTHON_EXE = sys.executable
SERVIDOR_SCRIPT = str(Path(__file__).resolve().parent / "mcp_servidor_pipa.py")


async def main():
    servidor = StdioServerParameters(command=PYTHON_EXE, args=[SERVIDOR_SCRIPT])
    async with stdio_client(servidor) as (lectura, escritura):
        async with ClientSession(lectura, escritura) as sesion:
            await sesion.initialize()

            tools_resp = await sesion.list_tools()
            print("=== HERRAMIENTAS EXPUESTAS POR EL SERVIDOR MCP ===")
            for tool in tools_resp.tools:
                print(f"- {tool.name}: {tool.description}")

            print("\n=== LLAMADA DE LECTURA: consultar_reserva('RES-101') ===")
            r_lectura = await sesion.call_tool("consultar_reserva", {"reserva_id": "RES-101"})
            print(r_lectura.content[0].text)

            print("\n=== LLAMADA DE ESCRITURA: actualizar_estado_reserva('RES-101', 'confirmada') ===")
            r_escritura = await sesion.call_tool(
                "actualizar_estado_reserva",
                {
                    "reserva_id": "RES-101",
                    "nuevo_estado": "confirmada",
                    "nota_operativa": "Confirmada en prueba MCP",
                },
            )
            print(r_escritura.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())