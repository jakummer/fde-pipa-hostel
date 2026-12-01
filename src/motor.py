import os
import time
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class RespuestaOperativa(BaseModel):
    categoria: str = Field(..., description="Categoría o motivo principal de la consulta")
    resumen: str = Field(..., description="Resumen breve de la solicitud")
    requiere_intervencion_humana: bool = Field(
        ..., description="True si requiere validación manual o excepción"
    )
    accion_siguiente: str = Field(..., description="Paso siguiente o respuesta sugerida")


def consultar_llm(texto: str) -> dict:
    inicio = time.perf_counter()

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Eres un asistente operativo. Clasifica la consulta, resume el caso, "
                    "indica si requiere intervención humana y sugiere el siguiente paso."
                ),
            },
            {"role": "user", "content": texto},
        ],
        response_format=RespuestaOperativa,
    )

    latencia_seg = round(time.perf_counter() - inicio, 3)
    uso = response.usage
    costo_usd = round(
        (uso.prompt_tokens * 0.15 + uso.completion_tokens * 0.60) / 1_000_000, 6
    )

    return {
        "salida": response.choices[0].message.parsed.model_dump(),
        "latencia_seg": latencia_seg,
        "tokens_in": uso.prompt_tokens,
        "tokens_out": uso.completion_tokens,
        "costo_usd": costo_usd,
    }


if __name__ == "__main__":
    consultas = [
        "Consulta 1: ...",
        "Consulta 2: ...",
        "Consulta 3: ...",
        "Consulta 4: ...",
        "Consulta 5: ...",
    ]

    for idx, q in enumerate(consultas, start=1):
        res = consultar_llm(q)
        print(f"=== Consulta {idx} ===")
        print(res)