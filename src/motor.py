import os
import time
from typing import Literal, Optional

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Falta OPENAI_API_KEY en el entorno o en el archivo .env")

client = OpenAI(api_key=api_key)

CategoriaConsulta = Literal[
    "cotizacion_reserva",
    "disponibilidad",
    "reglas_horarios",
    "excepcion_humana",
    "otra",
]


class ConsultaHuespedInput(BaseModel):
    mensaje: str = Field(
        ...,
        min_length=1,
        description="Texto original de la consulta enviada por el huésped",
    )
    canal: Literal["whatsapp"] = Field(
        default="whatsapp",
        description="Canal de origen de la consulta",
    )
    idioma_sugerido: Optional[Literal["es", "pt", "en", "auto"]] = Field(
        default="auto",
        description="Idioma esperado o 'auto' para detección automática",
    )


class RespuestaOperativa(BaseModel):
    categoria: CategoriaConsulta = Field(
        ..., description="Categoría principal de la consulta del huésped"
    )
    resumen: str = Field(
        ..., description="Resumen breve y claro de la solicitud en español"
    )
    requiere_intervencion_humana: bool = Field(
        ...,
        description=(
            "True si implica grupos (>4 habitaciones), mascotas, descuentos, "
            "pedidos especiales, cambios/reclamos o confirmación de reserva"
        ),
    )
    accion_siguiente: str = Field(
        ..., description="Siguiente paso operativo o borrador de respuesta sugerido"
    )


FICHA_PIPA_PANORAMA = """
Alojamiento: Pipa Panorama Flats & Apartamentos (Travessa dos Flamingos 171, Pipa, Brasil).
Unidades (10 tipologías): Loft Master con bañera de hidromasaje (sin cocina), Habitación Doble con bañera de hidromasaje, Suite, Suite Deluxe, Suite Premier, Suite Executive (sin cocina), Apartamento Deluxe, Apartamento Deluxe de 2 dormitorios con balcón, Apartamento - Planta baja y Habitación Doble Económica.
Servicios: Piscina al aire libre todo el año, bañera de hidromasaje, clases de yoga, jardín, terraza, WiFi gratis, parking privado gratis (sin reserva previa). Traslado aeropuerto y limpieza diaria son de pago.
Normas: Check-in de 15:00 a 23:00 (requiere documento con foto y tarjeta de crédito); check-out hasta las 11:00. Horario sin ruido de 22:00 a 07:00. No se admiten mascotas ni está permitido fumar. Cama supletoria a petición (>5 años) a R$ 90 por persona y noche. Grupos de más de 4 habitaciones pueden tener condiciones especiales.
""".strip()


def consultar_llm(entrada: ConsultaHuespedInput | str) -> dict:
    modelo_entrada = (
        entrada
        if isinstance(entrada, ConsultaHuespedInput)
        else ConsultaHuespedInput(mensaje=entrada)
    )
    inicio = time.perf_counter()

    try:
        response = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente operativo de pre-producción para Pipa Panorama "
                        "Flats & Apartamentos. Usa únicamente la información provista en la "
                        "ficha del alojamiento; no inventes precios base ni disponibilidad "
                        "confirmada. Clasifica la consulta, resume el caso, marca "
                        "requiere_intervencion_humana=True ante excepciones, grupos (>4 "
                        "habitaciones), mascotas, cambios/reclamos o confirmaciones "
                        "sensibles, y sugiere una acción siguiente clara.\n\n"
                        f"{FICHA_PIPA_PANORAMA}"
                    ),
                },
                {"role": "user", "content": modelo_entrada.mensaje},
            ],
            response_format=RespuestaOperativa,
        )
    except Exception as exc:
        latencia_seg = round(time.perf_counter() - inicio, 3)
        return {
            "error": str(exc),
            "latencia_seg": latencia_seg,
            "tokens_in": 0,
            "tokens_out": 0,
            "costo_usd": 0.0,
        }

    latencia_seg = round(time.perf_counter() - inicio, 3)
    uso = response.usage
    prompt_tokens = uso.prompt_tokens if uso else 0
    completion_tokens = uso.completion_tokens if uso else 0
    costo_usd = round(
        (prompt_tokens * 0.15 + completion_tokens * 0.60) / 1_000_000, 6
    )
    parsed = response.choices[0].message.parsed

    return {
        "entrada": modelo_entrada.model_dump(),
        "salida": parsed.model_dump() if parsed else {},
        "latencia_seg": latencia_seg,
        "tokens_in": prompt_tokens,
        "tokens_out": completion_tokens,
        "costo_usd": costo_usd,
    }


if __name__ == "__main__":
    benchmark_casos = [
        # 3 consultas estándar
        ("estandar_1", "Hola, ¿a qué hora es el check-in y el check-out?"),
        ("estandar_2", "¿El estacionamiento y el WiFi son gratis? ¿Tienen traslado al aeropuerto?"),
        ("estandar_3", "Quisiera cotizar un Apartamento Deluxe para 2 adultos del 10 al 14 de enero."),
        # 1 consulta ambigua
        ("ambigua_1", "Hola, ¿se puede ir con chicos y ver qué onda para la semana que viene?"),
        # 1 consulta fuera de tema
        ("fuera_de_tema_1", "¿Me pasás una receta de brownie sin gluten o el pronóstico de Fórmula 1?"),
    ]

    resultados = []
    for tipo, texto in benchmark_casos:
        res = consultar_llm(ConsultaHuespedInput(mensaje=texto))
        res["tipo_benchmark"] = tipo
        resultados.append(res)
        print(f"=== [{tipo}] {texto} ===")
        print(res)

    print("\n=== RESUMEN BENCHMARK (5 CONSULTAS) ===")
    total_lat = 0.0
    total_in = 0
    total_out = 0
    total_costo = 0.0
    for idx, r in enumerate(resultados, start=1):
        lat = r.get("latencia_seg", 0.0)
        t_in = r.get("tokens_in", 0)
        t_out = r.get("tokens_out", 0)
        cost = r.get("costo_usd", 0.0)
        cat = r.get("salida", {}).get("categoria", "error")
        hum = r.get("salida", {}).get("requiere_intervencion_humana", "N/A")
        total_lat += lat
        total_in += t_in
        total_out += t_out
        total_costo += cost
        print(
            f"#{idx} ({r['tipo_benchmark']}) | cat={cat} | hitl={hum} | "
            f"lat={lat}s | in={t_in} | out={t_out} | usd={cost}"
        )
    print(
        f"TOTALES -> lat_acum={round(total_lat, 3)}s | "
        f"tokens_in={total_in} | tokens_out={total_out} | costo_usd={round(total_costo, 6)}"
    )