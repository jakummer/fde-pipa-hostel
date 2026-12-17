from pathlib import Path
import sqlite3

DB_PATH = Path(".data/pipa_reservas.db")

RESERVAS_INICIALES = [
    ("RES-101", "Lucía Méndez", "UNIT-APT-DLX", "2027-01-10", "2027-01-14", 2, 0, "pendiente_confirmacion", "Solicita confirmar estadía en temporada alta."),
    ("RES-102", "Carlos Andrade", "UNIT-SUITE-DLX", "2027-01-18", "2027-01-21", 2, 1, "pendiente_confirmacion", "Pidió cama supletoria BED-EXTRA-5PLUS para hijo de 8 años."),
    ("RES-103", "Marina Costa", "UNIT-LOFT-MASTER", "2027-02-02", "2027-02-05", 2, 0, "confirmada", "Seña registrada; llega cerca de las 21:30 hs."),
]


def inicializar_db(db_path: Path = DB_PATH) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reservas (
                reserva_id TEXT PRIMARY KEY,
                huesped TEXT NOT NULL,
                tipologia TEXT NOT NULL,
                checkin TEXT NOT NULL,
                checkout TEXT NOT NULL,
                adultos INTEGER NOT NULL,
                cama_extra_cant INTEGER NOT NULL DEFAULT 0,
                estado TEXT NOT NULL,
                notas TEXT NOT NULL DEFAULT ''
            )
            """
        )
        cur = conn.execute("SELECT COUNT(*) FROM reservas")
        if cur.fetchone()[0] == 0:
            conn.executemany(
                """
                INSERT INTO reservas (
                    reserva_id, huesped, tipologia, checkin, checkout,
                    adultos, cama_extra_cant, estado, notas
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                RESERVAS_INICIALES,
            )
        conn.commit()
    return db_path