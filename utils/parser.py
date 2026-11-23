import io
import numpy as np
import pandas as pd
import streamlit as st

TRACK_LENGTH = 5793  # Полная длина трассы Монца, м
REQUIRED_COLS = ["DISTANCE", "SPEED", "THROTTLE", "BRAKE", "STEERANGLE", "GEAR"]


def _attach_lap_time(df: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет кумулятивное время круга (с) интегрированием шага dx=1м по скорости."""
    speed_ms = np.maximum(df["SPEED"].values / 3.6, 5.0)
    dt = np.zeros_like(speed_ms)
    dt[1:] = 1.0 / speed_ms[1:]
    df["LAP_TIME"] = np.cumsum(dt)
    return df


def load_telemetry(uploaded_file) -> pd.DataFrame | None:
    """
    Надёжное чтение CSV-файла телеметрии MoTeC / ACC.
    Возвращает DataFrame с интерполяцией на каждый метр трассы и расчётом LAP_TIME.
    """
    try:
        raw_bytes = uploaded_file.read()
        raw_text = raw_bytes.decode("utf-8-sig", errors="replace")
        lines = raw_text.splitlines()

        header_idx = None
        sep = ","

        for idx, line in enumerate(lines[:30]):
            clean = line.replace('"', '').replace("'", "").strip().lower()
            if clean.startswith("time,distance") or clean.startswith("time;distance"):
                sep = ";" if ";" in line else ","
                header_idx = idx
                break
            for try_sep in (",", ";"):
                parts = [p.replace('"', '').replace("'", "").strip().lower() for p in line.split(try_sep)]
                if len(parts) >= 2 and parts[0] == "time" and parts[1] == "distance":
                    sep = try_sep
                    header_idx = idx
                    break
            if header_idx is not None:
                break

        if header_idx is None:
            st.warning(
                f"⚠️ Не удалось найти строку заголовков (Time, Distance) "
                f"в первых 30 строках файла «{uploaded_file.name}»."
            )
            return None

        all_skip = list(range(0, header_idx))
        all_skip.append(header_idx + 1)

        df = pd.read_csv(
            io.StringIO("\n".join(lines)),
            sep=sep,
            engine="python",
            on_bad_lines="skip",
            quotechar='"',
            skiprows=all_skip,
        )

        df.columns = (
            df.columns
            .str.replace('"', '', regex=False)
            .str.replace("'", '', regex=False)
            .str.strip()
            .str.upper()
        )

        if not df.empty:
            first_row = df.iloc[0]
            is_text_row = True
            for val in first_row:
                try:
                    float(val)
                    is_text_row = False
                    break
                except (ValueError, TypeError):
                    continue
            if is_text_row:
                df = df.iloc[1:].reset_index(drop=True)

        df = df.apply(pd.to_numeric, errors="coerce")
        df.dropna(how="all", inplace=True)
        df.reset_index(drop=True, inplace=True)

        if "DISTANCE" not in df.columns:
            st.warning(
                f"⚠️ Колонка 'DISTANCE' не найдена в файле «{uploaded_file.name}».\n\n"
                f"Доступные колонки в файле: {df.columns.tolist()}"
            )
            return None

        df.dropna(subset=["DISTANCE"], inplace=True)
        df.reset_index(drop=True, inplace=True)

        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            st.warning(
                f"⚠️ В файле «{uploaded_file.name}» отсутствуют колонки: {missing}\n\n"
                f"Доступные колонки: {df.columns.tolist()}"
            )
            return None

        if df["SPEED"].max() < 100:
            df["SPEED"] = df["SPEED"] * 3.6

        for col in ("THROTTLE", "BRAKE"):
            if df[col].max() <= 1.5:
                df[col] = df[col] * 100

        common_dist = np.arange(0, TRACK_LENGTH + 1, 1, dtype=float)
        interpolated = {"DISTANCE": common_dist}
        for col in REQUIRED_COLS[1:]:
            interpolated[col] = np.interp(
                common_dist, df["DISTANCE"].values, df[col].values
            )
        df_out = pd.DataFrame(interpolated)
        return _attach_lap_time(df_out)

    except Exception as exc:
        st.error(f"❌ Ошибка при чтении «{uploaded_file.name}»: {exc}")
        return None


def generate_demo_telemetry() -> dict[str, pd.DataFrame]:
    """
    Генерирует реалистичную синтетическую телеметрию для Монцы (3 круга)
    для демонстрации работы приложения без загрузки CSV.
    """
    dist = np.arange(0, TRACK_LENGTH + 1, 1, dtype=float)
    rng = np.random.default_rng(42)

    # Повороты: (начало_торм, апекс, конец, мин_скорость_ref, угол_руля)
    corners = [
        (745, 860, 1020, 74.0, 82.0),     # T1-T2 Prima Variante
        (1990, 2060, 2170, 98.0, -70.0),  # T4-T5 Roggia
        (2345, 2410, 2520, 152.0, 52.0),  # T6 Lesmo 1
        (2745, 2810, 2920, 144.0, 56.0),  # T7 Lesmo 2
        (3810, 3960, 4170, 168.0, -48.0), # T8-T10 Ascari
        (4945, 5070, 5240, 146.0, 64.0),  # T11 Parabolica
    ]

    profiles = {
        "ref":     {"top_v": 280.0, "brake_shift": 0,   "v_pen": 0.0,  "coast": 0,  "jitter": 0.3},
        "pb":      {"top_v": 277.0, "brake_shift": -15, "v_pen": -4.0, "coast": 10, "jitter": 0.8},
        "current": {"top_v": 274.0, "brake_shift": -32, "v_pen": -8.5, "coast": 28, "jitter": 2.1},
    }

    result: dict[str, pd.DataFrame] = {}

    for key, cfg in profiles.items():
        speed = np.full_like(dist, cfg["top_v"])
        throttle = np.full_like(dist, 100.0)
        brake = np.zeros_like(dist)
        steer = rng.normal(0.0, cfg["jitter"] * 0.25, size=dist.shape)

        for b_start, apex, exit_m, min_v, s_angle in corners:
            b_pt = b_start + cfg["brake_shift"]
            target_v = min_v + cfg["v_pen"]

            # Зона торможения до апекса
            brake_len = max(apex - b_pt, 20)
            in_brake = (dist >= b_pt) & (dist <= apex)
            t_b = (dist[in_brake] - b_pt) / brake_len

            speed[in_brake] = cfg["top_v"] - (cfg["top_v"] - target_v) * np.sin(t_b * np.pi / 2)
            # Эмуляция trail braking (плавный спад тормоза к апексу)
            trail_factor = 1.0 - 0.75 * t_b if key == "ref" else np.maximum(0.0, 1.0 - 1.15 * t_b)
            brake[in_brake] = np.clip(95.0 * trail_factor, 0.0, 100.0)
            throttle[in_brake] = 0.0

            # Накат (coasting) перед точкой торможения для current/pb
            if cfg["coast"] > 0:
                in_coast = (dist >= b_pt - cfg["coast"]) & (dist < b_pt)
                throttle[in_coast] = 0.0
                speed[in_coast] -= 3.5

            # Выход из поворота
            exit_len = max(exit_m - apex, 20)
            in_exit = (dist > apex) & (dist <= exit_m)
            t_e = (dist[in_exit] - apex) / exit_len
            speed[in_exit] = target_v + (cfg["top_v"] * 0.88 - target_v) * (t_e ** 0.85)
            throttle[in_exit] = np.clip(25.0 + 75.0 * (t_e ** 0.7), 0.0, 100.0)

            # Угол руля в повороте
            in_turn = (dist >= b_pt + 20) & (dist <= exit_m - 15)
            turn_pos = (dist[in_turn] - (b_pt + 20)) / max((exit_m - 15) - (b_pt + 20), 1)
            steer[in_turn] = s_angle * np.sin(turn_pos * np.pi) + rng.normal(0.0, cfg["jitter"], size=in_turn.sum())

        # Расчёт передач от скорости
        gear = np.select(
            [speed < 85, speed < 125, speed < 165, speed < 205, speed < 245],
            [1, 2, 3, 4, 5],
            default=6,
        ).astype(float)

        df = pd.DataFrame({
            "DISTANCE": dist,
            "SPEED": np.clip(speed, 40.0, 300.0),
            "THROTTLE": np.clip(throttle, 0.0, 100.0),
            "BRAKE": np.clip(brake, 0.0, 100.0),
            "STEERANGLE": steer,
            "GEAR": gear,
        })
        result[key] = _attach_lap_time(df)

    return result