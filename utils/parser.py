import io
import numpy as np
import pandas as pd
import streamlit as st

from utils.tracks import TrackConfig, TrackSector

TRACK_LENGTH = 5793  # Запасная длина по умолчанию (Monza), если конфиг не передан
REQUIRED_COLS = ["DISTANCE", "SPEED", "THROTTLE", "BRAKE", "STEERANGLE", "GEAR"]


def _attach_lap_time(df: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет кумулятивное время круга (с) интегрированием шага dx=1м по скорости."""
    speed_ms = np.maximum(df["SPEED"].values / 3.6, 5.0)
    dt = np.zeros_like(speed_ms)
    dt[1:] = 1.0 / speed_ms[1:]
    df["LAP_TIME"] = np.cumsum(dt)
    return df


def parse_csv_bytes(
    raw_bytes: bytes,
    filename: str = "telemetry.csv",
    track_length: int | None = None,
) -> tuple[pd.DataFrame | None, str | None]:
    """
    Чистый парсер байтов CSV без привязки к UI (можно вызывать из CLI-скриптов).
    Если track_length=None — длина трассы определяется автоматически из файла.
    """
    try:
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
            return None, f"⚠️ Не удалось найти строку заголовков (Time, Distance) в файле «{filename}»."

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
            return None, f"⚠️ Колонка 'DISTANCE' не найдена в файле «{filename}». Доступные: {df.columns.tolist()}"

        df.dropna(subset=["DISTANCE"], inplace=True)
        df.reset_index(drop=True, inplace=True)

        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            return None, f"⚠️ В файле «{filename}» отсутствуют колонки: {missing}."

        if df["SPEED"].max() < 100:
            df["SPEED"] = df["SPEED"] * 3.6

        for col in ("THROTTLE", "BRAKE"):
            if df[col].max() <= 1.5:
                df[col] = df[col] * 100

        target_len = track_length if track_length is not None else max(int(round(df["DISTANCE"].max())), 100)
        common_dist = np.arange(0, target_len + 1, 1, dtype=float)
        interpolated = {"DISTANCE": common_dist}
        for col in REQUIRED_COLS[1:]:
            interpolated[col] = np.interp(common_dist, df["DISTANCE"].values, df[col].values)

        df_out = pd.DataFrame(interpolated)
        return _attach_lap_time(df_out), None

    except Exception as exc:
        return None, f"❌ Ошибка при чтении «{filename}»: {exc}"


def load_telemetry(uploaded_file, track_length: int | None = None) -> pd.DataFrame | None:
    """Обёртка над parse_csv_bytes для работы со Streamlit file_uploader."""
    raw_bytes = uploaded_file.read()
    df, err = parse_csv_bytes(raw_bytes, filename=uploaded_file.name, track_length=track_length)
    if err:
        st.warning(err)
        return None
    return df


def generate_demo_telemetry(track: TrackConfig | None = None) -> dict[str, pd.DataFrame]:
    """
    Универсальный генератор синтетической телеметрии для ЛЮБОЙ трассы из TrackConfig.
    """
    if track is None:
        length_m = TRACK_LENGTH
        top_speed = 280.0
        sectors = [
            TrackSector("T1-T2", 700, 1000, 845, 74.0, 82.0),
            TrackSector("T4-T5", 1950, 2150, 2050, 98.0, -70.0),
            TrackSector("T6", 2300, 2500, 2400, 152.0, 52.0),
            TrackSector("T7", 2700, 2900, 2800, 144.0, 56.0),
            TrackSector("T8-T10", 3750, 4150, 3950, 168.0, -48.0),
            TrackSector("T11", 4900, 5200, 5060, 146.0, 64.0),
        ]
    else:
        length_m = track.length_m
        top_speed = track.top_speed_kmh
        sectors = track.sectors

    dist = np.arange(0, length_m + 1, 1, dtype=float)
    rng = np.random.default_rng(42)

    profiles = {
        "ref":     {"top_v": top_speed,       "brake_shift": 0,   "v_pen": 0.0,  "coast": 0,  "jitter": 0.3},
        "pb":      {"top_v": top_speed - 3.0, "brake_shift": -15, "v_pen": -4.0, "coast": 10, "jitter": 0.8},
        "current": {"top_v": top_speed - 6.0, "brake_shift": -30, "v_pen": -8.5, "coast": 26, "jitter": 2.1},
    }

    result: dict[str, pd.DataFrame] = {}

    for key, cfg in profiles.items():
        speed = np.full_like(dist, cfg["top_v"])
        throttle = np.full_like(dist, 100.0)
        brake = np.zeros_like(dist)
        steer = rng.normal(0.0, cfg["jitter"] * 0.25, size=dist.shape)

        for idx, sec in enumerate(sectors):
            apex = sec.apex_m if sec.apex_m is not None else (sec.start_m + sec.end_m) // 2

            local_b_shift = cfg["brake_shift"]
            local_v_pen = cfg["v_pen"]
            local_coast = cfg["coast"]
            if key == "current" and sec.needs_braking and (idx % 4 == 1):
                local_b_shift = -6
                local_v_pen = -1.5
                local_coast = 0

            if not sec.needs_braking:
                in_turn = (dist >= sec.start_m) & (dist <= sec.end_m)
                turn_pos = (dist[in_turn] - sec.start_m) / max(sec.end_m - sec.start_m, 1)
                if sec.min_speed_kmh < cfg["top_v"] - 10:
                    target_v = max(60.0, sec.min_speed_kmh + local_v_pen * 0.5)
                    speed[in_turn] = cfg["top_v"] - (cfg["top_v"] - target_v) * np.sin(turn_pos * np.pi)
                    throttle[in_turn] = 88.0 if key == "ref" else 74.0
                steer[in_turn] = sec.steer_angle * np.sin(turn_pos * np.pi) + rng.normal(
                    0.0, cfg["jitter"] * 0.5, size=in_turn.sum()
                )
                continue

            b_pt = max(sec.start_m + 5, sec.start_m + 45 + local_b_shift)
            if b_pt >= apex:
                b_pt = max(sec.start_m + 2, apex - 40)

            target_v = max(45.0, sec.min_speed_kmh + local_v_pen)

            brake_len = max(apex - b_pt, 20)
            in_brake = (dist >= b_pt) & (dist <= apex)
            t_b = (dist[in_brake] - b_pt) / brake_len

            speed[in_brake] = cfg["top_v"] - (cfg["top_v"] - target_v) * np.sin(t_b * np.pi / 2)
            trail_factor = 1.0 - 0.65 * t_b if key == "ref" else np.maximum(0.0, 1.0 - 1.35 * t_b)
            brake[in_brake] = np.clip(95.0 * trail_factor, 0.0, 100.0)
            throttle[in_brake] = 0.0

            if local_coast > 0:
                coast_start = max(sec.start_m, b_pt - local_coast)
                in_coast = (dist >= coast_start) & (dist < b_pt)
                throttle[in_coast] = 0.0
                speed[in_coast] -= 3.5

            exit_m = sec.end_m
            exit_len = max(exit_m - apex, 20)
            in_exit = (dist > apex) & (dist <= exit_m)
            t_e = (dist[in_exit] - apex) / exit_len
            speed[in_exit] = target_v + (cfg["top_v"] * 0.88 - target_v) * (t_e ** 0.85)
            throttle[in_exit] = np.clip(25.0 + 75.0 * (t_e ** 0.7), 0.0, 100.0)

            in_turn = (dist >= b_pt + 15) & (dist <= exit_m - 10)
            turn_pos = (dist[in_turn] - (b_pt + 15)) / max((exit_m - 10) - (b_pt + 15), 1)
            steer[in_turn] = sec.steer_angle * np.sin(turn_pos * np.pi) + rng.normal(
                0.0, cfg["jitter"], size=in_turn.sum()
            )

        gear = np.select(
            [speed < 85, speed < 125, speed < 165, speed < 205, speed < 245],
            [1, 2, 3, 4, 5],
            default=6,
        ).astype(float)

        df = pd.DataFrame({
            "DISTANCE": dist,
            "SPEED": np.clip(speed, 40.0, 310.0),
            "THROTTLE": np.clip(throttle, 0.0, 100.0),
            "BRAKE": np.clip(brake, 0.0, 100.0),
            "STEERANGLE": steer,
            "GEAR": gear,
        })
        result[key] = _attach_lap_time(df)

    return result