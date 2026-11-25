import textwrap
import numpy as np
import pandas as pd
import requests

# Секторы трассы: (label, start_m, end_m)
SECTORS: list[tuple[str, int, int]] = [
    ("T1-T2 (Prima Variante)", 700, 1000),
    ("T4-T5 (Roggia)", 1950, 2150),
    ("T6 (Lesmo 1)", 2300, 2500),
    ("T7 (Lesmo 2)", 2700, 2900),
    ("T8-T10 (Ascari)", 3750, 4150),
    ("T11 (Parabolica)", 4900, 5200),
]

LABELS = {
    "current": "Текущий круг",
    "pb":      "Лучший круг (PB)",
    "ref":     "Эталон (Alien)",
}


def format_lap_time(seconds: float) -> str:
    """Форматирует секунды в гоночный формат М:СС.ммм."""
    mins = int(seconds // 60)
    rem = seconds % 60
    return f"{mins}:{rem:06.3f}"


def compute_driving_profile(df: pd.DataFrame) -> dict:
    """
    Вычисляет расширенные метрики стиля пилотажа и ошибок:
      - lap_time_sec / lap_time_str
      - max_speed
      - full_throttle_pct (газ >= 95%)
      - coasting_pct (накат: газ < 5% и тормоз < 5%)
      - overlap_pct (одновременное нажатие газа и тормоза > 10%)
      - trail_braking_pct (торможение с повёрнутым рулём)
      - steering_jitter (резкость/дрожание руля)
    """
    lap_time_sec = float(df["LAP_TIME"].iloc[-1]) if "LAP_TIME" in df.columns else 0.0
    max_speed = float(df["SPEED"].max())
    full_throttle = float((df["THROTTLE"] >= 95.0).mean() * 100.0)
    coasting = float(((df["THROTTLE"] < 5.0) & (df["BRAKE"] < 5.0)).mean() * 100.0)
    overlap = float(((df["THROTTLE"] > 10.0) & (df["BRAKE"] > 10.0)).mean() * 100.0)
    trail_braking = float(
        ((df["STEERANGLE"].abs() > 5.0) & (df["BRAKE"] > 5.0) & (df["BRAKE"] < 45.0)).mean() * 100.0
    )
    steer_diff = np.diff(df["STEERANGLE"].values)
    jitter = float(np.std(steer_diff)) if len(steer_diff) > 0 else 0.0

    return {
        "lap_time_sec": round(lap_time_sec, 3),
        "lap_time_str": format_lap_time(lap_time_sec),
        "max_speed": round(max_speed, 1),
        "full_throttle_pct": round(full_throttle, 1),
        "coasting_pct": round(coasting, 1),
        "overlap_pct": round(overlap, 2),
        "trail_braking_pct": round(trail_braking, 1),
        "steering_jitter": round(jitter, 2),
    }


def compute_sector_deltas(datasets: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame | None, str, str]:
    """
    Сравнивает время прохождения 6 секторов целевого круга против эталонного.
    Возвращает (DataFrame с дельтами, название целевого круга, название базового круга).
    """
    if len(datasets) < 2:
        return None, "", ""

    base_key = "ref" if "ref" in datasets else ("pb" if "pb" in datasets else next(iter(datasets)))
    target_key = "current" if "current" in datasets and base_key != "current" else (
        "pb" if "pb" in datasets and base_key != "pb" else next(k for k in datasets if k != base_key)
    )

    df_target = datasets[target_key]
    df_base = datasets[base_key]

    if "LAP_TIME" not in df_target.columns or "LAP_TIME" not in df_base.columns:
        return None, "", ""

    rows = []
    for label, s_start, s_end in SECTORS:
        t_mask = (df_target["DISTANCE"] >= s_start) & (df_target["DISTANCE"] <= s_end)
        b_mask = (df_base["DISTANCE"] >= s_start) & (df_base["DISTANCE"] <= s_end)
        if not t_mask.any() or not b_mask.any():
            continue

        t_time = float(df_target.loc[t_mask, "LAP_TIME"].iloc[-1] - df_target.loc[t_mask, "LAP_TIME"].iloc[0])
        b_time = float(df_base.loc[b_mask, "LAP_TIME"].iloc[-1] - df_base.loc[b_mask, "LAP_TIME"].iloc[0])
        delta = t_time - b_time

        rows.append({
            "Sector": label,
            "Delta": round(delta, 3),
            "TargetTime": round(t_time, 3),
            "BaseTime": round(b_time, 3),
        })

    return pd.DataFrame(rows), LABELS[target_key], LABELS[base_key]


def compute_sector_metrics(
    df: pd.DataFrame,
    sector_start: int,
    sector_end: int,
) -> dict | None:
    sector = df[(df["DISTANCE"] >= sector_start) & (df["DISTANCE"] <= sector_end)].copy()
    if sector.empty:
        return None

    braking = sector[sector["BRAKE"] > 5]
    if braking.empty:
        braking_point = sector_start
    else:
        braking_point = braking["DISTANCE"].iloc[0]

    after_brake = sector[sector["DISTANCE"] >= braking_point]
    if after_brake.empty:
        return None

    min_speed = after_brake["SPEED"].min()

    sample_dists = np.linspace(braking_point, sector_end, 10)
    rows = []
    for d in sample_dists:
        idx = (after_brake["DISTANCE"] - d).abs().idxmin()
        row = after_brake.loc[idx]
        rows.append({
            "Distance": round(float(row["DISTANCE"]), 1),
            "Speed":    round(float(row["SPEED"]), 1),
            "Brake":    round(float(row["BRAKE"]), 1),
            "Throttle": round(float(row["THROTTLE"]), 1),
            "Steer":    round(float(row["STEERANGLE"]), 1),
        })
    mini_table = pd.DataFrame(rows)

    return {
        "braking_point": round(braking_point, 1),
        "min_speed": round(min_speed, 1),
        "mini_table": mini_table,
    }


def generate_gemini_prompt(datasets: dict[str, pd.DataFrame]) -> str:
    data_block_parts: list[str] = []

    # Общая сводка профиля пилотажа
    profile_lines = ["### Общая сводка кругов\n"]
    for key in ("current", "pb", "ref"):
        if key not in datasets:
            continue
        prof = compute_driving_profile(datasets[key])
        profile_lines.append(
            f"- **{LABELS[key]}**: Время {prof['lap_time_str']} | Макс. скорость {prof['max_speed']} км/ч | "
            f"Накат (Coasting): {prof['coasting_pct']}% | Trail Braking: {prof['trail_braking_pct']}% | "
            f"Резкость руля: {prof['steering_jitter']}"
        )
    data_block_parts.append("\n".join(profile_lines))

    for sector_label, s_start, s_end in SECTORS:
        section_lines = [f"### {sector_label} ({s_start}м – {s_end}м)\n"]

        for key in ("current", "pb", "ref"):
            if key not in datasets:
                continue
            metrics = compute_sector_metrics(datasets[key], s_start, s_end)
            if metrics is None:
                continue

            lap_name = LABELS[key]
            section_lines.append(f"**{lap_name}**")
            section_lines.append(
                f"- Точка торможения: {metrics['braking_point']}м  "
                f"| Мин. скорость: {metrics['min_speed']} км/ч"
            )
            table_str = metrics["mini_table"].to_string(index=False)
            section_lines.append(f"```\n{table_str}\n```\n")

        data_block_parts.append("\n".join(section_lines))

    telemetry_data = "\n---\n".join(data_block_parts)

    loaded_laps = []
    if "current" in datasets:
        loaded_laps.append("1. Мой ТЕКУЩИЙ круг (на котором я совершаю ошибки и еду медленно).")
    if "pb" in datasets:
        loaded_laps.append("2. Мой ЛУЧШИЙ круг / PB (мой личный рекорд, к которому я хочу вернуться).")
    if "ref" in datasets:
        loaded_laps.append("3. ЭТАЛОННЫЙ круг / Alien (идеальный круг профессионального гонщика).")
    laps_description = "\n".join(loaded_laps)

    prompt = textwrap.dedent(f"""\
Роль: Ты — элитный гоночный инженер Aston Martin GT3. Перед тобой структурированные данные телеметрии моих кругов на трассе Монца:
{laps_description}

Изучи сводные метрики (включая процент наката и плавность руля) и мини-таблицы по каждому повороту.
Объясни мне простым человеческим языком:
- Почему на ТЕКУЩЕМ круге я еду медленнее? В каких поворотах я укоротил/растянул торможение, ехал накатом или потерял на выходе?
- Что мне нужно перенять у ЭТАЛОНА, чтобы стать быстрее (trail braking на входе, ранний газ)?
- Дай конкретные советы под управление геймпадом 8bitDo.

Вот данные телеметрии для анализа:

{telemetry_data}
""")
    return prompt


def ask_gemini_engineer(prompt: str, api_key: str) -> str:
    """Отправляет промпт напрямую в Google Gemini REST API и возвращает текст разбора."""
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key.strip()}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4},
    }
    try:
        resp = requests.post(url, json=payload, timeout=45)
        if resp.status_code != 200:
            err_msg = resp.json().get("error", {}).get("message", resp.text)
            return f"❌ Ошибка Gemini API ({resp.status_code}): {err_msg}"
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as exc:
        return f"❌ Не удалось подключиться к Gemini API: {exc}"