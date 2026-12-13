import html
import textwrap
from datetime import datetime
import numpy as np
import pandas as pd
import requests

from utils.tracks import TrackConfig, TrackSector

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


def compute_driving_profile(
    df: pd.DataFrame,
    sector: TrackSector | None = None,
) -> dict:
    """Вычисляет метрики стиля пилотажа (по всему кругу или внутри выбранного сектора)."""
    if sector is not None:
        sub = df[(df["DISTANCE"] >= sector.start_m) & (df["DISTANCE"] <= sector.end_m)]
        if not sub.empty:
            df = sub

    if "LAP_TIME" in df.columns and len(df) >= 2:
        lap_time_sec = float(df["LAP_TIME"].iloc[-1] - (df["LAP_TIME"].iloc[0] if sector else 0.0))
    else:
        lap_time_sec = 0.0

    lap_time_str = f"{lap_time_sec:.3f} с" if sector is not None else format_lap_time(lap_time_sec)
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
        "lap_time_str": lap_time_str,
        "max_speed": round(max_speed, 1),
        "full_throttle_pct": round(full_throttle, 1),
        "coasting_pct": round(coasting, 1),
        "overlap_pct": round(overlap, 2),
        "trail_braking_pct": round(trail_braking, 1),
        "steering_jitter": round(jitter, 2),
    }

def compute_radar_profiles(
    datasets: dict[str, pd.DataFrame],
    track: TrackConfig,
    sector: TrackSector | None = None,
) -> dict[str, dict[str, float]]:
    """
    Нормализует 5 ключевых навыков пилотажа в шкалу 0–100 для Radar Chart
    (по всей трассе либо по конкретному выбранному сектору).
    """
    target_sectors = [sector] if sector is not None else track.sectors

    corner_speeds: dict[str, float] = {}
    for key, df in datasets.items():
        if not target_sectors:
            corner_speeds[key] = float(df["SPEED"].mean())
            continue
        speeds = []
        for sec in target_sectors:
            seg = df[(df["DISTANCE"] >= sec.start_m) & (df["DISTANCE"] <= sec.end_m)]
            if not seg.empty:
                speeds.append(float(seg["SPEED"].mean()))
        corner_speeds[key] = float(np.mean(speeds)) if speeds else float(df["SPEED"].mean())

    profiles_map = {k: compute_driving_profile(df, sector=sector) for k, df in datasets.items()}
    best_corner_speed = max(corner_speeds.values()) if corner_speeds else 150.0
    best_full_throttle = max(p["full_throttle_pct"] for p in profiles_map.values())
    best_trail = max(p["trail_braking_pct"] for p in profiles_map.values())

    radar_data: dict[str, dict[str, float]] = {}
    for key, prof in profiles_map.items():
        speed_score = np.clip(96.0 - (best_corner_speed - corner_speeds[key]) * 2.2, 25.0, 100.0)
        smooth_score = np.clip(100.0 - prof["steering_jitter"] * 13.5, 25.0, 100.0)

        if best_trail <= 0.05:
            # На скоростных участках без торможения (Curva Grande, Blanchimont) не штрафуем
            trail_score = 100.0 if (sector is not None and not sector.needs_braking) else 25.0
        else:
            trail_score = np.clip((prof["trail_braking_pct"] / best_trail) * 95.0, 25.0, 100.0)

        if best_full_throttle <= 0.05:
            throttle_score = 50.0
        else:
            throttle_score = np.clip((prof["full_throttle_pct"] / best_full_throttle) * 95.0, 30.0, 100.0)

        no_coast_score = np.clip(100.0 - prof["coasting_pct"] * 6.5, 20.0, 100.0)

        radar_data[key] = {
            "Темп в поворотах": round(float(speed_score), 1),
            "Плавность руля":   round(float(smooth_score), 1),
            "Trail Braking":    round(float(trail_score), 1),
            "Работа газом":     round(float(throttle_score), 1),
            "Без наката":       round(float(no_coast_score), 1),
        }
    return radar_data


def compute_optimal_lap(
    datasets: dict[str, pd.DataFrame],
    track: TrackConfig,
) -> dict | None:
    """
    Вычисляет теоретический идеальный круг (Optimal Lap) из пользовательских кругов
    (Текущий + PB), собирая лучшее прохождение каждого отрезка трассы.
    """
    user_keys = [k for k in ("current", "pb") if k in datasets]
    if len(user_keys) < 2:
        return None

    # Строим сплошную нарезку 0 .. length_m по границам секторов
    boundaries = [0]
    for sec in sorted(track.sectors, key=lambda s: s.start_m):
        if sec.start_m > boundaries[-1]:
            boundaries.append(sec.start_m)
        if sec.end_m > boundaries[-1] and sec.end_m <= track.length_m:
            boundaries.append(sec.end_m)
    if boundaries[-1] < track.length_m:
        boundaries.append(track.length_m)

    optimal_sec = 0.0
    from_current = 0
    from_pb = 0

    for i in range(len(boundaries) - 1):
        a, b = boundaries[i], boundaries[i + 1]
        best_seg_time = None
        best_owner = None
        for k in user_keys:
            df = datasets[k]
            seg = df[(df["DISTANCE"] >= a) & (df["DISTANCE"] <= b)]
            if len(seg) < 2 or "LAP_TIME" not in seg.columns:
                continue
            dt = float(seg["LAP_TIME"].iloc[-1] - seg["LAP_TIME"].iloc[0])
            if best_seg_time is None or dt < best_seg_time:
                best_seg_time = dt
                best_owner = k
        if best_seg_time is not None:
            optimal_sec += best_seg_time
            if best_owner == "current":
                from_current += 1
            else:
                from_pb += 1

    best_actual_sec = min(float(datasets[k]["LAP_TIME"].iloc[-1]) for k in user_keys)
    gain_sec = max(0.0, best_actual_sec - optimal_sec)

    return {
        "optimal_sec": round(optimal_sec, 3),
        "optimal_str": format_lap_time(optimal_sec),
        "best_actual_str": format_lap_time(best_actual_sec),
        "gain_sec": round(gain_sec, 3),
        "segments_current": from_current,
        "segments_pb": from_pb,
    }


def compute_sector_metrics(df: pd.DataFrame, sector: TrackSector) -> dict | None:
    """Вычисляет метрики для заданного TrackSector (с учётом needs_braking)."""
    seg = df[(df["DISTANCE"] >= sector.start_m) & (df["DISTANCE"] <= sector.end_m)].copy()
    if seg.empty:
        return None

    braking_point: float | None = None
    if sector.needs_braking:
        braking = seg[seg["BRAKE"] > 5]
        braking_point = float(braking["DISTANCE"].iloc[0]) if not braking.empty else float(sector.start_m)
        analysis_seg = seg[seg["DISTANCE"] >= braking_point]
    else:
        analysis_seg = seg

    if analysis_seg.empty:
        analysis_seg = seg

    min_speed = float(analysis_seg["SPEED"].min())

    start_sample = braking_point if braking_point is not None else float(sector.start_m)
    sample_dists = np.linspace(start_sample, sector.end_m, 10)
    rows = []
    for d in sample_dists:
        idx = (analysis_seg["DISTANCE"] - d).abs().idxmin()
        row = analysis_seg.loc[idx]
        rows.append({
            "Distance": round(float(row["DISTANCE"]), 1),
            "Speed":    round(float(row["SPEED"]), 1),
            "Brake":    round(float(row["BRAKE"]), 1),
            "Throttle": round(float(row["THROTTLE"]), 1),
            "Steer":    round(float(row["STEERANGLE"]), 1),
        })
    mini_table = pd.DataFrame(rows)

    return {
        "braking_point": round(braking_point, 1) if braking_point is not None else None,
        "min_speed": round(min_speed, 1),
        "mini_table": mini_table,
    }


def compute_sector_deltas(
    datasets: dict[str, pd.DataFrame],
    track: TrackConfig,
) -> tuple[pd.DataFrame | None, str, str]:
    """Сравнивает время прохождения всех секторов трассы против эталона."""
    if len(datasets) < 2 or not track.sectors:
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
    for sec in track.sectors:
        t_mask = (df_target["DISTANCE"] >= sec.start_m) & (df_target["DISTANCE"] <= sec.end_m)
        b_mask = (df_base["DISTANCE"] >= sec.start_m) & (df_base["DISTANCE"] <= sec.end_m)
        if not t_mask.any() or not b_mask.any():
            continue

        t_time = float(df_target.loc[t_mask, "LAP_TIME"].iloc[-1] - df_target.loc[t_mask, "LAP_TIME"].iloc[0])
        b_time = float(df_base.loc[b_mask, "LAP_TIME"].iloc[-1] - df_base.loc[b_mask, "LAP_TIME"].iloc[0])

        rows.append({
            "Sector": sec.name,
            "Delta": round(t_time - b_time, 3),
            "TargetTime": round(t_time, 3),
            "BaseTime": round(b_time, 3),
            "TurnsCount": sec.turns_count,
        })

    return pd.DataFrame(rows), LABELS[target_key], LABELS[base_key]


def diagnose_top_bottleneck(
    datasets: dict[str, pd.DataFrame],
    track: TrackConfig,
) -> dict | None:
    """Находит поворот с максимальной потерей времени и формирует точный диагноз."""
    delta_df, t_label, b_label = compute_sector_deltas(datasets, track)
    if delta_df is None or delta_df.empty:
        return None

    worst_row = delta_df.loc[delta_df["Delta"].idxmax()]
    if worst_row["Delta"] <= 0:
        return None

    sector_obj = next((s for s in track.sectors if s.name == worst_row["Sector"]), None)
    if sector_obj is None:
        return None

    base_key = "ref" if "ref" in datasets else ("pb" if "pb" in datasets else next(iter(datasets)))
    target_key = "current" if "current" in datasets and base_key != "current" else (
        "pb" if "pb" in datasets and base_key != "pb" else next(k for k in datasets if k != base_key)
    )

    m_target = compute_sector_metrics(datasets[target_key], sector_obj)
    m_base = compute_sector_metrics(datasets[base_key], sector_obj)

    reasons = []
    if m_target and m_base:
        if sector_obj.needs_braking and m_target["braking_point"] is not None and m_base["braking_point"] is not None:
            bp_diff = m_target["braking_point"] - m_base["braking_point"]
            if bp_diff < -3:
                reasons.append(f"торможение раньше на {abs(bp_diff):.0f} м")
            elif bp_diff > 3:
                reasons.append(f"позднее торможение на {bp_diff:.0f} м (срыв траектории)")
        v_diff = m_target["min_speed"] - m_base["min_speed"]
        if v_diff < -1.5:
            reasons.append(f"минимальная скорость ниже на {abs(v_diff):.1f} км/ч")

    return {
        "sector_name": sector_obj.name,
        "delta_sec": float(worst_row["Delta"]),
        "target_label": t_label,
        "base_label": b_label,
        "reasons": ", ".join(reasons) if reasons else "потеря темпа на разгоне/выходе из сектора",
    }


def generate_gemini_prompt(
    datasets: dict[str, pd.DataFrame],
    track: TrackConfig,
    car_name: str = "Aston Martin Vantage AMR GT3",
    controller_type: str = "Геймпад (8BitDo / Xbox)",
) -> str:
    data_block_parts: list[str] = []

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

    # Для длинных трасс (>10 секторов, как Нордшляйфе) берём топ-8 самых убыточных секторов
    sectors_to_analyze = track.sectors
    if len(track.sectors) > 10:
        delta_df, _, _ = compute_sector_deltas(datasets, track)
        if delta_df is not None and not delta_df.empty:
            top_names = set(delta_df.sort_values("Delta", ascending=False).head(8)["Sector"])
            sectors_to_analyze = [s for s in track.sectors if s.name in top_names]
        else:
            sectors_to_analyze = track.sectors[:8]

    for sec in sectors_to_analyze:
        section_lines = [f"### {sec.name} ({sec.start_m}м – {sec.end_m}м)\n"]

        for key in ("current", "pb", "ref"):
            if key not in datasets:
                continue
            metrics = compute_sector_metrics(datasets[key], sec)
            if metrics is None:
                continue

            lap_name = LABELS[key]
            section_lines.append(f"**{lap_name}**")
            bp_info = (
                f"Точка торможения: {metrics['braking_point']}м | "
                if metrics["braking_point"] is not None
                else "Скоростной участок | "
            )
            section_lines.append(f"- {bp_info}Мин. скорость: {metrics['min_speed']} км/ч")
            table_str = metrics["mini_table"].to_string(index=False)
            section_lines.append(f"```\n{table_str}\n```\n")

        data_block_parts.append("\n".join(section_lines))

    telemetry_data = "\n---\n".join(data_block_parts)

    loaded_laps = []
    if "current" in datasets:
        loaded_laps.append("1. Мой ТЕКУЩИЙ круг (на котором я совершаю ошибки и еду медленно).")
    if "pb" in datasets:
        loaded_laps.append("2. Мой ЛУЧШИЙ круг / PB (мой личный рекорд).")
    if "ref" in datasets:
        loaded_laps.append("3. ЭТАЛОННЫЙ круг / Alien (идеальный круг профессионального гонщика).")
    laps_description = "\n".join(loaded_laps)

    prompt = textwrap.dedent(f"""\
Роль: Ты — элитный гоночный инженер класса GT3.
Автомобиль: {car_name}.
Трасса: {track.name} ({track.length_m} м, {track.total_turns} поворотов).
Управление пилота: {controller_type}.

Перед тобой данные телеметрии моих кругов:
{laps_description}

Изучи сводные метрики (накат, trail braking, резкость руля) и мини-таблицы по ключевым секторам.
Объясни мне простым человеческим языком:
- Почему на ТЕКУЩЕМ круге я еду медленнее? В каких поворотах я укоротил/растянул торможение, ехал накатом или потерял на выходе?
- Что мне нужно перенять у ЭТАЛОНА, чтобы стать быстрее (trail braking на входе, ранний газ)?
- Дай конкретные практические советы с учётом моего контроллера ({controller_type}).

Вот данные телеметрии для анализа:

{telemetry_data}
""")
    return prompt


def ask_gemini_engineer(
    prompt: str,
    api_key: str,
    model_id: str = "gemini-4-hydrogen",
) -> str:
    """
    Добровольная отправка промпта в Google Gemini REST API (вызывается
    исключительно по инициативе пользователя при введённом API-ключе).
    """
    if not api_key or not api_key.strip():
        return "⚠️ API-ключ не указан."

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_id}:generateContent?key={api_key.strip()}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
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


def generate_html_report(
    datasets: dict[str, pd.DataFrame],
    track: TrackConfig,
    car_name: str,
    controller_type: str,
) -> str:
    """Формирует стильный автономный HTML-отчёт сессии в тёмной теме MoTeC."""
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M")

    # Строки сводки кругов
    lap_rows = ""
    for key in ("current", "pb", "ref"):
        if key not in datasets:
            continue
        p = compute_driving_profile(datasets[key])
        lap_rows += (
            f"<tr><td><b>{html.escape(LABELS[key])}</b></td>"
            f"<td class='green'>{p['lap_time_str']}</td>"
            f"<td>{p['max_speed']} км/ч</td>"
            f"<td>{p['coasting_pct']}%</td>"
            f"<td>{p['trail_braking_pct']}%</td>"
            f"<td>{p['steering_jitter']}°</td></tr>"
        )

    # Сектора
    delta_df, _, _ = compute_sector_deltas(datasets, track)
    sector_rows = ""
    if delta_df is not None and not delta_df.empty:
        for _, r in delta_df.iterrows():
            cls = "red" if r["Delta"] > 0 else "green"
            sector_rows += (
                f"<tr><td>{html.escape(str(r['Sector']))}</td>"
                f"<td>{r['TargetTime']:.3f} с</td>"
                f"<td>{r['BaseTime']:.3f} с</td>"
                f"<td class='{cls}'><b>{r['Delta']:+.3f} с</b></td></tr>"
            )

    opt = compute_optimal_lap(datasets, track)
    opt_block = (
        f"<div class='card'><h3>⚡ Теоретический идеал (Optimal Lap)</h3>"
        f"<p>Потенциал: <b class='green'>{opt['optimal_str']}</b> "
        f"(выигрыш <b class='green'>-{opt['gain_sec']:.3f} с</b> относительно вашего лучшего круга {opt['best_actual_str']})</p></div>"
        if opt
        else ""
    )

    bottleneck = diagnose_top_bottleneck(datasets, track)
    bn_block = (
        f"<div class='card warn'><h3>🎯 Главная точка роста: {html.escape(bottleneck['sector_name'])}</h3>"
        f"<p>Потеря: <b class='red'>+{bottleneck['delta_sec']:.3f} с</b> "
        f"({html.escape(bottleneck['reasons'])}).</p></div>"
        if bottleneck
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>ACC Telemetry Report — {html.escape(track.name)}</title>
<style>
  body {{ background:#050505; color:#e5e5e5; font-family:'Courier New', monospace; padding:32px; max-width:960px; margin:auto; }}
  h1 {{ color:#00ff66; border-bottom:1px solid #222; padding-bottom:10px; }}
  h2, h3 {{ color:#00bfff; margin-top:28px; }}
  .meta {{ color:#888; font-size:0.9rem; margin-bottom:24px; }}
  .card {{ background:#0d0d0d; border:1px solid #222; border-radius:6px; padding:16px; margin:16px 0; }}
  .warn {{ border-left:4px solid #ff3333; }}
  table {{ width:100%; border-collapse:collapse; margin-top:12px; background:#0b0b0b; }}
  th, td {{ border:1px solid #222; padding:10px; text-align:left; }}
  th {{ background:#141414; color:#aaa; text-transform:uppercase; font-size:0.8rem; }}
  .green {{ color:#00ff66; }}
  .red {{ color:#ff3333; }}
</style>
</head>
<body>
  <h1>🏎️ ACC Telemetry Analyzer — Отчёт сессии</h1>
  <div class="meta">
    Трасса: <b>{html.escape(track.name)}</b> ({track.length_m} м · {track.total_turns} пов.) |
    Авто: <b>{html.escape(car_name)}</b> |
    Управление: <b>{html.escape(controller_type)}</b> |
    Дата: {now_str}
  </div>
  {opt_block}
  {bn_block}
  <h2>⏱️ Сводка кругов</h2>
  <table>
    <tr><th>Круг</th><th>Время</th><th>Макс. скорость</th><th>Накат</th><th>Trail Braking</th><th>Резкость руля</th></tr>
    {lap_rows}
  </table>
  {"<h2>📉 Дельта по секторам</h2><table><tr><th>Сектор</th><th>Целевой круг</th><th>Эталон</th><th>Дельта</th></tr>" + sector_rows + "</table>" if sector_rows else ""}
</body>
</html>"""