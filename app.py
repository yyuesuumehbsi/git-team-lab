"""
ACC Telemetry Analyzer — масштабируемая платформа анализа телеметрии
Assetto Corsa Competizione для любых трасс с интеграцией Gemini AI.

Запуск:
    pip install -r requirements.txt
    streamlit run app.py
"""

import pandas as pd
import streamlit as st

from utils.tracks import TrackSector, load_all_tracks
from utils.parser import load_telemetry, generate_demo_telemetry
from utils.metrics import (
    LABELS,
    compute_sector_metrics,
    compute_driving_profile,
    compute_radar_profiles,
    compute_optimal_lap,
    compute_sector_deltas,
    diagnose_top_bottleneck,
    generate_gemini_prompt,
    ask_gemini_engineer,
    generate_html_report,
)
from utils.charts import build_charts, build_sector_delta_chart, build_radar_chart


def main():
    st.set_page_config(
        page_title="ACC Telemetry Analyzer",
        page_icon="🏎️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown("""
    <style>
    .stApp { background-color: #000000 !important; }
    [data-testid="stSidebar"] { background-color: #0d0d0d !important; }
    .main-title, .subtitle, .stDataFrame, div[data-testid="stTable"],
    div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] {
        font-family: 'Courier New', Courier, Consolas, monospace !important;
    }
    .main-title {
        background: linear-gradient(90deg, #ff3333 0%, #00bfff 50%, #00ff66 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .subtitle {
        color: #888888;
        font-size: 0.9rem;
        margin-top: -0.5rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .block-container { padding-top: 1rem !important; padding-bottom: 2rem !important; }
    [data-testid="stFileUploader"] {
        border: 1px dashed #333333;
        background-color: #050505;
        border-radius: 4px;
        padding: 4px;
    }
    .stDataFrame, div[data-testid="stTable"] { border: 1px solid #222222; }
    div[data-testid="stMetric"] {
        background-color: #070707 !important;
        border: 1px solid #222222 !important;
        padding: 10px !important;
        border-radius: 4px !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: bold !important;
        color: #00ff66 !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #888888 !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
    }
    </style>
    """, unsafe_allow_html=True)

    tracks = load_all_tracks("tracks")
    if not tracks:
        st.error("❌ Не найдено ни одного конфига трасс в папке `tracks/`.")
        st.stop()

    # ============================================================
    # БОКОВАЯ ПАНЕЛЬ
    # ============================================================
    with st.sidebar:
        st.header("🏁 Выбор трассы")
        track_labels = {
            tid: f"{t.name} ({t.length_m} м · {t.total_turns} пов.)"
            for tid, t in tracks.items()
        }
        selected_id = st.selectbox(
            "Конфигурация автодрома",
            options=list(tracks.keys()),
            format_func=lambda tid: track_labels[tid],
        )
        selected_track = tracks[selected_id]

        st.divider()
        st.header("📂 Загрузка телеметрии")
        use_demo = st.toggle(
            f"🎮 Демо-режим ({selected_track.id.upper()})",
            value=False,
            help="Сгенерировать 3 синтетических круга для выбранной трассы без CSV-файлов",
        )

        st.caption("Или загрузите свои CSV-файлы MoTeC / ACC:")
        file_current = st.file_uploader("🔴 Мой ТЕКУЩИЙ круг", type=["csv"], key="file_current")
        file_pb = st.file_uploader("🔵 Мой ЛУЧШИЙ круг (PB)", type=["csv"], key="file_pb")
        file_ref = st.file_uploader("🟢 ЭТАЛОННЫЙ круг (Alien)", type=["csv"], key="file_ref")

        st.divider()
        st.header("🗺️ Сектор трассы")
        sector_options: dict[str, TrackSector | None] = {
            f"Вся трасса (0 – {selected_track.length_m}м)": None,
        }
        for sec in selected_track.sectors:
            sector_options[f"{sec.name} ({sec.start_m}м – {sec.end_m}м)"] = sec

        sector_choice = st.selectbox("Выбрать сектор для анализа", options=list(sector_options.keys()))
        selected_sector = sector_options[sector_choice]
        x_range = (
            (selected_sector.start_m, selected_sector.end_m)
            if selected_sector is not None
            else (0, selected_track.length_m)
        )

        st.divider()
        st.header("🤖 Настройки AI-инженера")
        car_name = st.text_input("Автомобиль", value="Aston Martin Vantage AMR GT3")
        controller_type = st.selectbox(
            "Контроллер",
            options=[
                "Геймпад (8BitDo / Xbox)",
                "Игровой руль и педали",
                "Direct Drive руль + Load Cell",
            ],
        )

        use_api = st.toggle(
            "⚡ Подключить свой Gemini API (по желанию)",
            value=False,
            help="Не обязательно! Без ключа вы можете просто бесплатно скопировать промпт в любой чат.",
        )
        api_key = ""
        ai_model = "gemini-4-hydrogen"
        if use_api:
            ai_model = st.selectbox(
                "Модель Gemini",
                options=[
                    "gemini-4-hydrogen",
                    "gemini-3.8-flash",
                    "gemini-3.5-flash-lite",
                ],
                index=0,
            )
            api_key = st.text_input(
                "🔑 Ваш Gemini API Key",
                type="password",
                help="Ключ никуда не сохраняется и живёт только до закрытия вкладки.",
            )
            st.caption("💡 У `gemini-4-hydrogen` и `3.8-flash` в Google AI Studio есть бесплатная квота (Free Tier).")

    # ---- Заголовок ----
    st.markdown('<p class="main-title">🏎️ ACC Telemetry Analyzer</p>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="subtitle">{selected_track.name} ({selected_track.length_m} м · '
        f'{selected_track.total_turns} пов.) · Анализ телеметрии & AI-инженер</p>',
        unsafe_allow_html=True,
    )

    # ============================================================
    # ЗАГРУЗКА ДАННЫХ
    # ============================================================
    datasets: dict[str, pd.DataFrame] = {}

    if use_demo:
        datasets = generate_demo_telemetry(selected_track)
    else:
        upload_map = {"current": file_current, "pb": file_pb, "ref": file_ref}
        for key, uploaded in upload_map.items():
            if uploaded is not None:
                with st.spinner(f"Загрузка {LABELS[key]}…"):
                    df = load_telemetry(uploaded, track_length=selected_track.length_m)
                    if df is not None:
                        datasets[key] = df

    if not datasets:
        st.session_state["last_loaded_sig"] = None
        st.info(
            "👈 Загрузите хотя бы один CSV-файл телеметрии на боковой панели "
            f"или включите **🎮 Демо-режим ({selected_track.id.upper()})**, чтобы сразу посмотреть работу системы."
        )
        st.stop()

    if use_demo:
        data_sig = ("demo", selected_track.id)
    else:
        data_sig = (
            "csv",
            selected_track.id,
            tuple(
                (k, f.name, f.size)
                for k, f in (("current", file_current), ("pb", file_pb), ("ref", file_ref))
                if f is not None
            ),
        )

    if st.session_state.get("last_loaded_sig") != data_sig:
        st.session_state["last_loaded_sig"] = data_sig
        loaded_names = [LABELS[k] for k in datasets]
        mode_badge = " (Демо)" if use_demo else ""
        st.toast(f"Загружено кругов: {len(datasets)} — {', '.join(loaded_names)}{mode_badge}", icon="✅")

    if selected_sector is not None:
        st.info(
            f"🔍 **Активен фильтр сектора:** `{selected_sector.name}` "
            f"({selected_sector.start_m}м – {selected_sector.end_m}м · {selected_sector.turns_count} пов.) · "
            f"[📉 Перейти к графику этого сектора ↓](#telemetry)"
        )

    # ============================================================
    # KPI-ПАНЕЛЬ И ПРОФИЛЬ ПИЛОТАЖА (С РЕАКТИВНЫМ ФИЛЬТРОМ СЕКТОРА)
    # ============================================================
    kpi_title = (
        f"⏱️ Сводка по сектору «{selected_sector.name}»"
        if selected_sector is not None
        else "⏱️ Сводка кругов и детектор ошибок пилотажа"
    )
    st.subheader(kpi_title)

    base_key = "ref" if "ref" in datasets else ("pb" if "pb" in datasets else next(iter(datasets)))
    base_profile = compute_driving_profile(datasets[base_key], sector=selected_sector)
    time_metric_label = "Время в секторе" if selected_sector is not None else "Время круга"

    kpi_cols = st.columns(len(datasets))
    for i, (key, df) in enumerate(datasets.items()):
        prof = compute_driving_profile(df, sector=selected_sector)
        is_baseline = (key == base_key)
        delta_t = prof["lap_time_sec"] - base_profile["lap_time_sec"]

        with kpi_cols[i]:
            st.markdown(f"**{LABELS[key]}**")
            if is_baseline:
                st.metric(time_metric_label, prof["lap_time_str"], delta="Базовый эталон", delta_color="off")
            else:
                st.metric(time_metric_label, prof["lap_time_str"], delta=f"{delta_t:+.3f} с", delta_color="inverse")

            c1, c2 = st.columns(2)
            c1.metric("Макс. скорость", f"{prof['max_speed']} км/ч")
            c2.metric("Накат (Coasting)", f"{prof['coasting_pct']}%")
            c3, c4 = st.columns(2)
            c3.metric("Trail Braking", f"{prof['trail_braking_pct']}%")
            c4.metric("Резкость руля", f"{prof['steering_jitter']}°")

# ============================================================
    # OPTIMAL LAP И АВТО-ДИАГНОЗ «ТОЧКА РОСТА №1» (ТОЛЬКО ДЛЯ ВСЕЙ ТРАССЫ)
    # ============================================================
    if selected_sector is None:
        opt_lap = compute_optimal_lap(datasets, selected_track)
        bottleneck = diagnose_top_bottleneck(datasets, selected_track)

        if opt_lap or bottleneck:
            st.divider()
            col_opt, col_bn = st.columns(2)
            with col_opt:
                if opt_lap:
                    if opt_lap["gain_sec"] > 0.005:
                        st.info(
                            f"⚡ **Теоретический идеал (Optimal Lap): `{opt_lap['optimal_str']}`**\n\n"
                            f"Вы уже способны снять **-{opt_lap['gain_sec']:.3f} с** со своего лучшего круга "
                            f"(`{opt_lap['best_actual_str']}`), собрав лучшие отрезки "
                            f"({opt_lap['segments_current']} из Текущего + {opt_lap['segments_pb']} из PB)."
                        )
                    else:
                        st.info(
                            f"⚡ **Теоретический идеал (Optimal Lap): `{opt_lap['optimal_str']}`**\n\n"
                            f"Ваш лучший круг (`{opt_lap['best_actual_str']}`) уже оптимален — он быстрее Текущего на каждом отрезке."
                        )
                else:
                    st.caption("💡 Загрузите оба своих круга (Текущий + PB) для расчёта **Optimal Lap**.")
            with col_bn:
                if bottleneck:
                    st.warning(
                        f"🎯 **Точка роста №1 — {bottleneck['sector_name']} (`+{bottleneck['delta_sec']:.3f} с`)**\n\n"
                        f"Главная причина потери ({bottleneck['target_label']} vs {bottleneck['base_label']}): "
                        f"**{bottleneck['reasons']}**."
                    )

    # ============================================================
    # БАР-ЧАРТ ПОТЕРЬ + ЛЕПЕСТКОВАЯ ДИАГРАММА (RADAR CHART)
    # ============================================================
    delta_df, t_label, b_label = compute_sector_deltas(datasets, selected_track)
    radar_profiles = compute_radar_profiles(datasets, selected_track, sector=selected_sector)
    radar_suffix = f" · {selected_sector.name}" if selected_sector is not None else ""

    st.subheader("📉 Анализ потерь времени и профиль навыков")
    if delta_df is not None and not delta_df.empty:
        col_bar, col_radar = st.columns([1.25, 1.0])
        with col_bar:
            delta_fig = build_sector_delta_chart(
                delta_df,
                t_label,
                b_label,
                selected_sector_name=selected_sector.name if selected_sector else None,
            )
            st.plotly_chart(delta_fig, use_container_width=True, theme=None)
        with col_radar:
            radar_fig = build_radar_chart(radar_profiles, title_suffix=radar_suffix)
            st.plotly_chart(radar_fig, use_container_width=True, theme=None)
    else:
        radar_fig = build_radar_chart(radar_profiles, title_suffix=radar_suffix)
        st.plotly_chart(radar_fig, use_container_width=True, theme=None)

    # ============================================================
    # ОСНОВНЫЕ ГРАФИКИ ТЕЛЕМЕТРИИ (С ЯКОРЕМ #telemetry)
    # ============================================================
    st.subheader("📊 Телеметрия", anchor="telemetry")
    fig = build_charts(datasets, x_range)
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"scrollZoom": True})

    # ============================================================
    # ТАБЛИЦА МЕТРИК ПО СЕКТОРАМ (С АВТО-РАСКРЫТИЕМ ВЫБРАННОГО)
    # ============================================================
    st.subheader(f"📋 Метрики по секторам ({len(selected_track.sectors)} секций)")
    for sec in selected_track.sectors:
        tag = f"{sec.turns_count} пов." if sec.needs_braking else f"{sec.turns_count} пов. · газ в пол"
        is_expanded = (selected_sector is not None and sec.name == selected_sector.name)
        with st.expander(f"{sec.name} ({sec.start_m}м – {sec.end_m}м · {tag})", expanded=is_expanded):
            cols = st.columns(len(datasets))
            for i, (key, df) in enumerate(datasets.items()):
                metrics = compute_sector_metrics(df, sec)
                with cols[i]:
                    st.markdown(f"**{LABELS[key]}**")
                    if metrics:
                        bp_val = f"{metrics['braking_point']} м" if metrics["braking_point"] is not None else "Без торможения"
                        st.metric("Точка торможения", bp_val)
                        st.metric("Мин. скорость", f"{metrics['min_speed']} км/ч")
                        st.dataframe(metrics["mini_table"], width="stretch", hide_index=True)
                    else:
                        st.caption("Нет данных для сектора")

    # ============================================================
    # AI-ИНЖЕНЕР И ЭКСПОРТ HTML-ОТЧЁТА
    # ============================================================
    st.subheader("🤖 Виртуальный гоночный инженер & Отчёт сессии")
    prompt_text = generate_gemini_prompt(datasets, selected_track, car_name, controller_type)

    col_ai, col_rep = st.columns([2, 1])
    with col_ai:
        if use_api and api_key.strip():
            if st.button(f"🚀 Запустить разбор через {ai_model}", type="primary"):
                with st.spinner(f"Гоночный инженер ({ai_model}) изучает телеметрию..."):
                    ai_response = ask_gemini_engineer(prompt_text, api_key, model_id=ai_model)
                st.markdown(ai_response)
        elif use_api:
            st.info("🔑 Введите свой API-ключ в боковой панели, чтобы активировать кнопку отправки.")
        else:
            st.caption(
                "✅ **Бесплатный режим:** просто скопируйте готовый промпт ниже и вставьте в обычный веб-чат Gemini / ChatGPT. "
                "API-ключ не требуется."
            )

    with col_rep:
        html_report = generate_html_report(datasets, selected_track, car_name, controller_type)
        st.download_button(
            label="📥 Скачать HTML-отчёт сессии",
            data=html_report,
            file_name=f"telemetry_report_{selected_track.id}.html",
            mime="text/html",
            use_container_width=True,
        )

    with st.expander("📄 Сгенерированный промпт для копирования", expanded=not (use_api and bool(api_key.strip()))):
        st.code(prompt_text, language="markdown")
        st.download_button(
            label="📋 Скачать промпт как .txt",
            data=prompt_text,
            file_name="gemini_prompt.txt",
            mime="text/plain",
        )


if __name__ == "__main__":
    main()