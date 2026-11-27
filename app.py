"""
ACC Telemetry Analyzer — интерактивное веб-приложение для трёхстороннего
сравнения телеметрии Assetto Corsa Competizione (Монца).

Запуск:
    pip install -r requirements.txt
    streamlit run app.py
"""

import pandas as pd
import streamlit as st

from utils.parser import TRACK_LENGTH, load_telemetry, generate_demo_telemetry
from utils.metrics import (
    SECTORS,
    LABELS,
    compute_sector_metrics,
    compute_driving_profile,
    compute_sector_deltas,
    generate_gemini_prompt,
    ask_gemini_engineer,
)
from utils.charts import build_charts, build_sector_delta_chart

SECTOR_OPTIONS: dict[str, tuple[int, int]] = {
    f"Вся трасса (0 – {TRACK_LENGTH}м)": (0, TRACK_LENGTH),
}
for label, s, e in SECTORS:
    SECTOR_OPTIONS[f"{label} ({s}м – {e}м)"] = (s, e)


def main():
    st.set_page_config(
        page_title="ACC Telemetry Analyzer — Monza",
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

    st.markdown('<p class="main-title">🏎️ ACC Telemetry Analyzer</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Монца · Трёхстороннее сравнение телеметрии & AI-инженер</p>', unsafe_allow_html=True)

    # ============================================================
    # БОКОВАЯ ПАНЕЛЬ
    # ============================================================
    with st.sidebar:
        st.header("📂 Загрузка телеметрии")
        use_demo = st.toggle(
            "🎮 Демо-режим (Monza GT3)",
            value=False,
            help="Мгновенно загрузить 3 синтетических круга без CSV-файлов",
        )

        st.caption("Или загрузите свои CSV-файлы MoTeC / ACC:")
        file_current = st.file_uploader("🔴 Мой ТЕКУЩИЙ круг", type=["csv"], key="file_current")
        file_pb = st.file_uploader("🔵 Мой ЛУЧШИЙ круг (PB)", type=["csv"], key="file_pb")
        file_ref = st.file_uploader("🟢 ЭТАЛОННЫЙ круг (Alien)", type=["csv"], key="file_ref")

        st.divider()
        st.header("🗺️ Сектор трассы")
        sector_choice = st.selectbox(
            "Выбрать сектор для детального анализа",
            options=list(SECTOR_OPTIONS.keys()),
        )
        x_range = SECTOR_OPTIONS[sector_choice]

        st.divider()
        st.header("🤖 Настройки AI-инженера")
        api_key = st.text_input(
            "🔑 Gemini API Key (опционально)",
            type="password",
            help="Введите ключ Google AI Studio для получения разбора прямо на экране",
        )

    # ============================================================
    # ЗАГРУЗКА ДАННЫХ
    # ============================================================
    datasets: dict[str, pd.DataFrame] = {}

    if use_demo:
        datasets = generate_demo_telemetry()
    else:
        upload_map = {"current": file_current, "pb": file_pb, "ref": file_ref}
        for key, uploaded in upload_map.items():
            if uploaded is not None:
                with st.spinner(f"Загрузка {LABELS[key]}…"):
                    df = load_telemetry(uploaded)
                    if df is not None:
                        datasets[key] = df

    if not datasets:
        st.info(
            "👈 Загрузите хотя бы один CSV-файл телеметрии на боковой панели "
            "или включите **🎮 Демо-режим**, чтобы сразу посмотреть работу системы."
        )
        st.stop()

    loaded_names = [f"{LABELS[k]}" for k in datasets]
    mode_badge = " *(Демо-данные)*" if use_demo else ""
    st.success(f"✅ Загружено кругов: **{len(datasets)}** — {', '.join(loaded_names)}{mode_badge}")

    # ============================================================
    # KPI-ПАНЕЛЬ И ПРОФИЛЬ ПИЛОТАЖА
    # ============================================================
    st.subheader("⏱️ Сводка кругов и детектор ошибок пилотажа")
    base_key = "ref" if "ref" in datasets else ("pb" if "pb" in datasets else next(iter(datasets)))
    base_profile = compute_driving_profile(datasets[base_key])

    kpi_cols = st.columns(len(datasets))
    for i, (key, df) in enumerate(datasets.items()):
        prof = compute_driving_profile(df)
        delta_t = prof["lap_time_sec"] - base_profile["lap_time_sec"]
        delta_str = f"{delta_t:+.3f} с" if key != base_key else "Эталон"

        with kpi_cols[i]:
            st.markdown(f"**{LABELS[key]}**")
            st.metric("Время круга", prof["lap_time_str"], delta=delta_str, delta_color="inverse")
            c1, c2 = st.columns(2)
            c1.metric("Макс. скорость", f"{prof['max_speed']} км/ч")
            c2.metric("Накат (Coasting)", f"{prof['coasting_pct']}%")
            c3, c4 = st.columns(2)
            c3.metric("Trail Braking", f"{prof['trail_braking_pct']}%")
            c4.metric("Резкость руля", f"{prof['steering_jitter']}°")

    # ============================================================
    # СРАВНЕНИЕ ПОТЕРЬ ПО СЕКТОРАМ (BAR CHART)
    # ============================================================
    delta_df, t_label, b_label = compute_sector_deltas(datasets)
    if delta_df is not None and not delta_df.empty:
        st.subheader("📉 Где теряется время? (Разбивка по поворотам)")
        delta_fig = build_sector_delta_chart(delta_df, t_label, b_label)
        st.plotly_chart(delta_fig, use_container_width=True, theme=None)

    # ============================================================
    # ОСНОВНЫЕ ГРАФИКИ ТЕЛЕМЕТРИИ
    # ============================================================
    st.subheader("📊 Телеметрия")
    fig = build_charts(datasets, x_range)
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"scrollZoom": True})

    # ============================================================
    # ТАБЛИЦА МЕТРИК ПО СЕКТОРАМ
    # ============================================================
    st.subheader("📋 Метрики по секторам")
    for sector_label, s_start, s_end in SECTORS:
        with st.expander(f"{sector_label} ({s_start}м – {s_end}м)", expanded=False):
            cols = st.columns(len(datasets))
            for i, (key, df) in enumerate(datasets.items()):
                metrics = compute_sector_metrics(df, s_start, s_end)
                with cols[i]:
                    st.markdown(f"**{LABELS[key]}**")
                    if metrics:
                        st.metric("Точка торможения", f"{metrics['braking_point']} м")
                        st.metric("Мин. скорость", f"{metrics['min_speed']} км/ч")
                        st.dataframe(metrics["mini_table"], width="stretch", hide_index=True)
                    else:
                        st.caption("Нет данных для сектора")

    # ============================================================
    # AI-ИНЖЕНЕР (GEMINI API + ПРОМПТ)
    # ============================================================
    st.subheader("🤖 Виртуальный гоночный инженер (Gemini AI)")
    prompt_text = generate_gemini_prompt(datasets)

    if api_key:
        if st.button("🚀 Запустить AI-разбор кругов", type="primary"):
            with st.spinner("Гоночный инженер изучает телеметрию..."):
                ai_response = ask_gemini_engineer(prompt_text, api_key)
            st.markdown(ai_response)
    else:
        st.caption("Укажите **Gemini API Key** в боковой панели для мгновенного разбора или скопируйте промпт вручную ниже.")

    with st.expander("📄 Сгенерированный промпт для ручной вставки", expanded=not bool(api_key)):
        st.code(prompt_text, language="markdown")
        st.download_button(
            label="📋 Скачать промпт как .txt",
            data=prompt_text,
            file_name="gemini_prompt.txt",
            mime="text/plain",
        )


if __name__ == "__main__":
    main()