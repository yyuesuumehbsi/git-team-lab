import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = {
    "current": "#ff3333",
    "pb":      "#00bfff",
    "ref":     "#00ff66",
}

FILL_COLORS = {
    "current": "rgba(255, 51, 51, 0.18)",
    "pb":      "rgba(0, 191, 255, 0.18)",
    "ref":     "rgba(0, 255, 102, 0.18)",
}

LABELS = {
    "current": "Текущий круг",
    "pb":      "Лучший круг (PB)",
    "ref":     "Эталон (Alien)",
}


def build_charts(
    datasets: dict[str, pd.DataFrame],
    x_range: tuple[int, int],
) -> go.Figure:
    """Строит 6 синхронизированных графиков телеметрии Plotly."""
    baseline_key = "ref" if "ref" in datasets else ("pb" if "pb" in datasets else next(iter(datasets)))

    fig = make_subplots(
        rows=6, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.015,
        subplot_titles=(
            "Скорость (км/ч)",
            "Газ (%)",
            "Тормоз (%)",
            "Угол руля (°)",
            "Передача",
            f"Дельта времени относительно «{LABELS[baseline_key]}» (с)",
        ),
        row_heights=[0.20, 0.15, 0.15, 0.15, 0.15, 0.20],
    )

    for key, df in datasets.items():
        color = COLORS[key]
        label = LABELS[key]

        fig.add_trace(
            go.Scattergl(x=df["DISTANCE"], y=df["SPEED"], mode="lines", name=label,
                         line=dict(color=color, width=1.5), legendgroup=key, showlegend=True),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scattergl(x=df["DISTANCE"], y=df["THROTTLE"], mode="lines", name=f"{label} — Throttle",
                         line=dict(color=color, width=1.5), legendgroup=key, showlegend=False),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scattergl(x=df["DISTANCE"], y=df["BRAKE"], mode="lines", name=f"{label} — Brake",
                         line=dict(color=color, width=1.5), legendgroup=key, showlegend=False),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scattergl(x=df["DISTANCE"], y=df["STEERANGLE"], mode="lines", name=f"{label} — Steer",
                         line=dict(color=color, width=1.5), legendgroup=key, showlegend=False),
            row=4, col=1,
        )
        fig.add_trace(
            go.Scattergl(x=df["DISTANCE"], y=df["GEAR"], mode="lines", name=f"{label} — Gear",
                         line=dict(color=color, width=1.5), line_shape="hv", legendgroup=key, showlegend=False),
            row=5, col=1,
        )

        delta_s = (
            df["LAP_TIME"] - datasets[baseline_key]["LAP_TIME"]
            if "LAP_TIME" in df.columns and "LAP_TIME" in datasets[baseline_key].columns
            else pd.Series(0.0, index=df.index)
        )
        fig.add_trace(
            go.Scattergl(x=df["DISTANCE"], y=delta_s, mode="lines", name=f"{label} — Delta",
                         line=dict(color=color, width=1.8), legendgroup=key, showlegend=False),
            row=6, col=1,
        )

    fig.add_hline(y=0, line_dash="dot", line_color="#555555", row=6, col=1)

    fig.update_layout(
        height=1250,
        template="plotly_dark",
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        legend=dict(
            bgcolor="#111111",
            font=dict(color="#ffffff", size=11, family="monospace"),
            bordercolor="#333333",
            borderwidth=1,
            orientation="h",
            yanchor="top",
            y=-0.08,
            xanchor="center",
            x=0.5,
        ),
        hoverlabel=dict(
            bgcolor="#111111",
            font=dict(color="#ffffff", size=12, family="monospace"),
            bordercolor="#333333",
        ),
        margin=dict(l=60, r=30, t=30, b=90),
        hovermode="x unified",
    )

    fig.update_xaxes(
        showgrid=True, gridcolor="#222222",
        tickfont=dict(family="Courier New, monospace", size=10, color="#888888"),
        linecolor="#333333", showspikes=True, spikemode="across",
        spikethickness=1, spikedash="solid", spikecolor="rgba(255, 255, 0, 0.4)",
    )
    fig.update_yaxes(
        showgrid=True, gridcolor="#222222",
        tickfont=dict(family="Courier New, monospace", size=10, color="#888888"),
        linecolor="#333333",
    )

    fig.update_xaxes(range=[x_range[0], x_range[1]], row=6, col=1, title_text="Дистанция (м)")
    fig.update_yaxes(title_text="км/ч", row=1, col=1)
    fig.update_yaxes(title_text="%", range=[-5, 105], row=2, col=1)
    fig.update_yaxes(title_text="%", range=[-5, 105], row=3, col=1)
    fig.update_yaxes(title_text="°", row=4, col=1)
    fig.update_yaxes(title_text="Gear", row=5, col=1)
    fig.update_yaxes(title_text="Δ с", row=6, col=1)
    fig.update_xaxes(range=[x_range[0], x_range[1]])

    return fig


def build_sector_delta_chart(
    delta_df: pd.DataFrame,
    target_label: str,
    base_label: str,
    selected_sector_name: str | None = None,
) -> go.Figure:
    """Строит горизонтальный Bar Chart потерь с подсветкой выбранного сектора."""
    bar_colors = []
    line_colors = []
    line_widths = []

    for _, row in delta_df.iterrows():
        is_loss = row["Delta"] > 0
        is_selected = (selected_sector_name is None) or (row["Sector"] == selected_sector_name)
        alpha = 1.0 if is_selected else 0.28

        bar_colors.append(f"rgba(255, 51, 51, {alpha})" if is_loss else f"rgba(0, 255, 102, {alpha})")
        if selected_sector_name and row["Sector"] == selected_sector_name:
            line_colors.append("#ffff00")
            line_widths.append(2.0)
        else:
            line_colors.append("rgba(0,0,0,0)")
            line_widths.append(0)

    text_labels = [f"{v:+.3f} с" for v in delta_df["Delta"]]
    chart_height = max(320, len(delta_df) * 28 + 90)

    fig = go.Figure(
        go.Bar(
            x=delta_df["Delta"],
            y=delta_df["Sector"],
            orientation="h",
            marker=dict(
                color=bar_colors,
                line=dict(color=line_colors, width=line_widths),
            ),
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(family="monospace", size=11, color="#ffffff"),
        )
    )
    fig.add_vline(x=0, line_color="#666666", line_width=1)

    fig.update_layout(
        title=dict(
            text=f"Потери (+) / Выигрыш (-) времени: {target_label} vs {base_label}",
            font=dict(family="monospace", size=12, color="#cccccc"),
        ),
        height=chart_height,
        template="plotly_dark",
        paper_bgcolor="#000000",
        plot_bgcolor="#070707",
        margin=dict(l=20, r=95, t=45, b=30),
        xaxis=dict(
            title="Дельта времени (сек)",
            gridcolor="#222222",
            zeroline=False,
            tickfont=dict(family="monospace", size=10, color="#888888"),
        ),
        yaxis=dict(
            autorange="reversed",
            gridcolor="#1a1a1a",
            tickfont=dict(family="monospace", size=10, color="#ffffff"),
        ),
    )
    return fig


def build_radar_chart(
    radar_profiles: dict[str, dict[str, float]],
    title_suffix: str = "",
) -> go.Figure:
    """Строит лепестковую диаграмму (Radar Chart) профиля пилотажа по 5 осям (0–100)."""
    fig = go.Figure()

    for key, scores in radar_profiles.items():
        categories = list(scores.keys())
        values = list(scores.values())
        categories_closed = categories + [categories[0]]
        values_closed = values + [values[0]]

        fig.add_trace(
            go.Scatterpolar(
                r=values_closed,
                theta=categories_closed,
                fill="toself",
                fillcolor=FILL_COLORS[key],
                line=dict(color=COLORS[key], width=2),
                name=LABELS[key],
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Профиль пилотажа{title_suffix} (0–100 баллов)",
            font=dict(family="monospace", size=12, color="#cccccc"),
        ),
        height=360,
        template="plotly_dark",
        paper_bgcolor="#000000",
        polar=dict(
            bgcolor="#070707",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                gridcolor="#222222",
                tickfont=dict(size=9, color="#777777", family="monospace"),
            ),
            angularaxis=dict(
                gridcolor="#222222",
                tickfont=dict(size=10, color="#ffffff", family="monospace"),
            ),
        ),
        legend=dict(
            bgcolor="#111111",
            font=dict(color="#ffffff", size=10, family="monospace"),
            bordercolor="#333333",
            borderwidth=1,
            orientation="h",
            yanchor="top",
            y=-0.12,
            xanchor="center",
            x=0.5,
        ),
        margin=dict(l=45, r=45, t=45, b=55),
    )
    return fig