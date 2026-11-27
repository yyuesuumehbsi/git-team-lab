# 🏎️ ACC Telemetry Analyzer (Monza)

Интерактивная система трёхстороннего телеметрического анализа для Assetto Corsa Competizione с интеграцией нейросети Gemini в роли виртуального гоночного инженера.

## 👥 Команда проекта и распределение ролей

```mermaid
pie title Распределение коммитов по ролям
    "Бэкенд & ETL (Data Pipeline)" : 4
    "Фронтенд & Визуализация" : 5
    "ML & AI-инжиниринг" : 4
```

- **Бэкенд:** Парсер MoTeC CSV, интерполяция дистанции, расчёт времени круга и генератор демо-телеметрии (`parser.py`).
- **ML & Аналитика:** Скоринг ошибок пилотажа (накат, trail braking, плавность руля), детекция секторов и интеграция с Gemini REST API (`metrics.py`).
- **Фронтенд:** Визуализация 6 графиков Plotly, Bar Chart потерь по поворотам, тёмная тема MoTeC и Streamlit UI (`charts.py`, `app.py`, `.streamlit`).

## 🚀 Запуск проекта
```bash
pip install -r requirements.txt
streamlit run app.py
```