"""
Консольный мастер добавления новых трасс в папку tracks/.

Использование:
    python scripts/add_track.py
"""

import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.parser import parse_csv_bytes
from utils.tracks import TrackConfig, TrackSector, save_track_config


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "custom_track"


def detect_sectors_from_csv(
    csv_path: Path,
    brake_threshold: float = 25.0,
    max_lap_length: int | None = None,
) -> tuple[int, float, list[TrackSector]]:
    """Автоматически находит длину трассы и все зоны торможения из CSV-лога."""
    raw_bytes = csv_path.read_bytes()
    df, err = parse_csv_bytes(raw_bytes, filename=csv_path.name, track_length=max_lap_length)
    if err or df is None:
        raise ValueError(err or "Не удалось прочитать CSV")

    # Если файл длиннее 26 км и лимит не задан — предупреждаем о мульти-круговой сессии
    detected_len = int(df["DISTANCE"].max())
    if max_lap_length is None and detected_len > 26000:
        print(f"\n⚠️  Внимание! Дистанция в файле = {detected_len} м ({detected_len / 1000:.1f} км).")
        print("   Похоже, из MoTeC экспортирована целая сессия из нескольких кругов вместо 1 круга.")
        custom_len = input(
            "   Введите длину 1 круга в метрах (например, 5793 для Monza или 7004 для Spa),\n"
            "   чтобы вырезать только 1-й круг [или Enter, чтобы оставить как есть]: "
        ).strip()
        if custom_len.isdigit() and int(custom_len) > 500:
            df, err = parse_csv_bytes(raw_bytes, filename=csv_path.name, track_length=int(custom_len))
            if err or df is None:
                raise ValueError(err or "Ошибка при обрезке круга")

    length_m = int(df["DISTANCE"].max())
    top_speed = round(float(df["SPEED"].max()), 1)

    is_braking = df["BRAKE"].values > brake_threshold
    raw_zones: list[tuple[int, int]] = []
    in_zone = False
    start_idx = 0

    for i, flag in enumerate(is_braking):
        if flag and not in_zone:
            in_zone = True
            start_idx = i
        elif not flag and in_zone:
            in_zone = False
            if i - start_idx >= 15:
                raw_zones.append((start_idx, i))
    if in_zone and len(is_braking) - start_idx >= 15:
        raw_zones.append((start_idx, len(is_braking) - 1))

    # Склеиваем зоны торможения, если между ними меньше 90м (двойные шиканы)
    merged: list[list[int]] = []
    for s, e in raw_zones:
        if merged and s - merged[-1][1] < 90:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    sectors: list[TrackSector] = []
    for idx, (b_start, b_end) in enumerate(merged, start=1):
        sec_start = max(0, b_start - 40)
        sec_end = min(length_m, b_end + 120)
        seg = df[(df["DISTANCE"] >= sec_start) & (df["DISTANCE"] <= sec_end)]
        if seg.empty:
            continue

        apex_idx = seg["SPEED"].idxmin()
        apex_m = int(seg.loc[apex_idx, "DISTANCE"])
        min_v = round(float(seg.loc[apex_idx, "SPEED"]), 1)
        steer_idx = seg["STEERANGLE"].abs().idxmax()
        steer_peak = round(float(seg.loc[steer_idx, "STEERANGLE"]), 1)

        sectors.append(
            TrackSector(
                name=f"Turn {idx}",
                start_m=sec_start,
                end_m=sec_end,
                apex_m=apex_m,
                min_speed_kmh=min_v,
                steer_angle=steer_peak,
                turns_count=1,
                needs_braking=True,
            )
        )

    return length_m, top_speed, sectors


def main():
    print("==================================================")
    print("🏁 Мастер добавления новой трассы")
    print("==================================================")
    print("1) Авто-разметка трассы из CSV-лога ACC (нужен 1 круг)")
    print("2) Создать шаблон трассы вручную")
    mode = input("Выберите режим [1/2]: ").strip()

    name = input("\nНазвание трассы (например, Spa-Francorchamps): ").strip()
    country = input("Страна (например, Belgium): ").strip() or "Unknown"

    auto_id = slugify(name)
    track_id = input(
        f"ID файла латиницей (оставьте пустым и нажмите Enter — создастся автоматически -> '{auto_id}'): "
    ).strip() or auto_id

    if mode == "1":
        print("\nПуть к CSV-файлу телеметрии (MoTeC / ACC):")
        print(r"  Пример: C:\Users\User\Documents\spa_lap.csv")
        print("  (Подсказка: файл можно просто перетащить мышкой прямо в это окно)")
        csv_input = input("> ").strip().strip("'\"").strip()
        csv_path = Path(csv_input)
        if not csv_path.exists():
            print(f"❌ Файл не найден: {csv_path}")
            return

        print("⏳ Анализирую телеметрию и ищу зоны торможения...")
        length_m, top_speed, sectors = detect_sectors_from_csv(csv_path)
        print(f"✅ Найдено: длина = {length_m} м, макс. скорость = {top_speed} км/ч, секций = {len(sectors)}")
    else:
        length_m = int(input("\nДлина трассы в метрах (например, 7004): ").strip())
        top_speed = float(input("Ориентировочная максималка на прямой (км/ч) [275]: ").strip() or "275")
        sectors = [
            TrackSector(
                name="Turn 1",
                start_m=500,
                end_m=900,
                apex_m=700,
                min_speed_kmh=95.0,
                steer_angle=70.0,
                turns_count=1,
                needs_braking=True,
            )
        ]

    cfg = TrackConfig(
        id=track_id,
        name=name,
        country=country,
        length_m=length_m,
        top_speed_kmh=top_speed,
        sectors=sectors,
    )
    saved_path = save_track_config(cfg, tracks_dir=ROOT_DIR / "tracks")
    print(f"\n🎉 Конфиг трассы сохранён: {saved_path}")
    print("Теперь просто обновите страницу в браузере (Streamlit) — трасса появится в списке!")


if __name__ == "__main__":
    main()