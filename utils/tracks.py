import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TrackSector:
    name: str
    start_m: int
    end_m: int
    apex_m: int | None = None
    min_speed_kmh: float = 120.0
    steer_angle: float = 55.0
    turns_count: int = 1
    needs_braking: bool = True

    def __post_init__(self):
        if self.apex_m is None:
            self.apex_m = (self.start_m + self.end_m) // 2


@dataclass
class TrackConfig:
    id: str
    name: str
    country: str
    length_m: int
    top_speed_kmh: float = 275.0
    sectors: list[TrackSector] = field(default_factory=list)

    @property
    def total_turns(self) -> int:
        return sum(s.turns_count for s in self.sectors)

    @classmethod
    def from_dict(cls, data: dict) -> "TrackConfig":
        sectors = [TrackSector(**s) for s in data.get("sectors", [])]
        return cls(
            id=data["id"],
            name=data["name"],
            country=data.get("country", "Unknown"),
            length_m=int(data["length_m"]),
            top_speed_kmh=float(data.get("top_speed_kmh", 275.0)),
            sectors=sectors,
        )

    def to_dict(self) -> dict:
        return asdict(self)


def load_all_tracks(tracks_dir: str | Path = "tracks") -> dict[str, TrackConfig]:
    """Загружает все JSON-конфиги трасс из указанной папки."""
    path = Path(tracks_dir)
    tracks: dict[str, TrackConfig] = {}
    if not path.exists():
        return tracks

    for file_path in sorted(path.glob("*.json")):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cfg = TrackConfig.from_dict(data)
            tracks[cfg.id] = cfg
        except Exception as exc:
            print(f"Ошибка загрузки {file_path}: {exc}")

    if "monza" in tracks:
        ordered = {"monza": tracks["monza"]}
        for k, v in tracks.items():
            if k != "monza":
                ordered[k] = v
        return ordered
    return tracks


def save_track_config(track: TrackConfig, tracks_dir: str | Path = "tracks") -> Path:
    """Сохраняет конфиг трассы в JSON."""
    path = Path(tracks_dir)
    path.mkdir(parents=True, exist_ok=True)
    out_file = path / f"{track.id}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(track.to_dict(), f, ensure_ascii=False, indent=2)
    return out_file