"""Configuration model for the ``source:`` section of ``config/config.yaml``.

``src/config_loader.py`` (not owned by the acquisition module) ignores unknown
top-level keys, so this module reads the ``source:`` section itself. If the
section is missing the gateway keeps its historical behaviour
(``type: csv_features`` = replay of the COG-BCI feature CSV via
``StreamSimulator``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, Field

SourceType = Literal["csv_features", "replay", "synthetic", "serial"]


class ReplaySourceConfig(BaseModel):
    input_file: Optional[str] = Field(
        default=None, description="BrainLink app export (.csv/.xlsx), 1 Hz rows."
    )
    sample_interval_seconds: float = Field(
        default=1.0, description="Row period used when no usable time column exists."
    )
    speed: float = Field(default=1.0, description="Playback speed factor (2.0 = twice real time).")
    loop: bool = Field(default=True, description="Restart at end of file.")
    column_aliases: Dict[str, List[str]] = Field(
        default_factory=dict,
        description=(
            "Extra header aliases per logical field (delta, theta, low_alpha, high_alpha, "
            "low_beta, high_beta, low_gamma, mid_gamma, attention, meditation, poor_signal, "
            "timestamp). Matched case/space/punctuation-insensitively, tried before defaults."
        ),
    )


class SyntheticSourceConfig(BaseModel):
    seed: int = 7
    speed: float = Field(default=1.0, description="Playback speed factor; 0 = as fast as possible.")
    eyes_open_s: float = 40.0
    eyes_closed_s: float = 20.0
    blink_rate_per_min: float = 15.0
    emg_burst_rate_per_min: float = 2.0
    contact_loss_rate_per_min: float = 0.5
    eyes_closed_periods_s: Optional[List[Tuple[float, float]]] = None


class SerialSourceConfig(BaseModel):
    port: Optional[str] = Field(
        default=None, description="e.g. /dev/rfcomm0, /dev/cu.BrainLink_Lite, COM5"
    )
    baudrate: int = Field(
        default=57600,
        description=(
            "57600 = NeuroSky default for 16-bit RAW (ThinkGear guide). Macrotellect's "
            "Python example uses 115200 for BrainLink Pro (INFERENCE: on an SPP virtual "
            "port the nominal baud is usually ignored; verify on Monday)."
        ),
    )
    read_timeout_seconds: float = 0.2
    stall_timeout_seconds: float = Field(
        default=5.0, description="No bytes for this long = treat as disconnection."
    )
    backoff_initial_seconds: float = 1.0
    backoff_max_seconds: float = 8.0


class SourceConfig(BaseModel):
    type: SourceType = "csv_features"
    window_seconds: float = Field(
        default=2.0, description="Raw-signal span attached to each 1 Hz window."
    )
    fs_nominal_hz: int = 512
    replay: ReplaySourceConfig = Field(default_factory=ReplaySourceConfig)
    synthetic: SyntheticSourceConfig = Field(default_factory=SyntheticSourceConfig)
    serial: SerialSourceConfig = Field(default_factory=SerialSourceConfig)


def load_source_config(config_path: str = "config/config.yaml") -> SourceConfig:
    path = Path(config_path)
    if not path.exists():
        return SourceConfig()
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return SourceConfig(**(data.get("source") or {}))
