"""ThinkGear (NeuroSky TGAM / BrainLink) acquisition package.

Modules:
    parser   -- byte-level ThinkGear packet parser and encoder (written from the
                public NeuroSky "ThinkGear Serial Stream Guide").
    sources  -- three interchangeable acquisition sources (replay, synthetic,
                serial) that turn ThinkGear byte streams into gateway windows.
    synthetic -- streaming generator of a synthetic 512 Hz single-channel
                frontal signal with labelled artefacts (ground truth).
    config   -- pydantic model for the ``source:`` section of config.yaml.
"""

from src.thinkgear.parser import (  # noqa: F401
    ASIC_BAND_NAMES,
    DataRow,
    Packet,
    ThinkGearParser,
    encode_packet,
)
