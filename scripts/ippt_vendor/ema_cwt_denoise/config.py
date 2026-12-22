from dataclasses import dataclass
@dataclass(frozen=True)
class Config:
    ct: float = 5.
    cf: float = 5.
    single_gap: float = 20.
    n_freqs: int = 64
    half_band: float = .01
    guard_samples: int = 0
    detrend: str = "constant"
    node_trunc_thresh: float = .1
    decay_thresh: float = .2
    amp_thresh: float = .5
    svd_enabled: bool = True
    svd_mode: str = "per_channel"
    svd_rank: int | None = 1
    svd_energy_ratio: float = .95
    spatial_min: int = 20
    spatial_cutoff: float = 20.
    lo: float = 10.
    hi: float = 220.
    max_modes: int = 12
    min_prominence_db: float = 6.
    peak_floor_db: float = 12.
    peak_distance_hz: float = 1.
    reconstruction: str | None = "modal_synthesis"
