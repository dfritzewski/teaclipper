from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass, field
import os
from pathlib import Path
import warnings
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import h5py
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.chebyshev import chebfit, chebval
from scipy.optimize import minimize_scalar

try:
    from .utils import make_ticks
except ImportError:  # module loaded outside the package
    def make_ticks(ax):
        ax.tick_params(top=True, right=True, which="both")
        ax.minorticks_on()

AMIGO_HEADER = (
    "# per           e_per           ampl           e_ampl           "
    "phase           e_phase           stopcrit"
)
AMIGO_DELIMITER = (
    "***************************************************************************************************************"
)

TicInput = Union[int, float, str, Iterable[Union[int, float, str]]]



PRIMARY_FALLBACK_MODES = [
(0, 1),   # primary prograde-dipole
(-2, 1),  # fallback: even Rossby mode (strict gate)
(0, 2),   # fallback: prograde sectoral quadrupole (strict gate)
]

SECONDARY_LOCKED_MODES = [
    (0, 1),   # prograde dipole (if rank-1 was non-dipole)
    (-2, 1),  # even Rossby mode
    (0, 2),   # prograde sectoral quadrupole
    (1, 0),   # zonal dipole (l=1, m=0)
    (1, 1),   # prograde tesseral quadrupole (l=2, m=+1)
    (2, 0),   # zonal quadrupole (l=2, m=0)
]


# =============================================================================
# 1. Path Resolution & star_shadow Loader
# =============================================================================

def _normalize_tics(tic: TicInput) -> List[int]:
    """Normalize a single TIC (int/float/str) or list-like of TICs into List[int]."""
    if isinstance(tic, (int, float, np.integer, np.floating, str)):
        raw_items = [tic]
    elif isinstance(tic, Iterable):
        raw_items = list(tic)
    else:
        raise TypeError(f"Unsupported TIC type: {type(tic)}")

    tics: List[int] = []
    for item in raw_items:
        if item is None or (isinstance(item, (float, np.floating)) and not np.isfinite(item)):
            continue
        tics.append(int(round(float(item))))
    return tics


def resolve_star_shadow_file(
    tic: int,
    red_name: str,
    base_dir: Union[str, Path] = ".",
) -> Path:
    """
    Locate the star_shadow pre-whitening output file inside:
      <base_dir>/STS/<red_name>/lc_tic<tic>_corrected_stitched_analysis/
    """
    sts_red_dir = Path(base_dir) / "STS" / red_name
    if not sts_red_dir.exists():
        raise FileNotFoundError(f"STS reduction folder not found: {sts_red_dir}")

    # Primary expected folder name from standard pipeline structure
    candidate_dirs = [sts_red_dir / f"lc_tic{tic}_corrected_stitched_analysis"]
    # Fallback glob in case light-curve prefix varies slightly
    candidate_dirs.extend(sorted(sts_red_dir.glob(f"*tic{tic}_*_analysis")))

    for analysis_dir in candidate_dirs:
        if analysis_dir.is_dir():
            for ext in ("*.hdf5", "*.h5", "*.csv"):
                matches = sorted(analysis_dir.glob(ext))
                if matches:
                    return matches[0]

    # Secondary check: file directly inside STS/<red_name>/
    for ext in ("*.hdf5", "*.h5"):
        matches = sorted(sts_red_dir.glob(f"*tic{tic}_*{ext[1:]}"))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"No star_shadow output (.hdf5/.h5/.csv) found for TIC {tic} in {sts_red_dir}"
    )


@dataclass
class PeakList:
    """Container for pre-whitened frequencies and parameters from star_shadow."""
    freq: np.ndarray               # d^-1
    amp: np.ndarray                # ppm or relative flux
    snr: np.ndarray                # signal-to-noise ratio
    freq_err: np.ndarray           # d^-1
    amp_err: np.ndarray            # same units as amp
    phase: np.ndarray              # radians
    phase_err: np.ndarray          # radians
    stopcrit: np.ndarray           # star_shadow stopping criterion value
    f_orb: Optional[float] = None  # orbital frequency if eclipsing binary
    tic: int = 0
    star_id: str = "target"
    freq_res: Optional[float] = None  # frequency resolution 1/T_coh [d^-1]; None = unknown
    is_comb_or_harm: np.ndarray = field(init=False)

    def __post_init__(self):
        arrays = {
            "freq": np.atleast_1d(np.asarray(self.freq, dtype=float)).ravel(),
            "amp": np.atleast_1d(np.asarray(self.amp, dtype=float)).ravel(),
            "snr": np.atleast_1d(np.asarray(self.snr, dtype=float)).ravel(),
            "freq_err": np.atleast_1d(np.asarray(self.freq_err, dtype=float)).ravel(),
            "amp_err": np.atleast_1d(np.asarray(self.amp_err, dtype=float)).ravel(),
            "phase": np.atleast_1d(np.asarray(self.phase, dtype=float)).ravel(),
            "phase_err": np.atleast_1d(np.asarray(self.phase_err, dtype=float)).ravel(),
            "stopcrit": np.atleast_1d(np.asarray(self.stopcrit, dtype=float)).ravel(),
        }
        lengths = {name: len(arr) for name, arr in arrays.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"PeakList fields must have equal length, got {lengths}")

        order = np.argsort(arrays["freq"])
        for name, arr in arrays.items():
            setattr(self, name, arr[order])
        self.is_comb_or_harm = np.zeros(len(self.freq), dtype=bool)


def load_star_shadow(
    filepath: Union[str, Path],
    tic: int = 0,
    min_snr: float = 3.0,
) -> PeakList:
    """
    Load pre-whitened frequencies, amplitudes, phases, errors, and stopcrit
    from a star_shadow HDF5 or ASCII CSV output.
    """
    path = Path(filepath)
    f_orb = None

    if path.suffix.lower() in {".h5", ".hdf5"}:
        with h5py.File(path, "r", locking=False) as f:
            def _get_dataset(candidates):
                for key in candidates:
                    if key in f:
                        return np.array(f[key], dtype=float).ravel()
                for grp in f.values():
                    if isinstance(grp, h5py.Group):
                        for key in candidates:
                            if key in grp:
                                return np.array(grp[key], dtype=float).ravel()
                return None

            freq = _get_dataset(["f_n", "frequencies", "freq"])
            amp = _get_dataset(["a_n", "amplitudes", "amp", "ampl"])
            freq_err = _get_dataset(["f_n_err", "e_f_n", "freq_err"])
            amp_err = _get_dataset(["a_n_err", "e_a_n", "amp_err", "e_ampl"])
            phase = _get_dataset(["ph_n", "phases", "phase"])
            phase_err = _get_dataset(["ph_n_err", "e_ph_n", "phase_err", "e_phase"])
            stopcrit = _get_dataset(["stopcrit", "stop_crit"])
            snr = _get_dataset(["snr", "s_n"])
            orb_arr = _get_dataset(["f_orb", "orbital_frequency"])
            if orb_arr is not None and len(orb_arr) > 0 and np.isfinite(orb_arr[0]):
                f_orb = float(orb_arr[0])

    else:
        data = np.genfromtxt(path, delimiter=None, names=True, comments="#", ndmin=1)
        if data.size == 0:
            raise ValueError(f"Empty peak table in {path}")
        names = set(data.dtype.names or [])
        freq = data["f_n"] if "f_n" in names else (data["freq"] if "freq" in names else 1.0 / data["per"])
        amp = data["a_n"] if "a_n" in names else (data["ampl"] if "ampl" in names else data["amp"])
        freq_err = data["e_f_n"] if "e_f_n" in names else (data["f_n_err"] if "f_n_err" in names else np.full_like(freq, 1e-4))
        amp_err = data["e_a_n"] if "e_a_n" in names else (data["a_n_err"] if "a_n_err" in names else None)
        phase = data["ph_n"] if "ph_n" in names else (data["phase"] if "phase" in names else None)
        phase_err = data["e_ph_n"] if "e_ph_n" in names else (data["ph_n_err"] if "ph_n_err" in names else None)
        stopcrit = data["stopcrit"] if "stopcrit" in names else None
        snr = data["snr"] if "snr" in names else None

    if freq is None or amp is None:
        raise ValueError(f"Could not locate frequency/amplitude arrays in {path}")

    if freq_err is None:
        freq_err = np.full_like(freq, 1e-4)

    if snr is None:
        if amp_err is not None and np.all(amp_err > 0):
            snr = (amp / amp_err) * np.sqrt(np.pi / 4.0)
        elif stopcrit is not None and np.all(stopcrit > 0):
            snr = stopcrit.copy()
        else:
            noise_floor = np.percentile(amp[np.isfinite(amp)], 25) / 3.0 if np.any(np.isfinite(amp)) else 1e-12
            snr = amp / max(noise_floor, 1e-12)

    if amp_err is None:
        amp_err = amp / np.maximum(snr, 1.0)
    if phase is None:
        phase = np.zeros_like(freq)
    if phase_err is None:
        phase_err = np.full_like(freq, 0.05)
    if stopcrit is None:
        stopcrit = snr.copy()

    mask = (
        np.isfinite(freq) & (freq > 0)
        & np.isfinite(amp) & (amp > 0)
        & np.isfinite(snr) & (snr >= min_snr)
        & np.isfinite(phase)
    )
    star_label = f"TIC{tic}" if tic else path.stem
    return PeakList(
        freq=freq[mask],
        amp=amp[mask],
        snr=snr[mask],
        freq_err=np.fmax(np.nan_to_num(freq_err[mask], nan=1e-4, posinf=1e-4, neginf=1e-4), 1e-7),
        amp_err=np.fmax(np.nan_to_num(amp_err[mask], nan=1e-7, posinf=1e-7, neginf=1e-7), 1e-7),
        phase=phase[mask],
        phase_err=np.fmax(np.nan_to_num(phase_err[mask], nan=0.05, posinf=0.05, neginf=0.05), 1e-5),
        stopcrit=np.nan_to_num(stopcrit[mask], nan=0.0, posinf=0.0, neginf=0.0),
        f_orb=f_orb,
        tic=tic,
        star_id=star_label,
    )



def load_light_curve(
    tic: int,
    red_name: str,
    base_dir: Union[str, Path],
    lc_dir: Optional[Union[str, Path]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Read the stitched TESSutils light curve (``<lc_dir>/stitched<red_name>/lc_tic<TIC>_corrected_stitched_detrended.csv``,
    default ``lc_dir = <base_dir>/TU``). Returns (time [d], flux) or None if it is not there.
    """
    root = Path(lc_dir) if lc_dir is not None else Path(base_dir) / "TU"
    path = root / f"stitched{red_name}" / f"lc_tic{tic}_corrected_stitched_detrended.csv"
    if not path.exists():
        return None
    data = np.genfromtxt(path, delimiter=",", names=True)
    t, flux = np.asarray(data["time"], dtype=float), np.asarray(data["flux"], dtype=float)
    ok = np.isfinite(t) & np.isfinite(flux)
    return t[ok], flux[ok]


def coherent_baseline(time: np.ndarray, max_gap: float = 3.0) -> float:
    """
    Length [d] of the longest stretch of the light curve without a gap above ``max_gap`` d.
    Separate TESS sectors that are not consecutive do not sharpen a peak (their phases are
    not connected within a mode), so this, not the total span, sets the width of an
    unresolved mode envelope.
    """
    t = np.sort(np.asarray(time, dtype=float))
    breaks = np.where(np.diff(t) > max_gap)[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [len(t) - 1]))
    return float(np.max(t[ends] - t[starts]))


def amplitude_spectrum(
    time: np.ndarray, flux: np.ndarray, f_max: float = 15.0, oversample: float = 10.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Lomb-Scargle amplitude spectrum (same units as ``flux``) on a uniform frequency grid [d^-1]."""
    from astropy.timeseries import LombScargle

    t = np.asarray(time, dtype=float)
    y = np.asarray(flux, dtype=float) - np.mean(flux)
    freq = np.arange(0.02, f_max, 1.0 / (oversample * (t.max() - t.min())))
    power = LombScargle(t, y, fit_mean=False, center_data=False).power(
        freq, normalization="psd", method="fast"
    )
    return freq, np.sqrt(4.0 * power / len(t))


def merge_unresolved_peaks(
    peaks: "PeakList", merge_res: float = 0.5, merge_sigma: float = 0.0
) -> "PeakList":
    """
    Replace groups of peaks that lie within ``merge_res`` / T_coh of each other by one mode.

    Several extracted frequencies inside one resolution element are aliases or blends of the
    same (possibly unresolved) mode, and they would otherwise all count as separate ladder
    members. Starting from the strongest peak, every peak within +/- ``merge_res`` * freq_res
    is absorbed. The merged mode sits at the amplitude-weighted centroid, carries the largest
    amplitude and SNR of the group, and its frequency error includes the spread of the group and
    ``merge_sigma`` resolution elements (the centroid of a blend is not known to better than that).
    """
    if peaks.freq_res is None or merge_res <= 0 or len(peaks.freq) < 2:
        return peaks
    radius = merge_res * peaks.freq_res
    free = np.ones(len(peaks.freq), dtype=bool)
    rows = []
    for i in np.argsort(peaks.snr)[::-1]:
        if not free[i]:
            continue
        members = np.where(free & (np.abs(peaks.freq - peaks.freq[i]) <= radius))[0]
        free[members] = False
        w = peaks.amp[members] ** 2
        f_c = float(np.average(peaks.freq[members], weights=w))
        spread = float(np.sqrt(np.average((peaks.freq[members] - f_c) ** 2, weights=w)))
        err = np.hypot(peaks.freq_err[i], spread)
        if len(members) > 1:
            err = float(np.hypot(err, merge_sigma * peaks.freq_res))
        rows.append((i, f_c, float(err)))
    lead = np.array([r[0] for r in rows])
    merged = PeakList(
        freq=np.array([r[1] for r in rows]),
        amp=peaks.amp[lead],
        snr=peaks.snr[lead],
        freq_err=np.array([r[2] for r in rows]),
        amp_err=peaks.amp_err[lead],
        phase=peaks.phase[lead],
        phase_err=peaks.phase_err[lead],
        stopcrit=peaks.stopcrit[lead],
        f_orb=peaks.f_orb,
        tic=peaks.tic,
        star_id=peaks.star_id,
        freq_res=peaks.freq_res,
    )
    return merged


# =============================================================================
# 2. GYRE TAR Eigenvalue Evaluator ($GYRE_DIR)
# =============================================================================

class GyreTarEvaluator:
    """
    Evaluates Laplace tidal eigenvalues lambda_{k,m}(q), with q = 2 f_rot / f_co,
    from GYRE's pre-computed fits in <GYRE_DIR>/data/tar/tar_fit.m{m:+d}.k{k:+d}.h5.

    The tables store the Chebyshev fit of lambda / (q^2 + l(l+1)), l = |m| + k, as
    function values at the extrema u_j = cos(j pi / n) of the fit variable
    u = (2x - (x_a + x_b)) / (x_a - x_b), with x = atan(q) / (pi / 2)
    (see GYRE src/tar/tar_fit_m.fypp).

    Rossby (r) modes have k < 0 and, in GYRE's convention, m > 0 (e.g. (k, m) = (-2, 1)): they
    appear prograde in the inertial frame with f_in = m f_rot - f_co, so ``s`` = 2 f_rot / |f_co|
    is passed in and q = -s. Their tables store lambda / lambda_norm as a function of
    x = atan(q - q_0) / (pi / 2), q_0 = -l (l + 1) / m, l = m + |k| - 1, with lambda_norm = m^2 / (2|k| - 1)^2
    (q^2 for k = -1). The modes exist only for s > s_crit = l (l + 1) / m and lambda -> 0 at s_crit.

    If no table is available a crude asymptotic approximation is used (with a
    warning) unless ``allow_fallback`` is False; it can be off by ~8% in lambda.
    """

    def __init__(self, gyre_path: Optional[str] = None, allow_fallback: bool = True):
        env_path = gyre_path or os.environ.get("GYRE_DIR") or os.environ.get("GYRE_PATH")
        self.tar_dir = Path(env_path) / "data" / "tar" if env_path else None
        self.allow_fallback = allow_fallback
        self._cache: Dict[Tuple[int, int], callable] = {}
        self._warned: set = set()

    def _load_gyre_cheb_table(self, k: int, m: int) -> Optional[callable]:
        if self.tar_dir is None or (k < 0 and m <= 0):
            return None

        fname = self.tar_dir / f"tar_fit.m{m:+d}.k{k:+d}.h5"
        if not fname.exists():
            return None

        with h5py.File(fname, "r", locking=False) as f:
            vals = np.array(f["cf/f"], dtype=float)
            x_a = float(f["cf"].attrs["x_a"])
            x_b = float(f["cf"].attrs["x_b"])

        n = len(vals) - 1
        coeffs = chebfit(np.cos(np.arange(n + 1) * np.pi / n), vals, n)
        if k < 0:
            s_crit = self.s_crit(k, m)

            def eval_ross(s) -> np.ndarray:
                s_arr = np.atleast_1d(np.asarray(s, dtype=float))
                out = np.full(s_arr.shape, np.nan)
                ok = np.isfinite(s_arr) & (s_arr > s_crit)
                x = -np.arctan(s_arr[ok] - s_crit) / (0.5 * np.pi)
                u = np.clip((2.0 * x - (x_a + x_b)) / (x_a - x_b), -1.0, 1.0)
                norm = s_arr[ok] ** 2 if k == -1 else m**2 / (2.0 * abs(k) - 1.0) ** 2
                out[ok] = chebval(u, coeffs) * norm
                return out

            return eval_ross

        l = abs(m) + k

        def eval_fn(q) -> np.ndarray:
            q_arr = np.atleast_1d(np.asarray(q, dtype=float))
            out = np.full(q_arr.shape, np.nan)
            ok = np.isfinite(q_arr)
            x = np.arctan(q_arr[ok]) / (0.5 * np.pi)
            u = np.clip((2.0 * x - (x_a + x_b)) / (x_a - x_b), -1.0, 1.0)
            out[ok] = chebval(u, coeffs) * (q_arr[ok] ** 2 + l * (l + 1.0))
            return out


        return eval_fn

    @staticmethod
    def s_crit(k: int, m: int) -> float:
        """Smallest spin parameter at which a Rossby mode (k < 0, m > 0) exists."""
        l = abs(m) + abs(k) - 1
        return l * (l + 1.0) / max(abs(m), 1)

    @staticmethod
    def _asymptotic_lambda(k: int, m: int, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        if k >= 0:
            l = k + abs(m)
            lam0 = l * (l + 1.0)
            if k == 0 and m > 0:
                return (m**2) + (lam0 - m**2) / (1.0 + 0.55 * s + 0.12 * s**2)
            return lam0 + ((2 * k + 1) ** 2) * (s**2) / (1.0 + 1.0 / np.maximum(s, 1e-3))
        else:
            # Rossby modes: lambda = 0 at s_crit, saturating at m^2 / (2|k| - 1)^2 for s -> infinity
            s_crit = GyreTarEvaluator.s_crit(k, m)
            lam_inf = (m**2) / ((2.0 * abs(k) - 1.0) ** 2)
            return np.where(s > s_crit, lam_inf * (1.0 - s_crit / np.maximum(s, s_crit)), np.nan)

    def __call__(self, k: int, m: int, s: np.ndarray) -> np.ndarray:
        if (k, m) not in self._cache:
            fn = self._load_gyre_cheb_table(k, m)
            if fn is None:
                if not self.allow_fallback:
                    raise FileNotFoundError(
                        f"GYRE tar_fit table for k={k}, m={m} not found in {self.tar_dir} "
                        "(set $GYRE_DIR)"
                    )
                if (k, m) not in self._warned:
                    warnings.warn(
                        f"No GYRE tar_fit table for (k={k}, m={m}); using the crude "
                        "asymptotic approximation. Set $GYRE_DIR for accurate results.",
                        stacklevel=2,
                    )
                    self._warned.add((k, m))
                fn = lambda x, _k=k, _m=m: np.atleast_1d(self._asymptotic_lambda(_k, _m, x))
            self._cache[(k, m)] = fn
        return self._cache[(k, m)](s)


_TAR_EVALUATOR_CACHE: Dict[Tuple[Optional[str], bool], GyreTarEvaluator] = {}


def get_tar_evaluator(
    gyre_path: Optional[str] = None,
    allow_fallback: bool = True,
) -> GyreTarEvaluator:
    """Return a process-cached GyreTarEvaluator so HDF5 TAR tables are read once."""
    env_path = gyre_path or os.environ.get("GYRE_DIR") or os.environ.get("GYRE_PATH")
    key = (str(Path(env_path).resolve()) if env_path else None, bool(allow_fallback))
    ev = _TAR_EVALUATOR_CACHE.get(key)
    if ev is None:
        ev = GyreTarEvaluator(gyre_path=env_path, allow_fallback=allow_fallback)
        _TAR_EVALUATOR_CACHE[key] = ev
    return ev



# =============================================================================
# 3. Pattern Solver & Multi-Mode Search (all matching is done in period space)
# =============================================================================

@dataclass
class PatternCandidate:
    k: int
    m: int
    f_rot: float                        # d^-1
    pi_0: float                         # seconds
    alpha_g: float                      # phase offset in [0, 1)
    chi2_red: float                     # mean squared P_eq residual in units of the match tolerance
    score: float                        # log-likelihood ratio vs. chance alignment
    matched_indices: List[int]          # indices into PeakList
    matched_n: List[int]                # assigned radial orders
    predicted_ladder: Dict[int, float]  # n -> predicted f_in (d^-1)


def flag_combinations_and_harmonics(peaks: PeakList, tol: float = 1.5e-3) -> None:
    """Flag peaks matching f_i +/- f_j, 2*f_i, 3*f_i, or orbital harmonics n*f_orb."""
    n_peaks = len(peaks.freq)
    top_idx = np.argsort(peaks.amp)[::-1][: min(8, n_peaks)]

    combos = set()
    for i in top_idx:
        combos.add(2.0 * peaks.freq[i])
        combos.add(3.0 * peaks.freq[i])
        for j in top_idx:
            if i != j:
                combos.add(peaks.freq[i] + peaks.freq[j])
                combos.add(abs(peaks.freq[i] - peaks.freq[j]))

    if peaks.f_orb is not None and peaks.f_orb > 0:
        for mult in range(1, 41):
            combos.add(mult * peaks.f_orb)

    combo_arr = np.array(list(combos))
    for idx in range(n_peaks):
        if idx in top_idx[:3]:
            continue
        if np.any(np.abs(combo_arr - peaks.freq[idx]) <= tol):
            peaks.is_comb_or_harm[idx] = True


S_MAX = 25.0  # largest spin parameter 2 f_rot / f_co considered (gravito-inertial modes)
S_MAX_ROSSBY = 60.0  # same for Rossby modes, whose frequencies cluster just below m f_rot


def _f_co_and_s(f_in: np.ndarray, f_rot, k: int, m: int) -> Tuple[np.ndarray, np.ndarray]:
    f_co = (f_in - m * f_rot) if k >= 0 else (m * f_rot - f_in)
    valid = f_co > 1e-5
    s = np.where(valid, 2.0 * f_rot / np.maximum(f_co, 1e-5), np.nan)
    return f_co, s


def _p_eq(f_in, f_rot, k: int, m: int, tar_eval) -> np.ndarray:
    """Non-rotating equivalent period P_eq = P_co sqrt(lambda) [s]; NaN where undefined."""
    f_in, f_rot = np.broadcast_arrays(np.asarray(f_in, dtype=float), np.asarray(f_rot, dtype=float))
    f_co, s = _f_co_and_s(f_in, f_rot, k, m)
    ok = np.isfinite(s) & (s > 0) & (s <= (S_MAX if k >= 0 else S_MAX_ROSSBY))
    lam = np.full(s.shape, np.nan)
    if np.any(ok):
        lam[ok] = tar_eval(k, m, s[ok])
    with np.errstate(invalid="ignore", divide="ignore"):
        p = 86400.0 / f_co * np.sqrt(lam)
    p[~(lam > 0)] = np.nan
    return p


def _effective_freq_sigma(peaks: "PeakList", res_tol: float) -> np.ndarray:
    """
    Frequency uncertainty [d^-1]: the formal error combined in quadrature with a blending term
    ``res_tol`` * freq_res * blend, where blend = max_j min(1, A_j / A_i) exp(-(d_ij / freq_res)^2)
    over the other peaks j. A neighbour closer than the resolution 1/T_coh pulls the apparent
    position of a peak by an amount that grows with its relative amplitude, so a strong or isolated
    mode keeps (about) its formal error while a blended one cannot be located better than a
    fraction of the resolution element.
    """
    if peaks.freq_res is None or res_tol <= 0 or len(peaks.freq) < 2:
        return peaks.freq_err
    df = np.abs(peaks.freq[None, :] - peaks.freq[:, None])
    near = df <= 3.0 * peaks.freq_res
    np.fill_diagonal(near, False)
    if not np.any(near):
        return peaks.freq_err
    amp_ratio = np.minimum(1.0, peaks.amp[None, :] / np.maximum(peaks.amp[:, None], 1e-30))
    contrib = np.where(near, amp_ratio * np.exp(-((df / peaks.freq_res) ** 2)), 0.0)
    blend = np.max(contrib, axis=1)
    return np.hypot(peaks.freq_err, res_tol * peaks.freq_res * blend)



def _sigma_peq(freq, sigma_f, f_rot, k, m, tar_eval, peq=None) -> np.ndarray:
    """Propagate the frequency uncertainty to P_eq [s] through the full TAR relation,
    falling back to one-sided / derivative estimates near domain boundaries."""
    freq = np.asarray(freq, dtype=float)
    sigma_f = np.asarray(sigma_f, dtype=float)
    p0 = _p_eq(freq, f_rot, k, m, tar_eval) if peq is None else np.asarray(peq, dtype=float)
    hi = _p_eq(freq + sigma_f, f_rot, k, m, tar_eval)
    lo = _p_eq(np.maximum(freq - sigma_f, 1e-6), f_rot, k, m, tar_eval)

    both = np.isfinite(hi) & np.isfinite(lo)
    only_hi = np.isfinite(hi) & (~np.isfinite(lo)) & np.isfinite(p0)
    only_lo = (~np.isfinite(hi)) & np.isfinite(lo) & np.isfinite(p0)
    neither = (~np.isfinite(hi)) & (~np.isfinite(lo)) & np.isfinite(p0)

    out = np.zeros_like(p0, dtype=float)
    out[both] = 0.5 * np.abs(hi[both] - lo[both])
    out[only_hi] = np.abs(hi[only_hi] - p0[only_hi])
    out[only_lo] = np.abs(p0[only_lo] - lo[only_lo])

    if np.any(neither):
        eps = np.minimum(1e-6, 0.05 * np.maximum(sigma_f[neither], 1e-7))
        sign = 1.0 if k >= 0 else -1.0
        p_in = _p_eq(np.maximum(freq[neither] + sign * eps, 1e-6), f_rot, k, m, tar_eval)
        ok_in = np.isfinite(p_in)
        f_co_n = np.maximum(np.abs(freq[neither] - m * f_rot), 1e-5)
        est = p0[neither] * (sigma_f[neither] / f_co_n)
        est[ok_in] = np.abs(p_in[ok_in] - p0[neither][ok_in]) * (sigma_f[neither][ok_in] / eps[ok_in])
        out[neither] = est

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)



def _rayleigh_candidates(
    seed_freq: np.ndarray,
    seed_weight: np.ndarray,
    k: int,
    m: int,
    f_rot_grid: np.ndarray,
    pi0_bounds: Tuple[float, float],
    pi0_step: float,
    n_candidates: int,
    tar_eval: GyreTarEvaluator,
    min_f_rot_sep: float = 0.02,
    min_pi0_sep: float = 60.0,
    include_core6: bool = True,
) -> List[Tuple[float, float, float, float]]:
    """
    2-D weighted Rayleigh coherent-phase scan on a uniform 1/Pi_0 grid using
    complex phasor recurrence. Simultaneously evaluates the full seed set and
    (optionally) the top-6 core subset in one pass.
    """
    n_f = len(f_rot_grid)
    pi0_lo, pi0_hi = float(pi0_bounds[0]), float(pi0_bounds[1])
    n_p = max(1, int(round((pi0_hi - pi0_lo) / pi0_step)) + 1)
    if n_p == 1 or pi0_hi <= pi0_lo:
        nu0_grid = np.array([1.0 / max(pi0_lo, 1.0)], dtype=float)
        d_nu0 = 0.0
    else:
        nu0_grid = np.linspace(1.0 / pi0_hi, 1.0 / pi0_lo, n_p)
        d_nu0 = float(nu0_grid[1] - nu0_grid[0])
    pi0_grid = 1.0 / nu0_grid
    nu0_start = float(nu0_grid[0])

    n_seeds = len(seed_freq)
    do_core = include_core6 and (n_seeds > 6)

    resultant = np.zeros((n_f, n_p), dtype=np.float32)
    alpha_map = np.zeros((n_f, n_p), dtype=np.float32)
    if do_core:
        res_core = np.zeros((n_f, n_p), dtype=np.float32)
        alp_core = np.zeros((n_f, n_p), dtype=np.float32)

    chunk = max(1, int(2.0e6 // max(n_seeds * n_p, 1)))
    w_tot = float(seed_weight.sum())
    w_core_tot = float(seed_weight[:6].sum()) if do_core else 0.0

    for lo in range(0, n_f, chunk):
        fr = f_rot_grid[lo:lo + chunk]
        peq = _p_eq(seed_freq[None, :], fr[:, None], k, m, tar_eval)
        valid = np.isfinite(peq)
        w = seed_weight[None, :] * valid
        peq_clean = np.where(valid, peq, 0.0)

        z_cur = w * np.exp(2j * np.pi * peq_clean * nu0_start)
        step = np.exp(2j * np.pi * peq_clean * d_nu0) if d_nu0 != 0.0 else None

        z_acc = np.empty((len(fr), n_p), dtype=np.complex128)
        if do_core:
            z_acc_c = np.empty((len(fr), n_p), dtype=np.complex128)

        for j in range(n_p):
            z_acc[:, j] = np.sum(z_cur, axis=1)
            if do_core:
                z_acc_c[:, j] = np.sum(z_cur[:, :6], axis=1)
            if step is not None and j + 1 < n_p:
                z_cur *= step

        w_sum = w.sum(axis=1)
        enough = w_sum >= 0.8 * w_tot
        r = np.abs(z_acc) / np.maximum(w_sum, 1e-12)[:, None]
        r[~enough] = 0.0
        resultant[lo:lo + chunk] = r
        alpha_map[lo:lo + chunk] = (np.angle(z_acc) / (2.0 * np.pi)) % 1.0

        if do_core:
            w_sum_c = w[:, :6].sum(axis=1)
            enough_c = w_sum_c >= 0.8 * w_core_tot
            rc = np.abs(z_acc_c) / np.maximum(w_sum_c, 1e-12)[:, None]
            rc[~enough_c] = 0.0
            res_core[lo:lo + chunk] = rc
            alp_core[lo:lo + chunk] = (np.angle(z_acc_c) / (2.0 * np.pi)) % 1.0

    def _extract_peaks(
        r_mat: np.ndarray, a_mat: np.ndarray, n_keep: int, w_sub: np.ndarray
    ) -> List[Tuple[float, float, float, float]]:
        n_eff = (float(w_sub.sum()) ** 2) / max(float(np.sum(w_sub ** 2)), 1e-12)
        r_min = min(0.42, 1.30 / np.sqrt(max(n_eff, 1.0)))
        flat_r = r_mat.ravel()
        k_top = min(20000, flat_r.size)
        if k_top <= 0:
            return []
        if flat_r.size > k_top:
            part = np.argpartition(flat_r, -k_top)[-k_top:]
            order = part[np.argsort(flat_r[part])[::-1]]
        else:
            order = np.argsort(flat_r)[::-1]

        picked: List[Tuple[float, float, float, float]] = []
        for flat in order:
            rv = float(flat_r[flat])
            if rv <= r_min:
                break
            i, j = divmod(int(flat), n_p)
            fr_v, p0_v = float(f_rot_grid[i]), float(pi0_grid[j])
            if any(abs(fr_v - c[1]) < min_f_rot_sep and abs(p0_v - c[2]) < min_pi0_sep for c in picked):
                continue
            picked.append((rv, fr_v, p0_v, float(a_mat[i, j])))
            if len(picked) >= n_keep:
                break
        return picked

    out = _extract_peaks(resultant, alpha_map, n_candidates, seed_weight)
    if do_core:
        out.extend(_extract_peaks(res_core, alp_core, max(1, n_candidates // 2), seed_weight[:6]))
    return out



def _amp_factor(snr: np.ndarray, strength: float = 0.4, max_factor: float = 2.5) -> np.ndarray:
    """Per-peak factor >= 1 that grows with ln(SNR / median SNR): strong peaks get a wider match
    tolerance, more weight in the fits, and a lower chance probability in the score."""
    ref = max(float(np.median(snr)), 1e-3)
    return np.clip(1.0 + strength * np.log(np.maximum(snr, 1e-3) / ref), 1.0, max_factor)


def _largest_cluster(sel: Dict[int, int], max_gap: int) -> Dict[int, int]:
    """Keep the run of matched orders (gaps of at most ``max_gap`` missing orders) with most members."""
    if not sel:
        return sel
    ns = sorted(sel)
    runs, cur = [], [ns[0]]
    for a, b in zip(ns[:-1], ns[1:]):
        if b - a - 1 > max_gap:
            runs.append(cur)
            cur = []
        cur.append(b)
    runs.append(cur)
    return {n: sel[n] for n in max(runs, key=len)}


def _track_ladder(
    peq: np.ndarray,
    sigma_peq: np.ndarray,
    pi0: float,
    alpha: float,
    init_idx: Sequence[int],
    tol_init: float = 0.04,
    tol_final: float = 0.008,
    n_iter: int = 8,
    grow: int = 2,
    max_gap: int = 3,
    amp_factor: Optional[np.ndarray] = None,
    tol_gain: float = 1.8,
    sigma_z: float = 3.0,
    tol_cap: float = 0.07,
    max_phase_dev: float = 0.15,
    max_deg: int = 6,
) -> Dict[int, int]:
    """
    Grow a ladder from the ``init_idx`` seed peaks in period space.

    Each peak gets an order n = round(P_eq / Pi_0 - alpha) and a deviation delta from the
    straight ladder. Real patterns are smooth (mode trapping gives slowly varying dips),
    so a low-order polynomial delta(n) is fitted to the current matches and the tolerance
    around it is tightened from ``tol_init`` to ``tol_final`` (fractions of Pi_0) while the
    order range grows by ``grow`` orders per side and iteration. The tolerance of each peak never
    drops below ``sigma_z`` times its own P_eq uncertainty (so poorly located, e.g. unresolved,
    modes are matched loosely, and more loosely at long periods), nor exceeds ``tol_cap`` * Pi_0.
    Matches must also lie within ``max_phase_dev`` * Pi_0 of the straight ladder (a vertical ridge in the
    echelle diagram), and the smooth deviation is a polynomial of degree at most ``max_deg``.
    Returns {n: peak index}.
    """
    valid = np.where(np.isfinite(peq))[0]
    n_real = peq[valid] / pi0 - alpha
    n_near = np.rint(n_real).astype(int)
    delta = (n_real - n_near) * pi0
    sigma = sigma_peq[valid]
    g = np.ones(len(valid)) if amp_factor is None else amp_factor[valid]
    g_tol = 1.0 + tol_gain * (g - 1.0)

    def best_per_order(mask: np.ndarray, dev: np.ndarray) -> Dict[int, int]:
        cand_j = np.where(mask)[0]
        if len(cand_j) == 0:
            return {}
        cand_n = n_near[cand_j]
        cand_sc = dev[cand_j] / g[cand_j]
        order = np.lexsort((cand_sc, cand_n))
        cand_n_s = cand_n[order]
        cand_j_s = cand_j[order]
        first = np.empty(len(cand_n_s), dtype=bool)
        first[0] = True
        first[1:] = cand_n_s[1:] != cand_n_s[:-1]
        return dict(zip(cand_n_s[first].tolist(), cand_j_s[first].tolist()))

    is_init = np.isin(valid, init_idx)
    tol0 = np.minimum(np.maximum(tol_init * pi0 * g_tol, sigma_z * sigma), tol_cap * pi0)
    on_ridge = np.abs(delta) <= max_phase_dev * pi0
    sel = best_per_order(is_init & on_ridge & (np.abs(delta) <= tol0), np.abs(delta))
    if len(sel) < 3:
        return {}

    strong = g >= 1.5
    has_strong = bool(np.any(strong))
    n_min_all = int(n_near.min()) - 1
    n_span_all = int(n_near.max()) - n_min_all + 2

    for it in range(n_iter):
        tol = tol_init * (tol_final / tol_init) ** (it / max(n_iter - 1, 1))
        ns = np.array(sorted(sel), dtype=int)
        sel_j = np.array([sel[int(n)] for n in ns], dtype=int)
        ds = delta[sel_j]
        deg = int(np.clip(2 if len(ns) >= 6 else 1, 1, max_deg)) if len(ns) < 10 else int(np.clip(len(ns) // 5, 1, max_deg))
        n_c = ns.mean()
        coef = np.polyfit(ns - n_c, ds, min(deg, len(ns) - 2), w=g[sel_j])
        n_lo, n_hi = int(ns[0]), int(ns[-1])

        n_clip = np.clip(n_near, n_lo, n_hi)
        curve = np.polyval(coef, n_clip - n_c)
        if len(coef) > 1:
            dcoef = np.polyder(coef)
            slope_lo = np.polyval(dcoef, n_lo - n_c)
            slope_hi = np.polyval(dcoef, n_hi - n_c)
            curve = curve + np.where(n_near < n_lo, 0.5 * slope_lo * (n_near - n_lo), 0.0)
            curve = curve + np.where(n_near > n_hi, 0.5 * slope_hi * (n_near - n_hi), 0.0)

        dev = np.abs(delta - curve)
        g_tol_it = g_tol
        if has_strong:
            if n_span_all <= 10000:
                occ = np.zeros(n_span_all, dtype=bool)
                occ[ns - n_min_all] = True
                idx_nn = n_near - n_min_all
                near_gap = (~occ[idx_nn - 1]) | (~occ[idx_nn]) | (~occ[idx_nn + 1])
            else:
                near_gap = ~(np.isin(n_near - 1, ns) & np.isin(n_near, ns) & np.isin(n_near + 1, ns))
            g_tol_it = np.where(strong & near_gap, g_tol * 1.35, g_tol)

        tol_i = np.minimum(np.maximum(tol * pi0 * g_tol_it, sigma_z * sigma), tol_cap * pi0)
        in_range = (n_near >= n_lo - grow) & (n_near <= n_hi + grow)
        new = _largest_cluster(best_per_order(in_range & on_ridge & (dev <= tol_i), dev), max_gap)
        if len(new) < 3:
            return {}
        sel = new

    return {int(n): int(valid[j]) for n, j in sel.items()}




def _polish_solution(
    freq: np.ndarray,
    idx: np.ndarray,
    n: np.ndarray,
    f_rot0: float,
    k: int,
    m: int,
    tar_eval,
    f_rot_halfwidth: float = 0.05,
    w: Optional[np.ndarray] = None,
    f_rot_bounds: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float, float, float]:
    """Fit f_rot, Pi_0, alpha to the matched modes (straight-ladder fit in P_eq)."""
    def fit(f_rot: float) -> Tuple[float, float, float, float]:
        peq = _p_eq(freq[idx], f_rot, k, m, tar_eval)
        if not np.all(np.isfinite(peq)):
            return np.inf, np.nan, np.nan, np.nan
        slope, icpt = np.polyfit(n, peq, 1, w=w)
        wt = np.ones(len(n)) if w is None else w
        rms = float(np.sqrt(np.average((peq - (icpt + slope * n)) ** 2, weights=wt**2)))
        return rms, f_rot, float(slope), float(icpt)

    lo = max(0.02, f_rot0 - f_rot_halfwidth)
    hi = f_rot0 + f_rot_halfwidth
    if f_rot_bounds is not None:
        lo = max(lo, f_rot_bounds[0])
        hi = min(hi, f_rot_bounds[1])

    f_sel = freq[idx]
    if k >= 0:
        if m > 0:
            f_phys_hi = (S_MAX / (2.0 + m * S_MAX)) * float(np.min(f_sel)) * (1.0 - 1e-6)
            hi = min(hi, f_phys_hi)
        elif m == 0:
            hi = min(hi, 0.5 * S_MAX * float(np.min(f_sel)) * (1.0 - 1e-6))
    else:
        s_crit = tar_eval.s_crit(k, m)
        if m - 2.0 / S_MAX_ROSSBY > 0:
            lo = max(lo, (float(np.min(f_sel)) / (m - 2.0 / S_MAX_ROSSBY)) * (1.0 + 1e-6))
        if m - 2.0 / s_crit > 0:
            hi = min(hi, (float(np.max(f_sel)) / (m - 2.0 / s_crit)) * (1.0 - 1e-6))

    if hi <= lo:
        rms, f_rot, pi0, icpt = fit(f_rot0)
        alpha = float((icpt / pi0) % 1.0) if np.isfinite(pi0) and pi0 > 0 else 0.0
        return f_rot, pi0, alpha, rms


    def objective(x: float) -> float:
        rms = fit(x)[0]
        return rms if np.isfinite(rms) else 1e12

    res = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    rms, f_rot, pi0, icpt = fit(float(res.x))
    if not np.isfinite(rms):
        rms, f_rot, pi0, icpt = fit(f_rot0)
    alpha = float((icpt / pi0) % 1.0)
    return f_rot, pi0, alpha, rms


def _order_llrs(
    n_matched: Dict[int, int],
    peq: np.ndarray,
    pi0: float,
    alpha: float,
    tol_final: float,
    weights: np.ndarray,
    u_rank: np.ndarray,
    sigma_peq: Optional[np.ndarray] = None,
    detect_prob: float = 0.80,
    sig_glitch: float = 0.015,
    gamma: float = 0.5,
    sigma_z: float = 3.0,
    tol_cap: float = 0.07,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Exact marked Poisson point-process per-order (n_lo, llrs, bayes) over [n_lo..n_hi]."""
    ns = sorted(n_matched.keys())
    n_lo, n_hi = int(ns[0]), int(ns[-1])
    n_real = peq / pi0 - alpha
    n_sorted = np.sort(n_real[np.isfinite(n_real)])

    if sigma_peq is None:
        tol_j = np.full(len(peq), tol_final, dtype=float)
    else:
        tol_j = np.clip(sigma_z * np.nan_to_num(sigma_peq) / pi0, tol_final, tol_cap)

    n_grid = np.arange(n_lo, n_hi + 1, dtype=float)
    if len(n_sorted) > 0:
        left = np.searchsorted(n_sorted, n_grid - 3.5, side="left")
        right = np.searchsorted(n_sorted, n_grid + 3.5, side="right")
        span = np.minimum(n_grid + 3.5, n_sorted[-1] + 0.5) - np.maximum(n_grid - 3.5, n_sorted[0] - 0.5)
        lam_grid = np.maximum((right - left) / np.maximum(span, 1.0), 0.25)
    else:
        lam_grid = np.full(len(n_grid), 0.25, dtype=float)

    llrs = np.full(len(n_grid), np.log(1.0 - detect_prob), dtype=float)
    bayes = np.zeros(len(n_grid), dtype=float)
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)

    for n, j in n_matched.items():
        k = int(n) - n_lo
        r = n_real[j] - n
        sig = np.hypot(tol_j[j] / sigma_z, sig_glitch)
        g = inv_sqrt_2pi / sig * np.exp(-0.5 * (r / sig) ** 2)
        f1 = (1.0 - gamma) * (u_rank[j] ** (-gamma))
        B = (g / lam_grid[k]) * f1
        bayes[k] = B
        llr_n = np.log((1.0 - detect_prob) + detect_prob * B)
        if llr_n > 0.0:
            llr_n *= weights[j]
        llrs[k] = llr_n

    return n_lo, llrs, bayes


def _ladder_score(
    n_matched: Dict[int, int],
    peq: np.ndarray,
    pi0: float,
    alpha: float,
    tol_final: float,
    weights: np.ndarray,
    u_rank: np.ndarray,
    detect_prob: float = 0.80,
    sigma_peq: Optional[np.ndarray] = None,
    sig_glitch: float = 0.015,
    gamma: float = 0.5,
    sigma_z: float = 3.0,
    tol_cap: float = 0.07,
) -> float:
    """Total marked Poisson point-process log-likelihood ratio over [n_lo..n_hi]."""
    if len(n_matched) == 0:
        return -np.inf
    _, llrs, _ = _order_llrs(
        n_matched, peq, pi0, alpha, tol_final, weights, u_rank,
        sigma_peq=sigma_peq, detect_prob=detect_prob,
        sig_glitch=sig_glitch, gamma=gamma, sigma_z=sigma_z, tol_cap=tol_cap,
    )
    return float(llrs.sum())


def _trim_ladder_fast(
    ladder: Dict[int, int],
    peq: np.ndarray,
    pi0: float,
    alpha: float,
    tol_final: float,
    weights: np.ndarray,
    u_rank: np.ndarray,
    sigma_peq: Optional[np.ndarray] = None,
    min_modes: int = 4,
    drop_bg: bool = True,
) -> Dict[int, int]:
    """Drop negative-LLR tails in O(N^2) float ops and optionally remove internal B < 1 peaks."""
    if len(ladder) < min_modes:
        return {}

    n_lo, llrs, bayes = _order_llrs(
        ladder, peq, pi0, alpha, tol_final, weights, u_rank, sigma_peq=sigma_peq,
    )
    csum = np.concatenate(([0.0], np.cumsum(llrs)))

    ns = sorted(ladder.keys())
    valid_ns = [n for n in ns if bayes[int(n) - n_lo] >= 1.0] if drop_bg else ns
    if len(valid_ns) < min_modes:
        return {}

    best_score = -np.inf
    best_span = (valid_ns[0], valid_ns[-1])
    for i in range(len(valid_ns)):
        a = int(valid_ns[i])
        for j in range(i + min_modes - 1, len(valid_ns)):
            b = int(valid_ns[j])
            sc = csum[b - n_lo + 1] - csum[a - n_lo]
            if sc > best_score:
                best_score = sc
                best_span = (a, b)

    a, b = best_span
    return {n: ladder[n] for n in valid_ns if a <= n <= b}




def _trim_noise_tails(
    ladder: Dict[int, int],
    peq: np.ndarray,
    pi0: float,
    alpha: float,
    tol_final: float,
    weights: np.ndarray,
    peaks: PeakList,
    amp_f: np.ndarray,
    sigma_peq: np.ndarray,
    min_modes: int = 4,
) -> Dict[int, int]:
    """Drop low-n or high-n tails that extend into dense noise and reduce the LLR score."""
    ns = sorted(ladder.keys())
    if len(ns) <= min_modes:
        return ladder

    best_sub = ladder
    best_score = _ladder_score(
        ladder, peq, pi0, alpha, tol_final, weights,
        snr=peaks.snr, amp=peaks.amp, amp_factor=amp_f, sigma_peq=sigma_peq,
    )
    for i in range(len(ns)):
        for j in range(i + min_modes, len(ns) + 1):
            sub_ns = ns[i:j]
            sub = {n: ladder[n] for n in sub_ns}
            sc = _ladder_score(
                sub, peq, pi0, alpha, tol_final, weights,
                snr=peaks.snr, amp=peaks.amp, amp_factor=amp_f, sigma_peq=sigma_peq,
            )
            if sc > best_score:
                best_score = sc
                best_sub = sub
    return best_sub


def _predict_ladder(
    f_rot: float, pi0: float, alpha: float, n_values: Sequence[int], k: int, m: int, tar_eval
) -> Dict[int, float]:
    """Predicted f_in for each order, by interpolating the monotonic P_eq(f_in) relation."""
    if k >= 0:
        f_grid = m * f_rot + np.geomspace(0.02, 15.0, 6000)
    else:
        # r modes live in (m f_rot - 2 f_rot / s_crit, m f_rot)
        f_min = max(1e-4, (m - 2.0 / tar_eval.s_crit(k, m)) * f_rot)
        f_max = m * f_rot * (1.0 - 1e-5)
        if f_max <= f_min:
            return {}
        f_grid = np.linspace(f_min, f_max, 6000)
    peq = _p_eq(f_grid, f_rot, k, m, tar_eval)
    ok = np.isfinite(peq)
    f_ok, p_ok = f_grid[ok], peq[ok]
    if len(f_ok) < 2:
        return {}
    order = np.argsort(p_ok)
    ladder: Dict[int, float] = {}
    for n in n_values:
        target = pi0 * (n + alpha)
        if p_ok[order[0]] <= target <= p_ok[order[-1]]:
            ladder[int(n)] = float(np.interp(target, p_ok[order], f_ok[order]))
    return ladder


def _jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(len(sa | sb), 1)


def find_period_spacing_patterns(
    peaks: PeakList,
    tar_eval: GyreTarEvaluator,
    k: int = 0,
    m: int = 1,
    period_window: float = 0.1,
    min_period: float = 0.1,
    n_centres: int = 3,
    n_seed_peaks: int = 12,
    pi0_bounds: Tuple[float, float] = (3000.0, 6000.0),
    n_max: int = 120,
    max_span: int = 50,
    min_fill: float = 0.3,
    f_rot_bounds: Optional[Tuple[float, float]] = None,
    f_rot_step: float = 0.002,
    pi0_step: float = 2.0,
    n_grid_candidates: int = 60,
    tol_final: float = 0.025,
    min_modes: int = 4,
    freq_match_tol: float = 0.005,
    top_k_results: int = 5,
    use_frot_prior: bool = True,
    prior_nsigma: float = 2.0,
    res_tol: float = 0.1,
    rel_window: float = 0.25,
    flag_combos: bool = True,
) -> List[PatternCandidate]:
    """
    Find (f_rot, Pi_0, alpha) ladders P_eq = Pi_0 (n + alpha) in the peak list restricted to the
    g-mode domain by min_period.

    1. Seeds: for each of the ``n_centres`` strongest clean peaks, the strongest
       ``n_seed_peaks`` peaks within +/- ``period_window`` [d] of its period.
    2. A (f_rot, Pi_0) grid with phase-coherence (Rayleigh) statistic on the seeds
       proposes candidates.
    3. Each candidate is grown over the whole peak list in period space (smooth
       deviations from the straight ladder allowed, tolerance tightened to
       ``tol_final`` * Pi_0), polished by fitting f_rot, Pi_0, alpha, and scored by a
       log-likelihood ratio against chance alignment.

    For prograde dipole modes (k=0, m=1) with a centre frequency above 1 d^-1, f_rot is first
    restricted to the empirical relation of Aerts et al. (2025, Eq. 4),
    f_rot = 0.836 f_dom - 0.272 d^-1, widened by ``prior_nsigma`` times its asymmetric scatter
    (-0.302/+0.186 d^-1, all geometries). If that finds nothing, the full range is searched.
    Explicit ``f_rot_bounds`` override the prior.

    Physical limits: Pi_0 within ``pi0_bounds``, radial order at most ``n_max``, span of at most
    ``max_span`` orders, and at least ``min_fill`` of the orders between first and last match
    must be matched. Strong peaks get a wider tolerance and a lower chance probability.

    Resolution awareness: if ``peaks.freq_res`` (1/T_coh) is known, the frequency error of a peak that
    is blended with a neighbour (closer than about 1/T_coh) is raised towards ``res_tol`` * freq_res, and the match tolerance of a peak is three times its resulting
    P_eq error (at most 0.3 Pi_0). Unresolved modes are therefore matched loosely, long-period ones
    more loosely than short-period ones, and the score accounts for the wider windows. The seed
    window is ``max(period_window, rel_window * P)`` so that long-period patterns keep enough seeds.

    ``freq_match_tol`` is only used for flagging combination frequencies.
    """
    if flag_combos:
        flag_combinations_and_harmonics(peaks, tol=freq_match_tol)

    in_g_regime = (1.0 / peaks.freq) > min_period

    clean_idx = np.where((~peaks.is_comb_or_harm) & in_g_regime)[0]
    if len(clean_idx) < 3:
        return []

    freq = peaks.freq
    period = 1.0 / freq
    weights = np.where(peaks.is_comb_or_harm, 0.5, 1.0)
    sigma_f = _effective_freq_sigma(peaks, res_tol)
    centres = clean_idx[np.argsort(peaks.snr[clean_idx])[::-1][:n_centres]]

    # Empirical SNR rank quantile in (0, 1) within the g-mode regime
    u_rank = np.ones(len(peaks.snr), dtype=float)
    g_idx = np.where(in_g_regime)[0]
    if len(g_idx) > 0:
        order_desc = np.argsort(-peaks.snr[g_idx])
        ranks = np.empty(len(g_idx), dtype=float)
        ranks[order_desc] = np.arange(len(g_idx), dtype=float)
        u_rank[g_idx] = (ranks + 0.5) / (len(g_idx) + 1.0)


    found: List[PatternCandidate] = []
    for centre in centres:
        window = max(period_window, rel_window * period[centre]) if k >= 0 else period_window
        in_window = clean_idx[np.abs(period[clean_idx] - period[centre]) <= window]
        seeds = in_window[np.argsort(peaks.snr[in_window])[::-1][:n_seed_peaks]]
        if len(seeds) < 4:
            continue

        if k >= 0:
            if m > 0:
                f_lo, f_hi = 0.02, freq[seeds].min() / m * 0.999
            else:
                f_lo, f_hi = 0.02, min(4.0, 0.5 * S_MAX * freq[seeds].min())

        else:
            # r modes: m f_rot - 2 f_rot / s_crit < f_in < m f_rot - 2 f_rot / S_MAX_ROSSBY
            s_crit = tar_eval.s_crit(k, m)
            f_lo = max(0.02, freq[seeds].min() / (m - 2.0 / S_MAX_ROSSBY))
            f_hi = freq[seeds].max() / (m - 2.0 / s_crit)
        if use_frot_prior and f_rot_bounds is None and (k, m) == (0, 1) and freq[centre] > 1.0:
            f_mid = 0.836 * freq[centre] - 0.272
            f_lo = max(f_lo, f_mid - prior_nsigma * 0.302)
            f_hi = min(f_hi, f_mid + prior_nsigma * 0.186)
        if f_rot_bounds is not None:
            f_lo, f_hi = max(f_lo, f_rot_bounds[0]), min(f_hi, f_rot_bounds[1])
        if f_hi <= f_lo:
            continue
        f_rot_grid = np.arange(f_lo, f_hi, f_rot_step)

        grid = _rayleigh_candidates(freq[seeds], np.sqrt(peaks.snr[seeds]), k,  m, f_rot_grid,
                                    pi0_bounds, pi0_step, n_grid_candidates, tar_eval,)


        # the Rayleigh statistic is also maximal at Pi_0 / 2; always score the 2 Pi_0 alias head to head
        proposals = list(grid)
        for _, f_rot, pi0, alpha in grid:
            if 2.0 * pi0 <= pi0_bounds[1]:
                proposals += [(0.0, f_rot, 2.0 * pi0, 0.5 * alpha), (0.0, f_rot, 2.0 * pi0, 0.5 * (alpha + 1.0))]
        for _, f_rot, pi0, alpha in proposals:
            cand = _refine_candidate(
                peaks, tar_eval, k, m, f_rot, pi0, alpha, seeds, weights, sigma_f, tol_final, min_modes,
                (pi0_bounds[0], pi0_bounds[1]), n_max, max_span, min_fill, min_period=min_period,
                u_rank=u_rank, f_rot_bounds=f_rot_bounds,)
            if cand is None:
                continue
            overlapping = [c for c in found if _jaccard(cand.matched_indices, c.matched_indices) > 0.5]
            if all(cand.score > c.score for c in overlapping):
                found = [c for c in found if c not in overlapping] + [cand]

    if not found and use_frot_prior and f_rot_bounds is None and (k, m) == (0, 1):
        return find_period_spacing_patterns(
            peaks, tar_eval, k=k, m=m, period_window=period_window, min_period=min_period,
            n_centres=n_centres, n_seed_peaks=n_seed_peaks, pi0_bounds=pi0_bounds, n_max=n_max,
            max_span=max_span, min_fill=min_fill, f_rot_bounds=f_rot_bounds, f_rot_step=f_rot_step,
            pi0_step=pi0_step, n_grid_candidates=n_grid_candidates, tol_final=tol_final,
            min_modes=min_modes, freq_match_tol=freq_match_tol, top_k_results=top_k_results,
            use_frot_prior=False, res_tol=res_tol, rel_window=rel_window, flag_combos=flag_combos,
        )


    found.sort(key=lambda c: c.score, reverse=True)
    return found[:top_k_results]


def _refine_candidate(
    peaks: PeakList,
    tar_eval,
    k: int,
    m: int,
    f_rot: float,
    pi0: float,
    alpha: float,
    seeds: np.ndarray,
    weights: np.ndarray,
    sigma_f: np.ndarray,
    tol_final: float,
    min_modes: int,
    pi0_bounds: Tuple[float, float] = (0.0, np.inf),
    n_max: int = 1000,
    max_span: int = 1000,
    min_fill: float = 0.0,
    min_period: float = 0.1,
    u_rank: Optional[np.ndarray] = None,
    f_rot_bounds: Optional[Tuple[float, float]] = None
) -> Optional[PatternCandidate]:
    """Grow, polish and score one (f_rot, Pi_0, alpha) proposal; None if it does not hold up."""
    freq = peaks.freq
    not_g_mode = (1.0 / freq) <= min_period
    init = seeds
    ladder: Dict[int, int] = {}
    amp_f = _amp_factor(peaks.snr)

    if u_rank is None:
        order_desc = np.argsort(-peaks.snr)
        ranks = np.empty(len(peaks.snr), dtype=float)
        ranks[order_desc] = np.arange(len(peaks.snr), dtype=float)
        u_rank = (ranks + 0.5) / (len(peaks.snr) + 1.0)


    eff_tol_gain = 1.8 if k >= 0 else 0.5
    for _ in range(3):
        peq = _p_eq(freq, f_rot, k, m, tar_eval)
        peq[not_g_mode] = np.nan
        sigma_peq = _sigma_peq(freq, sigma_f, f_rot, k, m, tar_eval)
        ladder = _track_ladder(peq, sigma_peq, pi0, alpha, init, tol_final=tol_final, amp_factor=amp_f, tol_gain=eff_tol_gain)
        # ladder = _trim_noise_tails(ladder, peq, pi0, alpha, tol_final, weights, peaks, amp_f, sigma_peq, min_modes=min_modes,)
        if len(ladder) < min_modes:
            return None

        ns = np.array(sorted(ladder))
        idx = np.array([ladder[n] for n in ns])
        # matched_amps = peaks.amp[idx]
        # n_core = int(np.sum(matched_amps >= 0.15 * np.max(matched_amps)))
        # if n_core < min(3, min_modes):
        #     return None
        w_fit = amp_f[idx] / np.sqrt(sigma_peq[idx] ** 2 + (0.3 * tol_final * pi0) ** 2)
        f_rot_new, pi0_new, alpha_new, _ = _polish_solution(freq, idx, ns, f_rot, k, m, tar_eval, w=w_fit, f_rot_bounds=f_rot_bounds)
        converged = abs(f_rot_new - f_rot) < 1e-4 and abs(pi0_new - pi0) < 0.5
        f_rot, pi0, alpha = f_rot_new, pi0_new, alpha_new
        init = idx
        if converged:
            break

    peq = _p_eq(freq, f_rot, k, m, tar_eval)
    peq[not_g_mode] = np.nan
    sigma_peq = _sigma_peq(freq, sigma_f, f_rot, k, m, tar_eval)
    ladder = _track_ladder(peq, sigma_peq, pi0, alpha, init, tol_final=tol_final, amp_factor=amp_f, tol_gain=eff_tol_gain,)
    if len(ladder) < min_modes:
        return None

    # Trim noise tails and internal B < 1 background matches once, post-polish
    trimmed = _trim_ladder_fast(
        ladder, peq, pi0, alpha, tol_final, weights, u_rank,
        sigma_peq=sigma_peq, min_modes=min_modes, drop_bg=False,
    )
    if len(trimmed) < min_modes:
        return None

    if len(trimmed) < len(ladder):
        ns_tmp = np.array(sorted(trimmed))
        idx_tmp = np.array([trimmed[n] for n in ns_tmp])
        w_fit = amp_f[idx_tmp] / np.sqrt(sigma_peq[idx_tmp] ** 2 + (0.3 * tol_final * pi0) ** 2)
        f_rot, pi0, alpha, _ = _polish_solution(freq, idx_tmp, ns_tmp, f_rot, k, m, tar_eval, w=w_fit, f_rot_bounds=f_rot_bounds)
        peq = _p_eq(freq, f_rot, k, m, tar_eval)
        peq[not_g_mode] = np.nan
        sigma_peq = _sigma_peq(freq, sigma_f, f_rot, k, m, tar_eval)
        # Re-anchor integer orders n because _polish_solution wraps alpha mod 1
        ladder = {int(np.rint(peq[j] / pi0 - alpha)): int(j) for j in idx_tmp if np.isfinite(peq[j])}
        if len(ladder) < min_modes:
            return None
    else:
        ladder = trimmed

    ns = np.array(sorted(ladder))
    idx = np.array([ladder[n] for n in ns])
    resid = peq[idx] - pi0 * (ns + alpha)
    if not (pi0_bounds[0] <= pi0 <= pi0_bounds[1]) or ns.max() > n_max or ns.max() - ns.min() + 1 > max_span:
        return None
    if len(ns) < min_fill * (ns.max() - ns.min() + 1):
        return None

    ns = np.array(sorted(ladder))
    if len(ns) < min_modes:
        return None

    # Block non-asymptotic n=0..3 Rossby artifacts while keeping genuine
    # low-order Rossby ladders and g-modes >= 8.
    min_allowed_n = 4 if k < 0 else 8
    if int(ns[0]) < min_allowed_n:
        return None

    # Reject exact 1/2x or 1/3x over-subdivision aliases
    # Allows genuine patterns with missing low-amplitude modes in between
    # (e.g. dn = [2, 2, 3], gcd = 1), while blocking grids where every step is
    # a multiple of 2 or 3.
    dn = np.diff(ns)
    if int(np.gcd.reduce(dn)) > 1:
        return None

    idx_sorted = np.array([ladder[n] for n in ns])
    matched_freqs = freq[idx_sorted]

    # Block sub-resolution short-hump fits (N <= 5)
    if peaks.freq_res is not None:
        df_per_order = np.abs(np.diff(matched_freqs)) / dn
        if float(np.median(df_per_order)) < 0.75 * peaks.freq_res:
            return None

    # Reject 2*dP sub-harmonic aliases
    # If spacing is suspiciously wide (Pi_0 > 4800 s or median dP > 1600 s),
    # check whether unmatched strong peaks form a ridge at half-phase (n + 0.5).
    if k >= 0:
        dp_per_order_s = np.abs(np.diff(1.0 / matched_freqs)) * 86400.0 / dn
        med_dp_s = float(np.median(dp_per_order_s))
        if pi0 > 4800.0 or med_dp_s > 1600.0:
            matched_mask = np.zeros(len(freq), dtype=bool)
            matched_mask[idx_sorted] = True
            med_matched_amp = float(np.median(peaks.amp[idx_sorted]))

            valid_unmatched = (~matched_mask) & np.isfinite(peq) & (peaks.amp >= 0.25 * med_matched_amp)
            if np.any(valid_unmatched):
                n_eff = peq[valid_unmatched] / pi0 - alpha
                in_span = (n_eff >= ns[0] - 0.5) & (n_eff <= ns[-1] + 0.5)
                near_half = np.abs((n_eff % 1.0) - 0.5) < 0.12
                half_slots = np.unique(np.floor(n_eff[in_span & near_half]).astype(int))
                if len(half_slots) >= max(3, int(0.45 * len(ns))):
                    return None

    ph_resid = np.abs(resid) / pi0
    if float(np.median(ph_resid)) > 0.06 or float(np.percentile(ph_resid, 90)) > 0.14:
        return None

    score = _ladder_score(
        ladder, peq, pi0, alpha, tol_final, weights, u_rank, sigma_peq=sigma_peq
    )
    if score <= 0:
        return None

    fill_frac = float(len(ns)) / float(ns[-1] - ns[0] + 1)

    # Allow Pi_0 in 3000..3400 s only for dense, multi-mode (0, 1) sequences
    if pi0 < 3400.0:
        if not (len(ns) >= 6 and fill_frac >= 0.80 and score >= 13.5):
            return None

    # Block very sparse 4-mode ladders (e.g. TIC 65171693 with 4 modes across 8 orders)
    if len(ns) == 4 and fill_frac < 0.51:
        return None

    # Reject narrow prewhitening/grass packets and faint tails (applies to g- and r-modes)
    in_g = np.where(~not_g_mode)[0]
    ref_idx = in_g if len(in_g) > 0 else np.arange(len(freq))
    top3_g = set(ref_idx[np.argsort(peaks.amp[ref_idx])[-min(3, len(ref_idx)):]].tolist())
    top3_in_ladder = top3_g.issubset(idx_sorted.tolist())

    if not top3_in_ladder:
        m_amps = np.sort(peaks.amp[idx_sorted])[::-1]
        ar21 = float(m_amps[1] / m_amps[0]) if len(m_amps) >= 2 and m_amps[0] > 0 else 0.0
        ar31 = float(m_amps[2] / m_amps[0]) if len(m_amps) >= 3 and m_amps[0] > 0 else 0.0

        if ar21 < 0.20 or (ar31 < 0.12 and len(ns) <= 8):
            return None

        if peaks.freq_res is not None and peaks.freq_res > 0:
            res_span = float(matched_freqs.max() - matched_freqs.min()) / peaks.freq_res
            min_res_span = max(5.5, 1.05 * (len(ns) - 1))
            if pi0 < 3600.0 and int(ns[0]) >= 30:
                min_res_span = max(min_res_span, 8.5)
            if res_span < min_res_span:
                return None
    elif peaks.freq_res is not None and peaks.freq_res > 0:
        res_span = float(matched_freqs.max() - matched_freqs.min()) / peaks.freq_res
        abs_min_span = 7.0 if (pi0 < 3800.0 and int(ns[0]) >= 30) else 5.0
        if res_span < abs_min_span:
            return None


    # Reject narrow prewhitening/grass packets clustered around one dominant peak
    # when stronger g-mode peaks exist elsewhere in the spectrum.
    if k >= 0:
        in_g = np.where(~not_g_mode)[0]
        ref_idx = in_g if len(in_g) > 0 else np.arange(len(freq))
        top3_g = set(ref_idx[np.argsort(peaks.amp[ref_idx])[-min(3, len(ref_idx)):]].tolist())
        top3_in_ladder = top3_g.issubset(idx_sorted.tolist())

        if not top3_in_ladder:
            m_amps = np.sort(peaks.amp[idx_sorted])[::-1]
            ar21 = float(m_amps[1] / m_amps[0]) if len(m_amps) >= 2 and m_amps[0] > 0 else 0.0
            ar31 = float(m_amps[2] / m_amps[0]) if len(m_amps) >= 3 and m_amps[0] > 0 else 0.0

            # 1. Single big peak surrounded by faint grass/sidelobes
            if ar21 < 0.20 or (ar31 < 0.12 and len(ns) <= 8):
                return None

            # 2. Unresolved/compressed packet crammed into a few resolution elements
            if peaks.freq_res is not None and peaks.freq_res > 0:
                res_span = float(matched_freqs.max() - matched_freqs.min()) / peaks.freq_res
                min_res_span = max(5.5, 1.05 * (len(ns) - 1))
                if pi0 < 3600.0 and int(ns[0]) >= 30:
                    min_res_span = max(min_res_span, 8.5)
                if res_span < min_res_span:
                    return None
        elif k >= 0 and peaks.freq_res is not None and peaks.freq_res > 0:
            res_span = float(matched_freqs.max() - matched_freqs.min()) / peaks.freq_res
            abs_min_span = 7.0 if (pi0 < 3800.0 and int(ns[0]) >= 30) else 5.0
            if res_span < abs_min_span:
                return None


    ns = np.array(sorted(ladder))
    idx = np.array([ladder[n] for n in ns])
    resid = peq[idx] - pi0 * (ns + alpha)

    return PatternCandidate(
        k=k,
        m=m,
        f_rot=float(f_rot),
        pi_0=float(pi0),
        alpha_g=float(alpha),
        chi2_red=float(np.mean((resid / np.maximum(tol_final * pi0, 3.0 * sigma_peq[idx])) ** 2)),
        score=score,
        matched_indices=idx.tolist(),
        matched_n=ns.tolist(),
        predicted_ladder=_predict_ladder(f_rot, pi0, alpha, range(ns.min() - 5, ns.max() + 6), k, m, tar_eval),
    )


def _passes_fallback_gate(
    cand: PatternCandidate,
    peaks: PeakList,
    global_idx: Sequence[int],
    tar_eval: GyreTarEvaluator,
    min_period: float = 0.1,
) -> bool:
    """Strict acceptance rules for unconstrained rank-1 non-(0,1) fallbacks."""
    # 1. Higher score floor than (0, 1)
    if cand.score < 12.0:
        return False

    # 2. Physical Pi_0 interior range
    if not (3300.0 <= cand.pi_0 <= 5800.0):
        return False

    # 3. Minimum mode count & consecutive-pair anchoring
    ns = np.asarray(cand.matched_n, dtype=int)
    idx = np.asarray(global_idx, dtype=int)
    order = np.argsort(ns)
    ns, idx = ns[order], idx[order]
    freqs = peaks.freq[idx]
    dn = np.diff(ns)
    n_consec = int(np.sum(dn == 1))
    fill_frac = float(len(ns)) / float(ns[-1] - ns[0] + 1)

    in_g = np.where((1.0 / peaks.freq) > min_period)[0]
    ref_idx = in_g if len(in_g) > 0 else np.arange(len(peaks.freq))
    top3_idx = set(ref_idx[np.argsort(peaks.amp[ref_idx])[-min(3, len(ref_idx)):]].tolist())
    top3_all_matched = top3_idx.issubset(set(idx.tolist()))

    min_n = 5 if top3_all_matched else 6
    if len(ns) < min_n or n_consec < 2:
        return False

    # 4. Prominence guard (relative to g-mode domain)
    max_g_amp = float(np.max(peaks.amp[ref_idx]))
    amp_ratio = float(np.max(peaks.amp[idx]) / max(max_g_amp, 1e-12))
    if amp_ratio < 0.20 and not top3_all_matched:
        return False

    # 5. Stricter Rayleigh-resolution margin than (0, 1)
    if peaks.freq_res is not None:
        df_per_order = np.abs(np.diff(freqs)) / dn
        min_res_factor = 0.90 if top3_all_matched else 1.00
        if float(np.median(df_per_order)) < min_res_factor * peaks.freq_res:
            return False

    # 6. Rossby-specific guards (catch faint-tail fits that skip giant Rossby peaks)
    if cand.k < 0:
        if cand.f_rot < 1.0:
            return False

        if not top3_all_matched:
            if fill_frac < 0.65 or n_consec < 3:
                return False

            m_amps = np.sort(peaks.amp[idx])[::-1]
            ar21 = float(m_amps[1] / m_amps[0]) if len(m_amps) >= 2 and m_amps[0] > 0 else 0.0
            if ar21 < 0.30:
                return False

            # Check clean unmatched peaks inside the exact Rossby frequency domain
            s_crit = tar_eval.s_crit(cand.k, cand.m)
            f_ross_lo = (cand.m - 2.0 / s_crit) * cand.f_rot
            f_ross_hi = (cand.m - 2.0 / S_MAX_ROSSBY) * cand.f_rot
            in_ross = (
                (~peaks.is_comb_or_harm)
                & (peaks.freq >= f_ross_lo)
                & (peaks.freq <= f_ross_hi)
            )
            if np.any(in_ross):
                ross_max = float(np.max(peaks.amp[in_ross]))
                # Reject if the ladder misses the dominant Rossby peak by >45%
                if float(m_amps[0]) < 0.55 * ross_max:
                    return False
                # Reject if >=2 unmatched clean peaks inside the Rossby domain tower
                # above the ladder's 2nd-strongest mode (e.g. TIC12927700, TIC138939440)
                matched_mask = np.zeros(len(peaks.freq), dtype=bool)
                matched_mask[idx] = True
                thresh = max(1.5 * float(m_amps[1]), 0.35 * ross_max)
                n_missed_bright = int(np.sum(in_ross & (~matched_mask) & (peaks.amp > thresh)))
                if n_missed_bright >= 2:
                    return False

    return True



def find_star_patterns(
    peaks: PeakList,
    tar_eval: GyreTarEvaluator,
    modes: Sequence[Tuple[int, int]] = PRIMARY_FALLBACK_MODES,
    secondary_modes: Sequence[Tuple[int, int]] = SECONDARY_LOCKED_MODES,
    freq_match_tol: float = 0.005,
    max_patterns_per_star: int = 3,
    **finder_kwargs,
) -> List[PatternCandidate]:
    """
    Search across prograde dipole (0, +1), prograde quadrupole (0, +2) and dipole Rossby (-2, +1) modes.
    Pi_0 is shared by all degrees, so once a pattern is accepted, later modes are
    searched only near its (f_rot, Pi_0) on the peaks it did not claim.
    """
    accepted: List[PatternCandidate] = []
    claimed_indices: set = set()


    if len(peaks.freq) < 3:
        return []

    flag_combinations_and_harmonics(peaks, tol=freq_match_tol)

    base_kwargs = dict(finder_kwargs)
    for reserved in ("k", "m", "freq_match_tol", "top_k_results", "flag_combos"):
        base_kwargs.pop(reserved, None)

    # ------------------------------------------------------------------
    # Stage 1: Rank-1 search — (0, 1) first, then strictly gated fallbacks
    # ------------------------------------------------------------------
    in_g = np.where((1.0 / peaks.freq) > finder_kwargs.get("min_period", 0.1))[0]
    ref_idx = in_g if len(in_g) > 0 else np.arange(len(peaks.freq))
    top3_idx = set(ref_idx[np.argsort(peaks.amp[ref_idx])[-min(3, len(ref_idx)):]].tolist())
    max_g_amp = float(np.max(peaks.amp[ref_idx]))

    # Stage 1: Rank-1 search — (0, 1) first, then strictly gated fallbacks
    for k, m in modes:
        cands = find_period_spacing_patterns(
            peaks,
            tar_eval,
            k=k,
            m=m,
            freq_match_tol=freq_match_tol,
            top_k_results=1,
            flag_combos=False,
            **base_kwargs,
        )
        if not cands:
            continue

        best = cands[0]
        global_idx = [int(i) for i in best.matched_indices]

        if (k, m) == (0, 1):
            top3_all_matched = top3_idx.issubset(global_idx)
            amp_ratio = float(np.max(peaks.amp[global_idx])) / max(max_g_amp, 1e-12)
            if not top3_idx.intersection(global_idx) and amp_ratio < 0.25:
                continue
            min_rank1_score = 6.0 if top3_all_matched else 8.5
            if best.score < min_rank1_score:
                continue

            best.matched_indices = global_idx
            accepted.append(best)
            if top3_all_matched or best.score >= 14.0:
                claimed_indices.update(best.matched_indices)
                break  # unambiguous (0, 1) anchor; move to locked secondary pass

        else:
            min_period_val = finder_kwargs.get("min_period", 0.1)
            if not _passes_fallback_gate(best, peaks, global_idx, tar_eval, min_period=min_period_val):
                continue
            if accepted:
                # Only override a provisional marginal (0, 1) fit with a much stronger fallback
                if best.score < max(15.0, accepted[0].score + 4.0):
                    continue
                accepted.clear()
            best.matched_indices = global_idx
            claimed_indices.update(best.matched_indices)
            accepted.append(best)
            break  # rank-1 fallback found; move to locked secondary pass

    if not accepted:
        return []
    if not claimed_indices:
        claimed_indices.update(accepted[0].matched_indices)


    # ------------------------------------------------------------------
    # Stage 2: Locked secondary (rank >= 2) search over expanded (k, m)
    # ------------------------------------------------------------------
    ref = accepted[0]
    tried_modes = {(ref.k, ref.m)}
    f_rot_half = 0.05
    sec_kwargs = {
        **base_kwargs,
        "f_rot_bounds": (max(0.02, ref.f_rot - f_rot_half), ref.f_rot + f_rot_half),
        "pi0_bounds": (0.94 * ref.pi_0, 1.06 * ref.pi_0),
    }

    for k, m in secondary_modes:
        if len(accepted) >= max_patterns_per_star:
            break
        if (k, m) in tried_modes:
            continue
        tried_modes.add((k, m))

        unclaimed = np.array(
            [i for i in range(len(peaks.freq)) if i not in claimed_indices],
            dtype=int,
        )
        if len(unclaimed) < 3:
            break

        sub_peaks = PeakList(
            freq=peaks.freq[unclaimed],
            amp=peaks.amp[unclaimed],
            snr=peaks.snr[unclaimed],
            freq_err=peaks.freq_err[unclaimed],
            amp_err=peaks.amp_err[unclaimed],
            phase=peaks.phase[unclaimed],
            phase_err=peaks.phase_err[unclaimed],
            stopcrit=peaks.stopcrit[unclaimed],
            f_orb=peaks.f_orb,
            tic=peaks.tic,
            star_id=peaks.star_id,
            freq_res=peaks.freq_res,
        )

        sub_peaks.is_comb_or_harm = peaks.is_comb_or_harm[unclaimed].copy()

        cands = find_period_spacing_patterns(
            sub_peaks,
            tar_eval,
            k=k,
            m=m,
            freq_match_tol=freq_match_tol,
            top_k_results=1,
            flag_combos=False,
            **sec_kwargs,
        )
        if not cands:
            continue

        best = cands[0]
        global_idx = [int(unclaimed[i]) for i in best.matched_indices]
        # Reject companions that ran into the +/-0.05 d^-1 box wall instead of locking onto ref.f_rot
        if abs(best.f_rot - ref.f_rot) >= 0.9 * f_rot_half:
            continue


        if (k, m) in {(0, 1), (-2, 1), (0, 2)}:
            if best.score < 8.0:
                continue
        else:
            if len(global_idx) < 5 or best.score < 9.0:
                continue

        best.matched_indices = global_idx
        claimed_indices.update(best.matched_indices)
        accepted.append(best)

    # Drop a weak N=4 (0, 1) seed that missed top-3 peaks unless Stage 2 found a strong companion
    if accepted and accepted[0].k == 0 and accepted[0].m == 1:
        r0 = accepted[0]
        if (not top3_idx.issubset(r0.matched_indices)) and len(r0.matched_indices) < 5 and r0.score < 11.5:
            if not any(c.score >= 13.0 for c in accepted[1:]):
                accepted.pop(0)
    if not accepted:
        return []

    accepted.sort(key=lambda c: c.score, reverse=True)
    return accepted


# =============================================================================
# 4. .amigo Exporter & Shared Metadata Summary
# =============================================================================

def export_amigo_file(
    candidates: Union[PatternCandidate, Sequence[PatternCandidate]],
    peaks: PeakList,
    output_path: Union[str, Path],
    period_unit: Literal["days", "seconds"] = "days",
) -> Path:
    """
    Write matched pattern(s) to <output_path> with the exact AMiGO header and
    asterisk delimiter, without any embedded metadata comments.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cand_list = [candidates] if isinstance(candidates, PatternCandidate) else list(candidates)
    scale = 1.0 if period_unit == "days" else 86400.0

    lines: List[str] = [AMIGO_HEADER]
    for cand in cand_list:
        per_all = scale / peaks.freq[cand.matched_indices]
        e_per_all = scale * peaks.freq_err[cand.matched_indices] / (peaks.freq[cand.matched_indices] ** 2)
        ampl_all = peaks.amp[cand.matched_indices]
        e_ampl_all = peaks.amp_err[cand.matched_indices]
        phase_all = peaks.phase[cand.matched_indices]
        e_phase_all = peaks.phase_err[cand.matched_indices]
        stop_all = peaks.stopcrit[cand.matched_indices]

        order = np.argsort(per_all)
        n_sorted = [cand.matched_n[i] for i in order]
        for pos, idx in enumerate(order):
            if pos > 0 and abs(n_sorted[pos] - n_sorted[pos - 1]) > 1:
                lines.append("--\t--\t--\t--\t--\t--\t--")
            lines.append(
                f"{per_all[idx]:15.10f} "
                f"{e_per_all[idx]:15.10f} "
                f"{ampl_all[idx]:14.6f} "
                f"{e_ampl_all[idx]:14.6f} "
                f"{phase_all[idx]:15.10f} "
                f"{e_phase_all[idx]:15.10f} "
                f"{stop_all[idx]:12.4f}"
            )
        lines.append(AMIGO_DELIMITER)

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_modelling_summary(
    candidates: Union[PatternCandidate, Sequence[PatternCandidate]],
    tic: int,
    output_dir: Union[str, Path],
    gyre_dir: str = "",
) -> Path:
    """
    Write ``TIC<tic>_modelling_summary.csv`` in the format expected by
    :class:`teaclipper.interactiveAmigo.AMiGO_data` so the GUI opens with the
    automated solution(s) and bracketed ``amigo_command`` pre-filled.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"TIC{tic}_modelling_summary.csv"

    cand_list = [candidates] if isinstance(candidates, PatternCandidate) else list(candidates)
    cols = ["frot", "frot_e", "Pi0", "Pi0_e", "alpha", "chi2_min", "amigo_command", "gyre_dir"]
    rows = []
    for cand in cand_list:
        frot_lo = round(max(0.0, cand.f_rot - 0.2), 3)
        frot_hi = round(cand.f_rot + 0.2, 3)
        pi0_lo = int(max(500, round(cand.pi_0 - 600, -1)))
        pi0_hi = int(round(cand.pi_0 + 600, -1))
        amigo_cmd = repr({
            "frot_bnd": [frot_lo, frot_hi, 0.005],
            "Pi0_bnd": [pi0_lo, pi0_hi, 10],
            "kval": int(cand.k),
            "mval": int(cand.m),
            "nthreads": 16,
        })
        rows.append({
            "frot": cand.f_rot,
            "frot_e": 0.0,
            "Pi0": cand.pi_0,
            "Pi0_e": 0.0,
            "alpha": cand.alpha_g,
            "chi2_min": cand.chi2_red,
            "amigo_command": amigo_cmd,
            "gyre_dir": gyre_dir,
        })

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    return summary_path


METADATA_COLUMNS = [
    "tic",
    "red_name",
    "pattern_rank",
    "k",
    "m",
    "f_rot_d_inv",
    "pi_0_s",
    "alpha_g",
    "chi2_red",
    "score",
    "n_matched",
    "n_min",
    "n_max",
    "delta_n",
    "fill_fraction",
    "n_dom",
    "f_dom_d_inv",
    "p_dom_d",
    "amp_dom",
    "snr_dom",
    "spin_dom",
    "amp_ratio_2_1",
    "amp_ratio_3_1",
    "n_top2",
    "n_top3",
    "top3_all_matched",
    "median_resid_pi0",
    "max_resid_pi0",
    "t_coh_d",
    "freq_res_d_inv",
    "matched_n",
    "matched_freqs_d_inv",
    "predicted_missing_freqs_d_inv",
    "amigo_file",
]


def save_metadata_summary(
    candidates: Union[PatternCandidate, Sequence[PatternCandidate]],
    peaks: PeakList,
    red_name: str,
    amigo_path: Union[str, Path],
    summary_csv_path: Union[str, Path],
    tar_eval: Optional["GyreTarEvaluator"] = None,
) -> Path:
    """
    Upsert pattern metadata for a star into a shared CSV file across all
    analyzed stars in this reduction.
    """
    csv_path = Path(summary_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    cand_list = [candidates] if isinstance(candidates, PatternCandidate) else list(candidates)
    tic_str = str(peaks.tic)

    existing_rows: List[Dict[str, str]] = []
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not (row.get("tic") == tic_str and row.get("red_name") == red_name):
                    existing_rows.append(row)

    new_rows: List[Dict[str, object]] = []
    for rank, cand in enumerate(cand_list, start=1):
        n_min, n_max = min(cand.matched_n), max(cand.matched_n)
        order = np.argsort(peaks.freq[cand.matched_indices])
        sorted_idx = np.array(cand.matched_indices)[order]
        sorted_n = np.array(cand.matched_n)[order]

        missing_freqs = [
            f"{cand.predicted_ladder[n]:.6f}"
            for n in sorted(cand.predicted_ladder.keys())
            if n_min < n < n_max and n not in cand.matched_n
        ]

        mi = np.array(cand.matched_indices)
        amps = peaks.amp[mi]
        top = np.argsort(amps)[::-1]
        d = mi[top[0]]
        n_of = dict(zip(cand.matched_indices, cand.matched_n))
        _, s_dom = _f_co_and_s(peaks.freq[d], cand.f_rot, cand.k, cand.m)
        glob_top3 = set(np.argsort(peaks.amp)[::-1][:3])

        def _ratio(j):
            return f"{amps[top[j]] / amps[top[0]]:.4f}" if len(top) > j else ""

        def _nj(j):
            return int(n_of[mi[top[j]]]) if len(top) > j else ""

        if tar_eval is not None:
            peq = _p_eq(peaks.freq[mi], cand.f_rot, cand.k, cand.m, tar_eval)
            ph = np.mod(peq / cand.pi_0 - cand.alpha_g + 0.5, 1.0) - 0.5
            res = np.abs(ph[np.isfinite(ph)])
        else:
            res = np.array([])

        new_rows.append({
            "n_min": n_min,
            "n_max": n_max,
            "delta_n": n_max - n_min,
            "fill_fraction": f"{len(mi) / (n_max - n_min + 1):.3f}",
            "n_dom": int(n_of[d]),
            "f_dom_d_inv": f"{peaks.freq[d]:.6f}",
            "p_dom_d": f"{1.0 / peaks.freq[d]:.6f}",
            "amp_dom": f"{peaks.amp[d]:.6g}",
            "snr_dom": f"{peaks.snr[d]:.2f}",
            "spin_dom": f"{float(s_dom):.4f}",
            "amp_ratio_2_1": _ratio(1),
            "amp_ratio_3_1": _ratio(2),
            "n_top2": _nj(1),
            "n_top3": _nj(2),
            "top3_all_matched": int(glob_top3 <= set(cand.matched_indices)),
            "median_resid_pi0": f"{np.median(res):.4f}" if res.size else "",
            "max_resid_pi0": f"{res.max():.4f}" if res.size else "",
            "t_coh_d": f"{1.0 / peaks.freq_res:.1f}" if peaks.freq_res else "",
            "freq_res_d_inv": f"{peaks.freq_res:.5f}" if peaks.freq_res else "",
            "tic": tic_str,
            "red_name": red_name,
            "pattern_rank": rank,
            "k": cand.k,
            "m": cand.m,
            "f_rot_d_inv": f"{cand.f_rot:.6f}",
            "pi_0_s": f"{cand.pi_0:.2f}",
            "alpha_g": f"{cand.alpha_g:.4f}",
            "chi2_red": f"{cand.chi2_red:.4f}",
            "score": f"{cand.score:.4f}",
            "n_matched": len(sorted_idx),
            "matched_n": ";".join(str(int(n)) for n in sorted_n),
            "matched_freqs_d_inv": ";".join(f"{peaks.freq[i]:.6f}" for i in sorted_idx),
            "predicted_missing_freqs_d_inv": ";".join(missing_freqs),
            "amigo_file": str(amigo_path),
        })

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        writer.writerows(existing_rows)
        writer.writerows(new_rows)

    return csv_path


# =============================================================================
# 5. Diagnostic Plotting (Matplotlib Mathtext Safe)
# =============================================================================

def plot_pattern_diagnostics(
    cand: PatternCandidate,
    peaks: PeakList,
    tar_eval: GyreTarEvaluator,
    glitch_frac: float = 0.05,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    spectrum: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    res_tol: float = 0.1,
) -> plt.Figure:
    """
    Create a 3-panel diagnostic figure:
      1. Top: Pre-whitened spectrum in period space (P_in [d]) with matched peaks
         and predicted missing radial orders, on top of the amplitude spectrum of the
         light curve if ``spectrum`` = (frequency [d^-1], amplitude) is given.
      2. Bottom-left: Inertial period spacing (Delta P_in vs P_in) with TAR model.
      3. Bottom-right: Centered non-rotating equivalent echelle diagram (P_eq mod Pi_0).
    """
    fig = plt.figure(figsize=(13, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25])
    ax_spec = fig.add_subplot(gs[0, :])
    ax_dp = fig.add_subplot(gs[1, 0])
    ax_ech = fig.add_subplot(gs[1, 1])

    matched_set = set(cand.matched_indices)
    n_by_idx = dict(zip(cand.matched_indices, cand.matched_n))
    n_min, n_max = min(cand.matched_n), max(cand.matched_n)

    # -------------------------------------------------------------------------
    # Panel 1: Pre-whitened Stick Spectrum in Period Space (P_in [d])
    # -------------------------------------------------------------------------
    p_all = 1.0 / peaks.freq
    p_rot = 1.0 / cand.f_rot

    unmatched_clean = [
        i for i in range(len(peaks.freq))
        if i not in matched_set and not peaks.is_comb_or_harm[i]
    ]
    comb_idx = [
        i for i in range(len(peaks.freq))
        if i not in matched_set and peaks.is_comb_or_harm[i]
    ]

    if unmatched_clean:
        ax_spec.vlines(
            p_all[unmatched_clean], 0, peaks.amp[unmatched_clean],
            color="#222222", lw=1.1, label="Other peaks"
        )
    if comb_idx:
        ax_spec.vlines(
            p_all[comb_idx], 0, peaks.amp[comb_idx],
            color="0.80", ls=":", lw=1.0
        )
        ax_spec.scatter(
            p_all[comb_idx], peaks.amp[comb_idx],
            marker="x", s=28, color="0.50", label="Combination / harmonic"
        )

    m_idx = np.array(sorted(cand.matched_indices, key=lambda i: p_all[i]))
    ax_spec.vlines(
        p_all[m_idx], 0, peaks.amp[m_idx],
        color="tab:blue", lw=2.0, label="Matched pattern modes"
    )
    ax_spec.scatter(p_all[m_idx], peaks.amp[m_idx], color="tab:blue", s=36, zorder=4)

    for idx in m_idx:
        ax_spec.annotate(
            f"n={n_by_idx[idx]}",
            (p_all[idx], peaks.amp[idx]),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=8,
            color="tab:blue",
        )

    # Overlay predicted missing radial orders in period space
    missing_periods = [
        1.0 / f for n, f in cand.predicted_ladder.items()
        if (n_min - 1) <= n <= (n_max + 1) and n not in cand.matched_n and f > 0
    ]

    # Frame period window around the pattern (+ P_rot if within 2.5x of pattern max)
    interest_p = list(p_all[m_idx]) + missing_periods
    if p_rot <= 1.5 * max(interest_p):
        interest_p.append(p_rot)
    p_lo, p_hi = min(interest_p), max(interest_p)
    p_span = max(p_hi - p_lo, 0.05)
    xlim_lo = max(0.0, p_lo - 0.18 * p_span)
    xlim_hi = p_hi + 0.18 * p_span
    ax_spec.set_xlim(xlim_lo, xlim_hi)

    in_view = (p_all >= xlim_lo) & (p_all <= xlim_hi)
    ymax = float(np.max(peaks.amp[in_view])) if np.any(in_view) else float(np.max(peaks.amp))
    if spectrum is not None:
        p_spec = 1.0 / spectrum[0]

        sel = (p_spec >= xlim_lo) & (p_spec <= xlim_hi)
        if sel.any():
            o = np.argsort(p_spec[sel])
            ax_spec.fill_between(
                p_spec[sel][o], 0, spectrum[1][sel][o], color="0.88", lw=0, zorder=0,
                label="Amplitude spectrum"
            )
            ax_spec.plot(p_spec[sel][o], spectrum[1][sel][o], color="0.6", lw=0.5, zorder=0)
            ymax = max(ymax, float(spectrum[1][sel].max()))

    if missing_periods:
        ax_spec.vlines(
            missing_periods, 0, ymax * 0.45,
            color="tab:red", ls="--", lw=1.1, alpha=0.8,
            label="Predicted missing orders"
        )

    ax_spec.axvline(
        p_rot, color="tab:green", ls="-.", lw=1.2, alpha=0.85,
        label=f"$P_{{rot}} = {p_rot:.4f}\\ \\mathrm{{d}}$"
    )
    ax_spec.set_ylim(0, ymax * 1.18)
    ax_spec.set_xlabel("Inertial Period $P_{\\mathrm{in}}$ [$\\mathrm{d}$]")
    ax_spec.set_ylabel("Amplitude")
    ax_spec.set_title(
        f"{peaks.star_id}  |  $(k={cand.k},\\ m={cand.m:+d})$  |  "
        f"$f_{{\\mathrm{{rot}}}} = {cand.f_rot:.4f}\\ \\mathrm{{d}}^{{-1}}$ "
        f"($P_{{\\mathrm{{rot}}}} = {p_rot:.4f}\\ \\mathrm{{d}}$), "
        f"$\\Pi_0 = {cand.pi_0:.1f}\\ \\mathrm{{s}}$, $\\alpha_g = {cand.alpha_g:.3f}$, "
        f"$\\chi^2_{{\\mathrm{{red}}}} = {cand.chi2_red:.2f}$",
        fontsize=11,
        fontweight="bold",
    )
    ax_spec.legend(loc="upper right", ncol=3, fontsize=8.5, frameon=True)

    # -------------------------------------------------------------------------
    # Panel 2: Observed Inertial Period Spacing (Delta P_in vs P_in)
    # -------------------------------------------------------------------------
    ladder_ns = sorted(cand.predicted_ladder.keys())
    ladder_pin_d = np.array([1.0 / cand.predicted_ladder[n] for n in ladder_ns])
    sort_p = np.argsort(ladder_pin_d)
    ladder_pin_d = ladder_pin_d[sort_p]
    dp_model_s = np.diff(ladder_pin_d) * 86400.0
    ax_dp.plot(
        ladder_pin_d[:-1], dp_model_s,
        color="tab:orange", lw=1.8, label="TAR asymptotic model ($\\Delta n = 1$)"
    )

    p_obs_d = p_all[m_idx]
    p_obs_err_s = 86400.0 * peaks.freq_err[m_idx] / (peaks.freq[m_idx] ** 2)
    n_obs = np.array([n_by_idx[i] for i in m_idx])

    consec_x, consec_y, consec_err = [], [], []
    gapped_x, gapped_y, gapped_err, gapped_dn = [], [], [], []

    for j in range(len(p_obs_d) - 1):
        dn = abs(int(n_obs[j + 1] - n_obs[j]))
        if dn <= 0:
            continue
        dp_norm = (p_obs_d[j + 1] - p_obs_d[j]) * 86400.0 / dn
        dp_err = np.sqrt(p_obs_err_s[j] ** 2 + p_obs_err_s[j + 1] ** 2) / dn
        if dn == 1:
            consec_x.append(p_obs_d[j])
            consec_y.append(dp_norm)
            consec_err.append(dp_err)
        else:
            gapped_x.append(p_obs_d[j])
            gapped_y.append(dp_norm)
            gapped_err.append(dp_err)
            gapped_dn.append(dn)

    if consec_x:
        ax_dp.errorbar(
            consec_x, consec_y, yerr=consec_err,
            fmt="o", color="tab:blue", capsize=3, label="Observed ($\\Delta n = 1$)"
        )
    if gapped_x:
        ax_dp.errorbar(
            gapped_x, gapped_y, yerr=gapped_err,
            fmt="o", mfc="white", mec="tab:blue", ecolor="tab:blue",
            capsize=3, label="Observed ($\\Delta P / \\Delta n$, gapped)"
        )
        for gx, gy, gdn in zip(gapped_x, gapped_y, gapped_dn):
            ax_dp.annotate(
                f"$\\Delta n={gdn}$", (gx, gy),
                textcoords="offset points", xytext=(4, 5),
                fontsize=8, color="tab:blue"
            )

    pad_p = 0.08 * max(p_obs_d[-1] - p_obs_d[0], 0.05)
    ax_dp.set_xlim(p_obs_d[0] - pad_p, p_obs_d[-1] + pad_p)
    ax_dp.set_xlabel("Inertial Period $P_{\\mathrm{in}}$ [$\\mathrm{d}$]")
    ax_dp.set_ylabel("Inertial Period Spacing $\\Delta P_{\\mathrm{in}} / \\Delta n$ [s]")
    ax_dp.set_title("Tilted Period Spacing Pattern")
    ax_dp.legend(loc="best", fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 3: Centered Non-Rotating Equivalent Échelle Diagram
    # -------------------------------------------------------------------------
    f_co_all, s_all = _f_co_and_s(peaks.freq, cand.f_rot, cand.k, cand.m)
    valid_all = np.isfinite(s_all) & (s_all > 0)
    lam_all = np.full_like(s_all, np.nan)
    lam_all[valid_all] = tar_eval(cand.k, cand.m, s_all[valid_all])
    good = valid_all & np.isfinite(lam_all) & (lam_all > 0)

    peq_all = _p_eq(peaks.freq, cand.f_rot, cand.k, cand.m, tar_eval)
    sigma_f_all = _effective_freq_sigma(peaks, res_tol)
    peq_err_all = _sigma_peq(
        peaks.freq, sigma_f_all, cand.f_rot, cand.k, cand.m, tar_eval, peq=peq_all
    )

    phase_centered = ((peq_all / cand.pi_0 - cand.alpha_g + 0.5) % 1.0) - 0.5
    order_y = peq_all / cand.pi_0

    ax_ech.axvspan(
        -glitch_frac, glitch_frac,
        color="tab:orange", alpha=0.15,
        label=f"$\\pm {round(glitch_frac * 100)}$% glitch band",
    )

    ax_ech.axvline(
        0.0, color="tab:orange", ls="--", lw=1.5,
        label=f"Ridge ($\\alpha_g = {cand.alpha_g:.2f}$)"
    )

    bg_mask = good & np.array([i not in matched_set for i in range(len(peaks.freq))])
    if np.any(bg_mask):
        ax_ech.scatter(
            phase_centered[bg_mask], order_y[bg_mask],
            s = 15 + 140 * (peaks.amp[bg_mask] / peaks.amp.max()), color="0.65", alpha=0.75, label="Unmatched peaks"
        )

    m_mask = np.zeros(len(peaks.freq), dtype=bool)
    m_mask[m_idx] = True
    m_good = m_mask & good
    ax_ech.errorbar(
        phase_centered[m_good],
        order_y[m_good],
        xerr=peq_err_all[m_good] / cand.pi_0,
        fmt="o",
        color="tab:blue",
        capsize=2.5,
        zorder=4,
        label="Matched pattern modes",
    )

    missing_ns = [
        n for n in cand.predicted_ladder
        if n_min <= n <= n_max and n not in cand.matched_n
    ]
    if missing_ns:
        ax_ech.scatter(
            np.zeros(len(missing_ns)),
            np.array(missing_ns) + cand.alpha_g,
            marker="D",
            s=36,
            facecolors="white",
            edgecolors="tab:red",
            zorder=5,
            label="Predicted missing orders",
        )

    ax_ech.set_xlim(-0.5, 0.5)
    ax_ech.set_ylim(n_min - 1.5, n_max + 2.5)
    ax_ech.set_xlabel(
        "Centered Equivalent Phase $(P_{\\mathrm{eq}} / \\Pi_0 - \\alpha_g)\\ \\mathrm{mod}\\ 1$"
    )
    ax_ech.set_ylabel("Non-Rotating Equivalent Order $P_{\\mathrm{eq}} / \\Pi_0$")
    ax_ech.set_title("Stretched TAR Échelle Diagram (Non-Rotating Frame)")
    for ax in (ax_spec, ax_dp, ax_ech):
        make_ticks(ax)
    ax_ech.legend(loc="upper right", fontsize=8.0)

    if save_path is not None:
        out_fig = Path(save_path)
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_fig, dpi=180)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


# =============================================================================
# 6. Main Package Entry Point: run_pattern_finder(TIC, red_name, ...)
# =============================================================================

def run_pattern_finder(
    TIC: TicInput,
    red_name: str = '',
    base_dir: Union[str, Path] = ".",
    amigo_root_prefix: str = "amigo_good",
    modes: Sequence[Tuple[int, int]] = PRIMARY_FALLBACK_MODES,
    secondary_modes: Sequence[Tuple[int, int]] = SECONDARY_LOCKED_MODES,
    min_snr: float = 5.0,
    freq_match_tol: float = 0.005,
    make_plots: bool = True,
    gyre_path: Optional[str] = None,
    lc_dir: Optional[Union[str, Path]] = None,
    res_tol: float = 0.1,
    merge_res: float = 0.5,
) -> Dict[int, List[PatternCandidate]]:
    """
    Package entry point matching your standardized directory workflow.

    Parameters
    ----------
    TIC : int, float, or list-like of int/float
        Single TIC ID or iterable of TIC IDs.
    red_name : str
        Reduction name (e.g., "test", "example").
    base_dir : str or Path
        Root directory containing STS/ and amigo_good_<red_name>/.
    amigo_root_prefix : str
        Prefix for the AMiGO output directory (default "amigo_good" ->
        "amigo_good_<red_name>/TIC<tic>/TIC<tic>_spacings.amigo").
    modes : sequence of (k, m) tuples
        Geometries to search (default: prograde dipole (0, 1), quadrupole (0, 2) and Rossby (-2, 1)).
    lc_dir : str or Path, optional
        TESSutils directory with ``stitched<red_name>/lc_tic<TIC>_corrected_stitched.csv``
        (default ``<base_dir>/TU``). If the light curve is found, its longest gap-free stretch
        sets the frequency resolution, which widens the match tolerance for poorly resolved
        modes (``res_tol``) and merges peaks closer than ``merge_res`` resolution elements into
        one mode; the amplitude spectrum is drawn behind the diagnostic plot. Without a light
        curve the old, resolution-blind behaviour is used.
    res_tol, merge_res : float
        See :func:`find_period_spacing_patterns` and :func:`merge_unresolved_peaks`. Set
        ``res_tol=0`` and ``merge_res=0`` to switch the resolution handling off.

    Returned candidates index the (possibly merged) mode list that is also written to the
    AMiGO file.

    Returns
    -------
    dict mapping tic (int) -> list of accepted PatternCandidate objects.
    """
    base_path = Path(base_dir)
    amigo_root = base_path / f"{amigo_root_prefix}{red_name}"
    summary_csv = amigo_root / "all_stars_pattern_metadata.csv"

    tar_eval = get_tar_evaluator(gyre_path=gyre_path)
    tic_list = _normalize_tics(TIC)
    results_by_tic: Dict[int, List[PatternCandidate]] = {}

    for tic in tic_list:
        try:
            sts_file = resolve_star_shadow_file(tic=tic, red_name=red_name, base_dir=base_path)
            peaks = load_star_shadow(sts_file, tic=tic, min_snr=min_snr)
        except Exception as exc:
            print(f"[TIC {tic}] Skipping due to input error: {exc}")
            results_by_tic[tic] = []
            continue
        print(sts_file)
        lc = load_light_curve(tic, red_name, base_path, lc_dir)
        spectrum = None
        if lc is not None:
            peaks.freq_res = 1.0 / coherent_baseline(lc[0])
            n_raw = len(peaks.freq)
            peaks = merge_unresolved_peaks(peaks, merge_res)
            print(f"[TIC {tic}] Resolution 1/T_coh = {peaks.freq_res:.4f} d^-1; "
                  f"{n_raw} peaks -> {len(peaks.freq)} modes")
            if make_plots:
                spectrum = amplitude_spectrum(*lc)

        patterns = find_star_patterns(
            peaks=peaks,
            tar_eval=tar_eval,
            modes=modes,
            freq_match_tol=freq_match_tol,
            res_tol=res_tol,
            secondary_modes=secondary_modes,
        )
        results_by_tic[tic] = patterns

        if not patterns:
            print(f"[TIC {tic}] No significant period-spacing pattern found.")
            continue

        star_out_dir = amigo_root / f"TIC{tic}"
        amigo_file = star_out_dir / f"TIC{tic}_spacings.amigo"
        export_amigo_file(patterns, peaks, amigo_file)
        export_modelling_summary(patterns, tic, star_out_dir, gyre_dir=str(gyre_path or ""))
        save_metadata_summary(patterns, peaks, red_name, amigo_file, summary_csv, tar_eval)

        if make_plots:
            for rank, cand in enumerate(patterns, start=1):
                suffix = "_pattern_diag.png" if rank == 1 else f"_pattern_diag_rank{rank}.png"
                plot_pattern_diagnostics(
                    cand,
                    peaks,
                    tar_eval,
                    save_path=star_out_dir / f"TIC{tic}{suffix}",
                    show=False,
                    spectrum=spectrum,
                )

        best = patterns[0]
        print(
            f"[TIC {tic}] Found {len(patterns)} pattern(s) -> {amigo_file} | "
            f"Best: (k={best.k}, m={best.m:+d}), f_rot={best.f_rot:.4f} d^-1, "
            f"Pi_0={best.pi_0:.1f} s, alpha={best.alpha_g:.3f} ({len(best.matched_indices)} modes)"
        )

    return results_by_tic


def _process_single_star(
    tic: int,
    red_name: str,
    base_dir: str,
    amigo_root_prefix: str,
    min_snr: float,
    freq_match_tol: float,
    make_plots: bool,
    gyre_path: Optional[str],
    lc_dir: Optional[str],
    res_tol: float,
    merge_res: float,
    modes: Sequence[Tuple[int, int]] = PRIMARY_FALLBACK_MODES,
    secondary_modes: Sequence[Tuple[int, int]] = SECONDARY_LOCKED_MODES,
) -> Tuple[int, List[PatternCandidate], Optional[PeakList], Optional[str]]:
    """Worker function executed in a separate process for one TIC."""
    plt.switch_backend("Agg")

    base_path = Path(base_dir)
    amigo_root = base_path / f"{amigo_root_prefix}{red_name}"
    tar_eval = get_tar_evaluator(gyre_path=gyre_path)

    try:
        sts_file = resolve_star_shadow_file(tic=tic, red_name=red_name, base_dir=base_path)
        peaks = load_star_shadow(sts_file, tic=tic, min_snr=min_snr)
    except Exception as exc:
        return tic, [], None, f"Input error: {exc}"

    lc = load_light_curve(tic, red_name, base_path, lc_dir)
    spectrum = None
    if lc is not None:
        peaks.freq_res = 1.0 / coherent_baseline(lc[0])
        peaks = merge_unresolved_peaks(peaks, merge_res)
        if make_plots:
            spectrum = amplitude_spectrum(*lc)

    patterns = find_star_patterns(
        peaks=peaks,
        tar_eval=tar_eval,
        modes=modes,
        freq_match_tol=freq_match_tol,
        res_tol=res_tol,
        secondary_modes=secondary_modes,
    )
    if not patterns:
        return tic, [], peaks, None

    star_out_dir = amigo_root / f"TIC{tic}"
    amigo_file = star_out_dir / f"TIC{tic}_spacings.amigo"
    export_amigo_file(patterns, peaks, amigo_file)
    export_modelling_summary(patterns, tic, star_out_dir, gyre_dir=str(gyre_path or ""))

    if make_plots:
        for rank, cand in enumerate(patterns, start=1):
            suffix = "_pattern_diag.png" if rank == 1 else f"_pattern_diag_rank{rank}.png"
            plot_pattern_diagnostics(
                cand, peaks, tar_eval,
                save_path=star_out_dir / f"TIC{tic}{suffix}",
                show=False,
                spectrum=spectrum,
            )

    return tic, patterns, peaks, None


def run_pattern_finder_parallel(
    TIC: TicInput,
    red_name: str = '',
    base_dir: Union[str, Path] = ".",
    amigo_root_prefix: str = "amigo_good",
    modes: Sequence[Tuple[int, int]] = PRIMARY_FALLBACK_MODES,
    secondary_modes: Sequence[Tuple[int, int]] = SECONDARY_LOCKED_MODES,
    min_snr: float = 5.0,
    freq_match_tol: float = 0.005,
    make_plots: bool = True,
    gyre_path: Optional[str] = None,
    lc_dir: Optional[Union[str, Path]] = None,
    res_tol: float = 0.1,
    merge_res: float = 0.5,
    n_workers: Optional[int] = None,
) -> Dict[int, List[PatternCandidate]]:
    """Multi-core version of :func:`run_pattern_finder` with safe main-process CSV aggregation."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    base_path = Path(base_dir)
    amigo_root = base_path / f"{amigo_root_prefix}{red_name}"
    summary_csv = amigo_root / "all_stars_pattern_metadata.csv"
    tar_eval = get_tar_evaluator(gyre_path=gyre_path)
    for k, m in set(modes) | set(secondary_modes):
        tar_eval(k, m, np.array([1.0]))  # pre-load & cache TAR tables before forking

    tic_list = _normalize_tics(TIC)
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    results_by_tic: Dict[int, List[PatternCandidate]] = {}

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {
            pool.submit(
                _process_single_star,
                tic, red_name, str(base_path), amigo_root_prefix,
                min_snr, freq_match_tol, make_plots,
                gyre_path, str(lc_dir) if lc_dir is not None else None,
                res_tol, merge_res, modes, secondary_modes,
            ): tic
            for tic in tic_list
        }

        for done_count, fut in enumerate(as_completed(futures), start=1):
            tic = futures[fut]
            try:
                tic, patterns, peaks, err = fut.result()
            except Exception as exc:
                print(f"[{done_count}/{len(tic_list)}] [TIC {tic}] Worker crash: {exc}")
                results_by_tic[tic] = []
                continue

            results_by_tic[tic] = patterns
            if err:
                print(f"[{done_count}/{len(tic_list)}] [TIC {tic}] {err}")
            elif not patterns:
                print(f"[{done_count}/{len(tic_list)}] [TIC {tic}] No pattern found.")
            else:
                amigo_file = amigo_root / f"TIC{tic}" / f"TIC{tic}_spacings.amigo"
                save_metadata_summary(patterns, peaks, red_name, amigo_file, summary_csv, tar_eval)
                best = patterns[0]
                print(
                    f"[{done_count}/{len(tic_list)}] [TIC {tic}] {len(patterns)} pattern(s) | "
                    f"(k={best.k}, m={best.m:+d}), f_rot={best.f_rot:.4f}, Pi_0={best.pi_0:.1f} s"
                )

    return results_by_tic
