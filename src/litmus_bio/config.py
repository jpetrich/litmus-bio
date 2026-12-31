"""Configuration, paths, and resilient HTTP utilities for litmus-bio."""

from __future__ import annotations

import importlib.resources
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
REPO_LITMUS_DB_PATH = DATA_DIR / "litmus_bio.db"
REPO_PUBCHEM_AID_CACHE_DIR = DATA_DIR / "cache" / "pubchem_aids"
MSA_CACHE_DIR = DATA_DIR / "msas"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "litmus_folds"
BENCHMARKS_DIR = DATA_DIR / "benchmarks"
TARGET_SPECS_PATH = DATA_DIR / "targets" / "target_specs.json"
BOLTZ_VENV_DIR = PROJECT_ROOT / ".venv-boltz"


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".litmus_write_probe_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def default_cache_dir() -> Path:
    """Resolve writable user cache dir: $LITMUS_CACHE_DIR -> $XDG_CACHE_HOME/litmus-bio -> ~/.cache/litmus-bio -> tempdir.

    Never writes inside the installed Python package tree (safe under chmod 0555 site-packages).
    """
    candidates: list[Path] = []
    env_dir = os.environ.get("LITMUS_CACHE_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        candidates.append(Path(xdg).expanduser() / "litmus-bio")
    candidates.append(Path.home() / ".cache" / "litmus-bio")
    candidates.append(Path(tempfile.gettempdir()) / "litmus-bio")

    for cand in candidates:
        if _is_writable_dir(cand):
            return cand
    return Path(tempfile.gettempdir()) / "litmus-bio"


def default_litmus_db_path() -> Path:
    return default_cache_dir() / "litmus_bio.db"


def default_pubchem_aid_cache_dir() -> Path:
    return default_cache_dir() / "pubchem_aids"


def default_pdb_coord_cache_dir() -> Path:
    return default_cache_dir() / "pdb_coords"


# Default module-level cache paths point outside the package tree (overridable via $LITMUS_CACHE_DIR)
LITMUS_DB_PATH = default_litmus_db_path()
PUBCHEM_AID_CACHE_DIR = default_pubchem_aid_cache_dir()
PDB_COORD_CACHE_DIR = default_pdb_coord_cache_dir()

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
UNIPROT_BASE = "https://rest.uniprot.org/uniprotkb"
RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_GRAPHQL_URL = "https://data.rcsb.org/graphql"
RCSB_FILES_URL = "https://files.rcsb.org/download"
BINDINGDB_BASE = "https://bindingdb.org/rest"
SURECHEMBL_BASE = "https://www.surechembl.org/api"

USER_AGENT = "litmus-bio/0.5.1 (provenance-and-discrimination-auditor)"
HTTP_HEADERS = {"User-Agent": USER_AGENT}
HTTP_TIMEOUT_SEC = 30.0
BOLTZ2_PDB_CUTOFF_DATE = "2023-06-01"
MIN_FREE_DISK_GIB = 25.0

CHEMBL_MOL_CACHE_NAMESPACE = "chembl_mol_v2"
PUBCHEM_PROP_CID_CACHE_NAMESPACE = "pubchem_prop_cid_v2"
PUBCHEM_PROP_IK_CACHE_NAMESPACE = "pubchem_prop_ik_v2"
PUBCHEM_PROP_NAME_CACHE_NAMESPACE = "pubchem_prop_name_v2"


def resolve_target_specs_path() -> Path | None:
    """Resolve portable target_specs.json: repo-local `data/targets/target_specs.json` or wheel-bundled data."""
    if TARGET_SPECS_PATH.is_file():
        return TARGET_SPECS_PATH
    try:
        bundled = importlib.resources.files("litmus_bio").joinpath("_bundled_data", "target_specs.json")
        bpath = Path(str(bundled))
        if bpath.is_file():
            return bpath
    except (ModuleNotFoundError, TypeError, ValueError):
        pass
    return None


def resolve_benchmarks_dir() -> Path | None:
    """Resolve benchmark JSON directory: repo-local `data/benchmarks/litmus_benchmarks` or wheel-bundled data."""
    local_dir = BENCHMARKS_DIR / "litmus_benchmarks"
    if local_dir.is_dir():
        return local_dir
    try:
        bundled = importlib.resources.files("litmus_bio").joinpath("_bundled_data", "litmus_benchmarks")
        bpath = Path(str(bundled))
        if bpath.is_dir():
            return bpath
    except (ModuleNotFoundError, TypeError, ValueError):
        pass
    return None


def resolve_alphascreen_aids_path() -> Path | None:
    """Resolve verified AlphaScreen counter-screen metadata JSON from repo or bundled wheel data."""
    local_path = DATA_DIR / "counter_screens" / "alphascreen_verified_aids.json"
    if local_path.is_file():
        return local_path
    try:
        bundled = importlib.resources.files("litmus_bio").joinpath(
            "_bundled_data", "counter_screens", "alphascreen_verified_aids.json"
        )
        bpath = Path(str(bundled))
        if bpath.is_file():
            return bpath
    except (ModuleNotFoundError, TypeError, ValueError):
        pass
    return None


@dataclass(frozen=True)
class HttpResult:
    ok: bool
    status_code: int | None
    data: Any | None
    error: str | None
    url: str


def _http_404_result(resp: httpx.Response) -> HttpResult:
    """Build an HttpResult for HTTP 404, preserving valid JSON payloads without retrying."""
    try:
        parsed_json = resp.json()
    except (ValueError, TypeError):
        return HttpResult(
            ok=False,
            status_code=404,
            data=None,
            error="HTTP 404 non-JSON response",
            url=str(resp.url),
        )
    return HttpResult(
        ok=False,
        status_code=404,
        data=parsed_json,
        error="HTTP 404 Not Found",
        url=str(resp.url),
    )


def is_pubchem_not_found_fault(res: HttpResult) -> bool:
    """Return True iff `res` is an HTTP 404 carrying a PubChem PUG-REST NotFound JSON Fault."""
    if res.ok or res.status_code != 404 or not isinstance(res.data, dict):
        return False
    fault = res.data.get("Fault")
    if not isinstance(fault, dict):
        return False
    code = fault.get("Code")
    return isinstance(code, str) and code.startswith("PUGREST.NotFound")


def http_get_json_resilient(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    *,
    retries: int = 3,
    timeout: float = 25.0,
    base_backoff: float = 1.2,
) -> HttpResult:
    """GET JSON with exponential backoff on HTTP 429/5xx and explicit error reporting."""
    import httpx

    last_status: int | None = None
    last_err: str | None = None
    for attempt in range(retries):
        try:
            resp = client.get(url, params=params, timeout=timeout)
            last_status = resp.status_code
            if resp.status_code == 200:
                return HttpResult(ok=True, status_code=200, data=resp.json(), error=None, url=str(resp.url))
            if resp.status_code == 404:
                return _http_404_result(resp)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}"
                time.sleep(base_backoff * (2**attempt))
                continue
            return HttpResult(
                ok=False,
                status_code=resp.status_code,
                data=None,
                error=f"HTTP {resp.status_code}",
                url=str(resp.url),
            )
        except (httpx.HTTPError, ValueError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(base_backoff * (2**attempt))
    return HttpResult(ok=False, status_code=last_status, data=None, error=last_err or "request_failed", url=url)


def http_post_json_resilient(
    client: httpx.Client,
    url: str,
    json_body: dict[str, Any],
    *,
    retries: int = 3,
    timeout: float = 30.0,
    base_backoff: float = 1.2,
) -> HttpResult:
    """POST JSON with exponential backoff on HTTP 429/5xx and explicit error reporting."""
    import httpx

    last_status: int | None = None
    last_err: str | None = None
    for attempt in range(retries):
        try:
            resp = client.post(url, json=json_body, timeout=timeout)
            last_status = resp.status_code
            if resp.status_code == 200:
                return HttpResult(ok=True, status_code=200, data=resp.json(), error=None, url=str(resp.url))
            if resp.status_code == 204:
                return HttpResult(ok=True, status_code=204, data={}, error=None, url=str(resp.url))
            if resp.status_code == 404:
                return _http_404_result(resp)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}"
                time.sleep(base_backoff * (2**attempt))
                continue
            return HttpResult(
                ok=False,
                status_code=resp.status_code,
                data=None,
                error=f"HTTP {resp.status_code}",
                url=str(resp.url),
            )
        except (httpx.HTTPError, ValueError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(base_backoff * (2**attempt))
    return HttpResult(ok=False, status_code=last_status, data=None, error=last_err or "request_failed", url=url)


def http_post_form_json_resilient(
    client: httpx.Client,
    url: str,
    form_data: dict[str, Any],
    *,
    retries: int = 3,
    timeout: float = 30.0,
    base_backoff: float = 1.2,
) -> HttpResult:
    """POST form-encoded body expecting JSON response (PubChem PUG-REST) with exponential backoff."""
    import httpx

    last_status: int | None = None
    last_err: str | None = None
    for attempt in range(retries):
        try:
            resp = client.post(url, data=form_data, timeout=timeout)
            last_status = resp.status_code
            if resp.status_code == 200:
                return HttpResult(ok=True, status_code=200, data=resp.json(), error=None, url=str(resp.url))
            if resp.status_code == 204:
                return HttpResult(ok=True, status_code=204, data={}, error=None, url=str(resp.url))
            if resp.status_code == 404:
                return _http_404_result(resp)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}"
                time.sleep(base_backoff * (2**attempt))
                continue
            return HttpResult(
                ok=False,
                status_code=resp.status_code,
                data=None,
                error=f"HTTP {resp.status_code}",
                url=str(resp.url),
            )
        except (httpx.HTTPError, ValueError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(base_backoff * (2**attempt))
    return HttpResult(ok=False, status_code=last_status, data=None, error=last_err or "request_failed", url=url)


_STRICT_ISO_DATE_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")

_POTENCY_UNIT_SCALE_TO_UM: dict[str, tuple[str, float]] = {
    "fm": ("div", 1_000_000_000.0),
    "pm": ("div", 1_000_000.0),
    "nm": ("div", 1_000.0),
    "um": ("mul", 1.0),
    "mm": ("mul", 1_000.0),
}


def validate_iso_date(value: Any, *, field_name: str = "date") -> str:
    """Validate an exact ASCII calendar ISO date string (`YYYY-MM-DD`); raises `ValueError` otherwise."""
    if not isinstance(value, str) or not _STRICT_ISO_DATE_RE.fullmatch(value):
        raise ValueError(
            f"Invalid {field_name} {value!r}; expected exact ISO date string YYYY-MM-DD."
        )
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"Invalid calendar {field_name} {value!r}: {exc}") from exc
    return value


def _is_bool_like(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if type(value).__module__ == "numpy" and type(value).__name__ in ("bool", "bool_"):
        return True
    dtype = getattr(value, "dtype", None)
    return getattr(dtype, "kind", None) == "b"


def _is_ndarray_like(value: Any) -> bool:
    return any(
        cls.__module__ == "numpy" and cls.__name__ == "ndarray"
        for cls in type(value).__mro__
    )


def validate_finite_float(
    value: Any,
    *,
    field_name: str = "value",
    min_value: float | None = None,
    max_value: float | None = None,
    inclusive_min: bool = True,
    inclusive_max: bool = True,
) -> float:
    """Validate and coerce a non-boolean finite float within optional bounds; raises `ValueError`."""
    if value is None or _is_bool_like(value) or _is_ndarray_like(value):
        raise ValueError(f"Invalid {field_name} {value!r}; expected a finite float.")
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {field_name} {value!r}; expected a finite float.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Invalid {field_name} {value!r}; expected a finite float.")
    if min_value is not None:
        if _is_bool_like(min_value) or _is_ndarray_like(min_value):
            raise ValueError(f"Invalid min_value {min_value!r} for {field_name}.")
        try:
            min_f = float(min_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid min_value {min_value!r} for {field_name}.") from exc
        if not math.isfinite(min_f):
            raise ValueError(f"Invalid min_value {min_value!r} for {field_name}.")
        if (val < min_f) if inclusive_min else (val <= min_f):
            op = ">=" if inclusive_min else ">"
            raise ValueError(f"Invalid {field_name} {value!r}; expected {op} {min_value}.")
    if max_value is not None:
        if _is_bool_like(max_value) or _is_ndarray_like(max_value):
            raise ValueError(f"Invalid max_value {max_value!r} for {field_name}.")
        try:
            max_f = float(max_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid max_value {max_value!r} for {field_name}.") from exc
        if not math.isfinite(max_f):
            raise ValueError(f"Invalid max_value {max_value!r} for {field_name}.")
        if (val > max_f) if inclusive_max else (val >= max_f):
            op = "<=" if inclusive_max else "<"
            raise ValueError(f"Invalid {field_name} {value!r}; expected {op} {max_value}.")
    return val


def _parse_positive_finite_float(raw: Any) -> float | None:
    if raw is None or _is_bool_like(raw) or _is_ndarray_like(raw):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return val if (math.isfinite(val) and val > 0.0) else None


def convert_potency_to_um(
    value: Any,
    units: Any,
    pchembl_value: Any = None,
) -> float | None:
    """Convert molar potency (`fM`, `pM`, `nM`, `uM`/`µM`/`μM`, `mM`, `M`) or `pchembl_value` to µM.

    Rejects percentage assays (`%`), booleans, non-finite values, and non-positive values (`<= 0`).
    Preserves full float64 precision.
    """
    spec: tuple[str, float] | None = None
    if isinstance(units, str):
        u_stripped = units.strip()
        if u_stripped == "%":
            return None
        if u_stripped == "M":
            spec = ("mul", 1_000_000.0)
        else:
            u_norm = u_stripped.replace("\u00b5", "u").replace("\u03bc", "u").lower()
            spec = _POTENCY_UNIT_SCALE_TO_UM.get(u_norm)

    has_explicit_value = value is not None and not (isinstance(value, str) and not value.strip())
    if spec is not None and has_explicit_value:
        val = _parse_positive_finite_float(value)
        if val is None:
            return None
        op, factor = spec
        out = (val / factor) if op == "div" else (val * factor)
        if math.isfinite(out) and out > 0.0:
            return out
        return None

    pchembl = _parse_positive_finite_float(pchembl_value)
    if pchembl is not None:
        try:
            out = 10.0 ** (6.0 - pchembl)
        except OverflowError:
            return None
        if math.isfinite(out) and out > 0.0:
            return out
    return None


def free_disk_gib(path: Path = PROJECT_ROOT) -> float:
    return shutil.disk_usage(path).free / (1024**3)


def mps_safe_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    return env
