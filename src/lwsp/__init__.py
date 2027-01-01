"""lwsp: Live Weight Space Programming."""

from importlib.metadata import PackageNotFoundError, version

from lwsp.client import (
    Client,
    auth_headers,
    checkpoints,
    delta,
    diff,
    download_delta,
    download_model,
    download_repo,
    edit,
    export,
    import_checkpoint,
    load_hf,
    patch,
    prune,
    serve,
    sleep,
    status,
    tag,
    wake,
    weight,
)
from lwsp.errors import EditLostError, EngineError, InvalidEditError, LWSPError, ModelFrozenError
from lwsp.types import (
    DELTA_FORMAT_VERSION,
    LowRank,
    RawOverride,
    RowSparse,
    low_rank,
    raw,
    rows,
)

try:
    __version__ = version("lwsp")
except PackageNotFoundError:  # pragma: no cover - editable / uninstalled source tree
    __version__ = "0.1.0"

__all__ = [
    "DELTA_FORMAT_VERSION",
    "EditLostError",
    "EngineError",
    "InvalidEditError",
    "LowRank",
    "ModelFrozenError",
    "RawOverride",
    "RowSparse",
    "Client",
    "LWSPError",
    "__version__",
    "auth_headers",
    "checkpoints",
    "delta",
    "diff",
    "download_delta",
    "download_model",
    "download_repo",
    "edit",
    "export",
    "import_checkpoint",
    "load_hf",
    "low_rank",
    "patch",
    "prune",
    "raw",
    "rows",
    "serve",
    "sleep",
    "status",
    "tag",
    "wake",
    "weight",
]
