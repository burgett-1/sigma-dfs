"""Per-sport data locations. NBA keeps today's flat layout at the data root
(the existing `config` constants, read at call time so test patches apply);
every other sport lives under its registry `data_prefix` (data/nfl/...)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import get


@dataclass(frozen=True)
class SportPaths:
    root: Path        # where this sport's top-level JSON goes
    state: Path
    slates: Path
    history: Path
    lineups: Path
    cache: Path       # raw downloads, outside data/ (never published)


def paths(sport: str, data_dir: Path | None = None, reg: dict | None = None) -> SportPaths:
    from .. import config
    base = Path(data_dir) if data_dir is not None else Path(config.DATA_DIR)
    prefix = get(sport, reg).get("data_prefix") or ""
    if not prefix:
        if data_dir is None:
            return SportPaths(root=Path(config.DATA_DIR), state=Path(config.STATE_DIR), slates=Path(config.SLATES_DIR),
                              history=Path(config.HISTORY_DIR), lineups=Path(config.DATA_DIR) / "lineups",
                              cache=cache_dir() / sport.lower())
        root = base
    else:
        root = base / prefix.strip("/")
    return SportPaths(root=root, state=root / "state", slates=root / "slates", history=root / "history",
                      lineups=root / "lineups", cache=cache_dir() / sport.lower())


def data_dir() -> Path:
    from .. import config
    return Path(config.DATA_DIR)


class CacheLocationError(ValueError):
    pass


def cache_dir(path=None) -> Path:
    """W3.8 guard: the raw-download cache (SIGMA_CACHE_DIR or `path`). Refused when
    it sits inside a DATA_DIR that is itself a git worktree (the Mac publishes its
    data/ worktree with `git add -A`). In a dev checkout data/ is gitignored, not
    a worktree, so `data/.devcache/cache` is accepted. Production default:
    ~/.cache/sigma-dfs."""
    from .. import config
    raw = Path(path) if path is not None else Path(config.CACHE_DIR)
    p = raw.expanduser().resolve()
    data = Path(config.DATA_DIR).expanduser().resolve()
    if (p == data or data in p.parents) and (data / ".git").exists():
        raise CacheLocationError(f"cache dir {p} is inside the published data dir {data} (a git worktree)")
    return raw
