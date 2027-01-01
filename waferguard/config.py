"""Application settings loaded from environment variables and configs/ YAML files."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file with PyYAML (falls back to simple parser if absent).

    Args:
        path: Path to a ``.yaml`` configuration file.

    Returns:
        Parsed dictionary.
    """
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        loaded = yaml.safe_load(text)
        return dict(loaded) if isinstance(loaded, dict) else {}
    except ImportError:
        return _minimal_yaml_load(text)


def _parse_scalar(raw: str) -> Any:
    """Convert scalar string token to bool, int, float, list, or str."""
    val = raw.strip()
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val.strip('"').strip("'")


def _minimal_yaml_load(text: str) -> dict[str, Any]:
    """Minimal indentation-based YAML reader for simple configs when PyYAML is unavailable."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any] | list[Any]]] = [(-1, root)]
    lines = text.splitlines()
    for idx, raw_line in enumerate(lines):
        stripped = raw_line.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        content = stripped.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            if isinstance(parent, list):
                parent.append(_parse_scalar(content[2:]))
            continue

        if ":" in content and isinstance(parent, dict):
            key, rest = content.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            if rest:
                parent[key] = _parse_scalar(rest)
            else:
                # Peek next non-empty line to see if child is list or dict
                next_is_list = False
                for nxt in lines[idx + 1 :]:
                    ns = nxt.split("#", 1)[0].strip()
                    if ns:
                        next_is_list = ns.startswith("- ")
                        break
                child: dict[str, Any] | list[Any] = [] if next_is_list else {}
                parent[key] = child
                stack.append((indent, child))
    return root


class Settings(BaseModel):
    """Typed runtime settings for WaferGuard (pydantic-settings compatible)."""

    model_config = ConfigDict(extra="ignore")

    env: str = Field(default_factory=lambda: os.getenv("WAFERGUARD_ENV", "development"))
    log_level: str = Field(default_factory=lambda: os.getenv("WAFERGUARD_LOG_LEVEL", "INFO"))
    seed: int = Field(default_factory=lambda: int(os.getenv("WAFERGUARD_SEED", "2026")))
    raw_dir: Path = Field(default_factory=lambda: ROOT_DIR / "data" / "raw")
    processed_dir: Path = Field(default_factory=lambda: ROOT_DIR / "data" / "processed")
    sop_path: Path = Field(
        default_factory=lambda: ROOT_DIR / "data" / "sop" / "fab_8d_manuals.json"
    )
    configs_dir: Path = Field(default_factory=lambda: ROOT_DIR / "configs")
    artifacts_dir: Path = Field(default_factory=lambda: ROOT_DIR / "artifacts")
    reports_dir: Path = Field(default_factory=lambda: ROOT_DIR / "reports")
    eval_sets_dir: Path = Field(default_factory=lambda: ROOT_DIR / "eval_sets")
    llm_provider: str = Field(default_factory=lambda: os.getenv("WAFERGUARD_LLM_PROVIDER", "local"))
    llm_api_key: str = Field(default_factory=lambda: os.getenv("WAFERGUARD_LLM_API_KEY", ""))
    llm_model: str = Field(
        default_factory=lambda: os.getenv("WAFERGUARD_LLM_MODEL", "gemini-2.5-flash")
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached ``Settings`` singleton."""
    return Settings()
