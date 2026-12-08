"""Runtime build identity for the Streamlit application."""

from __future__ import annotations

import subprocess
from pathlib import Path


# Increment this only for meaningful application releases.
APPLICATION_VERSION = "1.1.0"


def _git_value(project_dir: Path, *arguments: str) -> str | None:
    try:
        value = subprocess.check_output(
            ["git", *arguments],
            cwd=project_dir,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return value or None


def build_identity(project_dir: Path | None = None) -> tuple[str, str, str]:
    root = project_dir or Path(__file__).resolve().parents[1]
    branch = _git_value(root, "branch", "--show-current") or "unavailable"
    commit = _git_value(root, "rev-parse", "--short", "HEAD") or "unavailable"
    return APPLICATION_VERSION, branch, commit


def render_footer(project_dir: Path | None = None) -> str:
    version, branch, commit = build_identity(project_dir)
    return f"SleepGuardian-AI v{version} · branch: {branch} · commit: {commit}"
