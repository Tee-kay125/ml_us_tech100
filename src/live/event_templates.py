"""
Event template helper.

Purpose:
- Ensure manual economic calendar/news CSV files exist.
- Keeps templates outside data/raw so they survive packaging.
"""

from __future__ import annotations

from pathlib import Path
import shutil


def ensure_event_file(template_path: str | Path, target_path: str | Path) -> None:
    template = Path(template_path)
    target = Path(target_path)

    if target.exists():
        return

    target.parent.mkdir(parents=True, exist_ok=True)

    if template.exists():
        shutil.copyfile(template, target)
    else:
        target.write_text("", encoding="utf-8")


def ensure_event_templates() -> None:
    ensure_event_file(
        "templates/events/economic_calendar.csv",
        "data/raw/events/economic_calendar.csv",
    )
    ensure_event_file(
        "templates/events/news_events.csv",
        "data/raw/events/news_events.csv",
    )


if __name__ == "__main__":
    ensure_event_templates()
    print("Event CSV files checked/created.")
