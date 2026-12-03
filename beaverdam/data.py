"""Load the prelim dataset and turn GPS check-ins into (venue, hour-of-week) slots.

A slot is keyed by (venue, hour_of_week, category). The category is part of the
key because three cafes are tagged "dining" on some visits and "leisure" on
others, and the gap-aware method needs every slot to belong to exactly one
category (kappa(s) in the proposal).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES: tuple[str, ...] = ("academic", "study", "dining", "gym", "leisure")
CAT_INDEX = {c: i for i, c in enumerate(CATEGORIES)}

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "prelim"

# The files and columns a dataset folder must provide. Everything else is optional.
REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "students_nodes.csv": ("student_id",),
    "friendships_full.csv": ("student_id_1", "student_id_2"),
    "checkins_full.csv": ("student_id", "timestamp", "venue_id", "activity_category"),
}
# Needed only to drop the planted hangouts, which identify themselves through
# a non-empty shared_event_id.
ACTIVITIES_COLUMNS = ("event_id", "shared_event_id")


class DatasetError(ValueError):
    """Raised when a dataset folder is missing files or contains invalid values."""


@dataclass(frozen=True)
class SlotData:
    """Full-information visit matrix for every student.

    X[u, s] is True when student u was observed in slot s. slot_cat[s] is the
    index into CATEGORIES of slot s. This object holds everything, including
    categories a student will later withhold, so it must only be passed to an
    algorithm after `disclose` has been applied.
    """

    students: list[str]
    slots: list[tuple[str, int, str]]
    X: np.ndarray  # bool, shape (n_students, n_slots)
    slot_cat: np.ndarray  # int, shape (n_slots,)

    @property
    def n_students(self) -> int:
        return len(self.students)

    @cached_property
    def slot_venue(self) -> np.ndarray:
        """Return an integer venue index for each slot, numbered in sorted venue order."""
        venues = sorted({v for v, _, _ in self.slots})
        index = {v: i for i, v in enumerate(venues)}
        return np.array([index[v] for v, _, _ in self.slots], dtype=int)

    @cached_property
    def slot_hour(self) -> np.ndarray:
        """Return the hour of the week (Monday 00:00 is 0) of each slot."""
        return np.array([h for _, h, _ in self.slots], dtype=int)


def _hour_of_week(ts: str) -> int:
    t = datetime.fromisoformat(ts)
    return t.weekday() * 24 + t.hour


def has_shared_events(data_dir: Path) -> bool:
    """Return True when the folder has an activities file that marks planted hangouts."""
    path = Path(data_dir) / "activities_full.csv"
    if not path.exists():
        return False
    acts = pd.read_csv(path)
    return "shared_event_id" in acts and "event_id" in acts and acts["shared_event_id"].notna().any()


def load_checkins(data_dir: Path = DEFAULT_DATA_DIR, *, drop_flagged: bool = True,
                  drop_shared_events: bool = False) -> pd.DataFrame:
    """Read check-ins, optionally dropping implausible pings and planted hangouts.

    The quality_flag column is optional. When it is present, only rows flagged
    "ok" are kept. Shared events are identified by joining each check-in's
    event_id against the activities file, whose shared_event_id column marks
    the planted friend hangouts.
    """
    data_dir = Path(data_dir)
    df = pd.read_csv(data_dir / "checkins_full.csv")
    if drop_flagged and "quality_flag" in df:
        df = df[df["quality_flag"] == "ok"]
    if drop_shared_events:
        if not has_shared_events(data_dir):
            raise DatasetError(f"{data_dir} has no activities_full.csv with shared_event_id "
                               "values, so there are no planted hangouts to drop")
        acts = pd.read_csv(data_dir / "activities_full.csv")
        shared_ids = set(acts.loc[acts["shared_event_id"].notna(), "event_id"])
        df = df[~df["event_id"].isin(shared_ids)]
    unknown = set(df["activity_category"]) - set(CATEGORIES)
    if unknown:
        raise DatasetError(f"unexpected categories in check-ins: {sorted(unknown)}")
    return df.reset_index(drop=True)


def validate_dataset(data_dir: Path) -> dict:
    """Check that a dataset folder can be evaluated, and return a few counts.

    Every problem found is collected and reported together in one
    DatasetError, so that a teammate can fix a new dataset in a single pass.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise DatasetError(f"{data_dir} is not a folder")
    problems: list[str] = []
    frames: dict[str, pd.DataFrame] = {}
    for name, cols in REQUIRED_COLUMNS.items():
        path = data_dir / name
        if not path.exists():
            problems.append(f"{name} is missing")
            continue
        df = pd.read_csv(path)
        missing = [c for c in cols if c not in df]
        if missing:
            problems.append(f"{name} lacks the column(s) {', '.join(missing)}")
        else:
            frames[name] = df
    if problems:
        raise DatasetError(f"{data_dir} cannot be evaluated: " + "; ".join(problems))

    students = frames["students_nodes.csv"]["student_id"].astype(str)
    if students.duplicated().any():
        problems.append("students_nodes.csv lists some students more than once")
    known = set(students)
    friends = frames["friendships_full.csv"]
    stray = (set(friends["student_id_1"].astype(str))
             | set(friends["student_id_2"].astype(str))) - known
    if stray:
        problems.append(f"friendships_full.csv mentions {len(stray)} student(s) not in "
                        f"students_nodes.csv, such as {sorted(stray)[:3]}")
    if (friends["student_id_1"] == friends["student_id_2"]).any():
        problems.append("friendships_full.csv contains self-friendships")
    if len(friends) < 10:
        problems.append("friendships_full.csv needs at least 10 friendships to split "
                        "into tuning and test sets")
    checkins = frames["checkins_full.csv"]
    stray = set(checkins["student_id"].astype(str)) - known
    if stray:
        problems.append(f"checkins_full.csv mentions {len(stray)} student(s) not in "
                        f"students_nodes.csv, such as {sorted(stray)[:3]}")
    unknown = set(checkins["activity_category"]) - set(CATEGORIES)
    if unknown:
        problems.append(f"checkins_full.csv has categories {sorted(map(str, unknown))}, "
                        f"but only {', '.join(CATEGORIES)} are supported")
    try:
        pd.to_datetime(checkins["timestamp"].head(1000), format="ISO8601")
    except (ValueError, TypeError):
        problems.append("checkins_full.csv timestamps are not ISO 8601, "
                        "such as 2026-10-05T08:00:00-04:00")
    if problems:
        raise DatasetError(f"{data_dir} cannot be evaluated: " + "; ".join(problems))

    kept = (checkins["quality_flag"] == "ok").sum() if "quality_flag" in checkins else len(checkins)
    return {
        "students": len(students),
        "friendships": len(friends),
        "checkins_used": int(kept),
        "checkins_dropped_as_flagged": int(len(checkins) - kept),
        "venues": checkins["venue_id"].nunique(),
        "students_without_checkins": len(known - set(checkins["student_id"].astype(str))),
        "planted_hangouts": has_shared_events(data_dir),
    }


def load_students(data_dir: Path = DEFAULT_DATA_DIR) -> list[str]:
    return sorted(pd.read_csv(Path(data_dir) / "students_nodes.csv")["student_id"].astype(str))


def load_friendships(data_dir: Path = DEFAULT_DATA_DIR) -> list[tuple[str, str]]:
    df = pd.read_csv(Path(data_dir) / "friendships_full.csv")
    pairs = zip(df["student_id_1"].astype(str), df["student_id_2"].astype(str))
    # Duplicate rows and rows listing the same pair in both orders count once.
    # File order is kept, because the tuning and test split depends on it.
    return list(dict.fromkeys(tuple(sorted(p)) for p in pairs))


def build_slots(checkins: pd.DataFrame, students: list[str]) -> SlotData:
    how = checkins["timestamp"].map(_hour_of_week)
    keys = list(zip(checkins["venue_id"], how, checkins["activity_category"]))
    slots = sorted(set(keys))
    slot_index = {k: i for i, k in enumerate(slots)}
    stu_index = {s: i for i, s in enumerate(students)}

    X = np.zeros((len(students), len(slots)), dtype=bool)
    rows = checkins["student_id"].astype(str).map(stu_index).to_numpy()
    cols = np.fromiter((slot_index[k] for k in keys), dtype=int, count=len(keys))
    X[rows, cols] = True
    slot_cat = np.array([CAT_INDEX[cat] for _, _, cat in slots], dtype=int)
    return SlotData(students=students, slots=slots, X=X, slot_cat=slot_cat)


def load_slot_data(data_dir: Path = DEFAULT_DATA_DIR, *, drop_shared_events: bool = False) -> SlotData:
    students = load_students(data_dir)
    checkins = load_checkins(data_dir, drop_shared_events=drop_shared_events)
    return build_slots(checkins, students)
