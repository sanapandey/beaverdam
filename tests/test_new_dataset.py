"""Tests that a new dataset folder can be validated and evaluated end to end."""

import shutil

import pandas as pd
import pytest

from beaverdam.data import DEFAULT_DATA_DIR, DatasetError, validate_dataset
from beaverdam.evaluate import evaluate_datasets, resolve_dataset


def _small_dataset(folder, n_students=60, drop_optional=True):
    """Write a dataset with the first n prelim students, keeping only required files."""
    folder.mkdir()
    students = pd.read_csv(DEFAULT_DATA_DIR / "students_nodes.csv").head(n_students)
    keep = set(students["student_id"])
    friends = pd.read_csv(DEFAULT_DATA_DIR / "friendships_full.csv")
    friends = friends[friends["student_id_1"].isin(keep) & friends["student_id_2"].isin(keep)]
    checkins = pd.read_csv(DEFAULT_DATA_DIR / "checkins_full.csv")
    checkins = checkins[checkins["student_id"].isin(keep)]
    if drop_optional:
        checkins = checkins[checkins["quality_flag"] == "ok"]
        checkins = checkins[["student_id", "timestamp", "venue_id", "activity_category"]]
    else:
        shutil.copy(DEFAULT_DATA_DIR / "activities_full.csv", folder / "activities_full.csv")
    students.to_csv(folder / "students_nodes.csv", index=False)
    friends.to_csv(folder / "friendships_full.csv", index=False)
    checkins.to_csv(folder / "checkins_full.csv", index=False)
    return folder


def test_minimal_dataset_is_valid(tmp_path):
    info = validate_dataset(_small_dataset(tmp_path / "small"))
    assert info["students"] == 60 and info["planted_hangouts"] is False
    assert info["checkins_dropped_as_flagged"] == 0


def test_validation_reports_every_problem(tmp_path):
    folder = _small_dataset(tmp_path / "broken")
    checkins = pd.read_csv(folder / "checkins_full.csv")
    checkins.loc[0, "student_id"] = "NOBODY"
    checkins.loc[1, "activity_category"] = "dorm"
    checkins.to_csv(folder / "checkins_full.csv", index=False)
    with pytest.raises(DatasetError) as err:
        validate_dataset(folder)
    assert "NOBODY" in str(err.value) and "dorm" in str(err.value)

    (folder / "friendships_full.csv").unlink()
    pd.DataFrame({"id": ["S001"]}).to_csv(folder / "students_nodes.csv", index=False)
    with pytest.raises(DatasetError) as err:
        validate_dataset(folder)
    assert "friendships_full.csv is missing" in str(err.value)
    assert "student_id" in str(err.value)


def test_datasets_resolve_by_name_or_path(tmp_path):
    folder = _small_dataset(tmp_path / "small")
    assert resolve_dataset(str(folder), DEFAULT_DATA_DIR.parent) == ("small", folder.resolve())
    assert resolve_dataset("prelim", DEFAULT_DATA_DIR.parent)[0] == "prelim"
    with pytest.raises(DatasetError, match="v2_strong"):
        resolve_dataset("no_such_dataset", DEFAULT_DATA_DIR.parent)


def test_new_datasets_are_added_to_the_combined_tables(tmp_path):
    out = tmp_path / "results"
    small = _small_dataset(tmp_path / "small")
    other = _small_dataset(tmp_path / "other", n_students=80, drop_optional=False)
    kwargs = dict(seeds=2, algorithms=["overlap_reference", "gap_aware"], mixed_only=True)
    evaluate_datasets([("small", small)], out, **kwargs)
    summary, gaps, paired = evaluate_datasets([("other", other)], out, **kwargs)
    # The second run keeps the first dataset's rows instead of replacing them.
    assert set(summary["dataset"]) == {"small", "other"}
    assert set(pd.read_csv(out / "paired_vs_baseline.csv")["dataset"]) == {"small", "other"}
    # Only the dataset with an activities file gets the run without hangouts.
    assert set(summary.loc[summary["dataset"] == "small", "shared_events"]) == {"kept"}
    assert set(summary.loc[summary["dataset"] == "other", "shared_events"]) == {"kept", "dropped"}
    for name in ("small", "other"):
        assert (out / name / "summary.csv").exists()
        per_user = pd.read_csv(out / name / "per_user.csv")
        assert set(per_user["assignment"]) == {"mixed"}
