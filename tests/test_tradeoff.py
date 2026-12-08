import numpy as np
import pytest

from beaverdam.data import CAT_INDEX, SlotData
from beaverdam.tradeoff import profile_exposure


def test_profile_exposure_counts_visits_and_top_k_capacity():
    data = SlotData(
        students=["A", "B", "C"],
        slots=[("CLASS", 9, "academic"), ("CAFE", 12, "dining"),
               ("PARK", 15, "leisure")],
        X=np.array([[1, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=bool),
        slot_cat=np.array([CAT_INDEX["academic"], CAT_INDEX["dining"],
                           CAT_INDEX["leisure"]]),
    )
    p1 = profile_exposure(data, "P1_all_but_leisure", k=2)
    p4 = profile_exposure(data, "P4_academic_only", k=2)
    assert p1["hidden_categories"] == 1
    assert p4["hidden_categories"] == 4
    assert p1["hidden_visit_fraction"] == pytest.approx(1 / 9)
    assert p4["hidden_visit_fraction"] == pytest.approx(2 / 9)
    assert p1["one_slot_exposure_fraction"] == pytest.approx(1 / 9)
    assert p4["one_slot_exposure_fraction"] == 0
