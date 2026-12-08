"""Generate a large synthetic MIT Course 6 population in the prelim dataset format.

`python -m beaverdam.generate --students 2000 --weeks 4 --out data/campus2000`
writes the same files as `data/prelim/` (students, friendships, activities and
15-minute check-ins), so every other module runs on the result unchanged.

The generator follows the plan in the proposal (Section 9.1):

1. Each student gets latent attributes: a class year, a Course 6 track, a dorm
   (which sets their home dining hall and a dorm floor), and 1-3 clubs.
2. Students enroll in 3-4 subjects from a Course 6 catalog, chosen by year and
   track, without lecture clashes, and in one recitation section per subject.
3. Friendships form by homophily inside shared foci (dorm floor, clubs,
   recitation sections, and year and track), followed by triadic closure. The
   constants are set so the graph has roughly Gowalla's mean degree and
   clustering (see `graph_stats`).
4. A fraction of friend pairs (`--couple`, default 0.5) get a shared recurring
   routine, which is a meal or study block at one venue and time on 2-3 days a
   week, like the v2 datasets. A few friend pairs also meet once a week at a
   planted hangout, marked with shared_event_id.
5. Each student has a weekly template of classes, meals, study, gym and
   leisure. Each week, every non-class item is kept with the student's
   adherence probability p (0.6 to 0.95), shifted by an hour or moved to
   another venue of the same category, or skipped. Classes are attended with
   probability 0.92.

Because friends share dorms, sections and clubs, they overlap more than
strangers in every category, unlike `prelim`. The output is synthetic and must
not be read as a model of any real student.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

START = date(2026, 10, 5)  # a Monday
PING_MIN = 15
TRAVEL_MIN = 15
TZ = "-04:00"

# name: (latitude, longitude, category). The first 30 are the prelim venues;
# the rest are added so 2,000 students are not squeezed into the same rooms.
VENUES: dict[str, tuple[float, float, str]] = {
    "ROOM_1-190": (42.358086, -71.092357, "academic"),
    "ROOM_2-105": (42.358813, -71.090183, "academic"),
    "ROOM_26-100": (42.360858, -71.091153, "academic"),
    "ROOM_3-442": (42.359007, -71.092397, "academic"),
    "ROOM_34-101": (42.361138, -71.091951, "academic"),
    "ROOM_34-301": (42.361138, -71.091951, "academic"),
    "ROOM_34-302": (42.361138, -71.091951, "academic"),
    "ROOM_34-303": (42.361138, -71.091951, "academic"),
    "ROOM_34-304": (42.361138, -71.091951, "academic"),
    "ROOM_34-501": (42.361138, -71.091951, "academic"),
    "ROOM_35-308": (42.360381, -71.094028, "academic"),
    "ROOM_35-310": (42.360381, -71.094028, "academic"),
    "ROOM_36-112": (42.361437, -71.091668, "academic"),
    "ROOM_36-153": (42.361437, -71.091668, "academic"),
    "ROOM_36-155": (42.361437, -71.091668, "academic"),
    "ROOM_36-156": (42.361437, -71.091668, "academic"),
    "ROOM_4-159": (42.359443, -71.091087, "academic"),
    "ROOM_4-163": (42.359443, -71.091087, "academic"),
    "ROOM_45-230": (42.361731, -71.092400, "academic"),
    "ROOM_56-114": (42.360700, -71.089862, "academic"),
    "ROOM_10-250": (42.359655, -71.091850, "academic"),
    "ROOM_32-123": (42.361650, -71.090600, "academic"),
    "ROOM_32-141": (42.361650, -71.090600, "academic"),
    "ROOM_32-155": (42.361650, -71.090600, "academic"),
    "ROOM_4-370": (42.359443, -71.091087, "academic"),
    "ROOM_24-121": (42.361200, -71.092700, "academic"),
    "STUDY_BARKER": (42.359677, -71.092016, "study"),
    "STUDY_HAYDEN": (42.359183, -71.089304, "study"),
    "STUDY_STATA_READING": (42.361550, -71.090500, "study"),
    "STUDY_ROTCH": (42.359400, -71.093600, "study"),
    "STUDY_STUDENT_CENTER": (42.359100, -71.094800, "study"),
    "STUDY_DEWEY": (42.361300, -71.083500, "study"),
    "DINING_100_MAIN": (42.361352, -71.082648, "dining"),
    "DINING_FORBES": (42.361597, -71.090569, "dining"),
    "DINING_MASEEH": (42.357618, -71.093511, "dining"),
    "DINING_NEW_VASSAR": (42.358828, -71.098093, "dining"),
    "DINING_BAKER": (42.356700, -71.095600, "dining"),
    "DINING_MCCORMICK": (42.357400, -71.094800, "dining"),
    "DINING_NEXT": (42.354900, -71.101800, "dining"),
    "DINING_SIMMONS": (42.357000, -71.101300, "dining"),
    "GYM_ZESIGER": (42.358716, -71.095750, "gym"),
    "GYM_DUPONT": (42.359800, -71.096600, "gym"),
    "CAFE_BOSWORTH": (42.359289, -71.093187, "leisure"),
    "CAFE_HAYDEN": (42.359183, -71.089304, "leisure"),
    "CAFE_TEADO": (42.359042, -71.094775, "leisure"),
    "LEISURE_W20_CLUBS": (42.359100, -71.094800, "leisure"),
    "LEISURE_WALKER": (42.359300, -71.088500, "leisure"),
    "LEISURE_KRESGE": (42.358200, -71.095100, "leisure"),
}
LECTURE_HALLS = ["ROOM_10-250", "ROOM_26-100", "ROOM_32-123", "ROOM_34-101", "ROOM_36-155",
                 "ROOM_56-114", "ROOM_1-190", "ROOM_4-370", "ROOM_45-230", "ROOM_2-105"]
SMALL_ROOMS = ["ROOM_34-301", "ROOM_34-302", "ROOM_34-303", "ROOM_34-304", "ROOM_34-501",
               "ROOM_35-308", "ROOM_35-310", "ROOM_36-112", "ROOM_36-153", "ROOM_36-156",
               "ROOM_4-159", "ROOM_4-163", "ROOM_3-442", "ROOM_32-141", "ROOM_32-155",
               "ROOM_24-121"]
STUDY = [v for v, (_, _, c) in VENUES.items() if c == "study"]
DINING = [v for v, (_, _, c) in VENUES.items() if c == "dining"]
GYMS = [v for v, (_, _, c) in VENUES.items() if c == "gym"]
CAFES = ["CAFE_BOSWORTH", "CAFE_HAYDEN", "CAFE_TEADO"]
CLUB_ROOMS = ["LEISURE_W20_CLUBS", "LEISURE_WALKER", "LEISURE_KRESGE"]
CAMPUS_LUNCH = ["DINING_FORBES", "DINING_100_MAIN"]

# dorm: (home dining hall, relative size)
DORMS: dict[str, tuple[str, float]] = {
    "Baker": ("DINING_BAKER", 1.0), "Burton-Conner": ("DINING_SIMMONS", 1.0),
    "East Campus": ("DINING_100_MAIN", 1.1), "MacGregor": ("DINING_NEW_VASSAR", 1.0),
    "Maseeh": ("DINING_MASEEH", 1.4), "McCormick": ("DINING_MCCORMICK", 0.8),
    "New House": ("DINING_MASEEH", 0.9), "New Vassar": ("DINING_NEW_VASSAR", 1.2),
    "Next": ("DINING_NEXT", 1.0), "Random": ("DINING_100_MAIN", 0.4),
    "Simmons": ("DINING_SIMMONS", 1.0), "Off campus": ("DINING_FORBES", 0.6),
}
TRACKS = ("6-3", "6-4", "6-2", "6-5", "6-7", "6-14")
TRACK_WEIGHTS = (0.40, 0.22, 0.14, 0.10, 0.07, 0.07)
FLOOR_SIZE = 30
N_CLUBS = 80
OPEN = {"dining": (7 * 60, 21 * 60), "study": (8 * 60, 24 * 60 - 30),
        "gym": (6 * 60, 22 * 60), "leisure": (9 * 60, 23 * 60)}

# Focus-based friendship constants: expected new ties per student from each
# kind of focus, then a share of open triads that close. Tuned so the graph has
# a mean degree and clustering close to Gowalla's 9.7 and 0.24.
TIES = {"floor": 1.7, "club": 0.8, "section": 0.4, "cohort": 0.5, "random": 0.3}
CLOSURE_PER_STUDENT = 2.5


def _catalog(rng: np.random.Generator) -> list[dict]:
    """Course 6 subjects with a level, track affinity and lecture meeting times."""
    subjects = [
        ("6.100A", 1, None), ("6.1010", 1, "6-3"), ("6.1200", 1, None), ("6.1210", 2, "6-3"),
        ("6.1220", 3, "6-3"), ("6.1020", 2, "6-3"), ("6.1800", 3, "6-3"), ("6.1810", 3, "6-3"),
        ("6.1850", 3, "6-3"), ("6.1040", 3, "6-3"), ("6.1120", 3, "6-3"), ("6.1600", 3, "6-3"),
        ("6.1903", 2, "6-2"), ("6.1910", 2, "6-2"), ("6.2000", 2, "6-2"), ("6.2040", 3, "6-2"),
        ("6.2050", 3, "6-2"), ("6.3000", 2, "6-2"), ("6.3100", 3, "6-2"), ("6.3700", 2, "6-4"),
        ("6.3800", 3, "6-4"), ("6.3900", 2, "6-4"), ("6.4100", 3, "6-4"), ("6.4110", 4, "6-4"),
        ("6.4200", 4, "6-4"), ("6.4210", 4, "6-4"), ("6.4400", 4, "6-4"), ("6.5060", 4, "6-3"),
        ("6.5110", 4, "6-3"), ("6.5830", 4, "6-3"), ("6.5840", 4, "6-3"), ("6.7900", 4, "6-4"),
        ("6.8300", 4, "6-4"), ("6.8611", 4, "6-4"), ("6.8701", 3, "6-7"), ("6.8711", 3, "6-7"),
        ("6.9020", 3, None), ("6.S041", 3, "6-14"), ("14.32", 3, "6-14"), ("6.3260", 4, "6-14"),
        ("6.UAT", 4, None), ("6.3010", 3, "6-5"), ("6.2061", 3, "6-5"), ("6.1060", 3, "6-3"),
    ]
    patterns = [(0, 2), (1, 3), (0, 2, 4)]
    hours = [9 * 60, 10 * 60, 11 * 60, 13 * 60, 14 * 60, 15 * 60, 9 * 60 + 30, 11 * 60 + 30,
             14 * 60 + 30]
    out = []
    for code, level, track in subjects:
        pattern = patterns[rng.integers(len(patterns))]
        start = int(rng.choice(hours))
        length = 60 if len(pattern) == 3 else 90
        out.append(dict(code=code, level=level, track=track, days=pattern, start=start,
                        end=start + length, hall=str(rng.choice(LECTURE_HALLS))))
    return out


def _clash(a: list[tuple[int, int, int]], b: list[tuple[int, int, int]]) -> bool:
    return any(d1 == d2 and s1 < e2 + TRAVEL_MIN and s2 < e1 + TRAVEL_MIN
               for d1, s1, e1 in a for d2, s2, e2 in b)


class Day:
    """Busy intervals of one student on one day, in minutes after midnight."""

    def __init__(self):
        self.busy: list[tuple[int, int]] = []

    def free(self, s: int, e: int) -> bool:
        return all(s >= be + TRAVEL_MIN or e + TRAVEL_MIN <= bs for bs, be in self.busy)

    def take(self, s: int, e: int):
        self.busy.append((s, e))


def build_population(n: int, rng: np.random.Generator):
    students = [f"S{i:04d}" for i in range(1, n + 1)]
    dorm_names = list(DORMS)
    w = np.array([DORMS[d][1] for d in dorm_names])
    dorm = rng.choice(dorm_names, size=n, p=w / w.sum())
    year = rng.integers(1, 5, size=n)
    track = rng.choice(TRACKS, size=n, p=TRACK_WEIGHTS)
    club_pop = 1.0 / np.arange(1, N_CLUBS + 1) ** 0.8
    club_pop /= club_pop.sum()
    clubs = [list(rng.choice(N_CLUBS, size=rng.integers(1, 4), replace=False, p=club_pop))
             for _ in range(n)]
    floors = {}
    for d in dorm_names:
        members = np.flatnonzero(dorm == d)
        rng.shuffle(members)
        for j, u in enumerate(members):
            floors[int(u)] = f"{d}#{j // FLOOR_SIZE}"
    return students, dorm, year, track, clubs, floors


def enroll(n, year, track, catalog, rng):
    """Pick 3-4 subjects per student and a recitation section for each."""
    enrolled: list[list[int]] = []
    for u in range(n):
        weights = np.array([
            (3.0 if c["level"] == min(year[u], 4) else 1.0 if abs(c["level"] - year[u]) == 1
             else 0.15) * (2.5 if c["track"] == track[u] else 1.0 if c["track"] is None else 0.5)
            for c in catalog])
        picked, times = [], []
        for c in rng.choice(len(catalog), size=len(catalog), replace=False, p=weights / weights.sum()):
            t = [(d, catalog[c]["start"], catalog[c]["end"]) for d in catalog[c]["days"]]
            if not _clash(t, times):
                picked.append(int(c))
                times += t
            if len(picked) == (4 if rng.random() < 0.5 else 3):
                break
        enrolled.append(picked)
    # Recitation sections of about 25 at varied times, once a week for an hour.
    section_of: dict[tuple[int, int], int] = {}
    sections: list[dict] = []
    rec_hours = [10 * 60, 11 * 60, 12 * 60, 13 * 60, 14 * 60, 15 * 60, 16 * 60]
    for c in range(len(catalog)):
        takers = [u for u in range(n) if c in enrolled[u]]
        if not takers:
            continue
        n_sec = max(1, int(np.ceil(len(takers) / 25)))
        first = len(sections)
        for j in range(n_sec):
            day = int(rng.choice([1, 3, 4] if catalog[c]["days"] != (1, 3) else [0, 2, 4]))
            start = int(rng.choice(rec_hours))
            sections.append(dict(subject=c, idx=j + 1, day=day, start=start, end=start + 60,
                                 room=str(rng.choice(SMALL_ROOMS))))
        for u in takers:
            mine = [(d, catalog[s]["start"], catalog[s]["end"]) for s in enrolled[u]
                    for d in catalog[s]["days"]]
            options = [first + j for j in rng.permutation(n_sec)]
            choice = next((o for o in options if not _clash(
                [(sections[o]["day"], sections[o]["start"], sections[o]["end"])], mine)), None)
            if choice is not None:
                section_of[(u, c)] = choice
    return enrolled, sections, section_of


def make_friendships(n, year, track, clubs, floors, enrolled, section_of, rng):
    foci: dict[str, dict[str, list[int]]] = {k: defaultdict(list) for k in TIES}
    for u in range(n):
        foci["floor"][floors[u]].append(u)
        for c in clubs[u]:
            foci["club"][str(c)].append(u)
        for c in enrolled[u]:
            if (u, c) in section_of:
                foci["section"][str(section_of[(u, c)])].append(u)
        foci["cohort"][f"{year[u]}/{track[u]}"].append(u)
    foci["random"]["all"] = list(range(n))
    edges: set[tuple[int, int]] = set()
    for kind, groups in foci.items():
        for members in groups.values():
            m = len(members)
            if m < 2:
                continue
            p = min(1.0, TIES[kind] / (m - 1))
            # Expected number of pairs, then sample that many distinct pairs.
            n_pairs = rng.binomial(m * (m - 1) // 2, p)
            arr = np.array(members)
            for _ in range(n_pairs):
                a, b = rng.choice(arr, size=2, replace=False)
                edges.add((min(a, b), max(a, b)))
    adj: list[set[int]] = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    for _ in range(int(CLOSURE_PER_STUDENT * n)):
        u = int(rng.integers(n))
        if len(adj[u]) < 2:
            continue
        a, b = rng.choice(list(adj[u]), size=2, replace=False)
        if b not in adj[a]:
            adj[a].add(b)
            adj[b].add(a)
            edges.add((min(a, b), max(a, b)))
    return sorted(edges), adj


def graph_stats(n: int, edges: list[tuple[int, int]]) -> dict:
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    deg = np.array([len(x) for x in adj])
    clust = []
    for u in range(n):
        k = len(adj[u])
        if k < 2:
            clust.append(0.0)
            continue
        nb = list(adj[u])
        links = sum(1 for i in range(k) for j in range(i + 1, k) if nb[j] in adj[nb[i]])
        clust.append(2 * links / (k * (k - 1)))
    return {"students": n, "friendships": len(edges), "mean_degree": float(deg.mean()),
            "median_degree": float(np.median(deg)), "max_degree": int(deg.max()),
            "isolated": int((deg == 0).sum()), "avg_clustering": float(np.mean(clust)),
            "gowalla_reference": {"mean_degree": 9.67, "avg_clustering": 0.2367}}


def build_templates(n, dorm, enrolled, catalog, sections, section_of, adj, couple_frac,
                    rng):
    """Return each student's weekly template, the shared routines, and adherence."""
    templates: list[list[dict]] = [[] for _ in range(n)]
    days: list[list[Day]] = [[Day() for _ in range(7)] for _ in range(n)]

    def add(u, item):
        templates[u].append(item)
        days[u][item["day"]].take(item["start"], item["end"])

    for u in range(n):
        for c in enrolled[u]:
            subj = catalog[c]
            for d in subj["days"]:
                add(u, dict(kind="class", day=d, start=subj["start"], end=subj["end"],
                            cat="academic", venue=subj["hall"],
                            label=f"{subj['code']}-LEC"))
            if (u, c) in section_of:
                s = sections[section_of[(u, c)]]
                add(u, dict(kind="class", day=s["day"], start=s["start"], end=s["end"],
                            cat="academic", venue=s["room"],
                            label=f"{subj['code']}-REC-{s['idx']:02d}"))

    # Shared friend routines, as in the v2 datasets.
    routines = []
    pairs = sorted({(min(u, v), max(u, v)) for u in range(n) for v in adj[u]})
    order = rng.permutation(len(pairs))
    for idx in order[: int(round(couple_frac * len(pairs)))]:
        u, v = pairs[idx]
        if rng.random() < 0.6:
            cat = "dining"
            venue = str(rng.choice([DORMS[dorm[u]][0], DORMS[dorm[v]][0], *CAMPUS_LUNCH]))
            start = int(rng.choice([12 * 60, 12 * 60 + 30, 18 * 60, 18 * 60 + 30, 17 * 60 + 30]))
            length = 45
        else:
            cat = "study"
            venue = str(rng.choice(STUDY))
            start = int(rng.choice([16 * 60, 19 * 60, 20 * 60, 21 * 60]))
            length = 120
        weekend = start >= 17 * 60 and rng.random() < 0.3
        pool = [5, 6] if weekend else [0, 1, 2, 3, 4]
        ok = [d for d in rng.permutation(pool)
              if days[u][d].free(start, start + length) and days[v][d].free(start, start + length)]
        if len(ok) < 2:
            continue
        chosen = sorted(int(d) for d in ok[: int(rng.integers(2, 4))])
        rid = f"RT{len(routines):05d}"
        for d in chosen:
            for w in (u, v):
                add(w, dict(kind="routine", day=d, start=start, end=start + length, cat=cat,
                            venue=venue, routine=rid, partner=v if w == u else u))
        routines.append(dict(routine_id=rid, student_1=u, student_2=v, category=cat,
                             venue_id=venue, start=start, days=chosen))

    for u in range(n):
        home = DORMS[dorm[u]][0]
        p_breakfast = rng.uniform(0.2, 0.9)
        lunch_home = rng.random() < 0.4
        b_hour, l_hour, d_hour = (int(rng.choice([7, 8, 9])) * 60,
                                  int(rng.choice([11, 12, 13])) * 60 + int(rng.choice([0, 30])),
                                  int(rng.choice([17, 18, 19])) * 60 + int(rng.choice([0, 30])))
        libs = list(rng.choice(STUDY, size=2, replace=False))
        study_hour = int(rng.choice([15, 16, 19, 20, 21])) * 60
        gym = rng.random() < 0.45
        gym_hour = int(rng.choice([7, 8, 17, 18, 19, 20])) * 60
        for d in range(7):
            dining_today = any(t["day"] == d and t["cat"] == "dining" for t in templates[u])
            meals = [("breakfast", b_hour, 40, home, rng.random() < p_breakfast),
                     ("lunch", l_hour + (60 if d >= 5 else 0), 45,
                      home if (lunch_home or d >= 5) else str(rng.choice(CAMPUS_LUNCH)), True),
                     ("dinner", d_hour, 50, home, True)]
            for name, s, length, venue, want in meals:
                if not want:
                    continue
                if dining_today and name != "breakfast" and any(
                        t["day"] == d and t["cat"] == "dining" and abs(t["start"] - s) < 150
                        for t in templates[u]):
                    continue  # a shared routine already covers this meal
                for shift in (0, 30, -30, 60):
                    if days[u][d].free(s + shift, s + shift + length):
                        add(u, dict(kind="meal", day=d, start=s + shift, end=s + shift + length,
                                    cat="dining", venue=venue))
                        break
        n_study = int(rng.integers(4, 8))
        for d in rng.permutation(7)[:n_study]:
            length = int(rng.choice([60, 90, 120, 150]))
            for s in (study_hour, study_hour + 60, study_hour - 120, 10 * 60):
                if days[u][d].free(s, s + length):
                    add(u, dict(kind="study", day=int(d), start=s, end=s + length, cat="study",
                                venue=str(libs[0] if rng.random() < 0.7 else libs[1])))
                    break
        if gym:
            for d in rng.permutation(7)[: int(rng.integers(2, 5))]:
                for g in (gym_hour, gym_hour + 60, gym_hour - 60, gym_hour + 120):
                    if OPEN["gym"][0] <= g and days[u][d].free(g, g + 60):
                        add(u, dict(kind="gym", day=int(d), start=g, end=g + 60, cat="gym",
                                    venue=GYMS[0] if rng.random() < 0.8 else GYMS[1]))
                        break
        for c in range(int(rng.integers(0, 3))):
            d, s = int(rng.integers(7)), int(rng.choice([10, 14, 15, 16])) * 60
            if days[u][d].free(s, s + 60):
                add(u, dict(kind="cafe", day=d, start=s, end=s + 60, cat="leisure",
                            venue=str(rng.choice(CAFES))))
    adherence = rng.uniform(0.6, 0.95, size=n)
    return templates, days, routines, adherence


def club_meetings(clubs, rng):
    meet = {}
    for c in range(N_CLUBS):
        meet[c] = (int(rng.integers(0, 7)), int(rng.choice([19, 20, 21])) * 60,
                   str(rng.choice(CLUB_ROOMS)))
    return meet


def realize(n, students, templates, routines, adherence, clubs, meet, adj, weeks, rng):
    """Turn templates into dated activity rows for every week."""
    rows = []
    alternatives = {"dining": DINING, "study": STUDY, "gym": GYMS, "leisure": CAFES}
    pairs = sorted({(min(u, v), max(u, v)) for u in range(n) for v in adj[u]})
    for w in range(weeks):
        busy = [[Day() for _ in range(7)] for _ in range(n)]
        counter = [0] * n

        def emit(u, d, s, e, cat, venue, event_id=None, shared=None, routine=None):
            day = START + timedelta(days=7 * w + d)
            if event_id is None:
                event_id = f"L_{students[u]}_{w}_{counter[u]:04d}"
                counter[u] += 1
            rows.append(dict(event_id=event_id, student_id=students[u], date=day.isoformat(),
                             start_time=f"{s // 60:02d}:{s % 60:02d}",
                             end_time=f"{e // 60:02d}:{e % 60:02d}", activity_category=cat,
                             venue_id=venue, shared_event_id=shared, routine_id=routine))
            busy[u][d].take(s, e)

        # Classes, then shared routines (both friends attend together or not at all).
        for u in range(n):
            for t in templates[u]:
                if t["kind"] == "class" and rng.random() < 0.92:
                    day = START + timedelta(days=7 * w + t["day"])
                    emit(u, t["day"], t["start"], t["end"], "academic", t["venue"],
                         event_id=f"A_{students[u]}_{day.isoformat()}_{t['label']}-{t['start']}")
        for r in routines:
            u, v = r["student_1"], r["student_2"]
            p = min(adherence[u], adherence[v]) + 0.05
            for d in r["days"]:
                end = r["start"] + (45 if r["category"] == "dining" else 120)
                if rng.random() < p and busy[u][d].free(r["start"], end) and busy[v][d].free(r["start"], end):
                    for x in (u, v):
                        emit(x, d, r["start"], end, r["category"], r["venue_id"],
                             routine=r["routine_id"])
        # Planted one-off hangouts for a few friend pairs this week.
        for i in rng.choice(len(pairs), size=max(1, len(pairs) // 25), replace=False):
            u, v = pairs[i]
            d, s = int(rng.integers(7)), int(rng.choice([15, 16, 20, 21])) * 60
            venue = str(rng.choice(CAFES))
            if busy[u][d].free(s, s + 60) and busy[v][d].free(s, s + 60):
                sid = f"SH{w}{i:05d}"
                for x in (u, v):
                    emit(x, d, s, s + 60, "leisure", venue, event_id=f"{sid}_{students[x]}",
                         shared=sid)
        # Clubs.
        for u in range(n):
            for c in clubs[u]:
                d, s, venue = meet[c]
                if rng.random() < 0.8 and busy[u][d].free(s, s + 90):
                    emit(u, d, s, s + 90, "leisure", venue)
        # Everything else, with weekly variation.
        for u in range(n):
            p = adherence[u]
            for t in templates[u]:
                if t["kind"] in ("class", "routine"):
                    continue
                r = rng.random()
                s, e, venue = t["start"], t["end"], t["venue"]
                if r < p:
                    pass
                elif r < p + (1 - p) * 0.35:
                    shift = int(rng.choice([-60, 60]))
                    s, e = s + shift, e + shift
                elif r < p + (1 - p) * 0.7:
                    venue = str(rng.choice(alternatives[t["cat"]]))
                else:
                    continue
                lo, hi = OPEN[t["cat"]]
                if lo <= s and e <= hi and busy[u][t["day"]].free(s, e):
                    emit(u, t["day"], s, e, t["cat"], venue)
    return pd.DataFrame(rows)


def pings(acts: pd.DataFrame) -> pd.DataFrame:
    """One check-in every 15 minutes from the start of each visit, before its end."""
    start = acts["start_time"].str[:2].astype(int) * 60 + acts["start_time"].str[3:].astype(int)
    end = acts["end_time"].str[:2].astype(int) * 60 + acts["end_time"].str[3:].astype(int)
    n_pings = np.maximum(1, np.ceil((end - start) / PING_MIN).astype(int))
    rep = acts.loc[acts.index.repeat(n_pings)].copy()
    j = np.concatenate([np.arange(k) for k in n_pings])
    minute = np.repeat(start.to_numpy(), n_pings) + PING_MIN * j
    rep["timestamp"] = (rep["date"] + "T" + pd.Series(minute // 60, index=rep.index).map("{:02d}".format)
                        + ":" + pd.Series(minute % 60, index=rep.index).map("{:02d}".format)
                        + ":00" + TZ)
    rep["checkin_id"] = "C_" + rep["event_id"] + "_" + pd.Series(j, index=rep.index).map("{:03d}".format)
    rep["latitude"] = rep["venue_id"].map(lambda v: VENUES[v][0])
    rep["longitude"] = rep["venue_id"].map(lambda v: VENUES[v][1])
    rep["quality_flag"] = "ok"
    return rep[["checkin_id", "student_id", "timestamp", "venue_id", "latitude", "longitude",
                "activity_category", "event_id", "quality_flag"]]


def overlap_check(acts: pd.DataFrame, edges, students, rng, samples: int = 4000) -> dict:
    """Mean Jaccard overlap of venue-hour slots, friends vs random pairs, per category."""
    acts = acts.assign(how=pd.to_datetime(acts["date"]).dt.day_of_week * 24
                       + acts["start_time"].str[:2].astype(int))
    out = {}
    idx = {s: i for i, s in enumerate(students)}
    for cat, g in acts.groupby("activity_category"):
        sets = defaultdict(set)
        for s, v, h in zip(g["student_id"], g["venue_id"], g["how"]):
            sets[idx[s]].add((v, h))

        def jac(a, b):
            A, B = sets.get(a, set()), sets.get(b, set())
            return len(A & B) / len(A | B) if A | B else 0.0
        fr = [jac(a, b) for a, b in edges]
        n = len(students)
        rnd = [jac(*rng.choice(n, size=2, replace=False)) for _ in range(samples)]
        out[cat] = {"friends": float(np.mean(fr)), "random_pairs": float(np.mean(rnd))}
    return out


def build(n: int, weeks: int, couple: float, seed: int, out: Path) -> dict:
    rng = np.random.default_rng(seed)
    catalog = _catalog(rng)
    students, dorm, year, track, clubs, floors = build_population(n, rng)
    enrolled, sections, section_of = enroll(n, year, track, catalog, rng)
    edges, adj = make_friendships(n, year, track, clubs, floors, enrolled, section_of, rng)
    templates, _, routines, adherence = build_templates(n, dorm, enrolled, catalog, sections,
                                                        section_of, adj, couple, rng)
    meet = club_meetings(clubs, rng)
    acts = realize(n, students, templates, routines, adherence, clubs, meet, adj, weeks, rng)
    acts = acts.sort_values(["student_id", "date", "start_time"]).reset_index(drop=True)

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"student_id": students}).to_csv(out / "students_nodes.csv", index=False)
    pd.DataFrame({"student_id": students, "year": year, "track": track, "dorm": dorm,
                  "floor": [floors[u] for u in range(n)],
                  "clubs": [";".join(map(str, c)) for c in clubs],
                  "subjects": [";".join(catalog[c]["code"] for c in e) for e in enrolled],
                  "adherence": adherence.round(3)}).to_csv(out / "students_attributes.csv",
                                                           index=False)
    pd.DataFrame({"student_id_1": [students[a] for a, _ in edges],
                  "student_id_2": [students[b] for _, b in edges]}).to_csv(
        out / "friendships_full.csv", index=False)
    acts.to_csv(out / "activities_full.csv", index=False)
    pings(acts).to_csv(out / "checkins_full.csv", index=False)
    pd.DataFrame([{**r, "student_1": students[r["student_1"]], "student_2": students[r["student_2"]],
                   "days": ";".join(map(str, r["days"]))} for r in routines]).to_csv(
        out / "routines.csv", index=False)
    stats = {"seed": seed, "weeks": weeks, "couple_fraction": couple,
             "graph": graph_stats(n, edges), "activities": int(len(acts)),
             "activities_per_student_week": float(len(acts) / n / weeks),
             "routines": len(routines),
             "category_share": acts["activity_category"].value_counts(normalize=True).round(3).to_dict(),
             "slot_overlap_friends_vs_random": overlap_check(acts, edges, students, rng)}
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a large synthetic campus dataset")
    ap.add_argument("--students", type=int, default=2000)
    ap.add_argument("--weeks", type=int, default=4)
    ap.add_argument("--couple", type=float, default=0.5,
                    help="fraction of friend pairs given a shared recurring routine")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent
                    / "data" / "campus2000")
    args = ap.parse_args()
    stats = build(args.students, args.weeks, args.couple, args.seed, args.out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
