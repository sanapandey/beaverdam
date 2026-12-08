# Datasets

Every dataset folder describes the same 100 synthetic students (S001 to S100) over
one week, from Monday 2026-10-05 to Sunday 2026-10-11, and all of them share the
same friendship graph of 239 undirected edges.

| Folder | What it is |
|---|---|
| `prelim/` | This is the team's preliminary dataset, copied unchanged from `beaverdam-prelim-dataset-100students-1week`. In it, friends overlap no more than strangers do in any category that a profile discloses. |
| `v2_weak/` | This is prelim plus shared routines for 56 friend pairs, out of the 60 targeted (25% of friendships). |
| `v2_medium/` | This is prelim plus shared routines for 111 of the 120 targeted friend pairs (50%). |
| `v2_strong/` | This is prelim plus shared routines for 159 of the 179 targeted friend pairs (75%). |
| `campus2000/` | This is a generated population of 2,000 students over four weeks (see below). Only `students_nodes.csv` and `summary.json` are committed; rebuild the rest with `python -m beaverdam.generate`. |

Do not edit the v2 folders by hand, because `python -m beaverdam.synth` rebuilds
them from `prelim/`.

## Files

Only `students_nodes.csv`, `friendships_full.csv`, and `checkins_full.csv` are
needed to evaluate a dataset. The top-level README lists their required columns
under "Evaluating a new dataset", and `python -m beaverdam.evaluate --check
--datasets <folder>` checks a folder against them. The other files described
below are optional.

`students_nodes.csv` has a single column, `student_id`, that lists every student.

`friendships_full.csv` has one row per friendship, with columns `student_id_1`
and `student_id_2`. `friendships.graphml` is the same graph in GraphML format, so
it can be opened in tools like NetworkX or Gephi.

`activities_full.csv` is the clean schedule, with one row per visit. Its columns
are listed below.

| Column | Meaning |
|---|---|
| `event_id` | This is a unique visit ID. IDs starting with `A_` are classes, `L_` are other activities, `SH` are planted hangouts, and `RT` are v2 routines. |
| `student_id` | This is the student who made the visit. |
| `date`, `start_time`, `end_time` | These give the local date and time (Eastern, UTC-4), with the end time exclusive. |
| `activity_category` | This is one of `academic`, `study`, `dining`, `gym`, or `leisure`. |
| `venue_id` | This is one of 30 venues, such as `ROOM_1-190`, `DINING_MASEEH`, `STUDY_HAYDEN`, `GYM_ZESIGER`, or `CAFE_TEADO`. |
| `shared_event_id` | This is set only for the 43 planted hangouts, and the two friends at a hangout share the same ID. |
| `routine_id` | This column exists only in v2. It is set for visits added as a shared friend routine, and it matches `routines.csv`. |

`checkins_full.csv` holds the GPS pings that a deployed app would collect, and it
is what the algorithms actually read. Each visit produces one ping every 15
minutes from its start time, stopping before its end time. Its columns are
`checkin_id`, `student_id`, `timestamp` (ISO 8601 with the offset), `venue_id`,
`latitude`, `longitude`, `activity_category`, `event_id` (which links back to
`activities_full.csv`), and `quality_flag`. The flag is `ok` for 13,821 of the
13,880 prelim pings. The rest are marked `outside_opening_hours` or
`insufficient_travel_time`, and the loader drops them as implausible.

`routines.csv` exists only in v2 and lists every shared routine that was added.
Each row gives the two friends, which friend's existing visit was used as the
template (`leader`), the category, the venue, the time, the days, and how many
clashing visits were removed to make room.

## How the v2 routines are added

For each targeted friend pair, the generator chooses dining or study at random
and takes one of the leader's existing visits in that category as a template.
It then looks for up to three days of the same day type (weekday or weekend) on
which neither friend has a class, an existing routine, or a planted hangout
within 15 minutes of that time. If it finds at least two such days, it removes
any other non-academic visits either friend had in that window, and for dining
it also removes any other meal within two hours. Then it adds the shared visit
for both friends on those days. Pairs with fewer than two free days are skipped,
which is why slightly fewer pairs are coupled than are targeted.

Pairs are processed in a fixed random order, so the weak pairs are a subset of
the medium pairs, which are in turn a subset of the strong pairs. Classes and
planted hangouts are never moved, no visits overlap, and every unchanged visit
keeps its original pings. `tests/test_matching.py` checks all of these
properties.

## The generated `campus2000` dataset

`python -m beaverdam.generate --students 2000 --weeks 4` writes `data/campus2000/`
in about 10 seconds. The CSVs total about 160 MB, so they are not committed.
The generator is seeded, so the same command always rebuilds the same files.
It follows the plan in the proposal (Section 9.1):

- Each student has a year, a Course 6 track, a dorm (which sets a home dining
  hall and a floor of about 30), and 1-3 of 80 clubs. These are listed in
  `students_attributes.csv`.
- Each student takes 3-4 subjects from a 44-subject catalog, chosen by year and
  track with no lecture clashes, plus a recitation section of about 25.
- Friendships form inside shared settings (floor, clubs, recitation sections,
  year and track), followed by triadic closure.
- Half of friend pairs get a shared recurring meal or study block (like the v2
  datasets); 2,524 could be placed without clashes. About 4% of friend pairs
  also meet at a planted hangout each week, marked with `shared_event_id`.
- Every student follows a weekly template with their own adherence probability
  (0.6 to 0.95). Each week, non-class items are kept, moved by an hour, moved to
  another venue in the same category, or skipped. Classes are attended 92% of
  the time.
- The venues are the 30 prelim venues plus 18 more (lecture halls, libraries,
  dorm dining halls, a second gym, and club rooms), 48 in all.

| Property | campus2000 | Gowalla (reference) | prelim |
|---|---:|---:|---:|
| Students | 2,000 | 196,591 | 100 |
| Friendships | 9,217 | 950,327 | 239 |
| Mean degree | 9.2 | 9.7 | 5.0 |
| Average clustering | 0.25 | 0.24 | 0.19 |
| Visits per student per week | 31.7 | n/a | 33.4 |

Unlike `prelim`, friends overlap more than random pairs in every category
except gym, because friendships and routines both come from the same dorms,
sections and clubs (`summary.json` lists the overlaps). The degree and
clustering are matched to Gowalla, but nothing else is calibrated against real
data. This dataset is synthetic and does not model any real student.
