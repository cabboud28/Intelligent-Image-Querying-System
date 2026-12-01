"""
Tests for the database and the queries, on a small hand-made database whose
correct answers are known (no models needed: the "model output" is written
by hand in the same format as validate.analyze_image).

Run from the project root:
    python -m tests.test_database
"""
from src.database.db import add_image, connect, counts, set_name
from src.database.queries import (images_at_location_with_srel,
                                  images_event_srel_and_near,
                                  images_with_spatial, images_with_srel,
                                  infer_no_interaction)


def obj(name):
    return {"name": name, "label": name.split()[0], "bbox": (0, 0, 1, 1)}


def sem(a, b, rel, conf=0.9):
    return {"a": a, "b": b, "type": "semantic", "relation": rel, "confidence": conf, "pose_source": "mediapipe"}


def spa(a, b, rel, dist):
    return {"a": a, "b": b, "type": "spatial", "relation": rel, "distance": dist}


def t1(i, location, event):
    return {"ImageId": i, "Path": f"data/set3/img{i}.jpg", "Concept": "people", "Event": event,
            "Location": location, "Time": "2026"}


IMAGES = [
    # 1: handshake; p2-p3 no_interaction; p1-p3 unknown -> inference gives a NEW fact
    (t1(1, "Beirut", "conference"),
     {"objects": [obj("person 1"), obj("person 2"), obj("person 3"), obj("car 1")],
      "relations": [sem("person 1", "person 2", "handshake"), sem("person 2", "person 3", "no_interaction"),
                    sem("person 1", "person 3", "unknown", 0.4),
                    spa("person 1", "car 1", "left", "near"), spa("person 2", "car 1", "overlap", "near")]}),
    # 2: hug in Beirut, car left of tree
    (t1(2, "Beirut", "party"),
     {"objects": [obj("person 1"), obj("person 2"), obj("car 1"), obj("tree 1")],
      "relations": [sem("person 1", "person 2", "hug"), spa("car 1", "tree 1", "left", "far")]}),
    # 3: wedding, holding hands, car near a person
    (t1(3, "Paris", "wedding"),
     {"objects": [obj("person 1"), obj("person 2"), obj("car 1")],
      "relations": [sem("person 1", "person 2", "holding_hands"), spa("person 1", "car 1", "left", "near")]}),
    # 4: wedding, holding hands but the car is FAR -> not in query 5
    (t1(4, "Paris", "wedding"),
     {"objects": [obj("person 1"), obj("person 2"), obj("car 1")],
      "relations": [sem("person 1", "person 2", "holding_hands"), spa("person 2", "car 1", "left", "far")]}),
    # 5: inference CONFLICT (detected hug wins) and CONFIRMED in the same image
    (t1(5, "Tyre", "festival"),
     {"objects": [obj("person 1"), obj("person 2"), obj("person 3"), obj("person 4")],
      "relations": [sem("person 1", "person 2", "handshake"), sem("person 2", "person 3", "no_interaction"),
                    sem("person 1", "person 3", "hug"), sem("person 2", "person 4", "no_interaction"),
                    sem("person 1", "person 4", "no_interaction"), sem("person 3", "person 4", "no_interaction")]}),
]


def build():
    con = connect(":memory:")
    ids = [add_image(con, row, result) for row, result in IMAGES]
    return con, ids


def ids_of(result):
    return sorted({r["ImageId"] for r in result})


def test_both_directions_and_unknown_skipped():
    con, ids = build()
    # image 1: 2 stored semantic relations x 2 directions (the unknown one is not stored)
    assert con.execute("SELECT COUNT(*) FROM T2 WHERE ImageId = 1").fetchone()[0] == 4
    a, b = ids[0]["person 1"], ids[0]["person 2"]
    pair = con.execute("SELECT SRel FROM T2 WHERE PersonId = ? AND RelatedPersonId = ?", (b, a)).fetchone()
    assert pair["SRel"] == "handshake"
    assert con.execute("SELECT COUNT(*) FROM T2 WHERE SRel = 'unknown'").fetchone()[0] == 0


def test_spatial_inverse():
    con, ids = build()
    p, c = ids[0]["person 1"], ids[0]["car 1"]
    fwd = con.execute("SELECT SPRel, Distance FROM T3 WHERE ObjectId = ? AND RelatedObjectId = ?", (p, c)).fetchone()
    back = con.execute("SELECT SPRel, Distance, Desc FROM T3 WHERE ObjectId = ? AND RelatedObjectId = ?", (c, p)).fetchone()
    assert (fwd["SPRel"], back["SPRel"]) == ("left", "right")
    assert fwd["Distance"] == back["Distance"] == "near" and back["Desc"] == "car"
    p2 = ids[0]["person 2"]
    assert con.execute("SELECT SPRel FROM T3 WHERE ObjectId = ? AND RelatedObjectId = ?",
                       (c, p2)).fetchone()["SPRel"] == "overlap"


def test_ids_unique_over_database():
    _, ids = build()
    all_ids = [i for d in ids for i in d.values()]
    assert len(all_ids) == len(set(all_ids))          # no id reused in another image


def test_simple_queries():
    con, _ = build()
    assert ids_of(images_with_srel(con, "handshake")) == [1, 5]
    assert ids_of(images_with_spatial(con, "car", "left", "tree")) == [2]
    assert ids_of(images_with_spatial(con, "tree", "right", "car")) == [2]   # the inverse row
    assert ids_of(images_with_spatial(con, "person", "overlap", "car")) == [1]
    assert ids_of(images_with_spatial(con, "Person", "LEFT", "car", distance="near")) == [1, 3]


def test_join_queries():
    con, _ = build()
    assert ids_of(images_at_location_with_srel(con, "beirut", "hug")) == [2]
    assert ids_of(images_at_location_with_srel(con, "Paris", "hug")) == []
    assert ids_of(images_event_srel_and_near(con, "wedding", "holding_hands")) == [3]   # 4: car is far


def test_inference():
    con, ids = build()
    found = {(r["ImageId"], r["A"], r["C"]): r["Status"] for r in infer_no_interaction(con)}
    i1, i5 = ids[0], ids[4]
    assert found[(1, i1["person 1"], i1["person 3"])] == "new"          # model was unsure
    assert found[(5, i5["person 1"], i5["person 3"])] == "conflict"     # model said hug
    assert found[(5, i5["person 1"], i5["person 4"])] == "confirmed"    # model agrees
    # handshake is symmetric: person 2 handshake person 1 and person 1 no_interaction ... is also used
    assert all(a != c for (_, a, c) in found)


def test_set_name_and_replace():
    con, ids = build()
    p = ids[0]["person 1"]
    set_name(con, p, "Samir")
    assert {r[0] for r in con.execute("SELECT Name FROM T2 WHERE PersonId = ?", (p,))} == {"Samir"}
    assert {r[0] for r in con.execute("SELECT Name FROM T3 WHERE ObjectId = ?", (p,))} == {"Samir"}
    before = counts(con)
    add_image(con, *IMAGES[1])                     # same Path again -> replaced, not duplicated
    assert counts(con) == before


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} tests passed.")
