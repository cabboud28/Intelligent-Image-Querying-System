"""
SQLite database of the brief's Steps 4-5: T1 (images), T2 (semantic relations
between persons), T3 (spatial relations between objects).

    T1(ImageId PK, Path, Concept, Event, Location, Time)
    T2(Id PK, PersonId, Name, RelatedPersonId, SRel, Confidence, ImageId FK)
    T3(Id PK, ObjectId, Desc, Name, RelatedObjectId, SPRel, Distance, ImageId FK)

Compared with the brief's example tables, T2 and T3 also store WHO the
relation is with (RelatedPersonId / RelatedObjectId), otherwise "A handshake B"
cannot be queried, and T3 stores the near/far Distance next to the direction.

PersonId / ObjectId are unique over the whole database (not per image); a
person has the same id in T2 and T3. Every relation is stored in both
directions: T2 A->B and B->A with the same SRel; T3 A->B and its inverse
B->A (left<->right, above<->below; overlap and near/far unchanged).
Name is NULL ("to be filled later on", as in the brief): set_name() fills it.
"""
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "db" / "mdip.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS T1 (
    ImageId  INTEGER PRIMARY KEY,
    Path     TEXT NOT NULL UNIQUE,
    Concept  TEXT,
    Event    TEXT,
    Location TEXT,
    Time     TEXT
);
CREATE TABLE IF NOT EXISTS T2 (
    Id              INTEGER PRIMARY KEY AUTOINCREMENT,
    PersonId        INTEGER NOT NULL,
    Name            TEXT,
    RelatedPersonId INTEGER NOT NULL,
    SRel            TEXT NOT NULL,
    Confidence      REAL,
    ImageId         INTEGER NOT NULL REFERENCES T1(ImageId) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS T3 (
    Id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ObjectId        INTEGER NOT NULL,
    Desc            TEXT NOT NULL,
    Name            TEXT,
    RelatedObjectId INTEGER NOT NULL,
    SPRel           TEXT NOT NULL,
    Distance        TEXT NOT NULL,
    ImageId         INTEGER NOT NULL REFERENCES T1(ImageId) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS t2_rel   ON T2(SRel, ImageId);
CREATE INDEX IF NOT EXISTS t2_pair  ON T2(PersonId, RelatedPersonId);
CREATE INDEX IF NOT EXISTS t3_rel   ON T3(SPRel, Desc, ImageId);
CREATE INDEX IF NOT EXISTS t3_pair  ON T3(ObjectId, RelatedObjectId);
"""

INVERSE = {"left": "right", "right": "left", "above": "below", "below": "above",
           "overlap": "overlap"}
NOT_STORED = {"unknown"}     # the model was not sure: not a fact


def connect(path=DB_PATH):
    """Open (and create if needed) the database; path=':memory:' for tests."""
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def reset(con):
    con.executescript("DELETE FROM T3; DELETE FROM T2; DELETE FROM T1; "
                      "DELETE FROM sqlite_sequence WHERE name IN ('T2', 'T3');")
    con.commit()


def next_object_id(con):
    row = con.execute("SELECT MAX(m) FROM (SELECT MAX(PersonId) AS m FROM T2 "
                      "UNION ALL SELECT MAX(ObjectId) FROM T3)").fetchone()
    return (row[0] or 0) + 1


def add_image(con, t1_row, result):
    """
    Insert one image: its T1 row and the relations found by
    validate.analyze_image (result = {"objects": [...], "relations": [...]}).
    Returns {local object name: global ObjectId}.
    Re-adding an image with the same Path replaces its old rows.
    """
    old = con.execute("SELECT ImageId FROM T1 WHERE Path = ?", (t1_row["Path"],)).fetchone()
    if old:
        con.execute("DELETE FROM T1 WHERE ImageId = ?", (old[0],))
    cur = con.execute(
        "INSERT INTO T1 (ImageId, Path, Concept, Event, Location, Time) VALUES (?, ?, ?, ?, ?, ?)",
        (t1_row.get("ImageId"), t1_row["Path"], t1_row.get("Concept"), t1_row.get("Event"),
         t1_row.get("Location"), t1_row.get("Time")))
    image_id = cur.lastrowid

    first = next_object_id(con)
    ids = {o["name"]: first + i for i, o in enumerate(result["objects"])}
    desc = {o["name"]: o["label"] for o in result["objects"]}

    for r in result["relations"]:
        a, b = ids[r["a"]], ids[r["b"]]
        if r["type"] == "semantic":
            if r["relation"] in NOT_STORED:
                continue
            for p, q in ((a, b), (b, a)):
                con.execute("INSERT INTO T2 (PersonId, Name, RelatedPersonId, SRel, Confidence, ImageId) "
                            "VALUES (?, NULL, ?, ?, ?, ?)", (p, q, r["relation"], r.get("confidence"), image_id))
        else:
            rows = ((a, r["a"], b, r["relation"]), (b, r["b"], a, INVERSE[r["relation"]]))
            for obj, name, rel_obj, rel in rows:
                con.execute("INSERT INTO T3 (ObjectId, Desc, Name, RelatedObjectId, SPRel, Distance, ImageId) "
                            "VALUES (?, ?, NULL, ?, ?, ?, ?)", (obj, desc[name], rel_obj, rel, r["distance"], image_id))
    con.commit()
    return ids


def set_name(con, object_id, name):
    """Fill the Name of a person/object everywhere it appears (T2 and T3)."""
    con.execute("UPDATE T2 SET Name = ? WHERE PersonId = ?", (name, object_id))
    con.execute("UPDATE T3 SET Name = ? WHERE ObjectId = ?", (name, object_id))
    con.commit()


def counts(con):
    return {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("T1", "T2", "T3")}
