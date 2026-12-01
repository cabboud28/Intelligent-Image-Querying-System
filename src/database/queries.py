"""
Queries over T1, T2, T3 (Step 5), including query by inference.

    python -m src.database.queries                                  # all queries, default values
    python -m src.database.queries --location Beirut --event wedding

Every query returns a list of dicts (one per matching image or fact); the CLI
prints them. Text values are compared case-insensitively.

Spatial rows are stored in both directions, so "car left of tree" is one row
(car -> tree, SPRel = left) joined with the row of its partner (the tree) to
read the partner's Desc.

Inference (the brief's example):
    A handshake B  AND  B no_interaction C  (same image, A != C)
        =>  A no_interaction C
Every inferred fact is compared with what the model detected for A and C:
    new       : nothing detected for A-C (e.g. the model was unsure)  -> printed [inferred]
    confirmed : the model also said no_interaction                     -> agrees, nothing new
    conflict  : the model said something else (e.g. hug)              -> skipped, detected fact wins
"""
import argparse

from src.database.db import DB_PATH, connect


def rows(con, sql, params=()):
    return [dict(r) for r in con.execute(sql, params).fetchall()]


# --------------------------------------------------------------------------
# simple queries (one table + T1)
# --------------------------------------------------------------------------
def images_with_srel(con, srel):
    """Images where two persons have the semantic relation srel (e.g. handshake)."""
    return rows(con, """
        SELECT DISTINCT T1.ImageId, T1.Path, T2.PersonId, T2.RelatedPersonId
        FROM T2 JOIN T1 ON T1.ImageId = T2.ImageId
        WHERE LOWER(T2.SRel) = LOWER(?) AND T2.PersonId < T2.RelatedPersonId
        ORDER BY T1.ImageId""", (srel,))


def images_with_spatial(con, desc_a, sprel, desc_b, distance=None):
    """Images where an object desc_a is sprel (left/right/above/below/overlap) of an object desc_b."""
    sql = """
        SELECT DISTINCT T1.ImageId, T1.Path, a.ObjectId AS A, b.ObjectId AS B, a.Distance
        FROM T3 a
        JOIN T3 b  ON b.ObjectId = a.RelatedObjectId AND b.RelatedObjectId = a.ObjectId
        JOIN T1    ON T1.ImageId = a.ImageId
        WHERE LOWER(a.Desc) = LOWER(?) AND LOWER(a.SPRel) = LOWER(?) AND LOWER(b.Desc) = LOWER(?)"""
    params = [desc_a, sprel, desc_b]
    if distance:
        sql += " AND LOWER(a.Distance) = LOWER(?)"
        params.append(distance)
    return rows(con, sql + " ORDER BY T1.ImageId", params)


# --------------------------------------------------------------------------
# joins between T1, T2, T3
# --------------------------------------------------------------------------
def images_at_location_with_srel(con, location, srel):
    """Images taken at `location` that contain the semantic relation srel."""
    return rows(con, """
        SELECT DISTINCT T1.ImageId, T1.Path, T1.Location, T1.Event, T1.Time
        FROM T1 JOIN T2 ON T2.ImageId = T1.ImageId
        WHERE LOWER(T1.Location) = LOWER(?) AND LOWER(T2.SRel) = LOWER(?)
        ORDER BY T1.ImageId""", (location, srel))


def images_event_srel_and_near(con, event, srel, desc_a="car", desc_b="person"):
    """Images of `event` where two persons have srel AND a desc_a is near a desc_b."""
    return rows(con, """
        SELECT T1.ImageId, T1.Path, T1.Event, T1.Location
        FROM T1
        WHERE LOWER(T1.Event) = LOWER(?)
          AND EXISTS (SELECT 1 FROM T2 WHERE T2.ImageId = T1.ImageId AND LOWER(T2.SRel) = LOWER(?))
          AND EXISTS (SELECT 1 FROM T3 a JOIN T3 b ON b.ObjectId = a.RelatedObjectId
                                               AND b.RelatedObjectId = a.ObjectId
                      WHERE a.ImageId = T1.ImageId AND a.Distance = 'near'
                        AND LOWER(a.Desc) = LOWER(?) AND LOWER(b.Desc) = LOWER(?))
        ORDER BY T1.ImageId""", (event, srel, desc_a, desc_b))


# --------------------------------------------------------------------------
# query by inference
# --------------------------------------------------------------------------
def infer_no_interaction(con):
    """
    A handshake B and B no_interaction C (same image, A != C) => A no_interaction C,
    as a self-join of T2, compared with the detected A-C relation.
    Returns dicts with A, B, C, ImageId, Path, Detected and Status (new / confirmed / conflict).
    """
    return rows(con, """
        SELECT DISTINCT ab.ImageId, T1.Path,
               ab.PersonId AS A, ab.RelatedPersonId AS B, bc.RelatedPersonId AS C,
               ac.SRel AS Detected,
               CASE WHEN ac.SRel IS NULL THEN 'new'
                    WHEN ac.SRel = 'no_interaction' THEN 'confirmed'
                    ELSE 'conflict' END AS Status
        FROM T2 ab
        JOIN T2 bc ON bc.PersonId = ab.RelatedPersonId AND bc.ImageId = ab.ImageId
        JOIN T1    ON T1.ImageId = ab.ImageId
        LEFT JOIN T2 ac ON ac.PersonId = ab.PersonId AND ac.RelatedPersonId = bc.RelatedPersonId
        WHERE ab.SRel = 'handshake' AND bc.SRel = 'no_interaction'
          AND bc.RelatedPersonId <> ab.PersonId
        ORDER BY ab.ImageId, A, C""")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def show(title, result, columns):
    """One line per image (with how many matching pairs it has)."""
    per_image = {}
    for r in result:
        per_image.setdefault(r["ImageId"], []).append(r)
    print(f"\n{title}: {len(per_image)} image(s)")
    for image_id, rs in per_image.items():
        extra = "  ".join(f"{c}={rs[0][c]}" for c in columns if c not in ("ImageId", "Path"))
        pairs = f"  ({len(rs)} pairs)" if len(rs) > 1 else ""
        print(f"   image {image_id}: {rs[0]['Path']}  {extra}{pairs}")


def main():
    parser = argparse.ArgumentParser(description="Run the project queries on T1/T2/T3")
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--location", default="Beirut", help="for the location + hug query")
    parser.add_argument("--event", default="wedding", help="for the event + holding hands + car near person query")
    args = parser.parse_args()
    con = connect(args.db)

    show("1. Images with a handshake", images_with_srel(con, "handshake"),
         ["ImageId", "Path", "PersonId", "RelatedPersonId"])
    show("2. Images where a car is left of a tree", images_with_spatial(con, "car", "left", "tree"),
         ["ImageId", "Path"])
    show("3. Images where a person overlaps a car", images_with_spatial(con, "person", "overlap", "car"),
         ["ImageId", "Path"])
    show(f"4. Images at '{args.location}' with a hug", images_at_location_with_srel(con, args.location, "hug"),
         ["ImageId", "Path", "Event", "Time"])
    show(f"5. Images of '{args.event}' where people hold hands and a car is near a person",
         images_event_srel_and_near(con, args.event, "holding_hands"), ["ImageId", "Path", "Location"])

    inferred = infer_no_interaction(con)
    print(f"\n6. Inference: A handshake B and B no_interaction C => A no_interaction C")
    for r in inferred:
        if r["Status"] == "new":
            print(f"   [inferred]  person {r['A']} no_interaction person {r['C']}   "
                  f"(via person {r['B']}, image {r['ImageId']} {r['Path']})")
    n = {s: sum(r["Status"] == s for r in inferred) for s in ("new", "confirmed", "conflict")}
    print(f"   {n['new']} new fact(s); {n['confirmed']} already detected (agree); "
          f"{n['conflict']} skipped because the model detected another relation")
    for r in inferred:
        if r["Status"] == "conflict":
            print(f"   [skipped]   person {r['A']} - person {r['C']}: detected '{r['Detected']}' (image {r['ImageId']})")


if __name__ == "__main__":
    main()
