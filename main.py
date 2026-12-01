"""
Intelligent Image Querying System: one menu for the whole pipeline.

    python main.py

  1. Validate an image (both models on one photo: table + annotated image)
  2. Populate the database from SET3 (data/set3/t1.csv -> db/mdip.sqlite)
  3. Images with a semantic relation (handshake, high_five, hug, holding_hands, no_interaction)
  4. Images with a spatial relation (e.g. car left of tree, person overlap car)
  5. Images at a location with a semantic relation (T1 + T2)
  6. Images of an event with a semantic relation and an object near another (T1 + T2 + T3)
  7. Query by inference (A handshake B, B no_interaction C => A no_interaction C)
  8. Give a name to a person / object
  9. Database counts
  0. Quit
"""
from src.database import queries as q
from src.database.db import DB_PATH, connect, counts, set_name

SRELS = ["handshake", "high_five", "hug", "holding_hands", "no_interaction"]
SPRELS = ["left", "right", "above", "below", "overlap"]
DESCS = ["person", "car", "tree"]


def ask(prompt, default=None, choices=None):
    hint = f" [{'/'.join(choices)}]" if choices else ""
    hint += f" (default: {default})" if default else ""
    while True:
        value = input(f"{prompt}{hint}: ").strip() or default
        if value and (not choices or value.lower() in choices):
            return value
        print(f"  please choose one of: {', '.join(choices)}" if choices else "  a value is needed")


def main():
    con = connect(DB_PATH)
    print(f"Database: {DB_PATH} {counts(con)}")
    while True:
        print(__doc__.split("python main.py")[1].rstrip())
        choice = input("\nChoice: ").strip()
        if choice == "0":
            break
        if choice == "1":
            import cv2
            from pathlib import Path
            from src.classification.validate import OUT_DIR, analyze_image, draw, print_table
            path = ask("Image path")
            img = cv2.imread(path)
            if img is None:
                print(f"  cannot read {path}")
                continue
            result = analyze_image(img)
            print_table(result)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            out = OUT_DIR / f"{Path(path).stem}.jpg"
            cv2.imwrite(str(out), draw(img, result))
            print(f"  annotated image: {out}")
        elif choice == "2":
            import sys
            from src.database import populate
            reset = ask("Empty the database first? (y/n)", "y", ["y", "n"]) == "y"
            sys.argv = ["populate"] + (["--reset"] if reset else [])
            populate.main()
            con = connect(DB_PATH)
        elif choice == "3":
            srel = ask("Semantic relation", "handshake", SRELS)
            q.show(f"Images with {srel}", q.images_with_srel(con, srel), ["ImageId", "Path"])
        elif choice == "4":
            a = ask("Object A", "car", DESCS)
            rel = ask("Relation", "left", SPRELS)
            b = ask("Object B", "tree", DESCS)
            phrase = "overlaps" if rel == "overlap" else f"is {rel} of"
            q.show(f"Images where a {a} {phrase} a {b}", q.images_with_spatial(con, a, rel, b),
                   ["ImageId", "Path"])
        elif choice == "5":
            loc = ask("Location")
            srel = ask("Semantic relation", "hug", SRELS)
            q.show(f"Images at {loc} with {srel}", q.images_at_location_with_srel(con, loc, srel),
                   ["ImageId", "Path", "Event", "Time"])
        elif choice == "6":
            event = ask("Event")
            srel = ask("Semantic relation", "holding_hands", SRELS)
            a = ask("Object near ...", "car", DESCS)
            b = ask("... another object", "person", DESCS)
            q.show(f"Images of {event} with {srel} and a {a} near a {b}",
                   q.images_event_srel_and_near(con, event, srel, a, b), ["ImageId", "Path", "Location"])
        elif choice == "7":
            for r in q.infer_no_interaction(con):
                tag = {"new": "[inferred]", "confirmed": "[agrees]", "conflict": "[skipped]"}[r["Status"]]
                note = f"  (detected: {r['Detected']})" if r["Status"] == "conflict" else ""
                print(f"  {tag} person {r['A']} no_interaction person {r['C']} via person {r['B']}, "
                      f"image {r['ImageId']}{note}")
        elif choice == "8":
            set_name(con, int(ask("ObjectId / PersonId")), ask("Name"))
            print("  saved")
        elif choice == "9":
            print(f"  {counts(con)}")
        else:
            print("  unknown choice")


if __name__ == "__main__":
    main()
