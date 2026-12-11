"""Build the bundled species index from exported fishing configuration tables.

The source SHA-256 values identify the four input tables. Species are keyed
by illustration ID and retain the separate fish ID. Ponds come from the
exported fish book, whose archived snapshot predates 孟渚泽.

The bundled index was checked against the November 27, 2026 OPPO resource
manifest (462002). Its 83 numeric IDs match both illustration sizes exactly;
the tutorial name shares the illustration for 草鱼.
"""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


TABLES = ("fish_fish", "fish_book", "fish_place", "fish_proficiency")
OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "fish_catalog" / "index.json"
ROW = re.compile(r"^(?:\[\d+\]=)?\{\n(.*?)\n\}(?=,|\};)", re.MULTILINE | re.DOTALL)


def field(row, key, pattern):
    match = re.search(rf"(?:^|,)\s*{key}={pattern}", row)
    if match is None:
        raise ValueError(f"Expected field {key!r} in game table row")
    return match[1]


def integer(row, key):
    return int(field(row, key, r"(\d+)\b"))


def name(row):
    return field(row, "name", r'"([^"]+)"')


def read_table(source, table):
    path = source / f"{table}.lua"
    content = path.read_bytes()
    rows = ROW.findall(content.decode("utf-8-sig").replace("\r\n", "\n"))
    if not rows:
        raise ValueError(f"No configuration rows found in {path}")
    return rows, sha256(content).hexdigest()


def build_catalog(source):
    contents = {table: read_table(source, table) for table in TABLES}
    qualities = {
        integer(row, "quality"): field(row, "levelDesc", r'"(.+?)鱼的熟练度')
        for row in contents["fish_proficiency"][0]
    }
    places = {
        integer(row, "placeId"): (name(row), integer(row, "fishNum"))
        for row in contents["fish_place"][0]
    }
    ponds = {}
    fish_ponds = defaultdict(list)
    for row in contents["fish_book"][0]:
        place_id = integer(row, "placeId")
        pond_name, fish_count = places[place_id]
        ids = [int(item) for item in field(row, "fishes", r"\{([\d,\s]*)\}").split(",") if item.strip()]
        if name(row) != pond_name or len(set(ids)) != fish_count or len(ids) != fish_count:
            raise ValueError(f"Inconsistent fish book for {pond_name}")
        ponds[pond_name] = {"place_id": place_id, "fish_ids": ids}
        for fish_id in ids:
            fish_ponds[fish_id].append(pond_name)

    illustrations = defaultdict(list)
    seen_fish_ids = set()
    for row in contents["fish_fish"][0]:
        fish_id = integer(row, "fishId")
        picture = integer(row, "picBig")
        quality = integer(row, "quality")
        if fish_id in seen_fish_ids:
            raise ValueError(f"Duplicate fish ID {fish_id}")
        seen_fish_ids.add(fish_id)
        illustrations[picture].append({
            "fish_id": fish_id,
            "name": name(row),
            "quality_id": quality,
            "quality": qualities[quality],
            "ponds": fish_ponds[fish_id],
        })

    species = {}
    for picture, entries in illustrations.items():
        if len(entries) == 1:
            species[str(picture)] = entries[0]
            continue
        primary = next((entry for entry in entries if entry["fish_id"] == picture), None)
        if primary is None:
            raise ValueError(f"Shared illustration {picture} has no matching primary fish ID")
        # The tutorial can reuse an existing species illustration.
        species[str(picture)] = {**primary, "aliases": [entry for entry in entries if entry is not primary]}

    missing = fish_ponds.keys() - seen_fish_ids
    if missing:
        raise ValueError(f"Fish book entries missing from species table: {sorted(missing)}")
    return {
        "version": 1,
        "source_sha256": {f"{table}.lua": contents[table][1] for table in TABLES},
        "ponds": ponds,
        "species": species,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the four exported Lua data tables")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    catalog = build_catalog(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Indexed {len(catalog['species'])} species and {len(catalog['ponds'])} ponds")


if __name__ == "__main__":
    main()
