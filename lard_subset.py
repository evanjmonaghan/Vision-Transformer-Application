import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


API = "https://datasets-server.huggingface.co/rows"
CORNERS = ("TL", "TR", "BL", "BR")


# Convert annotated pixel corners into a clipped normalized bounding box
def runway_box(row):
    width, height = row["width"], row["height"]
    xs = [row["x_" + key] for key in CORNERS]
    ys = [row["y_" + key] for key in CORNERS]
    if width <= 0 or height <= 0 or None in xs or None in ys:
        return None
    box = [max(0, min(1, value)) for value in (
        min(xs) / width, min(ys) / height, max(xs) / width, max(ys) / height,
    )]
    return box if box[0] < box[2] and box[1] < box[3] else None


# Sample across each official split while capping frames from each airport
def collect(root, split, offsets, excluded, limit, per_airport, config, min_width):
    records, counts = [], {}
    for offset in offsets:
        query = urlencode(dict(dataset="DEEL-AI/LARD_V2", config=config, split=split, offset=offset, length=32))
        with urlopen(f"{API}?{query}", timeout=45) as response:
            rows = json.load(response)["rows"]
        for item in rows:
            row = item["row"]
            airport = row["airport"]
            box = runway_box(row)
            if not airport or airport in excluded or counts.get(airport, 0) >= per_airport or box is None:
                continue
            if box[2] - box[0] < min_width:
                continue
            file = root / f"{split}-{item['row_idx']}.image"
            if not file.exists():
                with urlopen(row["image"]["src"], timeout=45) as response:
                    image = response.read()
                file.write_bytes(image)
            records.append(dict(image=file.name, airport=airport, box=box, row=item["row_idx"], source_split=split, config=config))
            counts[airport] = counts.get(airport, 0) + 1
            if len(records) == limit:
                return records
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/lard-pilot"))
    parser.add_argument("--config", choices=("arcgis", "xplane"), default="arcgis")
    parser.add_argument("--min-width", type=float, default=0)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    train = collect(root, "train", range(0, 12000, 400), set(), 120, 8, args.config, args.min_width)
    airports = sorted({row["airport"] for row in train})
    if len(airports) < 6:
        return 1
    held = set(airports[::5])
    test = collect(root, "test", range(0, 11000, 400), set(airports), 40, 8, args.config, args.min_width)
    if len({row["airport"] for row in test}) < 2:
        return 1
    manifest = {
        "train": [row for row in train if row["airport"] not in held],
        "val": [row for row in train if row["airport"] in held],
        "test": test,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print({split: len(records) for split, records in manifest.items()}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
