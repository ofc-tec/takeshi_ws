"""Export Vosk phrases using the competition GPSR command generator."""

import argparse
import json
from pathlib import Path
import random
import re

from robocupathome_generator.generator import (
    parse_locations,
    parse_names,
    parse_objects,
    parse_rooms,
)
from robocupathome_generator.gpsr_commands import CommandGenerator


def build_phrases(template, samples, local_facts=None):
    """Combine generated sentence patterns with the source vocabulary."""
    names = parse_names((template / "names/names.md").read_text(encoding="utf-8"))
    locations, placements = parse_locations(
        (template / "maps/location_names.md").read_text(encoding="utf-8"),
    )
    rooms = parse_rooms((template / "maps/room_names.md").read_text(encoding="utf-8"))
    objects, plurals, singulars = parse_objects(
        (template / "objects/objects.md").read_text(encoding="utf-8"),
    )
    if not all((names, locations, placements, rooms, objects, plurals, singulars)):
        raise ValueError("CompetitionTemplate is missing GPSR vocabulary")

    if local_facts is not None:
        facts = json.loads(local_facts.read_text(encoding="utf-8"))["facts"]
        for fact in facts:
            label = fact["subject"].replace("_", " ").lower()
            if fact["relation"] == "counting_observation_area" and label not in placements:
                placements.append(label)
            if fact["relation"] in {"navigation_destination", "counting_observation_area"}:
                if label not in locations and label not in rooms:
                    locations.append(label)

    generator = CommandGenerator(names, locations, placements, rooms, objects, plurals, singulars)
    phrases = names + locations + rooms + objects + plurals + singulars
    for category in ("people", "objects"):
        phrases.extend(generator.generate_command_start(category) for _ in range(samples))

    # Vosk expects spoken words in lowercase, separated by spaces.
    normalized = {" ".join(re.findall(r"[a-z0-9]+", phrase.lower())) for phrase in phrases}
    return sorted(normalized - {"", "warning"}) + ["[unk]"]


def main():
    """Write a JSON phrase array for the GPSR tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path, help="CompetitionTemplate checkout")
    parser.add_argument("output", type=Path, help="Output JSON grammar")
    parser.add_argument("--local-facts", type=Path, help="Optional deployment facts JSON")
    parser.add_argument("--samples", type=int, default=256, help="Commands per category")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    random.seed(0)
    phrases = build_phrases(args.template, args.samples, args.local_facts)
    args.output.write_text(json.dumps(phrases, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(phrases)} phrases to {args.output}")


if __name__ == "__main__":
    main()
