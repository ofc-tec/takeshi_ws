"""Derive countable categories and object labels from the competition taxonomy."""

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class CountingCategory:
    singular: str
    plural: str
    labels: frozenset[str]


def spoken_label(value):
    """Normalize category IDs and detection labels to words."""
    return " ".join(value.casefold().replace("_", " ").split())


def load_counting_catalog(objects_file):
    """Load category membership from the competition object list."""
    categories = {}
    members = None
    for line in objects_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            heading = re.fullmatch(r"# Class\s+(.+?)\s*\(([^()]+)\)\s*", line)
            members = None
            if heading:
                plural, singular = map(spoken_label, heading.groups())
                members = set()
                categories[singular] = (plural, members)
        elif line.startswith("|") and "![" in line and members is not None:
            members.add(spoken_label(line.split("|", 2)[1]))

    catalog = {
        singular: CountingCategory(singular, plural, frozenset(members))
        for singular, (plural, members) in categories.items() if members
    }
    if not catalog:
        raise ValueError(f"No object categories in {objects_file}")
    objects = frozenset().union(*(category.labels for category in catalog.values()))
    catalog["any"] = CountingCategory("object", "objects", objects)
    return catalog


def configure_counting_catalog(node):
    """Use the configured competition object list."""
    objects_file = node.declare_parameter(
        "gpsr_objects_file", "~/CompetitionTemplate/objects/objects.md",
    ).value
    try:
        return load_counting_catalog(Path(objects_file).expanduser())
    except (OSError, ValueError) as error:
        node.get_logger().warning(f"Competition object catalog unavailable: {error}")
        return {}


def resolve_category(catalog, category):
    """Resolve a plan's category or spoken plural."""
    if isinstance(category, str):
        name = spoken_label(category)
        if name in catalog:
            return catalog[name]
        for entry in catalog.values():
            if name in (entry.singular, entry.plural):
                return entry
    raise ValueError(f"Unsupported detection category {category!r}")


PERSON = CountingCategory("person", "people", frozenset({"person"}))


def countable_object_labels(catalog):
    """Expose person to the planner without adding people to generic object counts."""
    objects = catalog["any"].labels if "any" in catalog else frozenset()
    return objects | PERSON.labels


def resolve_count_object(catalog, object_name):
    """Resolve a single exact label into a counting target."""
    if isinstance(object_name, str):
        label = spoken_label(object_name)
        if label in (PERSON.singular, PERSON.plural):
            return PERSON
        if label in countable_object_labels(catalog):
            return CountingCategory(
                f"object labeled {label}", f"objects labeled {label}", frozenset({label}),
            )
    raise ValueError(f"Unsupported counted object {object_name!r}")
