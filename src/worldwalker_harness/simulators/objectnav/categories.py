
OFFICIAL_CATEGORIES = (
    "hm3d_v2",
    "hm3d_ovon",
)
SOURCE_CATEGORIES = OFFICIAL_CATEGORIES
BACKEND_CATEGORIES = {
    "objectnav-" + category.replace("_", "-"): category
    for category in OFFICIAL_CATEGORIES
}


def backend_key(category):
    if category not in SOURCE_CATEGORIES:
        raise ValueError('unknown ObjectNav category: ' + category)
    return 'objectnav-' + category.replace('_', '-')


def select_category(rows, category=None):
    if category is None:
        return rows
    if category not in SOURCE_CATEGORIES:
        raise ValueError("unknown official ObjectNav dataset: " + category)
    selected = [row for row in rows if row["category"] == category]
    if not selected:
        raise ValueError("empty official ObjectNav dataset: " + category)
    return selected


def backend_definitions(builder, enabled):
    return {
        key: {
            "label": key,
            "desc": ("Official ObjectNav: " + category
                     + ". Scores STOP against the dataset protocol using all matching objects and valid viewpoints."),
            "hidden": not enabled,
            "build": lambda args, category=category: builder(args, category=category),
        }
        for key, category in BACKEND_CATEGORIES.items()
    }


def expected_counts(rows):
    unknown = {row["category"] for row in rows} - set(SOURCE_CATEGORIES)
    if unknown:
        raise ValueError("unregistered official ObjectNav datasets: " + ", ".join(sorted(unknown)))
    return {
        key: {"episodes": len(selected), "scenes": len({row["scene"] for row in selected})}
        for key, category in BACKEND_CATEGORIES.items()
        for selected in [select_category(rows, category)]
    }
