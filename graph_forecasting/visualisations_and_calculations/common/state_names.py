"""German -> English state-name translation for thesis figures."""

STATE_NAMES_DE_TO_EN: dict[str, str] = {
    "Baden-Württemberg":      "Baden-Württemberg",
    "Bayern":                 "Bavaria",
    "Berlin":                 "Berlin",
    "Brandenburg":            "Brandenburg",
    "Bremen":                 "Bremen",
    "Hamburg":                "Hamburg",
    "Hessen":                 "Hesse",
    "Mecklenburg-Vorpommern": "Mecklenburg-Western Pomerania",
    "Niedersachsen":          "Lower Saxony",
    "Nordrhein-Westfalen":    "North Rhine-Westphalia",
    "Rheinland-Pfalz":        "Rhineland-Palatinate",
    "Saarland":               "Saarland",
    "Sachsen":                "Saxony",
    "Sachsen-Anhalt":         "Saxony-Anhalt",
    "Schleswig-Holstein":     "Schleswig-Holstein",
    "Thüringen":              "Thuringia",
}


def to_english_state(name: str) -> str:
    """Return the English form if known, else the input unchanged."""
    return STATE_NAMES_DE_TO_EN.get(name, name)
