"""Shared definitions for groups of federal states used across thesis figures.

The ``WEST_STATES`` set covers the four contiguous south-/west-German federal
states with the highest sequencing density: Nordrhein-Westfalen,
Rheinland-Pfalz, Baden-Württemberg, and Saarland.  Several thesis plots
(regional variant development, SPR sequences-per-population, …) reference
this same group.  Keep the single source of truth here so geometry, names,
colours, and ROR_CODE ranges stay consistent.
"""

from visualisations_and_calculations.common.style import COLORS

# state_id -> (German state name, list of ROR_CODEs belonging to that state)
WEST_STATES: dict[int, tuple[str, list[int]]] = {
    5:  ("Nordrhein-Westfalen", list(range(501, 514))),
    7:  ("Rheinland-Pfalz",     list(range(701, 706))),
    8:  ("Baden-Württemberg",   list(range(801, 813))),
    10: ("Saarland",            [1001]),
}

# Convenience tuple of German names (matches ``region_name``/``STATE_NAME``).
WEST_STATE_NAMES: tuple[str, ...] = tuple(name for name, _rors in WEST_STATES.values())

# Parent-state base colours (Okabe-Ito) and matching sequential cmaps for
# within-state SPR variation.
WEST_STATE_BASE_COLOR: dict[int, str] = {
    5:  COLORS.PURPLE,
    7:  COLORS.AMBER,
    8:  COLORS.BLUE,
    10: COLORS.GREEN,
}
WEST_STATE_CMAP: dict[int, str] = {
    5:  "Purples",
    7:  "Oranges",
    8:  "Blues",
    10: "Greens",
}


# SOUTH group (Baden-Württemberg + Bayern)
# Alternative SPR scope used as a second view in the regional variant
# development plots.

SOUTH_STATES: dict[int, tuple[str, list[int]]] = {
    8: ("Baden-Württemberg", list(range(801, 813))),
    9: ("Bayern",            list(range(901, 919))),
}

SOUTH_STATE_NAMES: tuple[str, ...] = tuple(name for name, _rors in SOUTH_STATES.values())

SOUTH_STATE_BASE_COLOR: dict[int, str] = {
    8: COLORS.BLUE,
    9: COLORS.RED,
}
SOUTH_STATE_CMAP: dict[int, str] = {
    8: "Blues",
    9: "Reds",
}


# TOP_SEQ group (Nordrhein-Westfalen + Rheinland-Pfalz +
#    Baden-Württemberg + Bayern) — the four federal states with the highest
#    sequencing density. Used as a third SPR scope alongside WEST and SOUTH.

TOP_SEQ_STATES: dict[int, tuple[str, list[int]]] = {
    5: ("Nordrhein-Westfalen", list(range(501, 514))),
    7: ("Rheinland-Pfalz",     list(range(701, 706))),
    8: ("Baden-Württemberg",   list(range(801, 813))),
    9: ("Bayern",              list(range(901, 919))),
}

TOP_SEQ_STATE_NAMES: tuple[str, ...] = tuple(name for name, _rors in TOP_SEQ_STATES.values())

# State ids represented at ROR granularity in the graph 
TOP_SEQ_STATE_IDS: frozenset[int] = frozenset(TOP_SEQ_STATES)

TOP_SEQ_STATE_BASE_COLOR: dict[int, str] = {
    5: COLORS.PURPLE,
    7: COLORS.AMBER,
    8: COLORS.BLUE,
    9: COLORS.RED,
}
TOP_SEQ_STATE_CMAP: dict[int, str] = {
    5: "Purples",
    7: "Oranges",
    8: "Blues",
    9: "Reds",
}
