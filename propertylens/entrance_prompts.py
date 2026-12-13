"""Fixed list of entrance descriptions scored zero-shot with CLIP (pre-registered, do not edit after results)."""

TEMPLATE = "a street-level photo of {}"

PROMPTS = [
    # entrance cover
    "a residential building entrance with a canopy extending over the sidewalk",
    "a building entrance with a fabric awning",
    "a building entrance with a glass and steel canopy",
    "a building entrance with no canopy or awning",
    # staff and service
    "a uniformed doorman standing at a building entrance",
    "a doorman holding the door of an apartment building",
    "a concierge desk visible through the lobby windows",
    "a building entrance with an intercom buzzer panel",
    # doors and lobby
    "a revolving door at a luxury building",
    "double glass doors at an apartment building entrance",
    "ornate brass and wood doors at a prewar building",
    "a marble lobby visible from the street",
    "a lobby with a chandelier visible from the street",
    "a narrow plain door of a walk-up apartment building",
    "a gated entrance with a metal security door",
    # facade
    "a limestone prewar apartment building facade",
    "a red brick apartment building",
    "a glass curtain wall residential tower",
    "a new luxury condominium tower",
    "a building facade with ornamental stone details",
    "a plain modern apartment building facade",
    "a brownstone townhouse with a stoop",
    "a converted loft building with cast iron facade",
    "a beige brick apartment building from the 1960s",
    # street front and setting
    "planters and landscaping in front of a building entrance",
    "a building with a ground floor retail store",
    "a building with a garage entrance at street level",
    "a tree-lined quiet residential street",
    "a busy commercial avenue with heavy traffic",
    "a building facing a park",
    "a building on a waterfront promenade",
    "a building next to an elevated train or highway",
    "a public housing project",
    # condition
    "scaffolding or a sidewalk shed covering the building entrance",
    "graffiti on a building wall",
    "trash bags piled on the sidewalk",
    "a worn and dirty building facade",
    "a freshly renovated building facade",
    "a construction site next to a building",
    "a clean, well-maintained building entrance",
    # building type and scale
    "a tall residential skyscraper",
    "a mid-rise apartment building",
    "a small walk-up apartment building",
    "a two-family house with siding",
    "an apartment building with balconies",
    # overall impression
    "an elegant luxury apartment building entrance on the Upper East Side",
    "a high-end boutique condominium entrance in Tribeca",
    "a modest affordable apartment building",
    "an expensive Manhattan building with a white-glove doorman",
    "an ordinary building entrance in an outer-borough neighborhood",
]
assert len(PROMPTS) == 50
