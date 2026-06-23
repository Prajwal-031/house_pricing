"""Feature engineering for housing valuation."""

import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create density and composition features with economic interpretation.

    - rooms_per_household: housing stock density per dwelling unit
    - bedrooms_per_room: bedroom share of total rooms (layout efficiency)
    - population_per_household: neighborhood crowding indicator
    """
    result = df.copy()
    result["rooms_per_household"] = result["total_rooms"] / result["households"]
    result["bedrooms_per_room"] = result["total_bedrooms"] / result["total_rooms"]
    result["population_per_household"] = result["population"] / result["households"]
    return result


FEATURE_INTERPRETATIONS = {
    "rooms_per_household": (
        "Average room count per household; higher values may indicate "
        "larger dwellings or multi-unit structures in dense areas."
    ),
    "bedrooms_per_room": (
        "Proportion of rooms that are bedrooms; captures housing layout "
        "and functional space allocation."
    ),
    "population_per_household": (
        "Average household size in the block group; proxy for "
        "neighborhood density and demographic composition."
    ),
}
