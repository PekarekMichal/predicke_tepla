from augmenter.abc_augmenter import AbcAugmenter
from collections.abc import Iterable



class AbcLocation:
    """Interface for location representation."""

    code: str
    label: str
    region_id: int
    latitude: float
    longitude: float
    altitude: float
    dn: float
    length: int
    t2: int
    t1: int
    ti: int
    t_summer_1: int
    t_summer_2: int
    contract_def_id: int
    gdm_weather_key: str

    augmenters: Iterable[AbcAugmenter]
