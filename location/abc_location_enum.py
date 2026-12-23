from enum import Enum
from collections.abc import Iterable

from augmenter.abc_augmenter import AbcAugmenter
from location.abc_location import AbcLocation

class AbcLocationEnum(AbcLocation):
    """
    Abstract base for location enumerations. Concrete subclasses must also
    inherit from Enum (e.g. `class LocationHC(AbcLocationEnum, Enum): ...`).
    """

    def __new__(cls, value: str, *args, **kwargs):
        obj = object.__new__(cls)
        obj._value_ = value
        return obj
    
    def __init__(
        self,
        value: str,
        code: str,
        label: str,
        region_id: int,
        latitude: float,
        longitude: float,
        altitude: float,
        dn: float,
        length: int,
        t2: int,
        t1: int,
        ti: int,
        t_summer_1: int,
        t_summer_2: int,
        augmenters: Iterable[AbcAugmenter] = (),
    ):
        
        self.set_value(value)
        self.code = code
        self.label = label
        self.region_id = region_id
        self.latitude = latitude
        self.longitude = longitude
        self.altitude = altitude
        self.dn = dn
        self.length = length
        self.t2 = t2
        self.t1 = t1
        self.ti = ti
        self.t_summer_1 = t_summer_1
        self.t_summer_2 = t_summer_2
        self.augmenters = augmenters
        self.gdm_weather_key = str(self)

    def __str__(self) -> str:

        assert isinstance(self, Enum)
        return str(self.value)
    
    def set_value(self, value: str) -> None:
        """Set the internal enum value."""
        assert isinstance(self, Enum)
        self._value_ = value

    def set_gdm_weather_key(self, key: str) -> None:
        
        self.gdm_weather_key = key

    def set_contract_def_id(self, contract_def_id: int) -> None:
        
        self.contract_def_id = contract_def_id