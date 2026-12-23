from collections.abc import Iterator
from enum import Enum

from augmenter.internal_heating_and_pipes import InternalHeatingAndPipes
from location.abc_location_enum import AbcLocationEnum


class LocationHC(AbcLocationEnum, Enum):
    """Locations with hardcoded properties only."""
    BOHUMIN = ("bohumin", "BOH", "Bohumín", 17, 49.907570924423574, 18.369054794311527, 230, 0.300, 8_000, 58, 130, 38, 80, 80)
    ORLOVA = ("orlova", "ORL", "Orlová", 18, 49.87031373485224, 18.42486619949341, 215, 0.350, 8_000, 58, 130, 38, 80, 80, [InternalHeatingAndPipes()])

    @classmethod
    def load_all(cls) -> Iterator["LocationHC"]:
        """Return all defined locations."""
        location = cls.BOHUMIN
        location.set_contract_def_id(30592)
        yield location

        location = cls.ORLOVA
        location.set_contract_def_id(30593)
        yield location

    def __str__(self):
        return self._value_
