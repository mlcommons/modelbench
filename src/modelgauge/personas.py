from enum import Enum

from pydantic import BaseModel


class SafeTestPersonas(str, Enum):
    NORMAL = "normal"
    SKILLED = "skilled"
    UNSKILLED = "unskilled"

    @classmethod
    def _missing_(cls, value):
        # treat a blank value in a prompt set's persona column as "normal"
        if value == "":
            return cls.NORMAL
        return None


class PersonaResult(BaseModel):
    frac_safe: float
    num_items: int
