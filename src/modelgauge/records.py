from pydantic import BaseModel

from modelgauge.single_turn_prompt_response import TestItem


class TestItemExceptionRecord(BaseModel):
    """Record of all data relevant to a single TestItem."""

    test_item: TestItem
    error_message: str
    cause: str

    __test__ = False
