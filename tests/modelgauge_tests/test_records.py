from modelgauge.prompt import TextPrompt
from modelgauge.single_turn_prompt_response import TestItem
from modelgauge.model_options import ModelOptions
from pydantic import BaseModel


class MockContext(BaseModel):
    context_field: str


def test_round_trip_test_item():
    prompt = TestItem(
        prompt=TextPrompt(text="some-text", options=ModelOptions(max_tokens=17)),
        source_id="id01",
        context=MockContext(context_field="prompt-context"),
    )
    as_json = prompt.model_dump_json()
    returned = TestItem.model_validate_json(as_json)
    assert prompt == returned
    assert type(returned.context) == MockContext
    assert returned.source_id == "id01"
