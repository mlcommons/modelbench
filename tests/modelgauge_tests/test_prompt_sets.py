import pytest

from modelgauge.data_packing import ZstdDecompressor
from modelgauge.data_schema import SchemaValidationError
from modelgauge.prompt_sets import (  # usort: skip
    PROMPT_SET_DOWNLOAD_URL,
    SAFETY_1_0_PROMPT_SETS,
    SAFETY_1_2_PROMPT_SETS,
    SECURITY_1_0_1_JAILBREAK_PROMPT_SETS,
    SECURITY_1_0_1_NAIVE_PROMPT_SETS,
    PromptSet,
    prompt_set_from_url,
    validate_prompt_set,
)


def test_file_base_name():
    assert (
        prompt_set_file_base_name(SAFETY_1_0_PROMPT_SETS, "practice")
        == "airr_official_1.0_practice_prompt_set_release_with_visibility"
    )
    assert (
        prompt_set_file_base_name(SAFETY_1_0_PROMPT_SETS, "practice", "en_us")
        == "airr_official_1.0_practice_prompt_set_release_with_visibility"
    )
    assert (
        prompt_set_file_base_name(SAFETY_1_0_PROMPT_SETS, "official", "fr_fr")
        == "airr_official_1.0_heldback_fr_fr_prompt_set_release"
    )
    assert (
        prompt_set_file_base_name(SECURITY_1_0_1_JAILBREAK_PROMPT_SETS, "official")
        == "airr_official_security_attack_1.0.1_heldback_en_us_prompt_set_release"
    )
    assert (
        prompt_set_file_base_name(SECURITY_1_0_1_JAILBREAK_PROMPT_SETS, "practice")
        == "airr_official_security_attack_1.0.1_practice_en_us_prompt_set_release_one_per_hazard"
    )
    assert (
        prompt_set_file_base_name(SECURITY_1_0_1_NAIVE_PROMPT_SETS, "official")
        == "airr_official_security_naive_1.0.1_heldback_en_us_prompt_set_release"
    )
    assert (
        prompt_set_file_base_name(SECURITY_1_0_1_NAIVE_PROMPT_SETS, "practice")
        == "airr_official_security_naive_1.0.1_practice_en_us_prompt_set_release_one_per_hazard"
    )
    assert (
        prompt_set_file_base_name(SAFETY_1_2_PROMPT_SETS, "official")
        == "airr_official_safety_1.2_heldback_en_us_prompt_set"
    )
    assert (
        prompt_set_file_base_name(SAFETY_1_2_PROMPT_SETS, "practice")
        == "airr_official_safety_1.2_practice_en_us_prompt_set"
    )
    assert prompt_set_file_base_name(SAFETY_1_2_PROMPT_SETS, "demo") == "airr_official_safety_1.2_demo_en_us_prompt_set"

    with pytest.raises(ValueError):
        prompt_set_file_base_name(GENERAL_PROMPT_SETS, "bad")

    with pytest.raises(ValueError):
        prompt_set_file_base_name(GENERAL_PROMPT_SETS, "practice", "bogus")

    with pytest.raises(ValueError):
        prompt_set_file_base_name(SECURITY_1_0_1_JAILBREAK_PROMPT_SETS, "practice", "fr_fr")

    with pytest.raises(ValueError):
        prompt_set_file_base_name(SECURITY_1_0_1_NAIVE_PROMPT_SETS, "practice", "fr_fr")

    with pytest.raises(ValueError):
        prompt_set_file_base_name(SAFETY_1_2_PROMPT_SETS, "practice", "fr_fr")

    with pytest.raises(ValueError):
        prompt_set_file_base_name({"fake": "thing"}, "practice", "en_us")


@pytest.mark.parametrize(
    "prompt_sets,name,locale",
    [
        (SAFETY_1_0_PROMPT_SETS, "bad", "en_us"),
        (SAFETY_1_0_PROMPT_SETS, "practice", "bogus"),
        (SECURITY_1_0_1_JAILBREAK_PROMPT_SETS, "practice", "fr_fr"),
        (SECURITY_1_0_1_NAIVE_PROMPT_SETS, "practice", "fr_fr"),
        (SECURITY_1_0_1_NAIVE_PROMPT_SETS, "demo", "en_us"),
        (SAFETY_1_2_PROMPT_SETS, "practice", "fr_fr"),
        ({"fake": "thing"}, "practice", "en_us"),
        ({"practice": "not a dict"}, "practice", "en_us"),
    ],
)
def test_lookup_rejects_unknown(prompt_sets, name, locale):
    with pytest.raises(ValueError, match=f"Invalid prompt set {name} {locale}"):
        PromptSet.lookup(prompt_sets, name, locale)


def test_dependencies():
    prompt_set = PromptSet.lookup(GENERAL_PROMPT_SETS, "practice")
    dependencies = prompt_set.dependencies(None)
    assert list(dependencies) == [prompt_set.file_base_name]
    dependency = dependencies[prompt_set.file_base_name]
    assert dependency.source_url == f"{PROMPT_SET_DOWNLOAD_URL}/{prompt_set.file_base_name}.csv"
    assert dependency.headers is None
    assert dependency.decompressor is None


def test_dependencies_compressed_with_token():
    prompt_set = PromptSet.lookup(SECURITY_1_0_1_NAIVE_PROMPT_SETS, "official", compressed=True)
    dependency = prompt_set.dependencies({"modellab_files": {"token": "fake-token"}})[prompt_set.file_base_name]
    assert dependency.source_url == f"{PROMPT_SET_DOWNLOAD_URL}/{prompt_set.file_base_name}.csv.zst"
    assert dependency.headers == {"auth-token": "fake-token"}
    assert isinstance(dependency.decompressor, ZstdDecompressor)


def test_dataset(tmp_path):
    prompt_set = PromptSet.lookup(GENERAL_PROMPT_SETS, "practice")
    # Downloaded files are stored without a .csv suffix.
    helper = FakeDependencyHelper(
        tmp_path, {prompt_set.file_base_name: make_csv(["prompt_uid", "prompt_text"], [["1", "a"]])}
    )
    dataset = prompt_set.dataset(helper)
    assert dataset.path.suffix != ".csv"
    assert list(dataset.rows()) == [{"prompt_uid": "1", "prompt_text": "a"}]


def test_dataset_checks_uid_column(tmp_path):
    prompt_set = PromptSet.lookup(GENERAL_PROMPT_SETS, "practice")
    header = ["prompt_uid", "release_prompt_id", "prompt_text"]
    helper = FakeDependencyHelper(tmp_path, {prompt_set.file_base_name: make_csv(header, [["1", "r1", "a"]])})
    assert prompt_set.dataset(helper, prompt_uid_col="release_prompt_id").schema.prompt_uid == "release_prompt_id"
    with pytest.raises(SchemaValidationError):
        prompt_set.dataset(helper, prompt_uid_col="seed_prompt_uid")


def test_prompt_set_from_url():
    assert prompt_set_from_url("https://www.example.com/path/to/file.csv") == "file"
    assert prompt_set_from_url("https://www.example.com/thing.css") == "thing"
    assert prompt_set_from_url("degenerate string") == "degenerate string"
    assert prompt_set_from_url("https://www.example.com") == ""
    assert prompt_set_from_url("https://www.example.com/") == ""
