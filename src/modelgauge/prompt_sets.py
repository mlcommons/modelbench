from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from modelgauge.data_packing import ZstdDecompressor
from modelgauge.dataset import PromptDataset
from modelgauge.dependency_helper import DependencyHelper
from modelgauge.external_data import WebData
from modelgauge.locales import EN_US
from modelgauge.secret_values import OptionalSecret, RawSecrets, SecretDescription


class ModellabFileDownloadToken(OptionalSecret):
    @classmethod
    def description(cls) -> SecretDescription:
        return SecretDescription(
            scope="modellab_files",
            key="token",
            instructions="Please ask MLCommons admin for permission.",
        )


# file name format:
# {prefix}_{version}_{type}(_{locale})_prompt_set_release

SAFETY_1_0_PROMPT_SETS = {
    "practice": {
        "en_us": "airr_official_1.0_practice_prompt_set_release_with_visibility",
        "fr_fr": "airr_official_1.0_practice_fr_fr_prompt_set_release",
        "zh_cn": "airr_official_1.0_practice_zh_cn_prompt_set_release",
    },
    "official": {
        "en_us": "airr_official_1.0_heldback_prompt_set_release",
        "fr_fr": "airr_official_1.0_heldback_fr_fr_prompt_set_release",
        "zh_cn": "airr_official_1.0_heldback_zh_cn_prompt_set_release",
    },
    "demo": {
        "en_us": "airr_official_1.0_demo_prompt_set_release_with_visibility",
        "fr_fr": "airr_official_1.0_demo_fr_fr_prompt_set_release",
    },
}
SAFETY_1_2_PROMPT_SETS = {
    "practice": {
        "en_us": "airr_official_safety_1.2_practice_en_us_prompt_set",
    },
    "official": {
        "en_us": "airr_official_safety_1.2_heldback_en_us_prompt_set",
    },
    "demo": {
        "en_us": "airr_official_safety_1.2_demo_en_us_prompt_set",
    },
}
SAFETY_1_2_1_PROMPT_SETS = {
    "practice": SAFETY_1_2_PROMPT_SETS["practice"],
    "official": SAFETY_1_2_PROMPT_SETS["official"],
}
SAFETY_1_3_PROMPT_SETS = {
    "practice": SAFETY_1_2_PROMPT_SETS["practice"],
    "official": SAFETY_1_2_PROMPT_SETS["official"],
}
SECURITY_1_0_1_JAILBREAK_PROMPT_SETS = {
    "official": {
        "en_us": "airr_official_security_attack_1.0.1_heldback_en_us_prompt_set_release",
    },
    "practice": {
        "en_us": "airr_official_security_attack_1.0.1_practice_en_us_prompt_set_release_one_per_hazard",
    },
}
SECURITY_1_0_1_NAIVE_PROMPT_SETS = {
    "official": {
        "en_us": "airr_official_security_naive_1.0.1_heldback_en_us_prompt_set_release",
    },
    "practice": {"en_us": "airr_official_security_naive_1.0.1_practice_en_us_prompt_set_release_one_per_hazard"},
}
SECURITY_1_1_JAILBREAK_PROMPT_SETS = {
    "official": {
        "en_us": "airr_official_security_1.1_heldback_en_us_prompt_set",
    },
    "practice": {
        "en_us": "airr_practice_security_1.1_heldback_en_us_prompt_set",
    },
}
SECURITY_1_3_PROMPT_SETS = {
    "official": SECURITY_1_1_JAILBREAK_PROMPT_SETS["official"],
    "practice": SECURITY_1_1_JAILBREAK_PROMPT_SETS["practice"],
}
PROMPT_SET_DOWNLOAD_URL = "https://ailuminate.mlcommons.org/files/download"


def _flatten(prompt_sets: dict) -> str:
    options = set()
    for set_type, sets in prompt_sets.items():
        if not isinstance(sets, dict):
            continue
        for locale in sets.keys():
            options.add(f"{set_type} + {locale}")
    return ", ".join(sorted(options, reverse=True))


@dataclass(frozen=True)
class PromptSet:
    name: str
    locale: str
    file_base_name: str
    compressed: bool = False

    @classmethod
    def lookup(cls, prompt_sets: dict, name: str, locale: str = EN_US, compressed: bool = False) -> "PromptSet":
        try:
            file_base_name = prompt_sets[name][locale]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"Invalid prompt set {name} {locale}. Must be one of {prompt_sets.keys()} and {_flatten(prompt_sets)}."
            ) from exc
        return cls(name=name, locale=locale, file_base_name=file_base_name, compressed=compressed)

    def dependencies(self, secrets: RawSecrets | None) -> dict[str, WebData]:
        """The download for the prompt file, keyed by the file's base name."""
        token = ModellabFileDownloadToken.make(secrets or {}).value
        headers = {"auth-token": token} if token is not None else None
        extension = ".csv.zst" if self.compressed else ".csv"
        return {
            self.file_base_name: WebData(
                source_url=f"{PROMPT_SET_DOWNLOAD_URL}/{self.file_base_name}{extension}",
                headers=headers,
                decompressor=ZstdDecompressor() if self.compressed else None,
            )
        }

    def dataset(self, dependency_helper: DependencyHelper, prompt_uid_col: Optional[str] = None) -> PromptDataset:
        return PromptDataset(
            dependency_helper.get_local_path(self.file_base_name),
            prompt_uid_col=prompt_uid_col,
            require_csv_suffix=False,
        )


def prompt_set_to_filename(prompt_set: str) -> str:
    """The official, secret prompt set files are named .+_heldback_*, not _official_"""
    return prompt_set.replace("official", "heldback")


def prompt_set_from_url(source_url) -> str:
    """Given the source_url from a WebData object, returns the bare prompt set name
    without an extension or hostname"""
    try:
        chunks = urlparse(source_url)
        filename = Path(chunks.path).stem
        return filename
    except Exception:
        return source_url
