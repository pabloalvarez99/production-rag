"""Keys in the shipped profile must sit where the loader reads them.

Unknown keys are ignored, so a block indented one level too deep loads cleanly
and silently does nothing. ``generation.citations`` and ``generation.prompt``
once sat under ``cache`` that way, hidden because their values matched the
defaults.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from production_rag.config_loader import CacheConfig, CitationsConfig, PromptConfig

PROFILE = Path(__file__).parents[2] / "configs" / "default.yaml"


@pytest.mark.parametrize(
    ("block", "model"), [("citations", CitationsConfig), ("prompt", PromptConfig)]
)
def test_generation_blocks_are_under_generation(block: str, model: type[BaseModel]) -> None:
    generation = yaml.safe_load(PROFILE.read_text(encoding="utf-8"))["generation"]

    assert set(generation[block]) <= set(model.model_fields)


def test_cache_block_holds_only_cache_keys() -> None:
    cache = yaml.safe_load(PROFILE.read_text(encoding="utf-8"))["cache"]

    assert set(cache) <= set(CacheConfig.model_fields)
