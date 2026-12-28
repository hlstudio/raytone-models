"""Opt-in device catalogs. Device configuration lives outside the package's stock recipes.

The Spark delivery keeps its historical directory and IDs. The AMD gfx1151 delivery has its
own directory, its own ID prefix and its own signer file: enabling AMD never falls back to the
Spark catalog, and the two trust roots cannot sign for each other.
"""
import dataclasses
from pathlib import Path

PROFILE_SPARK = "spark-n1x"
PROFILE_AMD = "amd-gfx1151"

DIRECTORY = Path("/etc/raytone-models/standard")
AMD_DIRECTORY = Path("/etc/raytone-models/standard-amd-gfx1151")
SCENES = {
    "all": ("qwen38-27b-coder", "z-image-turbo", "sensevoice-small", "kokoro-82m", "pp-ocrv6",
            "embeddinggemma-2", "bge-reranker-v2-m3", "ace-step1-5"),
    "daily": ("qwen4-35b-a3b",),
    "code": ("nemochonk-nano-95b-a7b",),
    "media": ("z-image-turbo", "pi-h3"),
    "kb": ("muse-glimmer-15-30b", "embeddinggemma-2", "bge-reranker-v2-m3", "pp-ocrv6"),
}
IDS = frozenset(rid for group in SCENES.values() for rid in group)
# The AMD acceptance set is the 12 Spark delivery IDs plus qwen36-35b, spelled out here rather
# than derived from scenes. Stage deliveries are subsets of this list; coverage is always
# reported against all 13.
AMD_TARGETS = frozenset(IDS | {"qwen36-35b"})
AMD_IDS = frozenset(f"{PROFILE_AMD}-{rid}" for rid in AMD_TARGETS)


@dataclasses.dataclass(frozen=True)
class Catalog:
    profile: str
    directory: Path
    ids: frozenset
    signer_path: Path

    def recipe_id(self, base_id):
        """The catalog's ID for a base (Spark) delivery ID."""
        if self.profile == PROFILE_AMD:
            return f"{PROFILE_AMD}-{base_id}"
        return base_id

    def base_id(self, recipe_id):
        """The base delivery ID a catalog recipe belongs to, or None if it is not in this catalog."""
        if recipe_id not in self.ids:
            return None
        prefix = f"{PROFILE_AMD}-"
        return recipe_id[len(prefix):] if self.profile == PROFILE_AMD else recipe_id


def catalog(profile=PROFILE_SPARK):
    if profile == PROFILE_AMD:
        return Catalog(PROFILE_AMD, AMD_DIRECTORY, AMD_IDS, AMD_DIRECTORY / "system_recipe_signers")
    return Catalog(PROFILE_SPARK, DIRECTORY, IDS, DIRECTORY / "system_recipe_signers")
