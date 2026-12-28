"""The AMD x86_64 CPU delivery templates: four scene-cpu recipes for raytone/scene-cpu-amd64.

The repository ships unsigned templates (like engines/scene-cpu/recipes for Spark); the release
process signs the installed copies into /etc/raytone-models/standard-amd-gfx1151 with the key
named in that directory's system_recipe_signers.
"""
import json
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from core import delivery, recipes, spec
from tests.test_store import put

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPARK = ROOT / "engines/scene-cpu/recipes"
AMD = ROOT / "recipes/amd"


class AmdSceneCpuTemplateTests(unittest.TestCase):
    def test_four_templates_cover_the_cpu_stage(self):
        files = sorted(AMD.glob("*.json"))
        self.assertEqual(len(files), 4)
        ids = {f.stem for f in files}
        self.assertEqual(ids, {f"amd-gfx1151-{x}" for x in delivery.STAGES["s0"]})
        for f in files:
            with self.subTest(f.name):
                r = recipes.load(json.loads(f.read_text(encoding="utf-8")))
                self.assertEqual(r.id, f.stem)
                self.assertEqual(r.platforms, ("amd-gfx1151",))
                self.assertEqual(len(r.components), 1)
                c = r.components[0]
                self.assertIn(c.engine, spec.SCENE_CPU)
                self.assertEqual(c.image, "raytone/scene-cpu-amd64@local")
                # same model binding as the Spark template of the same base recipe
                base = json.loads((SPARK / (f.stem[len("amd-gfx1151-"):] + ".json")).read_text(encoding="utf-8"))
                bc = base["components"][0]
                self.assertEqual((c.repo, c.revision, c.include), (bc["model"]["repo"], bc["model"]["revision"],
                                                                   tuple(bc["model"]["include"])))
                self.assertEqual((c.role, c.served_name, c.memory_gib),
                                 (bc["role"], bc["served_name"], bc["memory_gib"]))

    def test_templates_sign_and_resolve_against_the_amd_engine_record(self):
        if not shutil.which("ssh-keygen"):
            self.skipTest("no ssh-keygen")
        with tempfile.TemporaryDirectory() as tmp:
            t = pathlib.Path(tmp)
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(t / "k")], check=True)
            pub = (t / "k.pub").read_text().split()
            catalog = t / "standard-amd-gfx1151"
            catalog.mkdir()
            (catalog / "system_recipe_signers").write_text(f"recipes@raytone.ai {pub[0]} {pub[1]}\n")
            for f in sorted(AMD.glob("*.json")):
                shutil.copy(f, catalog / f.name)
                subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-f", str(t / "k"), "-n", "raytone-recipe",
                                str(catalog / f.name)], check=True, capture_output=True)
            hf = t / "hf"
            for f in sorted(AMD.glob("*.json")):
                d = json.loads(f.read_text(encoding="utf-8"))
                m = d["components"][0]["model"]
                root = put(hf / "hub", m["repo"], m["revision"], {x: b"{}" for x in m["include"]})
                (root / "trees").mkdir()
                (root / "trees" / f"{m['revision']}.json").write_text(
                    json.dumps({"files": {x: {"size": 2} for x in m["include"]}}))
            from core import platform as platform_mod
            with patch.object(delivery, "AMD_DIRECTORY", catalog):
                good, bad = recipes.available([catalog], platform=platform_mod.Platform(
                    platform_mod.PROFILE_AMD, "x86_64", vendor="amd", arch_id="gfx1151", pci_bdf="0000:66:00.0",
                    render_node="/dev/dri/renderD128", driver="amdgpu"), policy=platform_mod.Policy(True))
            self.assertEqual((sorted(r.id for r in good), bad), (sorted(f.stem for f in AMD.glob("*.json")), []))
            images = {"scene-cpu-amd64": {"image": "raytone/scene-cpu-amd64@sha256:" + "a" * 64}}
            for r in good:
                self.assertEqual(recipes.status(r, hf)["state"], "ready")
                s, = recipes.specs(r, hf, images=images)
                self.assertEqual(s.image, images["scene-cpu-amd64"]["image"])
                self.assertIn(s.engine, spec.SCENE_CPU)


class AmdSceneCpuDockerfileTests(unittest.TestCase):
    def test_dockerfile_is_x86_64_based_and_not_the_arm_image(self):
        text = (ROOT / "engines/scene-cpu/Dockerfile.amd64").read_text(encoding="utf-8")
        self.assertIn("ARG ENGINE_BASE=python:3.12-slim@sha256:", text)
        self.assertIn("FROM ${ENGINE_BASE}", text)
        self.assertIn("ARG APT_MIRROR=http://deb.debian.org/debian", text)
        self.assertIn("ARG PYPI_INDEX=https://pypi.org/simple", text)
        self.assertIn("ARG PYTORCH_INDEX=https://download.pytorch.org/whl/cpu", text)
        live = "\n".join(l for l in text.splitlines() if not l.strip().startswith("#"))
        self.assertNotIn("raytone/funasr", live)
        self.assertNotIn("FROM raytone/", live)
        self.assertIn("/opt/asr/bin/python", live)
        self.assertIn("torch==2.6.0", live)
        self.assertIn("funasr==1.2.6", live)
        self.assertIn("torchaudio==2.6.0", live)
        self.assertIn("download.pytorch.org/whl/cpu", text)
        self.assertIn("--find-links \"$PYTORCH_FIND_LINKS\"", live)
        self.assertIn("--extra-index-url \"$PYPI_INDEX\"", live)
        # bootstrap tools and the server stack are pinned (validated versions) and use PYPI_INDEX
        self.assertIn('--index-url "$PYPI_INDEX" "pip==26.3.1" "setuptools==84.2.1" "wheel==0.48.0"', live)
        self.assertNotIn("--upgrade pip", live)
        for pin in ('"flask==3.1.3"', '"waitress==3.0.2"', '"soundfile==0.14.0"', '"scipy==1.17.1"',
                    '"pyyaml==6.0.5"', '"numpy==1.26.4"'):
            self.assertIn(pin, live)
        # every pip install names its index explicitly (no implicit pypi.org with a mirror configured)
        installs = [l for l in live.splitlines() if "/opt/asr/bin/pip install" in l]
        self.assertEqual(len(installs), 6)
        for line in installs:
            self.assertTrue(any(opt in line for opt in ("--index-url", "--no-index")), line)
        # an APT_MIRROR that did not match the base image's sources must fail, not be ignored
        self.assertIn('grep -qF "$APT_MIRROR" /etc/apt/sources.list.d/debian.sources', live)
        self.assertIn("APT_MIRROR did not replace", live)
        self.assertIn("--network=none", live)
        self.assertIn("-m unittest -v test_server", live)
        self.assertIn("org.raytone.models.engine=scene-cpu", live)


if __name__ == "__main__":
    unittest.main()
