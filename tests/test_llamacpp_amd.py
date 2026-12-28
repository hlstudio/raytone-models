"""The AMD gfx1151 llama.cpp (ROCm/HIP) engine image: the Spark llama.cpp commit, built for
gfx1151 from the ROCm development image by scripts/build-engine llamacpp-amd-gfx1151."""
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "engines/llamacpp/Dockerfile.amd-gfx1151"
SPARK = ROOT / "engines/llamacpp/Dockerfile"
COMMIT = "136887b665180c13c6209a4ce0673637b6cd3afd"
TARBALL_SHA256 = "967752b80aa5f130fb8e7976d91217a4387888ea4ee723fd2737ae941bf943af"
ROCM_DIGEST = "21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86"
# the same forbidden ENV list the AMD helper enforces on every image (core/platform.py)
FORBIDDEN_ENV = ("NVIDIA_", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HIP_VISIBLE_DEVICES",
                 "ROCR_VISIBLE_DEVICES", "AMD_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
                 "HSA_OVERRIDE_GFX_VERSION", "GGML_HIP_ARCH_OVERRIDE")


def live_lines(text):
    """Non-comment Dockerfile instructions, with backslash continuations joined."""
    out, cur = [], ""
    for line in text.splitlines():
        if not cur and line.lstrip().startswith("#"):
            continue
        if line.rstrip().endswith("\\"):
            cur += line.rstrip()[:-1] + " "
            continue
        out.append(cur + line)
        cur = ""
    if cur:
        out.append(cur)
    return out


class AmdLlamaCppDockerfileTests(unittest.TestCase):
    def setUp(self):
        self.text = DOCKERFILE.read_text(encoding="utf-8")
        self.instructions = live_lines(self.text)

    def instruction(self, prefix):
        found = [i for i in self.instructions if prefix in i]
        self.assertEqual(len(found), 1, f"expected one {prefix!r} instruction, got {len(found)}")
        return found[0]

    def test_pins_the_same_llama_cpp_commit_as_spark_and_its_tarball_digest(self):
        self.assertIn(f"ARG LLAMA_CPP_COMMIT={COMMIT}", self.instructions)
        self.assertIn(f"ARG LLAMA_CPP_COMMIT={COMMIT}", SPARK.read_text(encoding="utf-8"))
        self.assertIn(f"ARG LLAMA_CPP_TARBALL_SHA256={TARBALL_SHA256}", self.instructions)
        fetch = self.instruction("curl -fsSL \"https://codeload.github.com")
        # fetched as the commit's GitHub tarball, digest checked, then unpacked into /src in that order
        curl = fetch.index('https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$LLAMA_CPP_COMMIT')
        check = fetch.index('echo "$LLAMA_CPP_TARBALL_SHA256  /tmp/llama.cpp.tar.gz" | sha256sum -c -')
        untar = fetch.index("tar xzf /tmp/llama.cpp.tar.gz -C /src --strip-components=1")
        self.assertLess(curl, check)
        self.assertLess(check, untar)
        self.assertNotIn("git clone", "\n".join(self.instructions))
        self.assertNotIn("git -C /src checkout", "\n".join(self.instructions))

    def test_builds_hip_for_gfx1151_from_the_rocm_dev_image(self):
        self.assertIn(f"ARG ROCM_BASE=rocm/dev-ubuntu-24.04@sha256:{ROCM_DIGEST}", self.instructions)
        self.assertEqual(sum(1 for i in self.instructions if i.startswith("FROM ${ROCM_BASE}")), 2)
        build = self.instruction("HIPCXX=")
        self.assertEqual(build.count('HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"'), 1)
        for flag in ("-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DCMAKE_BUILD_TYPE=Release",
                     "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DBUILD_SHARED_LIBS=OFF",
                     "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "--target llama-server"):
            self.assertIn(flag, build)
        # the tarball has no git metadata: report the pinned commit and build number
        self.assertIn('-DLLAMA_BUILD_COMMIT="$LLAMA_CPP_COMMIT"', build)
        self.assertIn("-DLLAMA_BUILD_NUMBER=11221", build)
        self.assertLess(build.index("cmake -S /src"), build.index("cmake --build /src/build"))
        self.assertLess(self.instructions.index(self.instruction("curl -fsSL \"https://codeload.github.com")), self.instructions.index(build))
        joined = "\n".join(self.instructions)
        self.assertNotIn("GGML_CUDA", joined)
        self.assertNotIn("nvidia/cuda", joined)

    def test_no_forbidden_environment_is_set(self):
        # only base-image ENV (PATH, ROCM_PATH): no ENV instruction, no forbidden names anywhere live
        self.assertFalse([i for i in self.instructions if i.startswith("ENV ")])
        for name in FORBIDDEN_ENV:
            self.assertNotIn(name, "\n".join(self.instructions))
        self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", self.text)

    def test_runtime_carries_the_binary_and_checks_its_libraries(self):
        joined = "\n".join(self.instructions)
        self.assertIn("COPY --from=build /src/build/bin/llama-server /usr/local/bin/llama-server", joined)
        # ldd itself must succeed, and then its output must not list a missing library
        ldd = self.instruction("ldd /usr/local/bin/llama-server")
        self.assertEqual(ldd.strip(), 'RUN ldd /usr/local/bin/llama-server > /tmp/ldd.txt && ! grep -q "not found" /tmp/ldd.txt && rm -f /tmp/ldd.txt')
        self.assertLess(joined.index("COPY --from=build"), joined.index("RUN ldd /usr/local/bin/llama-server"))
        self.assertIn("org.raytone.models.engine=llamacpp", joined)
        self.assertIn("org.raytone.models.platform=amd-gfx1151", joined)
        self.assertIn("ENTRYPOINT []", joined)

    def test_apt_mirror_override_is_checked_and_runs_before_apt(self):
        self.assertIn("ARG APT_MIRROR=", self.instructions)
        apt = self.instruction("apt-get install -y --no-install-recommends curl")
        sed = apt.index("sed -i")
        check = apt.index('grep -qF "$APT_MIRROR" "$f" && ! grep -q "archive.ubuntu.com\\|security.ubuntu.com" "$f"')
        self.assertIn("f=/etc/apt/sources.list.d/ubuntu.sources", apt)
        self.assertIn('|| { echo "APT_MIRROR did not replace the base image\'s Ubuntu sources" >&2; exit 1; }', apt)
        self.assertLess(sed, check)
        self.assertLess(check, apt.index("apt-get update"))
        self.assertLess(apt.index("apt-get update"), apt.index("apt-get install"))
        # no unconditional official Ubuntu URLs are pulled in outside the base image's own sources
        plain = "\n".join(i for i in self.instructions if "sed -i" not in i and "grep" not in i and "echo" not in i)
        self.assertNotIn("archive.ubuntu.com", plain)
        self.assertNotIn("security.ubuntu.com", plain)


if __name__ == "__main__":
    unittest.main()
