"""AMD gfx1151 delivery gates: platform-bound argv, helper double gate, handoff window,
telemetry identity, catalog isolation and CLI selection. No Docker, GPU or model execution."""
import dataclasses
import fcntl
import io
import json
import os
import pathlib
import shutil
import stat
import subprocess
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from core import cli, delivery, engines, helper, live, platform as platform_mod, recipes, spec
from core import ollama as ollama_mod
from tests.test_recipes import recipe as recipe_data
from tests.test_spec import DIGEST, GGUF, SNAPSHOT, good, llamacpp
from tests.test_store import SHA, put

AMD_IMG = f"raytone/llamacpp-amd-gfx1151@{DIGEST}"
CPU_IMG = f"raytone/scene-cpu-amd64@{DIGEST}"


def amd_platform(render_node="/dev/dri/renderD128", **over):
    return platform_mod.Platform(platform_mod.PROFILE_AMD, "x86_64", vendor="amd", arch_id="gfx1151",
                                 pci_bdf="0000:66:00.0", render_node=str(render_node), driver="amdgpu", **over)


def amd_gpu_spec(**over):
    return llamacpp(image=AMD_IMG, **over)


def amd_cpu_spec(**over):
    return good(id="kokoro-82m", engine="kokoro", image=CPU_IMG, served_name="kokoro-82m", args={}, env={},
                model=SNAPSHOT, port=18010, **over)


def root_lstat(is_dir=False, mode=0o644, uid=0, link=False):
    kind = stat.S_IFLNK if link else (stat.S_IFDIR if is_dir else stat.S_IFREG)
    return lambda p: os.stat_result((kind | mode, 0, 0, 0, uid, 0, 0, 0, 0, 0))


def root_fstat(mode=0o644, uid=0, kind=stat.S_IFREG):
    return lambda fd: os.stat_result((kind | mode, 0, 0, 0, uid, 0, 0, 0, 0, 0))


NVIDIA_VLLM_ARGV = [
    'docker', 'run', '--rm', '--name', 'raytone-qwen38-27b', '--user=961:961', '--group-add=983', '--group-add=987',
    '--pull=never', '--cap-drop=ALL', '--security-opt=no-new-privileges', '--device=nvidia.com/gpu=all', '--shm-size=16g',
    '--publish=127.0.0.1:18001:8000', '--volume=/srv/hf:/hf:ro',
    '--volume=/var/cache/raytone-models/qwen38-27b:/cache', '--env=HF_HOME=/hf',
    '--env=HF_MODULES_CACHE=/cache/huggingface/modules', '--env=HF_HUB_OFFLINE=1', '--env=HOME=/cache',
    '--env=USER=raytone-engine', '--env=LOGNAME=raytone-engine', '--env=XDG_CACHE_HOME=/cache',
    '--env=VLLM_CACHE_ROOT=/cache/vllm', '--env=TRITON_CACHE_DIR=/cache/triton',
    '--env=TORCHINDUCTOR_CACHE_DIR=/cache/inductor', '--label=org.raytone.models.id=qwen38-27b',
    f'vllm/vllm-openai@{DIGEST}', '/hf/hub/' + SNAPSHOT, '--served-model-name', 'qwen3.8-27b', '--host', '0.0.0.0',
    '--port', '8000', '--enable-auto-tool-choice', '--enable-prefix-caching', '--gpu-memory-utilization', '0.6',
    '--max-model-len', '131072', '--reasoning-parser', 'qwen3', '--tool-call-parser', 'qwen3_coder']
AMD_LLAMA_ARGV = [
    'docker', 'run', '--rm', '--name', 'raytone-qwen38-27b', '--user=961:961', '--group-add=987', '--pull=never',
    '--cap-drop=ALL', '--security-opt=no-new-privileges', '--device=/dev/kfd', '--device=/dev/dri/renderD128',
    '--shm-size=16g', '--publish=127.0.0.1:18001:8000', '--volume=/srv/hf:/hf:ro',
    '--volume=/var/cache/raytone-models/q:/cache', '--env=HF_HOME=/hf',
    '--env=HF_MODULES_CACHE=/cache/huggingface/modules', '--env=HF_HUB_OFFLINE=1', '--env=HOME=/cache',
    '--env=USER=raytone-engine', '--env=LOGNAME=raytone-engine', '--env=XDG_CACHE_HOME=/cache',
    '--env=VLLM_CACHE_ROOT=/cache/vllm', '--env=TRITON_CACHE_DIR=/cache/triton',
    '--env=TORCHINDUCTOR_CACHE_DIR=/cache/inductor', '--label=org.raytone.models.id=qwen38-27b',
    DIGEST, 'llama-server', '-m', '/hf/hub/' + GGUF + '/Qwen3-0.6B-Q4_K_M.gguf', '--alias', 'qwen3-0.6b',
    '--host', '0.0.0.0', '--port', '8000', '--metrics', '--ctx-size', '32768', '--flash-attn', 'on', '--jinja',
    '--n-gpu-layers', '999']


class AmdArgvTests(unittest.TestCase):
    def test_full_argv_snapshots(self):
        # Omitting the platform and passing an NVIDIA platform both produce the historical argv,
        # byte for byte; the AMD platform changes only the device line.
        nv = platform_mod.Platform(platform_mod.PROFILE_NVIDIA, "aarch64", vendor="nvidia")
        s = spec.load(good())
        for plat in (None, nv):
            self.assertEqual(engines.docker_argv(s, store="/srv/hf", cache="/var/cache/raytone-models/qwen38-27b",
                                                 user=(961, 961), groups=(983, 987), platform=plat), NVIDIA_VLLM_ARGV)
        self.assertEqual(engines.docker_argv(spec.load(llamacpp(image=AMD_IMG)), store="/srv/hf",
                                             cache="/var/cache/raytone-models/q", user=(961, 961), groups=(987,),
                                             platform=amd_platform()), AMD_LLAMA_ARGV)
    def argv(self, s, plat=amd_platform(), groups=()):
        return engines.docker_argv(spec.load(s), store="/srv/hf", cache="/var/cache/raytone-models/x",
                                   user=(961, 961), groups=groups, platform=plat)

    def test_amd_gpu_gets_only_kfd_and_the_certified_render_node(self):
        a = self.argv(amd_gpu_spec())
        self.assertIn("--device=/dev/kfd", a)
        self.assertIn("--device=/dev/dri/renderD128", a)
        self.assertNotIn("--device=nvidia.com/gpu=all", a)
        self.assertNotIn("--device=/dev/dri", a)
        for bad in ("--privileged", "--network=host", "--ipc=host", "--pid=host"):
            self.assertNotIn(bad, a)
        for keep in ("--pull=never", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=961:961",
                     "--publish=127.0.0.1:18001:8000", "--volume=/srv/hf:/hf:ro", "--env=HF_HUB_OFFLINE=1"):
            self.assertIn(keep, a)
        self.assertFalse(any("nvidia" in x.lower() or "cuda" in x.lower() for x in a))
        self.assertFalse(any("/opt/rocm" in x for x in a))

    def test_unsigned_render_node_comes_from_the_platform_not_a_guess(self):
        a = self.argv(amd_gpu_spec(), plat=amd_platform("/dev/dri/renderD129"))
        self.assertIn("--device=/dev/dri/renderD129", a)
        self.assertNotIn("--device=/dev/dri/renderD128", a)

    def test_omitting_the_platform_keeps_the_old_nvidia_argv(self):
        a = self.argv(amd_gpu_spec(), plat=None)
        self.assertIn("--device=nvidia.com/gpu=all", a)
        self.assertFalse(any(x.startswith("--device=/dev/kfd") for x in a))

    def test_cpu_engine_never_gets_a_device_on_amd(self):
        a = self.argv(amd_cpu_spec())
        self.assertIn("--cpus=4", a)
        self.assertFalse(any(x.startswith("--device") for x in a))

    def test_engine_without_amd_profile_is_refused_not_nvidia_defaulted(self):
        from tests.test_spec import comfyui
        with self.assertRaises(ValueError):
            self.argv(comfyui(image=f"raytone/comfyui@{DIGEST}"))


class AmdPlatformExtraTests(unittest.TestCase):
    def test_inspect_image_reports_linux_amd64_or_refuses(self):
        class R:
            def __init__(self, rc, out="", err=""):
                self.returncode, self.stdout, self.stderr = rc, out, err
        calls = []
        out = "sha256:" + "a" * 64 + "\nlinux\namd64\n" + json.dumps(["PATH=/usr/bin", "NVIDIA_VISIBLE_DEVICES=all"])
        info = platform_mod.inspect_image("sha256:" + "a" * 64,
                                          runner=lambda argv, **kw: calls.append(argv) or R(0, out))
        self.assertEqual(info.image_id, "sha256:" + "a" * 64)
        self.assertEqual((info.os, info.architecture), ("linux", "amd64"))
        self.assertEqual(info.env, ("PATH=/usr/bin", "NVIDIA_VISIBLE_DEVICES=all"))
        self.assertEqual(platform_mod.forbidden_image_env(info.env), ["NVIDIA_VISIBLE_DEVICES"])
        self.assertEqual(platform_mod.forbidden_image_env(("HSA_OVERRIDE_GFX_VERSION=11.0.0", "HIP_VISIBLE_DEVICES=0")),
                         ["HIP_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION"])
        self.assertEqual(platform_mod.forbidden_image_env(("PATH=/usr/bin", "HSA_ENABLE_SDMA=0")), [])
        self.assertIn("image", calls[0]); self.assertIn("inspect", calls[0])
        null_env = platform_mod.inspect_image("x", runner=lambda a, **k: R(0, "sha256:" + "a" * 64 + "\nlinux\namd64\nnull\n"))
        self.assertEqual(null_env.env, ())
        with self.assertRaisesRegex(platform_mod.PlatformError, "No such image"):
            platform_mod.inspect_image("x", runner=lambda a, **k: R(1, "", "Error: No such image: x"))
        with self.assertRaises(platform_mod.PlatformError):
            platform_mod.inspect_image("x", runner=lambda a, **k: R(0, "garbage"))
        with self.assertRaisesRegex(platform_mod.PlatformError, "env output"):
            platform_mod.inspect_image("x", runner=lambda a, **k: R(0, "sha256:" + "a" * 64 + "\nlinux\namd64\n{bad\n"))
        def boom(a, **k):
            raise FileNotFoundError("docker")
        with self.assertRaisesRegex(platform_mod.PlatformError, "cannot inspect"):
            platform_mod.inspect_image("x", runner=boom)

    def test_image_compatible_compares_linux_and_host_arch(self):
        amd = amd_platform()
        self.assertTrue(platform_mod.image_compatible(amd, platform_mod.ImageInfo("i", "linux", "amd64")))
        self.assertFalse(platform_mod.image_compatible(amd, platform_mod.ImageInfo("i", "linux", "arm64")))
        self.assertFalse(platform_mod.image_compatible(amd, platform_mod.ImageInfo("i", "windows", "amd64")))

    def test_amd_disabled_refuses_even_cpu_engines(self):
        cpu = types.SimpleNamespace(engine="kokoro")
        img = platform_mod.ImageInfo("sha256:" + "a" * 64, "linux", "amd64")
        with self.assertRaisesRegex(platform_mod.PlatformError, "disabled"):
            platform_mod.authorize(cpu, platform=amd_platform(), policy=platform_mod.Policy(False), image_info=img)
        platform_mod.authorize(cpu, platform=amd_platform(), policy=platform_mod.Policy(True), image_info=img)

    def test_cpu_engine_on_amd_wrong_arch_refused(self):
        cpu = types.SimpleNamespace(engine="kokoro")
        with self.assertRaisesRegex(platform_mod.PlatformError, "linux/amd64"):
            platform_mod.authorize(cpu, platform=amd_platform(), policy=platform_mod.Policy(True),
                                   image_info=platform_mod.ImageInfo("sha256:" + "a" * 64, "linux", "arm64"))


class AmdHelperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = pathlib.Path(self.tmp.name)
        self.store, self.run, self.cache = t / "hf", t / "run", t / "cache"
        (self.store / "hub" / GGUF).mkdir(parents=True)
        (self.store / "hub" / SNAPSHOT).mkdir(parents=True)
        self.kfd = t / "kfd"; self.kfd.write_text(""); os.chmod(self.kfd, 0o666)
        self.render = t / "renderD128"; self.render.write_text(""); os.chmod(self.render, 0o666)
        self.plat = amd_platform(self.render)
        self.images = {"raytone/llamacpp-amd-gfx1151": AMD_IMG, "raytone/scene-cpu-amd64": CPU_IMG}
        self.entries = {
            "raytone/llamacpp-amd-gfx1151": {"image": AMD_IMG, "platform": "amd-gfx1151", "cpu_arch": "x86_64"},
            "raytone/scene-cpu-amd64": {"image": CPU_IMG, "platform": "amd-gfx1151", "cpu_arch": "amd64"},
        }
        self.calls = []
        self.chowned = []
        self.user_platforms = []
        self.handoff = t / "gpu-handoff.json"
        self.proc = t / "proc"; self.proc.mkdir()
        self.lock = t / "gpu.lock"
        self.run_lock = t / "gpu-run.lock"
        self.inspect_result = platform_mod.ImageInfo(DIGEST, "linux", "amd64")
        self.inspect_calls = []
        # kfd and render are character devices with the given owner/mode (root-owned 0666 here)
        self.modes = {str(self.kfd): [stat.S_IFCHR | 0o666, 0, 0],
                      str(self.render): [stat.S_IFCHR | 0o666, 0, 0]}
        real_stat = os.stat

        def fake_stat(path, *a, **kw):
            entry = self.modes.get(str(path))
            if entry is not None:
                mode, uid, gid = entry
                return os.stat_result((mode, 0, 0, 0, uid, gid, 0, 0, 0, 0))
            return real_stat(path, *a, **kw)
        patcher = patch.object(platform_mod.os, "stat", side_effect=fake_stat)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.paths = dict(store=self.store, run_dir=self.run, cache=self.cache, systemctl=self.calls.append,
                          engine_user=self.engine_user, local_images=lambda: self.images,
                          local_entries=lambda: self.entries,
                          chown=lambda p, uid, gid: self.chowned.append((pathlib.Path(p).name, uid, gid)),
                          platform_probe=lambda: self.plat, policy_loader=self.policy,
                          inspect=self.inspect, handoff_path=self.handoff, lock_path=self.lock,
                          run_lock_path=self.run_lock, handoff_fstat=root_fstat(),
                          hostname="raytone-gmktec-evox3", now=1000,
                          proc_root=self.proc, kfd_node=self.kfd, run_wait=0)

    def tearDown(self):
        while helper._RUN_LOCK_FDS:
            helper._RUN_LOCK_FDS.pop().close()
        self.tmp.cleanup()

    def engine_user(self, platform=None):
        self.user_platforms.append(platform)
        return (961, 961), ()

    def policy(self, enabled=True):
        return platform_mod.Policy(amd_enabled=enabled)

    def inspect(self, ref):
        self.inspect_calls.append(ref)
        if isinstance(self.inspect_result, Exception):
            raise self.inspect_result
        return self.inspect_result

    def write_handoff(self, **over):
        data = {"host": "raytone-gmktec-evox3", "pci_bdf": "0000:66:00.0", "confirmed_by": "levin",
                "expires": 2000, "gw_drain": True, "strata_stopped": True}
        data.update(over)
        self.handoff.write_text(json.dumps(data))

    def fake_proc(self, pid, comm, argv, fds=()):
        d = self.proc / str(pid)
        (d / "fd").mkdir(parents=True, exist_ok=True)
        (d / "comm").write_text(comm + "\n")
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        for i, target in enumerate(fds):
            (d / "fd" / str(3 + i)).symlink_to(target)

    def start(self, data, **over):
        return helper.start(json.dumps(data), **{**self.paths, **over})

    def test_policy_off_refuses_gpu_before_any_side_effect(self):
        with self.assertRaisesRegex(helper.HelperError, "disabled"):
            self.start(amd_gpu_spec(), policy_loader=lambda: platform_mod.Policy(False))
        self.assertEqual(self.calls, [])
        self.assertFalse((self.run / "instances").exists())

    def test_cpu_engine_needs_policy_and_amd64_image_but_no_handoff(self):
        with self.assertRaisesRegex(helper.HelperError, "disabled"):
            self.start(amd_cpu_spec(), policy_loader=lambda: platform_mod.Policy(False))
        self.start(amd_cpu_spec())          # no handoff file, Strata running: CPU is unaffected
        self.assertEqual(self.calls[-1], ["start", "raytone-engine@kokoro-82m.service"])
        self.assertIs(self.user_platforms[-1], self.plat)

    def test_cpu_engine_with_arm64_image_is_refused(self):
        self.inspect_result = platform_mod.ImageInfo(DIGEST, "linux", "arm64")
        with self.assertRaisesRegex(helper.HelperError, "not linux/amd64"):
            self.start(amd_cpu_spec())

    def test_image_must_be_recorded_exact_id_linux_amd64_and_clean_env(self):
        with self.assertRaisesRegex(helper.HelperError, "built on this machine"):
            self.start(llamacpp(image=f"raytone/llamacpp-amd-gfx1151@sha256:" + "e" * 64))
        # the record must name this platform and an amd64 build
        self.entries["raytone/scene-cpu-amd64"] = {"image": CPU_IMG, "platform": "spark-n1x", "cpu_arch": "arm64"}
        with self.assertRaisesRegex(helper.HelperError, "build record is for"):
            self.start(amd_cpu_spec())
        self.entries["raytone/scene-cpu-amd64"] = {"image": CPU_IMG, "platform": "amd-gfx1151", "cpu_arch": "arm64"}
        with self.assertRaisesRegex(helper.HelperError, "not amd64"):
            self.start(amd_cpu_spec())
        self.entries["raytone/scene-cpu-amd64"] = {"image": CPU_IMG}
        with self.assertRaisesRegex(helper.HelperError, "build record is for"):
            self.start(amd_cpu_spec())
        self.entries["raytone/scene-cpu-amd64"] = {"image": CPU_IMG, "platform": "amd-gfx1151", "cpu_arch": "amd64"}
        self.inspect_result = platform_mod.ImageInfo(DIGEST, "linux", "arm64")
        with self.assertRaisesRegex(helper.HelperError, "not linux/amd64"):
            self.start(amd_cpu_spec())
        self.inspect_result = platform_mod.ImageInfo("sha256:" + "f" * 64, "linux", "amd64")
        with self.assertRaisesRegex(helper.HelperError, "docker reports"):
            self.start(amd_cpu_spec())
        self.inspect_result = platform_mod.PlatformError("cannot inspect image x: permission denied")
        with self.assertRaisesRegex(helper.HelperError, "permission denied"):
            self.start(amd_cpu_spec())
        self.inspect_result = platform_mod.ImageInfo(DIGEST, "linux", "amd64", env=("PATH=/usr/bin", "HIP_VISIBLE_DEVICES=0"))
        with self.assertRaisesRegex(helper.HelperError, "forbidden environment: HIP_VISIBLE_DEVICES"):
            self.start(amd_cpu_spec())
        # both gates share the validation: ExecStart refuses the same image too
        self.start(amd_cpu_spec(), inspect=lambda ref: platform_mod.ImageInfo(DIGEST, "linux", "amd64"))
        with self.assertRaisesRegex(helper.HelperError, "forbidden environment"):
            helper.run_argv("kokoro-82m", **self.paths)

    def test_gpu_start_requires_a_valid_handoff_window(self):
        with self.assertRaisesRegex(helper.HelperError, "handoff"):
            self.start(amd_gpu_spec())
        self.write_handoff(expires=999)
        with self.assertRaisesRegex(helper.HelperError, "expired"):
            self.start(amd_gpu_spec())
        self.write_handoff(host="other-host")
        with self.assertRaisesRegex(helper.HelperError, "other-host"):
            self.start(amd_gpu_spec())
        self.write_handoff(pci_bdf="0000:67:00.0")
        with self.assertRaisesRegex(helper.HelperError, "0000:67:00.0"):
            self.start(amd_gpu_spec())
        # the record must name the GW drain and the Strata stop window
        self.write_handoff(gw_drain=False)
        with self.assertRaisesRegex(helper.HelperError, "gpuworks agent was drained"):
            self.start(amd_gpu_spec())
        self.write_handoff(gw_drain=True, strata_stopped=False)
        with self.assertRaisesRegex(helper.HelperError, "Strata was stopped"):
            self.start(amd_gpu_spec())
        self.assertEqual(self.calls, [])

    def test_external_gpu_work_refuses_even_with_a_valid_handoff(self):
        self.write_handoff()
        self.start(amd_gpu_spec())              # clean /proc: starts
        self.assertEqual(self.calls[-1], ["start", "raytone-engine@qwen38-27b.service"])
        self.calls.clear()
        self.fake_proc(23352, "strata-host", ["/opt/strata/bin/strata", "--serve", "--pack", "/x"])
        with self.assertRaisesRegex(helper.HelperError, "strata pid 23352"):
            self.start(amd_gpu_spec())
        shutil.rmtree(self.proc / "23352")
        self.fake_proc(400, "gpuworks-agent", ["/usr/local/bin/gpuworks-agent", "run"])
        with self.assertRaisesRegex(helper.HelperError, "gpuworks-agent pid 400"):
            self.start(amd_gpu_spec())
        shutil.rmtree(self.proc / "400")
        # a process holding the selected device node is refused too
        self.fake_proc(500, "docker-proxy", ["docker-proxy", "-container-ip", "172.17.0.2"], fds=[str(self.kfd)])
        with self.assertRaisesRegex(helper.HelperError, r"device is held by: docker-proxy pid 500"):
            self.start(amd_gpu_spec())
        self.assertEqual(self.calls, [])

    def test_unreadable_proc_or_fd_table_refuses(self):
        self.write_handoff()
        with self.assertRaisesRegex(helper.HelperError, "cannot inspect"):
            self.start(amd_gpu_spec(), proc_root=str(self.proc / "missing"))
        self.fake_proc(600, "raytone-engine", ["docker", "run"])      # fd dir created, then removed
        (self.proc / "600" / "fd").rmdir()
        with self.assertRaisesRegex(helper.HelperError, "cannot read"):
            self.start(amd_gpu_spec())

    def test_run_argv_double_gate_and_amd_device_injection(self):
        self.write_handoff()
        self.start(amd_gpu_spec())
        argv = helper.run_argv("qwen38-27b", **self.paths)
        self.assertIn("--device=/dev/kfd", argv)
        self.assertIn(f"--device={self.render}", argv)
        self.assertNotIn("--device=nvidia.com/gpu=all", argv)
        self.assertIn(DIGEST, argv)
        # ExecStart re-checks the opt-in
        with self.assertRaisesRegex(helper.HelperError, "disabled"):
            helper.run_argv("qwen38-27b", **{**self.paths, "policy_loader": lambda: platform_mod.Policy(False)})
        # ExecStart re-checks the handoff window
        self.handoff.unlink()
        with self.assertRaisesRegex(helper.HelperError, "handoff"):
            helper.run_argv("qwen38-27b", **self.paths)
        # ExecStart re-checks external GPU work
        self.write_handoff()
        self.fake_proc(23352, "strata-host", ["/opt/strata/bin/strata", "--serve"])
        with self.assertRaisesRegex(helper.HelperError, "external GPU work"):
            helper.run_argv("qwen38-27b", **self.paths)
        # while the first ExecStart holds the run lock (tagged with its instance id), a second
        # ExecStart and a start of a DIFFERENT instance are refused
        shutil.rmtree(self.proc / "23352")
        self.assertEqual(helper._run_lock_info(self.run_lock), "qwen38-27b")
        with self.assertRaisesRegex(helper.HelperError, "already running"):
            helper.run_argv("qwen38-27b", **self.paths)
        with self.assertRaisesRegex(helper.HelperError, r"already running \(qwen38-27b\)"):
            self.start(amd_gpu_spec(id="other", served_name="other", port=18002))

    def test_start_waits_for_execstart_then_releases_the_gate(self):
        self.write_handoff()

        def systemctl(args):
            self.calls.append(args)
            if args[0] == "start":
                helper._RUN_LOCK_FDS.append(helper._acquire_run_lock(self.run_lock, "qwen38-27b"))
        self.start(amd_gpu_spec(), systemctl=systemctl, run_wait=1.0, sleep=lambda s: None)
        self.assertEqual(self.calls, [["start", "raytone-engine@qwen38-27b.service"]])
        self.assertEqual(helper._run_lock_info(self.run_lock), "qwen38-27b")
        with self.assertRaisesRegex(helper.HelperError, r"already running \(qwen38-27b\)"):
            self.start(amd_gpu_spec(id="other", served_name="other", port=18002))

    def test_replacing_the_same_instance_stops_the_old_engine_and_waits_for_its_release(self):
        self.write_handoff()
        self.start(amd_gpu_spec())              # registers the instance (run_wait=0: no ExecStart yet)
        self.calls.clear()
        old = helper._acquire_run_lock(self.run_lock, "qwen38-27b")
        helper._RUN_LOCK_FDS.append(old)
        # the old engine's container is alive: its process holds the render node
        self.fake_proc(800, "raytone-engine", ["docker", "run"], fds=[str(self.render)])

        def systemctl(args):
            self.calls.append(args)
            if args[0] == "start":
                helper._RUN_LOCK_FDS.append(helper._acquire_run_lock(self.run_lock, "qwen38-27b"))

        def sleep(_):
            # `systemctl stop` ends the old unit: its process exits, releasing the device and lock
            old.close()
            helper._RUN_LOCK_FDS.remove(old)
            shutil.rmtree(self.proc / "800")
        self.start(amd_gpu_spec(), systemctl=systemctl, run_wait=1.0, sleep=sleep)
        self.assertEqual(self.calls, [["stop", "raytone-engine@qwen38-27b.service"],
                                      ["start", "raytone-engine@qwen38-27b.service"]])
        self.assertEqual(helper._run_lock_info(self.run_lock), "qwen38-27b")

    def test_replacement_that_never_releases_the_device_is_refused(self):
        self.write_handoff()
        self.start(amd_gpu_spec())
        self.calls.clear()
        old = helper._acquire_run_lock(self.run_lock, "qwen38-27b")
        helper._RUN_LOCK_FDS.append(old)
        with self.assertRaisesRegex(helper.HelperError, "did not release the GPU"):
            self.start(amd_gpu_spec(), run_wait=0.05, sleep=lambda s: None)
        self.assertEqual(self.calls, [["stop", "raytone-engine@qwen38-27b.service"]])

    def test_unreadable_cmdline_fd_table_or_fd_link_refuses(self):
        self.write_handoff()
        self.fake_proc(700, "worker", ["worker"])
        (self.proc / "700" / "cmdline").unlink()
        with self.assertRaisesRegex(helper.HelperError, "cannot read .*cmdline"):
            self.start(amd_gpu_spec())
        shutil.rmtree(self.proc / "700")
        self.fake_proc(701, "worker", ["worker"], fds=["/dev/null"])
        fd_dir = self.proc / "701" / "fd"
        os.chmod(fd_dir, 0)
        try:
            with self.assertRaisesRegex(helper.HelperError, "cannot read"):
                self.start(amd_gpu_spec())
        finally:
            os.chmod(fd_dir, 0o755)
        self.assertEqual(self.calls, [])

    def test_run_lock_is_tagged_and_survives_exec(self):
        import sys
        import core
        root = str(pathlib.Path(core.__file__).resolve().parents[1])
        code = ("import os, sys\n"
                "sys.path.insert(0, sys.argv[2])\n"
                "from core import helper\n"
                "f = helper._acquire_run_lock(sys.argv[1], 'qwen38-27b')\n"
                "os.execv(sys.executable, [sys.executable, '-c', 'import time; time.sleep(30)', 'exec-marked'])\n")
        child = subprocess.Popen([sys.executable, "-c", code, str(self.run_lock), root])
        try:
            # wait for the child to have EXECed the marker program while still holding the lock
            executed = False
            for _ in range(200):
                cmd = pathlib.Path(f"/proc/{child.pid}/cmdline")
                try:
                    if b"\x00exec-marked" in cmd.read_bytes():
                        executed = True
                        break
                except OSError:
                    pass
                __import__("time").sleep(0.02)
            self.assertTrue(executed, "child never reached the exec'd program")
            self.assertEqual(helper._run_lock_info(self.run_lock), "qwen38-27b")
            self.assertIsNone(helper._run_lock_info(self.run_lock.parent / "absent.lock"))
            self.write_handoff()
            with self.assertRaisesRegex(helper.HelperError, r"already running \(qwen38-27b\)"):
                self.start(amd_gpu_spec(id="other", served_name="other", port=18002))
        finally:
            child.kill()
            child.wait(timeout=5)
        for _ in range(100):
            if helper._run_lock_info(self.run_lock) is None:
                break
            __import__("time").sleep(0.02)
        self.assertIsNone(helper._run_lock_info(self.run_lock))

    def test_start_fails_if_execstart_never_takes_the_run_lock(self):
        self.write_handoff()
        with self.assertRaisesRegex(helper.HelperError, "did not reach its ExecStart"):
            self.start(amd_gpu_spec(), run_wait=0.05, sleep=lambda s: None)
        self.assertEqual(self.calls[-1], ["stop", "raytone-engine@qwen38-27b.service"])
        self.assertFalse((self.run / "instances" / "qwen38-27b.json").exists())

    def test_cpu_engine_run_argv_has_no_device_and_needs_no_handoff(self):
        self.start(amd_cpu_spec())
        argv = helper.run_argv("kokoro-82m", **self.paths)
        self.assertIn("--cpus=4", argv)
        self.assertFalse(any(x.startswith("--device") for x in argv))

    def test_one_gpu_gate_at_a_time(self):
        self.write_handoff()
        with open(self.lock, "a+") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(helper.HelperError, "GPU gate"):
                self.start(amd_gpu_spec())
        self.assertEqual(self.calls, [])

    def test_handoff_file_must_be_root_owned_and_not_group_writable(self):
        self.handoff.write_text(json.dumps({"host": "h", "pci_bdf": "0000:66:00.0", "confirmed_by": "l",
                                            "expires": 5, "gw_drain": True, "strata_stopped": True}))
        self.assertIsNotNone(helper.load_handoff(self.handoff, fstat=root_fstat()))
        self.assertIsNotNone(helper.load_handoff(self.handoff, fstat=root_fstat(mode=0o600)))
        for fstat in (root_fstat(uid=1000), root_fstat(mode=0o664), root_fstat(mode=0o646),
                      root_fstat(kind=stat.S_IFDIR | 0o755)):
            self.assertIsNone(helper.load_handoff(self.handoff, fstat=fstat))
        self.assertIsNone(helper.load_handoff(self.handoff.parent / "missing", fstat=root_fstat()))
        self.handoff.write_text(json.dumps({"host": "h", "expires": 5}))
        self.assertIsNone(helper.load_handoff(self.handoff, fstat=root_fstat()))
        if os.name == "posix":
            link = self.handoff.parent / "link.json"
            link.symlink_to(self.handoff)
            self.assertIsNone(helper.load_handoff(link, fstat=root_fstat()))

    def test_external_gpu_users_scans_argv_and_comm(self):
        self.fake_proc(10, "python3", ["/home/u/.local/share/strata/terminal/1/python3", "-m", "serve.server"])
        self.fake_proc(11, "python3", ["python3", "-m", "strata_control.runtime"])
        self.fake_proc(12, "python3", ["python3", "-m", "unittest"])
        self.fake_proc(13, "gpuworks-agent", ["gpuworks-agent"])
        self.fake_proc(14, "llama-server", ["llama-server", "-m", "/hf/hub/models--x--y/strata-model.gguf"])
        self.fake_proc(15, "python3", ["python3", "/home/u/strata/server.py", "--port", "8080"])
        self.fake_proc(16, "stratagem", ["stratagem-ng", "--serve"])
        self.fake_proc(17, "python3", ["python3", "-c", "import strata"])
        self.fake_proc(18, "gpuworks-agentx", ["gpuworks-agentx"])
        kinds = {u["pid"]: u["kind"] for u in helper.external_gpu_users(self.proc)}
        self.assertEqual(kinds, {10: "strata", 11: "strata", 13: "gpuworks-agent", 15: "strata"})
        with self.assertRaises(helper.HelperError):
            helper.external_gpu_users(self.proc / "missing")

    def test_fd_link_gone_is_skipped_but_unreadable_link_refuses(self):
        self.fake_proc(30, "worker", ["worker"], fds=[str(self.kfd)])

        def vanished(fd):
            os.unlink(fd)              # the descriptor closed between listing and readlink
            raise FileNotFoundError(fd)
        with patch.object(helper.os, "readlink", side_effect=vanished):
            self.assertEqual(helper.device_holders([str(self.kfd)], self.proc), [])
        self.fake_proc(31, "worker2", ["worker2"], fds=[str(self.kfd)])
        with patch.object(helper.os, "readlink", side_effect=FileNotFoundError("boom")):
            with self.assertRaisesRegex(helper.HelperError, "cannot read fd link"):
                helper.device_holders([str(self.kfd)], self.proc)

    def test_device_holders_match_only_the_selected_nodes(self):
        self.fake_proc(20, "strata-host", ["strata-host"], fds=[str(self.kfd), "/dev/null"])
        self.fake_proc(21, "python3", ["python3", "x.py"], fds=["/dev/dri/renderD129"])
        got = helper.device_holders([str(self.kfd), str(self.render)], self.proc)
        self.assertEqual([(h["pid"], h["device"]) for h in got], [(20, str(self.kfd))])

    def test_engine_user_uses_real_supplementary_groups_on_amd(self):
        pw = types.SimpleNamespace(pw_uid=961, pw_gid=961)
        with patch.object(helper.pwd, "getpwnam", return_value=pw), \
                patch.object(helper.os, "getgrouplist", return_value=[961, 987, 983]):
            self.assertEqual(helper._engine_user(self.plat), ((961, 961), (987, 983)))
        groups = {n: types.SimpleNamespace(gr_gid=g) for n, g in (("video", 983), ("render", 987))}
        with patch.object(helper.pwd, "getpwnam", return_value=pw), \
                patch.object(helper.grp, "getgrnam", side_effect=groups.__getitem__):
            self.assertEqual(helper._engine_user(platform_mod.Platform("nvidia", "aarch64", vendor="nvidia")),
                             ((961, 961), (983, 987)))


class AmdLiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        from tests.test_platform import _amd_tree
        self.sys_root, self.dev_root, pci = _amd_tree(self.tmp.name)
        (pci / "gpu_busy_percent").write_text("37\n")
        hwmon = pci / "hwmon" / "hwmon5"
        hwmon.mkdir(parents=True)
        (hwmon / "temp1_input").write_text("46500\n")
        (hwmon / "power1_average").write_text("31250000\n")
        self.plat = amd_platform(self.dev_root / "dri" / "renderD128")
        self.sys = self.sys_root

    def test_amd_readings_are_bound_to_the_selected_pci_function(self):
        got = live._amd_gpu(self.plat, sys_root=self.sys)
        self.assertEqual((got["busy"], got["temperature"], got["watts"]), (37, 46.5, 31.25))
        self.assertEqual((got["vendor"], got["arch_id"], got["pci_bdf"]), ("amd", "gfx1151", "0000:66:00.0"))
        self.assertEqual(got["capacity_source"], "gtt_pool")
        self.assertEqual(got["capacity_total_bytes"], 125019508736)
        self.assertEqual(got["capacity_used_bytes"], 36000000000)
        self.assertEqual(got["vram_total_bytes"], 1073741824)
        self.assertEqual(got["gtt_total_bytes"], 125019508736)

    def test_missing_or_malformed_files_stay_unknown(self):
        hwmon = self.sys / "bus/pci/devices/0000:66:00.0/hwmon/hwmon5"
        (hwmon / "temp1_input").write_text("-5\n")
        (hwmon / "power1_average").write_text("n/a\n")
        (self.sys / "bus/pci/devices/0000:66:00.0/gpu_busy_percent").unlink()
        got = live._amd_gpu(self.plat, sys_root=self.sys)
        for key in ("busy", "temperature", "watts"):
            self.assertNotIn(key, got)
        other = dataclasses.replace(self.plat, pci_bdf="0000:99:00.0")
        self.assertNotIn("busy", live._amd_gpu(other, sys_root=self.sys))
        with patch.object(live, "_amd_gpu", return_value={"capacity_source": None}):
            self.assertIsNone(live.gpu(platform=other))

    def test_gpu_with_platform_dispatches_to_amd_not_nvidia_smi(self):
        with patch.object(live, "_amd_gpu", return_value={"busy": 1, "capacity_source": None}) as amd, \
                patch.object(live.subprocess, "check_output") as nv:
            self.assertEqual(live.gpu(platform=self.plat)["busy"], 1)
            amd.assert_called_once()
            nv.assert_not_called()
        with patch.object(live, "_amd_gpu", return_value={"capacity_source": None}):
            self.assertIsNone(live.gpu(platform=self.plat))
        # certified capacity is a valid reading even when busy/temperature/power are missing
        with patch.object(live, "_amd_gpu", return_value={"capacity_source": "gtt_pool",
                                                           "capacity_total_bytes": 125019508736}):
            self.assertEqual(live.gpu(platform=self.plat)["capacity_source"], "gtt_pool")

    def test_amd_video_sizes_never_auto_opens_768p(self):
        missing = pathlib.Path(self.tmp.name) / "no-nvfancontrol.conf"
        self.assertEqual(live.video_sizes(missing, platform=self.plat), ["480p"])
        uncertified = platform_mod.Platform(platform_mod.PROFILE_UNSUPPORTED, "x86_64", vendor="amd", reason="x")
        self.assertEqual(live.video_sizes(missing, platform=uncertified), ["480p"])
        self.assertEqual(live.video_sizes(missing), ["480p", "768p"])   # legacy hosts unchanged


class AmdCatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = pathlib.Path(self.tmp.name)
        self.amd = self.t / "standard-amd-gfx1151"
        self.amd.mkdir()
        self.policy_on = platform_mod.Policy(True)
        self.policy_off = platform_mod.Policy(False)

    def sign(self, directory, data, key):
        path = directory / (data["id"] + ".json")
        path.write_text(json.dumps(data))
        subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-f", str(key), "-n", "raytone-recipe", str(path)],
                       check=True, capture_output=True)
        return path

    def make_keys(self):
        if not __import__("shutil").which("ssh-keygen"):
            self.skipTest("no ssh-keygen")
        for name in ("a", "b"):
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(self.t / name)], check=True)
        pub = (self.t / "a.pub").read_text().split()
        (self.amd / "system_recipe_signers").write_text(f"recipes@raytone.ai {pub[0]} {pub[1]}\n")

    def amd_recipe(self, base="kokoro-82m", **over):
        data = recipe_data(id=delivery.PROFILE_AMD + "-" + base, platforms=[delivery.PROFILE_AMD],
                           components=[{
                               "role": "tts", "served_name": "kokoro-82m",
                               "model": {"repo": "hexgrad/Kokoro-82M-v1.1-zh", "revision": SHA},
                               "engine": "kokoro", "image": "raytone/scene-cpu-amd64@local",
                               "args": {}, "env": {}}],
                           agents={"default_model": "kokoro-82m"})
        data.update(over)
        return data

    def test_target_list_is_thirteen_ids_and_includes_qwen36(self):
        self.assertEqual(len(delivery.AMD_IDS), 13)
        self.assertEqual(len(delivery.AMD_TARGETS), 13)
        self.assertIn("amd-gfx1151-qwen36-35b", delivery.AMD_IDS)
        self.assertEqual(delivery.AMD_IDS, {f"amd-gfx1151-{x}" for x in delivery.IDS | {"qwen36-35b"}})
        cat = delivery.catalog(delivery.PROFILE_AMD)
        self.assertEqual(cat.directory, delivery.AMD_DIRECTORY)
        self.assertEqual(cat.signer_path, delivery.AMD_DIRECTORY / "system_recipe_signers")
        self.assertEqual(cat.base_id("amd-gfx1151-pi-h3"), "pi-h3")
        self.assertEqual(delivery.catalog().ids, delivery.IDS)
        self.assertEqual(len(delivery.IDS), 12)
        # the Spark delivery IDs are frozen literals, not derived from the scene presets
        self.assertEqual(set().union(*delivery.SCENES.values()), delivery.IDS)
        # stage expectations are explicit, disjoint, and cover all 13
        stages = delivery.STAGES
        flat = [x for ids in stages.values() for x in ids]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat), delivery.AMD_TARGETS)
        self.assertEqual({k: len(v) for k, v in stages.items()}, {"s0": 4, "s2": 5, "s3": 1, "s4": 3})

    def test_dirs_do_not_fall_back_to_spark(self):
        with patch.object(delivery, "AMD_DIRECTORY", self.amd):
            self.assertEqual(recipes.default_dirs(platform=amd_platform(), policy=self.policy_off), [])
            self.assertEqual(recipes.default_dirs(platform=amd_platform(), policy=self.policy_on), [self.amd])
            # an uncertified AMD host is still AMD: no Spark fallback, same policy switch
            uncertified = platform_mod.Platform(platform_mod.PROFILE_UNSUPPORTED, "x86_64", vendor="amd",
                                                reason="KFD node does not uniquely match")
            self.assertTrue(uncertified.is_amd_host)
            self.assertEqual(recipes.default_dirs(platform=uncertified, policy=self.policy_off), [])
            self.assertEqual(recipes.default_dirs(platform=uncertified, policy=self.policy_on), [self.amd])
        # a non-AMD host is unchanged
        self.assertTrue(recipes.default_dirs(self.t / "user", platform=platform_mod.Platform("cpu", "aarch64")))

    def test_missing_amd_catalog_or_closed_opt_in_never_shows_spark(self):
        missing = self.t / "does-not-exist"
        with patch.object(delivery, "AMD_DIRECTORY", missing):
            with self.assertRaisesRegex(recipes.RecipeError, "missing"):
                recipes.available(platform=amd_platform(), policy=self.policy_on)
            self.assertEqual(recipes.available(platform=amd_platform(), policy=self.policy_off), ([], []))

    def test_amd_recipe_validation_and_signer_isolation(self):
        self.make_keys()
        with patch.object(delivery, "AMD_DIRECTORY", self.amd):
            path = self.sign(self.amd, self.amd_recipe(), self.t / "a")
            good, bad = recipes.available([self.amd], platform=amd_platform(), policy=self.policy_on)
            self.assertEqual(([r.id for r in good], bad), (["amd-gfx1151-kokoro-82m"], []))
            # signed by another key than the catalog's signer file: refused
            other = self.amd_recipe("bge-reranker-v2-m3")
            self.sign(self.amd, other, self.t / "b")
            good, bad = recipes.available([self.amd], platform=amd_platform(), policy=self.policy_on)
            self.assertEqual([r.id for r in good], ["amd-gfx1151-kokoro-82m"])
            self.assertEqual(len(bad), 1)
            # a target ID whose recipe declares the Spark platform instead: refused even when signed
            spark_id = self.amd_recipe(platforms=["spark-n1x"])
            spark_id["id"] = "amd-gfx1151-qwen36-35b"
            self.sign(self.amd, spark_id, self.t / "a")
            bad_ids = {pathlib.Path(b["file"]).stem: b["error"] for b in recipes.available(
                [self.amd], platform=amd_platform(), policy=self.policy_on)[1]}
            self.assertIn("must declare platform amd-gfx1151", bad_ids["amd-gfx1151-qwen36-35b"])

    def test_amd_recipe_rules(self):
        self.make_keys()
        with patch.object(delivery, "AMD_DIRECTORY", self.amd):
            cases = {
                "two components": self.amd_recipe(components=[self.amd_recipe()["components"][0],
                                                              {**self.amd_recipe()["components"][0], "served_name": "x"}]),
                "not amd": self.amd_recipe(id="kokoro-82m"),
                "registry image": self.amd_recipe(components=[{**self.amd_recipe()["components"][0],
                                                               "image": f"raytone/scene-cpu-amd64@{DIGEST}"}]),
            }
            for name, data in cases.items():
                with self.subTest(name):
                    (self.amd / (data["id"] + ".json")).unlink(missing_ok=True)
                    (self.amd / (data["id"] + ".json.sig")).unlink(missing_ok=True)
                    self.sign(self.amd, data, self.t / "a")
                    good, bad = recipes.available([self.amd], platform=amd_platform(), policy=self.policy_on)
                    self.assertEqual(good, [], name)
                    self.assertTrue(bad, name)

    def test_trust_root_check_helpers(self):
        self.assertFalse(recipes._root_controlled(self.amd, lstat=root_lstat(is_dir=True, uid=1000)))
        self.assertFalse(recipes._root_controlled(self.amd, lstat=root_lstat(is_dir=True, mode=0o775)))
        self.assertTrue(recipes._root_controlled(self.amd, lstat=root_lstat(is_dir=True, mode=0o755)))
        self.assertFalse(recipes._root_controlled(self.amd / "s", lstat=root_lstat(link=True)))
        self.assertTrue(recipes._root_controlled(self.amd / "s", lstat=root_lstat(mode=0o644)))


class AmdCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = pathlib.Path(self.tmp.name)
        self.hf, self.reg = t / "hf", t / "reg"
        self.reg.mkdir()
        put(self.hf / "hub", "unsloth/Qwen3-0.6B-GGUF", SHA, {"config.json": b"{}"})
        put(self.hf / "hub", "hexgrad/Kokoro-82M-v1.1-zh", SHA, {"config.json": b"{}"})
        self.helper_calls = []
        self.plat = amd_platform()
        self.policy = platform_mod.Policy(True)
        self.env = self.make_env(recipe_dirs=[t / "recipes"])

    def tearDown(self):
        self.tmp.cleanup()

    def make_env(self, **over):
        t = pathlib.Path(self.tmp.name)
        kw = dict(hf_home=self.hf, registry=self.reg, state=t / "state", home=t / "home", current=t / "current",
                  recipe_dirs=[t / "recipes"], platform=self.plat, policy=self.policy,
                  engines={}, inspect_image=lambda ref: platform_mod.ImageInfo(DIGEST, "linux", "amd64"),
                  helper=lambda args, stdin=None: self.helper_calls.append((args, stdin)) or {"ok": True},
                  probe=lambda url: False, ollama=ollama_mod.Ollama("http://127.0.0.1:1"))
        kw.update(over)
        return cli.Env(**kw)

    def run_cli(self, *argv, env=None):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.main(list(argv), env=env or self.env)
        return rc, out.getvalue(), err.getvalue()

    def test_select_image_uses_only_the_amd_record_on_amd(self):
        entries = {"llamacpp": {"image": "raytone/llamacpp@sha256:" + "a" * 64},
                   "llamacpp-amd-gfx1151": {"image": AMD_IMG},
                   "scene-cpu-amd64": {"image": CPU_IMG}}
        self.assertEqual(cli.select_image("llamacpp", platform=self.plat, entries=entries), AMD_IMG)
        self.assertEqual(cli.select_image("scene-cpu", platform=self.plat, entries=entries), CPU_IMG)
        for engine in ("kokoro", "sensevoice", "ppocr", "bge-reranker"):
            self.assertEqual(cli.select_image(engine, platform=self.plat, entries=entries), CPU_IMG, engine)
        self.assertIsNone(cli.select_image("vllm", platform=self.plat, entries=entries))
        self.assertIsNone(cli.select_image("scene-cpu", platform=platform_mod.Platform("cpu", "aarch64"), entries=entries))
        self.assertEqual(cli.select_image("llamacpp", platform=platform_mod.Platform("cpu", "aarch64"), entries=entries),
                         entries["llamacpp"]["image"])
        # an uncertified AMD host still never falls back to the Spark/NVIDIA record
        uncertified = platform_mod.Platform(platform_mod.PROFILE_UNSUPPORTED, "x86_64", vendor="amd", reason="no kfd")
        self.assertEqual(cli.select_image("kokoro", platform=uncertified, entries=entries), CPU_IMG)
        self.assertIsNone(cli.select_image("vllm", platform=uncertified, entries=entries))

    def test_uncertified_amd_host_still_refuses_scenes_and_never_shows_spark(self):
        uncertified = platform_mod.Platform(platform_mod.PROFILE_UNSUPPORTED, "x86_64", vendor="amd", reason="no kfd")
        env = self.make_env(platform=uncertified, recipe_dirs=[pathlib.Path(self.tmp.name) / "none"])
        rc, _, err = self.run_cli("scene", "start", "all", env=env)
        self.assertEqual(rc, 1)
        self.assertIn("not available on the AMD", err)
        rc, out, _ = self.run_cli("recipes", "--json", env=env)
        self.assertEqual((rc, json.loads(out)["scenes"]), (0, []))

    def test_start_on_amd_refuses_without_amd_record_and_uses_it_when_recorded(self):
        rc, _, err = self.run_cli("start", "unsloth/Qwen3-0.6B-GGUF", "--engine", "llamacpp", "--name", "q",
                                  "--arg", "model-file=Qwen3-0.6B-Q4_K_M.gguf")
        self.assertEqual(rc, 1)
        self.assertIn("llamacpp-amd-gfx1151", err)
        self.assertEqual(self.helper_calls, [])
        env = self.make_env(recipe_dirs=[pathlib.Path(self.tmp.name) / "recipes"],
                            engines={"llamacpp": {"image": "raytone/llamacpp@sha256:" + "a" * 64},
                                     "llamacpp-amd-gfx1151": {"image": AMD_IMG}})
        rc, out, err = self.run_cli("start", "unsloth/Qwen3-0.6B-GGUF", "--engine", "llamacpp", "--name", "q",
                                    "--arg", "model-file=Qwen3-0.6B-Q4_K_M.gguf", "--json", env=env)
        self.assertEqual(rc, 0, err)
        [(args, stdin)] = self.helper_calls
        self.assertEqual(args, ["start"])
        self.assertEqual(json.loads(stdin)["image"], AMD_IMG)

    def test_engines_rows_carry_installed_compatible_platform(self):
        d = pathlib.Path(self.tmp.name) / "standard-amd-gfx1151"
        d.mkdir()
        self.addCleanup(lambda: d.exists() and d.rmdir())
        entries = {"llamacpp-amd-gfx1151": {"image": AMD_IMG, "tag": "local"}}
        env = self.make_env(recipe_dirs=[d], engines=entries)
        r = recipes.Recipe("amd-gfx1151-kokoro-82m", "t", "", (delivery.PROFILE_AMD,), 1, 1, "",
                           (recipes.Component("tts", "kokoro-82m", "hexgrad/Kokoro-82M-v1.1-zh", SHA, (), "kokoro",
                                              "raytone/scene-cpu-amd64@local", {}, {}),), "kokoro-82m")
        with patch.object(delivery, "AMD_DIRECTORY", d), patch.object(cli, "_recipes", return_value=([r], [])):
            rows = cli.cmd_engines(env)
        [row] = rows
        self.assertEqual((row["engine"], row["configured"], row["installed"], row["compatible"]),
                         ("scene-cpu-amd64", False, False, None))
        self.assertEqual((row["platform"], row["cpu_arch"]), (delivery.PROFILE_AMD, "amd64"))
        env.engines = {"scene-cpu-amd64": {"image": CPU_IMG}}
        with patch.object(delivery, "AMD_DIRECTORY", d), patch.object(cli, "_recipes", return_value=([r], [])):
            [row] = cli.cmd_engines(env)
        self.assertEqual((row["configured"], row["installed"], row["compatible"], row["reason"]),
                         (True, True, True, ""))
        # unknown when docker cannot be asked; False only on a definite "no such image"
        for exc, installed in ((platform_mod.PlatformError("cannot inspect image x: permission denied"), None),
                               (platform_mod.PlatformError("cannot inspect image x: No such image: x"), False)):
            env.inspect_image = lambda ref, exc=exc: (_ for _ in ()).throw(exc)
            with patch.object(delivery, "AMD_DIRECTORY", d), patch.object(cli, "_recipes", return_value=([r], [])):
                [row] = cli.cmd_engines(env)
            self.assertIs(row["installed"], installed)
            self.assertTrue(row["reason"])

    def test_scene_refuses_on_amd_without_side_effects(self):
        rc, out, err = self.run_cli("scene", "start", "all")
        self.assertEqual(rc, 1)
        self.assertIn("not available on the AMD", err)
        self.assertEqual(self.helper_calls, [])

    def test_recipes_on_amd_report_coverage_and_no_spark_scenes(self):
        rc, out, _ = self.run_cli("recipes", "--json")
        got = json.loads(out)
        self.assertEqual(got["recipes"], [])
        self.assertEqual(got["scenes"], [])
        self.assertEqual(got["platform"]["profile"], delivery.PROFILE_AMD)
        self.assertEqual(got["catalog"]["expected"], sorted(delivery.AMD_IDS))
        self.assertEqual(got["catalog"]["missing"], sorted(delivery.AMD_IDS))
        with patch.object(cli, "_recipes", side_effect=recipes.RecipeError("AMD recipe catalog /x is missing")):
            rc, out, _ = self.run_cli("recipes", "--json")
        got = json.loads(out)
        self.assertIn("missing", got["catalog"]["error"])
        self.assertEqual(got["scenes"], [])

    def test_instances_platform_comes_from_the_image_record(self):
        self.env.engines = {"scene-cpu-amd64": {"image": CPU_IMG}}
        (self.reg / "kokoro.json").write_text(json.dumps(
            {"id": "kokoro-82m", "served_name": "kokoro-82m", "engine": "kokoro", "port": 18010, "image": CPU_IMG}))
        (self.reg / "qwen.json").write_text(json.dumps(
            {"id": "qwen", "served_name": "qwen3.8-27b", "engine": "vllm", "port": 18011,
             "image": "vllm/vllm-openai@sha256:" + "b" * 64}))
        self.env.probe = lambda url: url.startswith("http://127.0.0.1:18010")
        rc, out, _ = self.run_cli("instances", "--json")
        got = {i["id"]: i for i in json.loads(out)}
        self.assertEqual((got["kokoro-82m"]["platform"], got["kokoro-82m"]["cpu_arch"]), (delivery.PROFILE_AMD, "amd64"))
        self.assertEqual((got["kokoro-82m"]["ready"], got["kokoro-82m"]["running"]), (True, True))
        self.assertIsNone(got["qwen"]["platform"])
        self.assertEqual((got["qwen"]["ready"], got["qwen"]["running"]), (False, False))

    def test_default_video_sizes_and_stats_follow_the_amd_platform(self):
        self.assertEqual(self.env.video_sizes(), ["480p"])
        with patch.object(live, "_amd_gpu", return_value={"capacity_source": None}):
            self.assertIsNone(self.env.gpu())      # capacity alone is not a GPU reading
        with patch.object(live, "_amd_gpu", return_value={"busy": 4, "capacity_source": None}):
            self.assertEqual(self.env.gpu()["busy"], 4)


if __name__ == "__main__":
    unittest.main()
