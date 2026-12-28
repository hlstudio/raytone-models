"""Platform detection and policy gates for engine containers.

NVIDIA hosts keep the historical NVIDIA CDI path unchanged.  An AMD Strix Halo
(Ryzen AI Max+ 395, gfx1151) host is recognised only when the PCI function,
its single render node and its KFD topology node all agree; anything ambiguous
is refused rather than treated as NVIDIA.  The AMD opt-in lives in a root-owned
file (/etc/raytone-models/platform.json, {"amd_gfx1151": true}) so a user
environment cannot grant itself the device.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import platform as platform_mod
import re
import stat
import subprocess

PROFILE_NVIDIA = "nvidia"
PROFILE_AMD = "amd-gfx1151"
PROFILE_CPU = "cpu"
PROFILE_UNSUPPORTED = "unsupported"

AMD_VENDOR_ID = "0x1002"
AMD_STRIX_HALO_DEVICE = "0x1586"
AMD_VENDOR_NUMERIC = 0x1002
AMD_DEVICE_NUMERIC = 0x1586
AMD_GFX1151_TARGET = 110501
AMD_ARCH = "gfx1151"
NVIDIA_VENDOR_ID = "0x10de"

POLICY_PATH = pathlib.Path("/etc/raytone-models/platform.json")

_BDF_RE = re.compile(r"^([0-9a-fA-F]{4}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])$")
_RENDER_RE = re.compile(r"^renderD(\d+)$")
_ARCH_NAMES = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}


class PlatformError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class Platform:
    profile: str
    cpu_arch: str
    vendor: str = None
    arch_id: str = None
    pci_bdf: str = None
    render_node: str = None
    driver: str = None
    reason: str = ""

    @property
    def is_amd(self):
        return self.profile == PROFILE_AMD

    def to_json(self):
        return {k: getattr(self, k) for k in
                ("profile", "cpu_arch", "vendor", "arch_id", "pci_bdf", "render_node", "driver", "reason")}


@dataclasses.dataclass(frozen=True)
class Policy:
    amd_enabled: bool = False


@dataclasses.dataclass(frozen=True)
class ImageInfo:
    image_id: str = None
    os: str = None
    architecture: str = None


def _read(path):
    try:
        return pathlib.Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_int(path):
    text = _read(path)
    if text is None:
        return None
    try:
        return int(text, 0)
    except ValueError:
        return None


def _driver_name(pci_dir):
    link = pci_dir / "driver"
    try:
        return link.resolve().name or None
    except OSError:
        try:
            return os.readlink(link).rstrip("/").split("/")[-1] or None
        except OSError:
            return None


def _kfd_nodes(sys_root):
    out = []
    nodes = sys_root / "class" / "kfd" / "kfd" / "topology" / "nodes"
    try:
        entries = sorted(nodes.iterdir(), key=lambda p: p.name)
    except OSError:
        return out
    for node in entries:
        props = {}
        text = _read(node / "properties")
        if text is None:
            continue
        for line in text.splitlines():
            key, _, value = line.partition(" ")
            if key and value:
                try:
                    props[key] = int(value.strip(), 0)
                except ValueError:
                    props[key] = value.strip()
        banks = []
        try:
            for bank in sorted((node / "mem_banks").iterdir()):
                bank_props = {}
                btext = _read(bank / "properties")
                if btext:
                    for line in btext.splitlines():
                        key, _, value = line.partition(" ")
                        if key and value:
                            try:
                                bank_props[key] = int(value.strip(), 0)
                            except ValueError:
                                bank_props[key] = value.strip()
                banks.append(bank_props)
        except OSError:
            pass
        out.append({"node": node.name, "props": props, "banks": banks})
    return out


def _machine_arch(machine=None):
    text = (machine or platform_mod.machine() or "").lower()
    return text


def detect(*, sys_root="/sys", dev_root="/dev", machine=None) -> Platform:
    """Identify the GPU platform of this host from sysfs/dev nodes alone."""
    sys_root = pathlib.Path(sys_root)
    dev_root = pathlib.Path(dev_root)
    arch = _machine_arch(machine)
    devices_dir = sys_root / "bus" / "pci" / "devices"
    try:
        pci_dirs = sorted(devices_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        pci_dirs = []
    pci = []
    for d in pci_dirs:
        pci.append((d, (_read(d / "vendor") or "").lower(), (_read(d / "device") or "").lower()))
    nvidia = [d for d, vendor, _ in pci if vendor == NVIDIA_VENDOR_ID]
    amd_strix = [d for d, vendor, device in pci
                 if vendor == AMD_VENDOR_ID and device == AMD_STRIX_HALO_DEVICE]
    amd_other = [d for d, vendor, _ in pci if vendor == AMD_VENDOR_ID and d not in amd_strix]

    if arch not in ("x86_64", "amd64"):
        if nvidia:
            return Platform(PROFILE_NVIDIA, arch, vendor="nvidia", driver=_driver_name(nvidia[0]))
        return Platform(PROFILE_CPU, arch, reason="gpu platform not certified for %s" % (arch or "unknown"))

    if amd_strix:
        if len(amd_strix) > 1:
            return Platform(PROFILE_UNSUPPORTED, arch, reason="more than one Strix Halo display device")
        pci_dir = amd_strix[0]
        bdf = pci_dir.name
        m = _BDF_RE.fullmatch(bdf)
        if not m:
            return Platform(PROFILE_UNSUPPORTED, arch, reason="unexpected PCI name %r" % bdf)
        driver = _driver_name(pci_dir)
        if driver != "amdgpu":
            return Platform(PROFILE_UNSUPPORTED, arch, reason="Strix Halo is not bound to amdgpu (%s)" % driver)
        try:
            pci_real = os.path.realpath(pci_dir)
        except OSError:
            pci_real = None
        renders = []
        drm = sys_root / "class" / "drm"
        try:
            entries = sorted(drm.iterdir(), key=lambda p: p.name)
        except OSError:
            entries = []
        for entry in entries:
            if not _RENDER_RE.match(entry.name):
                continue
            try:
                dev_real = os.path.realpath(entry / "device")
            except OSError:
                continue
            if pci_real and dev_real == pci_real:
                renders.append(entry.name)
        if len(renders) != 1:
            return Platform(PROFILE_UNSUPPORTED, arch,
                            reason="expected one render node for %s, found %d" % (bdf, len(renders)))
        render_name = renders[0]
        render_node = str(dev_root / "dri" / render_name)
        if not (dev_root / "kfd").exists():
            return Platform(PROFILE_UNSUPPORTED, arch, reason="/dev/kfd is missing")
        if not pathlib.Path(render_node).exists():
            return Platform(PROFILE_UNSUPPORTED, arch, reason="%s is missing" % render_node)
        minor = int(_RENDER_RE.match(render_name).group(1))
        domain = int(m.group(1), 16)
        location = (int(m.group(2), 16) << 8) | int(m.group(3), 16)
        nodes = [n for n in _kfd_nodes(sys_root)
                 if n["props"].get("vendor_id") == AMD_VENDOR_NUMERIC
                 and n["props"].get("device_id") == AMD_DEVICE_NUMERIC
                 and n["props"].get("domain") == domain
                 and n["props"].get("location_id") == location
                 and n["props"].get("drm_render_minor") == minor]
        if len(nodes) != 1:
            return Platform(PROFILE_UNSUPPORTED, arch,
                            reason="KFD node does not uniquely match %s/renderD%d" % (bdf, minor))
        if nodes[0]["props"].get("gfx_target_version") != AMD_GFX1151_TARGET:
            return Platform(PROFILE_UNSUPPORTED, arch,
                            reason="unsupported gfx target %r" % nodes[0]["props"].get("gfx_target_version"))
        return Platform(PROFILE_AMD, arch, vendor="amd", arch_id=AMD_ARCH, pci_bdf=bdf,
                        render_node=render_node, driver=driver)
    if amd_other:
        return Platform(PROFILE_UNSUPPORTED, arch, vendor="amd",
                        reason="AMD display device %s is not certified" % amd_other[0].name)
    if nvidia:
        return Platform(PROFILE_NVIDIA, arch, vendor="nvidia", driver=_driver_name(nvidia[0]))
    return Platform(PROFILE_CPU, arch)


def capacity(platform: Platform, *, sys_root="/sys") -> dict:
    """Certified GPU memory accounting for the selected device.

    For gfx1151 the unified pool is reported as the GTT pool only when the KFD
    node agrees with the PCI device and the render minor (local_mem_size 0, a
    single public bank equal to mem_info_gtt_total).  Otherwise capacity stays
    unknown; host RAM is never substituted.
    """
    out = {"capacity_source": None, "capacity_total_bytes": None, "capacity_used_bytes": None,
           "gtt_total_bytes": None, "gtt_used_bytes": None,
           "vram_total_bytes": None, "vram_used_bytes": None}
    if platform is None or platform.profile != PROFILE_AMD or not platform.pci_bdf:
        return out
    sys_root = pathlib.Path(sys_root)
    pci_dir = sys_root / "bus" / "pci" / "devices" / platform.pci_bdf
    gtt_total = _read_int(pci_dir / "mem_info_gtt_total")
    gtt_used = _read_int(pci_dir / "mem_info_gtt_used")
    vram_total = _read_int(pci_dir / "mem_info_vram_total")
    vram_used = _read_int(pci_dir / "mem_info_vram_used")
    out.update(gtt_total_bytes=gtt_total, gtt_used_bytes=gtt_used,
               vram_total_bytes=vram_total, vram_used_bytes=vram_used)
    m = _BDF_RE.fullmatch(platform.pci_bdf)
    if not m or not platform.render_node:
        return out
    rm = _RENDER_RE.match(pathlib.Path(platform.render_node).name)
    if not rm:
        return out
    minor = int(rm.group(1))
    domain = int(m.group(1), 16)
    location = (int(m.group(2), 16) << 8) | int(m.group(3), 16)
    nodes = [n for n in _kfd_nodes(sys_root)
             if n["props"].get("vendor_id") == AMD_VENDOR_NUMERIC
             and n["props"].get("device_id") == AMD_DEVICE_NUMERIC
             and n["props"].get("domain") == domain
             and n["props"].get("location_id") == location
             and n["props"].get("drm_render_minor") == minor]
    if len(nodes) != 1 or gtt_total is None or gtt_used is None:
        return out
    props = nodes[0]["props"]
    banks = nodes[0]["banks"]
    if (props.get("gfx_target_version") != AMD_GFX1151_TARGET
            or props.get("local_mem_size") != 0
            or props.get("mem_banks_count") != 1 or len(banks) != 1
            or banks[0].get("size_in_bytes") != gtt_total):
        return out
    if gtt_total <= 0 or gtt_used < 0 or gtt_used > gtt_total:
        return out
    out.update(capacity_source="gtt_pool", capacity_total_bytes=gtt_total, capacity_used_bytes=gtt_used)
    return out


def load_policy(path=POLICY_PATH, *, lstat=os.lstat) -> Policy:
    """Root-owned opt-in file; missing, malformed, symlinked or writable by the
    user's group/others all mean AMD is disabled."""
    p = pathlib.Path(path)
    try:
        st = lstat(p)
    except OSError:
        return Policy()
    if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022:
        return Policy()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Policy()
    if not isinstance(data, dict):
        return Policy()
    return Policy(amd_enabled=data.get("amd_gfx1151") is True)


def _arch_ok(host_arch, image_arch):
    want = _ARCH_NAMES.get((host_arch or "").lower())
    return bool(want) and (image_arch or "").lower() == want


def arch_name(host_arch):
    """The docker/Oci name of a host CPU architecture, or None when unknown."""
    return _ARCH_NAMES.get((host_arch or "").lower())


def image_compatible(platform, image_info) -> bool:
    """A linux image of this host's CPU architecture can run here."""
    return bool(image_info is not None and platform is not None
                and image_info.os == "linux" and _arch_ok(platform.cpu_arch, image_info.architecture))


def inspect_image(ref, *, runner=subprocess.run, timeout=5.0) -> ImageInfo:
    """Ask the local docker daemon what an image ID is: linux/amd64 is certified for gfx1151.

    Any failure (no permission, no such image, no daemon) is an error, never treated as absent
    and never followed by a pull.
    """
    try:
        r = runner(["docker", "image", "inspect", "--format", "{{.Id}} {{.Os}} {{.Architecture}}", ref],
                   capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        raise PlatformError(f"cannot inspect image {ref}: {e}") from None
    if r.returncode:
        detail = (r.stderr or "").strip().splitlines()
        raise PlatformError(f"cannot inspect image {ref}: {detail[-1] if detail else r.returncode}")
    fields = (r.stdout or "").strip().split()
    if len(fields) != 3 or not fields[0].startswith("sha256:"):
        raise PlatformError(f"unexpected docker inspect output for {ref}")
    return ImageInfo(fields[0], fields[1], fields[2])


def _can_access(path, uid, gid, groups):
    try:
        st = os.stat(path)
    except OSError:
        return False
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o006 == 0o006:
        return True
    if st.st_uid == uid and mode & 0o600 == 0o600:
        return True
    gids = {gid, *groups}
    if st.st_gid in gids and mode & 0o060 == 0o060:
        return True
    return False


def authorize(spec, *, platform: Platform, policy: Policy, image_info: ImageInfo = None,
              user=None, groups=(), kfd_node="/dev/kfd") -> None:
    """Gate a GPU (or CPU) engine start on the trusted platform facts.

    * CPU engines never receive a device and only need an image of this host's
      architecture.
    * NVIDIA hosts keep their historical behaviour (no new gate here).
    * AMD GPU engines require the opt-in policy, a certified gfx1151 platform,
      a linux/amd64 image and a user that can open /dev/kfd and the render node.
    """
    from . import spec as spec_mod  # local import: spec imports nothing from platform
    engine = spec.engine
    arch = platform.cpu_arch if platform is not None else None
    # The opt-in covers every AMD delivery, CPU engines included: a gfx1151 host with AMD
    # disabled runs nothing from the AMD catalog, and cannot borrow the Spark catalog either.
    if platform is not None and platform.profile == PROFILE_AMD and not policy.amd_enabled:
        raise PlatformError("AMD GPU engines are disabled; enable amd_gfx1151 in /etc/raytone-models/platform.json")
    if engine in spec_mod.SCENE_CPU:
        if image_info is not None and not (image_info.os == "linux" and _arch_ok(arch, image_info.architecture)):
            raise PlatformError("image %s is %s/%s, not linux/%s"
                                % (image_info.image_id or "?", image_info.os, image_info.architecture,
                                   _ARCH_NAMES.get((arch or "").lower(), arch)))
        return
    if platform is None:
        raise PlatformError("a trusted platform is required to start a GPU engine")
    if platform.profile == PROFILE_NVIDIA:
        return
    if platform.profile != PROFILE_AMD:
        raise PlatformError("GPU engines are not supported on this platform (%s%s)"
                            % (platform.profile, (": " + platform.reason) if platform.reason else ""))
    if not platform.vendor == "amd" or platform.arch_id != AMD_ARCH or not platform.render_node:
        raise PlatformError("AMD platform is not certified: %s" % (platform.reason or "missing identity"))
    if image_info is not None:
        if image_info.os != "linux" or not _arch_ok(arch, image_info.architecture):
            raise PlatformError("image %s is %s/%s, not linux/amd64"
                                % (image_info.image_id or "?", image_info.os, image_info.architecture))
    if user is None:
        raise PlatformError("engine user is required to check device access")
    uid, gid = user
    if not _can_access(kfd_node, uid, gid, tuple(groups or ())):
        raise PlatformError("engine user %d:%d cannot access %s" % (uid, gid, kfd_node))
    if not _can_access(platform.render_node, uid, gid, tuple(groups or ())):
        raise PlatformError("engine user %d:%d cannot access %s" % (uid, gid, platform.render_node))
