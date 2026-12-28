"""The privileged helper, the only part of Raytone Models that runs as root.

    raytone-models-helper start      (spec JSON on stdin)  register the instance, start its unit
    raytone-models-helper start-workspace                   start the local RaytoneOS cluster
    raytone-models-helper stop-workspace --confirm          stop the local cluster and its containers
    raytone-models-helper stop ID                           stop the unit, unregister
    raytone-models-helper run ID                            the unit's ExecStart: exec the docker run
    raytone-models-helper unregister ID                     the unit's ExecStopPost

Users reach it through pkexec (polkit action org.raytone.models.manage), which clears the
environment; the paths below are fixed here, never taken from arguments or the environment.
Engine requests must pass spec.load(), re-checked at every step, with the model resolved
inside the store: a user who can start engines cannot turn that into root on the host.
"""
import argparse
import contextlib
import dataclasses
import fcntl
import grp
import json
import os
import pathlib
import pwd
import re
import socket
import stat
import subprocess
import sys
import syslog
import tempfile
import time

from . import console, engines, platform as platform_mod, spec as spec_mod, workspace

CONFIG = pathlib.Path("/etc/raytone-models/helper.json")   # {"store": "/home/USER/.local/share/raytone/hf"}
LOCAL_ENGINES = pathlib.Path("/etc/raytone-models/engines.json")   # written by build-engine, as root
RUN_DIR = pathlib.Path("/run/raytone-models")
CACHE = pathlib.Path("/var/cache/raytone-models")
ENGINE_USER = "raytone-engine"                 # created by the package (sysusers.d)
ENGINE_GROUPS = ("video", "render")            # /dev/nvmap and /dev/dri on the Thor
STORE_ROOT = "/var/lib/raytone-models/"
# AMD gfx1151: the handoff window and the two-lock host protocol.  gpu.lock serialises the
# check -> register -> start step; gpu-run.lock is taken by the unit's ExecStart (run_argv) and
# inherited by the docker run process, so it is held for the engine's whole life.  start() does
# not release gpu.lock until ExecStart has taken gpu-run.lock.  The locks order raytone-models'
# own operations only; they cannot constrain an external scheduler.
HANDOFF_PATH = pathlib.Path("/etc/raytone-models/gpu-handoff.json")
GPU_LOCK = pathlib.Path("/run/raytone-models/gpu.lock")
GPU_RUN_LOCK = pathlib.Path("/run/raytone-models/gpu-run.lock")


class HelperError(RuntimeError):
    pass


def _systemctl(args):
    subprocess.run(["systemctl", *args], check=True)


def _engine_user(platform=None):
    pw = pwd.getpwnam(ENGINE_USER)
    if platform is not None and platform.is_amd_host:
        # Use the account's real supplementary groups (os.getgrouplist), not fixed group names:
        # an AMD host that does not run Steam/Thor services may have no video/render groups at
        # all, and a 0660 render node must still be granted through the group that owns it.
        try:
            gids = tuple(g for g in os.getgrouplist(ENGINE_USER, pw.pw_gid) if g != pw.pw_gid)
        except OSError:
            gids = ()
        return (pw.pw_uid, pw.pw_gid), gids
    groups = tuple(g.gr_gid for g in (grp.getgrnam(n) for n in ENGINE_GROUPS))
    return (pw.pw_uid, pw.pw_gid), groups


def local_engines(path=LOCAL_ENGINES, *, opener=os.open, fstat=os.fstat):
    """repo -> the engines.json record build-engine wrote, from a root-owned file nobody else can
    write (one open file description: the checked inode is the parsed one)."""
    data = platform_mod.read_root_json(path, opener=opener, fstat=fstat)
    if not data:
        return {}
    out = {}
    for e in data.values():
        if isinstance(e, dict) and spec_mod.is_local(e.get("image")):
            out[e["image"].split("@", 1)[0]] = e
    return out


def local_images(path=LOCAL_ENGINES, *, opener=os.open, fstat=os.fstat):
    """image repository -> the image build-engine recorded."""
    return {repo: e["image"] for repo, e in local_engines(path, opener=opener, fstat=fstat).items()}


def _check_image(s, local_images, *, platform=None, inspect=None, entries=None):
    # a local engine runs by its bare image ID: only the ID built and recorded here may run
    if spec_mod.is_local(s.image) and local_images().get(s.image.split("@", 1)[0]) != s.image:
        raise HelperError(f"{s.image} is not the image built on this machine (raytone-models-build-engine)")
    if platform is not None and platform.is_amd_host:
        # AMD runs only images built and recorded on this machine, and the record must say it was
        # built for this delivery; docker inspect then proves the exact image ID, linux/amd64 and
        # an environment that inherits no NVIDIA/CUDA/HIP/ROCR visibility or arch spoof variable.
        if not spec_mod.is_local(s.image):
            raise HelperError(f"{s.image}: AMD engines must be images built and recorded on this machine")
        repo = s.image.split("@", 1)[0]
        entries = (entries or (lambda: {}))()
        record = entries.get(repo)
        if not isinstance(record, dict) or record.get("image") != s.image:
            raise HelperError(f"{s.image}: no platform build record in {LOCAL_ENGINES}")
        if record.get("platform") != platform_mod.PROFILE_AMD:
            raise HelperError(f"{s.image}: build record is for {record.get('platform')!r}, "
                              f"not {platform_mod.PROFILE_AMD}")
        if platform_mod.arch_name(record.get("cpu_arch")) != "amd64":
            raise HelperError(f"{s.image}: build record cpu_arch {record.get('cpu_arch')!r} is not amd64")
        image_id = s.image.split("@", 1)[1]
        inspect = inspect or platform_mod.inspect_image
        try:
            info = inspect(image_id)
        except platform_mod.PlatformError as e:
            raise HelperError(str(e)) from None
        if info.image_id != image_id:
            raise HelperError(f"{image_id}: docker reports {info.image_id}")
        if info.os != "linux" or info.architecture != "amd64":
            raise HelperError(f"{image_id} is {info.os}/{info.architecture}, not linux/amd64")
        bad = platform_mod.forbidden_image_env(info.env)
        if bad:
            raise HelperError(f"{image_id} inherits forbidden environment: {', '.join(bad)}")
        return info
    return None


@dataclasses.dataclass(frozen=True)
class Handoff:
    host: str
    pci_bdf: str
    confirmed_by: str
    expires: int
    gw_drain: bool
    strata_stopped: bool


def load_handoff(path=HANDOFF_PATH, *, opener=os.open, fstat=os.fstat):
    """The GPU handoff window: a root-owned JSON record naming this host, its PCI function, who
    confirmed the window and until when (epoch seconds), and that the confirmer also drained the
    gpuworks agent and stopped Strata for that window.  Anything else means no window."""
    data = platform_mod.read_root_json(path, opener=opener, fstat=fstat)
    if not data:
        return None
    host, bdf = data.get("host"), data.get("pci_bdf")
    by, expires = data.get("confirmed_by"), data.get("expires")
    if not (isinstance(host, str) and host and isinstance(bdf, str) and bdf
            and isinstance(by, str) and by.strip()
            and isinstance(expires, int) and not isinstance(expires, bool)):
        return None
    return Handoff(host, bdf, by.strip(), expires,
                   data.get("gw_drain") is True, data.get("strata_stopped") is True)


def _proc_identity(pid_dir):
    """(comm, argv tokens) of a live process, or None when it exited or has an empty cmdline
    (kernel threads, zombies).  A process that still exists but whose cmdline or comm cannot be
    read makes the scan inconclusive: raise, never skip."""
    try:
        raw = (pid_dir / "cmdline").read_bytes()
    except FileNotFoundError:
        if pid_dir.exists():
            raise HelperError(f"cannot read {pid_dir}/cmdline to verify external GPU work") from None
        return None
    except OSError as e:
        raise HelperError(f"cannot read {pid_dir}/cmdline to verify external GPU work: {e}") from None
    tokens = [t.decode("utf-8", "replace") for t in raw.split(b"\0") if t]
    if not tokens:
        return None
    try:
        comm = (pid_dir / "comm").read_text(errors="replace").strip()
    except FileNotFoundError:
        if pid_dir.exists():
            raise HelperError(f"cannot read {pid_dir}/comm to verify external GPU work") from None
        return None
    except OSError as e:
        raise HelperError(f"cannot read {pid_dir}/comm to verify external GPU work: {e}") from None
    return comm, tokens


_INTERPRETERS = ("python", "pypy", "node", "bash", "sh", "dash", "zsh", "perl", "ruby")


def _name_kind(name):
    """The external GPU manager a binary/comm name belongs to, or None.

    Exact names or a name followed by a separator only: 'strata' and 'strata-*'/'strata_*' match,
    'stratagem' does not; 'gpuworks-agent' and 'gpuworks-agent-*' match, nothing else does."""
    low = os.path.basename((name or "").strip().lower())
    if low == "strata" or low.startswith(("strata-", "strata_", "strata.")):
        return "strata"
    if low == "gpuworks-agent" or low.startswith("gpuworks-agent-"):
        return "gpuworks-agent"
    return None


def _path_kind(path):
    """strata checkouts are named by their directory component; gpuworks-agent by its basename."""
    low = (path or "").lower()
    parts = [p for p in low.replace("\\", "/").split("/") if p]
    if "strata" in parts:
        return "strata"
    return _name_kind(parts[-1] if parts else "")


def _gpu_work_kind(comm, tokens):
    """strata / gpuworks-agent from the process name and the interpreter's first program
    argument (script path or `-m module`).  Data arguments (model paths and the like) are never
    inspected, so a model file named strata* is not a match."""
    for name in (comm, tokens[0]):
        kind = _name_kind(name) or _path_kind(tokens[0] if name == tokens[0] else "")
        if kind:
            return kind
    base0 = os.path.basename(tokens[0].lower())
    if any(base0.startswith(x) for x in _INTERPRETERS):
        rest = tokens[1:4]
        i = 0
        while i < len(rest) and rest[i].startswith("-") and rest[i] != "-m":
            if rest[i] in ("-c", "-e"):
                return None            # inline code: no script/module to identify
            i += 1
        if i < len(rest):
            if rest[i] == "-m" and i + 1 < len(rest):
                module = rest[i + 1].lower().split(".")[0]
                if module in ("strata", "strata_control", "gpuworks", "gpuworks_agent"):
                    return "strata" if module.startswith("strata") else "gpuworks-agent"
            elif not rest[i].startswith("-"):
                return _path_kind(rest[i])
    return None


def external_gpu_users(proc_root="/proc", *, exclude=()):
    """Processes outside raytone-models that may hold or schedule the GPU: the Strata server
    (which has no knowledge of rm) and the gpuworks agent (which may be placing work here).
    A running agent is a fail-closed signal; its absence is not a handoff.  An unreadable proc
    root is an error: the caller must refuse rather than assume the GPU is free."""
    proc_root = pathlib.Path(proc_root)
    skip = {os.getpid(), *exclude}
    try:
        entries = sorted(proc_root.iterdir(), key=lambda p: p.name)
    except OSError as e:
        raise HelperError(f"cannot inspect {proc_root} to verify external GPU work: {e}") from None
    out = []
    for d in entries:
        if not d.name.isdigit() or int(d.name) in skip:
            continue
        ident = _proc_identity(d)
        if ident is None:
            continue
        kind = _gpu_work_kind(*ident)
        if kind:
            out.append({"pid": int(d.name), "kind": kind, "comm": ident[0]})
    return out


def device_holders(devices, proc_root="/proc", *, exclude=()):
    """Processes that have one of the selected device nodes open.  Running as root the helper can
    read every /proc/<pid>/fd; a process whose fd table cannot be read (and that has not simply
    exited) makes the scan inconclusive: raise instead of assuming no one holds the device."""
    targets = {str(d) for d in devices if d}
    proc_root = pathlib.Path(proc_root)
    skip = {os.getpid(), *exclude}
    try:
        entries = list(proc_root.iterdir())
    except OSError as e:
        raise HelperError(f"cannot inspect {proc_root} to verify device holders: {e}") from None
    out = []
    for d in entries:
        if not d.name.isdigit() or int(d.name) in skip:
            continue
        fd_dir = d / "fd"
        try:
            fds = list(fd_dir.iterdir())
        except FileNotFoundError:
            if d.exists():
                raise HelperError(f"cannot read {fd_dir} to verify device holders") from None
            continue                       # the process exited during the scan
        except PermissionError:
            raise HelperError(f"cannot read {fd_dir} to verify device holders") from None
        except OSError:
            if d.exists():
                raise HelperError(f"cannot read {fd_dir} to verify device holders") from None
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except FileNotFoundError:
                # Only the link ITSELF disappearing (lstat ENOENT, never following the link)
                # proves the descriptor was closed meanwhile; a link that still exists but
                # cannot be read makes the scan inconclusive.
                try:
                    os.lstat(fd)
                except FileNotFoundError:
                    continue
                except OSError as e:
                    raise HelperError(f"cannot read fd link {fd} to verify device holders: {e}") from None
                raise HelperError(f"cannot read fd link {fd} to verify device holders") from None
            except OSError as e:
                if d.exists():
                    raise HelperError(f"cannot read fd link {fd} to verify device holders: {e}") from None
                continue
            if target in targets:
                try:
                    comm = (d / "comm").read_text(errors="replace").strip()
                except OSError:
                    comm = ""
                out.append({"pid": int(d.name), "kind": "device", "device": target, "comm": comm})
                break
    return out


def _check_gpu_window(platform, *, handoff_path=HANDOFF_PATH, hostname=None, now=None, proc_root="/proc",
                      handoff_opener=os.open, handoff_fstat=os.fstat, kfd_node="/dev/kfd"):
    handoff = load_handoff(handoff_path, opener=handoff_opener, fstat=handoff_fstat)
    host = socket.gethostname() if hostname is None else hostname
    now = time.time() if now is None else now
    if handoff is None:
        raise HelperError(f"no valid GPU handoff record at {handoff_path} "
                          "(root-owned JSON: host, pci_bdf, confirmed_by, expires, gw_drain, strata_stopped)")
    if handoff.host != host:
        raise HelperError(f"GPU handoff record is for {handoff.host}, not {host}")
    if handoff.pci_bdf != platform.pci_bdf:
        raise HelperError(f"GPU handoff record is for {handoff.pci_bdf}, not {platform.pci_bdf}")
    if handoff.expires <= now:
        raise HelperError("the GPU handoff record has expired")
    if not handoff.gw_drain:
        raise HelperError("the GPU handoff record does not confirm the gpuworks agent was drained")
    if not handoff.strata_stopped:
        raise HelperError("the GPU handoff record does not confirm Strata was stopped")
    users = external_gpu_users(proc_root)
    if users:
        raise HelperError("external GPU work is running: "
                          + ", ".join(f"{u['kind']} pid {u['pid']}" for u in users))
    holders = device_holders([kfd_node, platform.render_node], proc_root)
    if holders:
        raise HelperError("the GPU device is held by: "
                          + ", ".join(f"{h['comm'] or '?'} pid {h['pid']} ({h['device']})" for h in holders))


@contextlib.contextmanager
def gpu_lock(path=GPU_LOCK):
    """One raytone-models GPU check -> register -> start at a time on this host."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise HelperError("another raytone-models operation is using the GPU gate") from None
        yield f


def _handshake_path(run_lock_path):
    return pathlib.Path(str(run_lock_path) + ".handshake")


def _handshake(path):
    """Short critical section shared by run_argv (flock run lock + write its id label) and
    start()/observers (test the run lock + read the label).  Without it an observer could see
    a lock just taken by B while the label file still says A, or the reverse.  It is never held
    while waiting for another lock, so it cannot deadlock with gpu.lock."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return open(p, "a+")


@contextlib.contextmanager
def _handshake_locked(run_lock_path):
    with _handshake(_handshake_path(run_lock_path)) as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _run_lock_info(path):
    """None when the run lock is free, else the instance id recorded in it (or "unknown").
    The flock test and the label read happen under the handshake lock of the lock path."""
    p = pathlib.Path(path)
    with _handshake_locked(p):
        if not p.exists():
            return None
        with open(p, "a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass                       # held: read who holds it
            else:
                fcntl.flock(f, fcntl.LOCK_UN)
                return None
        try:
            return p.read_text(encoding="utf-8", errors="replace").strip() or "unknown"
        except OSError:
            return "unknown"


def _acquire_run_lock(path, instance_id):
    """Take gpu-run.lock for the life of this process (kept inheritable across execvp) and write
    the instance id into it, so a waiting start() knows which ExecStart took the lock.  Lock and
    label are one atomic step under the handshake lock."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _handshake_locked(p):
        f = open(p, "a+")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            raise HelperError("a raytone-models GPU engine is already running") from None
        try:
            f.seek(0)
            f.truncate()
            f.write(instance_id)
            f.flush()
        except OSError:
            f.close()
            raise
        os.set_inheritable(f.fileno(), True)
    return f


def _registry(run_dir):
    return pathlib.Path(run_dir) / "instances"


def _load(text):
    try:
        return spec_mod.load(json.loads(text))
    except (ValueError, spec_mod.SpecError) as e:
        raise HelperError(f"spec refused: {e}") from None


def _check_model(s, store):
    hub = pathlib.Path(store, "hub").resolve()
    snap = (hub / s.model).resolve()
    if not snap.is_dir() or hub not in snap.parents:
        raise HelperError(f"{s.model} is not a snapshot in the store")


def _registered(run_dir):
    out = {}
    for f in _registry(run_dir).glob("*.json"):
        try:
            out[f.stem] = spec_mod.load(json.loads(f.read_text()))
        except (OSError, ValueError, spec_mod.SpecError):
            continue
    return out


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _amd_gpu_engine(s, plat):
    return plat is not None and plat.is_amd and s.engine not in spec_mod.SCENE_CPU


def start(text, *, store, run_dir=RUN_DIR, cache=CACHE, systemctl=_systemctl, engine_user=_engine_user, chown=os.chown,
          local_images=local_images, local_entries=local_engines, platform_probe=platform_mod.detect,
          policy_loader=platform_mod.load_policy, inspect=None, handoff_path=HANDOFF_PATH, lock_path=GPU_LOCK,
          run_lock_path=GPU_RUN_LOCK, handoff_opener=os.open, handoff_fstat=os.fstat,
          hostname=None, now=None, proc_root="/proc", kfd_node="/dev/kfd", run_wait=20.0, sleep=time.sleep):
    s = _load(text)
    plat = platform_probe()
    policy = policy_loader()
    _check_model(s, store)
    info = _check_image(s, local_images, platform=plat, inspect=inspect, entries=local_entries)
    amd_gpu = _amd_gpu_engine(s, plat)
    replacing = None
    with contextlib.ExitStack() as stack:
        if amd_gpu:
            stack.enter_context(gpu_lock(lock_path))
            holder = _run_lock_info(run_lock_path)
            if holder is not None:
                if holder != s.id:
                    raise HelperError(f"a raytone-models GPU engine is already running ({holder})")
                # the same instance may be replaced: a running same-id engine is stopped first
                replacing = holder
        user, groups = engine_user(plat) if (plat is not None and plat.is_amd_host) else engine_user()
        try:
            platform_mod.authorize(s, platform=plat, policy=policy, image_info=info, user=user, groups=groups,
                                   kfd_node=kfd_node)
        except platform_mod.PlatformError as e:
            raise HelperError(str(e)) from None
        registered = _registered(run_dir)
        for other_id, other in registered.items():
            if other_id == s.id:
                continue
            if other.port == s.port:
                raise HelperError(f"port {s.port} is used by {other_id}")
            if other.served_name == s.served_name:
                raise HelperError(f"{other.served_name} is already served by {other_id}")
        unit = f"raytone-engine@{s.id}.service"
        stopped_old = False
        if amd_gpu and replacing is not None:
            # the running same-id engine's container holds /dev/kfd and the render node until it
            # has exited: stop it and wait for its ExecStart to release the run lock before the
            # device-holder check below
            systemctl(["stop", unit])
            stopped_old = True
            if run_wait > 0:
                deadline = time.monotonic() + run_wait
                while _run_lock_info(run_lock_path) is not None:
                    if time.monotonic() >= deadline:
                        raise HelperError(f"the previous {s.id} did not release the GPU within {run_wait:g}s")
                    sleep(0.05)
        if amd_gpu:
            _check_gpu_window(plat, handoff_path=handoff_path, hostname=hostname, now=now,
                              proc_root=proc_root, handoff_opener=handoff_opener, handoff_fstat=handoff_fstat,
                              kfd_node=kfd_node)
        (uid, gid), _ = user, groups
        pathlib.Path(cache).mkdir(parents=True, exist_ok=True, mode=0o711)
        mine = pathlib.Path(cache) / s.id
        mine.mkdir(exist_ok=True, mode=0o700)
        os.chmod(mine, 0o700)
        chown(mine, uid, gid)
        if s.engine == "tensorfold-dsv41":
            for sub in ("prepared", "sessions"):
                d = mine / sub
                d.mkdir(exist_ok=True, mode=0o700)
                chown(d, uid, gid)
        if s.id in registered and not stopped_old:
            # `systemctl start` leaves a running unit as it is: stop the old instance first
            systemctl(["stop", unit])
        entry = _registry(run_dir) / f"{s.id}.json"
        _write(entry, s.to_json())
        try:
            systemctl(["start", unit])
        except subprocess.CalledProcessError as e:
            entry.unlink(missing_ok=True)
            raise HelperError(f"{unit} did not start ({e.returncode})") from None
        if amd_gpu and run_wait > 0:
            # The unit is Type=simple: systemctl returns before the gate in ExecStart has run.
            # Keep gpu.lock until THIS instance's ExecStart holds gpu-run.lock (the id written in
            # the lock proves it is ours, not a still-exiting previous engine), so a second start
            # cannot pass the gate in the window between registration and the device opening.
            deadline = time.monotonic() + run_wait
            while _run_lock_info(run_lock_path) != s.id:
                if time.monotonic() >= deadline:
                    entry.unlink(missing_ok=True)
                    with contextlib.suppress(OSError, subprocess.CalledProcessError):
                        systemctl(["stop", unit])
                    raise HelperError(f"{unit} did not reach its ExecStart within {run_wait:g}s")
                sleep(0.05)
        return s


def _check_id(instance_id):
    if not spec_mod.ID_RE.fullmatch(instance_id or ""):
        raise HelperError("bad instance id")


def stop(instance_id, *, store=None, run_dir=RUN_DIR, cache=CACHE, systemctl=_systemctl, **_):
    _check_id(instance_id)
    systemctl(["stop", f"raytone-engine@{instance_id}.service"])
    (_registry(run_dir) / f"{instance_id}.json").unlink(missing_ok=True)


def unregister(instance_id, *, run_dir=RUN_DIR, **_):
    """The unit's ExecStopPost: an engine that ended, however, leaves the registry."""
    _check_id(instance_id)
    (_registry(run_dir) / f"{instance_id}.json").unlink(missing_ok=True)


_RUN_LOCK_FDS = []          # keeps the ExecStart run lock open until os.execvp (inheritable)


def run_argv(instance_id, *, store, run_dir=RUN_DIR, cache=CACHE, systemctl=None, engine_user=_engine_user,
             local_images=local_images, local_entries=local_engines, platform_probe=platform_mod.detect,
             policy_loader=platform_mod.load_policy, inspect=None, handoff_path=HANDOFF_PATH,
             handoff_opener=os.open, handoff_fstat=os.fstat, hostname=None, now=None, proc_root="/proc",
             kfd_node="/dev/kfd", run_lock_path=GPU_RUN_LOCK, **_):
    _check_id(instance_id)
    try:
        text = (_registry(run_dir) / f"{instance_id}.json").read_text()
    except OSError:
        raise HelperError(f"{instance_id} is not registered") from None
    s = _load(text)
    if s.id != instance_id:
        raise HelperError("registry entry does not match its name")
    # The ExecStart re-checks everything start() did: a unit restart or a stale registration
    # cannot bypass the opt-in, the image identity, the platform or the handoff window.
    plat = platform_probe()
    policy = policy_loader()
    _check_model(s, store)
    info = _check_image(s, local_images, platform=plat, inspect=inspect, entries=local_entries)
    user, groups = engine_user(plat) if (plat is not None and plat.is_amd_host) else engine_user()
    try:
        platform_mod.authorize(s, platform=plat, policy=policy, image_info=info, user=user, groups=groups,
                               kfd_node=kfd_node)
    except platform_mod.PlatformError as e:
        raise HelperError(str(e)) from None
    amd_gpu = _amd_gpu_engine(s, plat)
    if amd_gpu:
        _check_gpu_window(plat, handoff_path=handoff_path, hostname=hostname, now=now,
                          proc_root=proc_root, handoff_opener=handoff_opener, handoff_fstat=handoff_fstat,
                          kfd_node=kfd_node)
        # Held until docker run exits (inherited across execvp) and tagged with this instance id;
        # a second GPU engine or a restart while it runs is refused by the same lock.
        _RUN_LOCK_FDS.append(_acquire_run_lock(run_lock_path, s.id))
    return engines.docker_argv(s, store=str(store), cache=str(pathlib.Path(cache) / s.id), user=user,
                               groups=groups, platform=plat)


# On RaytoneOS K3s uses KillMode=process. Its container scopes survive a service stop,
# including gVisor shims installed outside the K3s binary directory. Only use the local
# runtime's task IDs. A global killall would also reset unrelated CNI and network state.
TASKS = pathlib.Path("/run/k3s/containerd/io.containerd.runtime.v2.task/k8s.io")
PODS = pathlib.Path("/sys/fs/cgroup/kubepods.slice")
WORKSPACE_LOCK = pathlib.Path("/run/raytone-models-workspace.lock")


def _workspace_scopes():
    names = {"cri-containerd-" + task.name + ".scope" for task in TASKS.glob("*")
             if re.fullmatch("[a-f0-9]{64}", task.name)}
    return {p for p in PODS.rglob("cri-containerd-*.scope") if p.name in names}


def _workspace_log(message, level=syslog.LOG_WARNING):
    syslog.openlog("raytone-models-helper")
    syslog.syslog(level, "stop-workspace: " + message)


def _stop_units(units, *, no_block=False):
    """Submit only local task scopes or the fixed K3s service. Verify cgroups separately."""
    cmd = ["/usr/bin/systemctl", "stop"]
    if no_block:
        cmd.append("--no-block")
    try:
        result = subprocess.run([*cmd, *units], capture_output=True, text=True,
                                errors="replace", timeout=5 if no_block else 60)
    except subprocess.TimeoutExpired:
        _workspace_log(f"systemctl timed out for {units[0]} ({len(units)} units)")
        return False
    if result.returncode:
        detail = " ".join(result.stderr.splitlines())[:1024]
        _workspace_log(f"systemctl exited {result.returncode} for {units[0]} ({len(units)} units): {detail}")
        return False
    return True


def _require_stopped():
    if workspace._state() not in ("inactive", "failed"):
        raise HelperError("K3s is still active or restarted during shutdown.")


def _live_scopes(scopes):
    # gVisor can leave empty cgroups for which systemd no longer has a unit.
    # Including one in a batch can reject the entire stop transaction.
    return sorted(p for p in scopes if workspace.populated(p))


def _stop_workspace():
    if not (workspace.SERVICE_GROUP.parent.parent / "cgroup.controllers").is_file():
        raise HelperError("Stopping K3s requires cgroup v2")
    scopes = _workspace_scopes()
    state = workspace._state()
    if state == "active" and not scopes:
        raise HelperError("Cannot identify the local K3s containers")
    if state not in ("inactive", "failed"):
        if not _stop_units(["k3s.service"]):
            raise HelperError("Could not stop k3s.service. Check the helper log.")
    _require_stopped()
    # Include containers that appeared while the server was shutting down.
    scopes |= _workspace_scopes()
    live = _live_scopes(scopes)
    _workspace_log(f"{len(live)} populated scopes, {len(scopes) - len(live)} empty or gone", syslog.LOG_INFO)
    if live:
        ok = _stop_units([p.name for p in live])
        # A unit can vanish between reading cgroup.events and submitting the
        # batch. Independent jobs isolate that failure without serial stop waits.
        remaining = _live_scopes(scopes)
        if remaining:
            _require_stopped()
            _workspace_log(f"retrying {len(remaining)} scopes individually (batch success={ok})")
            deadline = time.monotonic() + 30
            for group in remaining:
                if time.monotonic() >= deadline:
                    break
                if workspace.populated(group):
                    _stop_units([group.name], no_block=True)
            for _ in range(100):
                if not any(workspace.populated(p) for p in remaining):
                    break
                time.sleep(0.1)

    # Fail closed if a task survived, including one added after the first scan.
    remaining = _live_scopes(scopes | _workspace_scopes())
    if remaining:
        _workspace_log(f"{len(remaining)} scopes still populated: " + ", ".join(p.name for p in remaining[:5]))
        raise HelperError("Some K3s containers are still running. Check the helper log.")
    if workspace.populated():
        _require_stopped()
        try:
            with (workspace.SERVICE_GROUP / "cgroup.kill").open("w") as stream:
                stream.write("1")
        except FileNotFoundError:
            pass
    for _ in range(50):
        if not workspace.populated():
            break
        time.sleep(0.1)
    if workspace.status() != "inactive":
        raise HelperError("K3s runtime processes are still running. Check the helper log.")
    _workspace_log("verified shutdown of K3s, containers and runtime", syslog.LOG_INFO)


def _manage_workspace(command):
    if not workspace.NODE_UNIT.is_file():
        raise HelperError("RaytoneOS workspace is not installed")
    try:
        with WORKSPACE_LOCK.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise HelperError("A workspace operation is already in progress.") from None
            console.manage(command, lambda: _systemctl(["--no-block", "start", "k3s.service"]),
                           _stop_workspace)
    except console.Error as exc:
        raise HelperError(str(exc)) from None
    except (OSError, subprocess.SubprocessError, SystemExit, ValueError) as exc:
        raise HelperError(f"Cannot change workspace state: {exc}") from exc


def parse_args(argv):
    p = argparse.ArgumentParser(prog="raytone-models-helper")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("start")
    sub.add_parser("start-console")
    sub.add_parser("stop-console").add_argument("--confirm", action="store_true", required=True)
    sub.add_parser("start-workspace")
    sub.add_parser("stop-workspace").add_argument("--confirm", action="store_true", required=True)
    for name in ("stop", "run", "unregister"):
        sub.add_parser(name).add_argument("id")
    return p.parse_args(argv)


def check_store(path, *, lstat=os.lstat):
    """The store is checked here and then handed to docker by path, so nobody but root may be able
    to replace it in between: /var/lib/raytone-models/NAME, and every directory from / down to it
    root-owned, not group- or other-writable, and not a link. (What is inside, hub/ and xet/, may
    be the user's: renaming them needs write access to the store itself.)"""
    p = str(path)
    parts = p.split("/")
    if not p.startswith(STORE_ROOT) or len(parts) < 5 or not all(parts[1:]) or ".." in parts or "." in parts:
        raise HelperError(f"store {p!r} must be {STORE_ROOT}NAME")
    for i in range(1, len(parts) + 1):
        prefix = "/".join(parts[:i]) or "/"
        try:
            st = lstat(prefix)
        except OSError:
            raise HelperError(f"store: {prefix} does not exist") from None
        if not stat.S_ISDIR(st.st_mode):
            raise HelperError(f"store: {prefix} is not a directory (or is a link)")
        if st.st_uid != 0 or st.st_mode & 0o022:
            raise HelperError(f"store: {prefix} must be root's and writable by root only")
    return pathlib.Path(p)


def _store_from_config():
    try:
        store = json.loads(CONFIG.read_text())["store"]
    except (OSError, ValueError, KeyError):
        raise HelperError(f"no store configured in {CONFIG}") from None
    return check_store(store)


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if a.command in ("start-workspace", "stop-workspace", "start-console", "stop-console"):
            _manage_workspace(a.command)
            return 0
        store = _store_from_config()
        if a.command == "start":
            s = start(sys.stdin.read(), store=store)
            print(json.dumps({"started": s.id, "served_name": s.served_name, "port": s.port}))
        elif a.command == "stop":
            stop(a.id, store=store)
            print(json.dumps({"stopped": a.id}))
        elif a.command == "unregister":
            unregister(a.id)
        else:
            argv = run_argv(a.id, store=store)
            os.execvp(argv[0], argv)
    except (HelperError, subprocess.CalledProcessError) as e:
        if a.command in ("stop-workspace", "stop-console"):
            _workspace_log(str(e), syslog.LOG_ERR)
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 1
    return 0
