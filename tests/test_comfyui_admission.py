"""The AMD gfx1151 ComfyUI task admission (engines/comfyui/raytone-comfyui --single-task).

A GPU permit for comfyui binds one workflow digest and a submission count; the adapter puts
ComfyUI on loopback behind an admission proxy on the published port. The proxy forwards the
read-only routes the CLI, instances list and health probe use, admits POST /prompt only for the
approved workflow, at most max_tasks times, and refuses every other route and method -- so the
workflow's size, frames, steps, seed and prompt cannot be changed by a direct /prompt call."""
import http.client
import http.server
import importlib.machinery
import importlib.util
import json
import pathlib
import socket
import threading
import unittest

from core import video

ROOT = pathlib.Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "engines/comfyui/raytone-comfyui"
PROMPT = "A small red ball bounces on a wooden table in a sunlit room."


def load_adapter():
    loader = importlib.machinery.SourceFileLoader("raytone_comfyui_adapter", str(ADAPTER))
    spec = importlib.util.spec_from_loader("raytone_comfyui_adapter", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


mod = load_adapter()


class FakeComfy(http.server.ThreadingHTTPServer):
    """Records what reaches ComfyUI; answers every route with 200 JSON."""
    def __init__(self):
        super().__init__(("127.0.0.1", 0), _UpstreamHandler)
        self.seen = []
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.shutdown()
        self.server_close()


class _UpstreamHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _answer(self, method, body=b""):
        self.server.seen.append((method, self.path, body))
        data = json.dumps({"ok": True, "prompt_id": "p1", "path": self.path}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._answer("GET")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        self._answer("POST", self.rfile.read(n))


def closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class ComfyGuardTests(unittest.TestCase):
    def setUp(self):
        self.wf = video.workflow(PROMPT, size="480p", seconds=2, seed=7, steps=2)
        self.digest = video.workflow_sha256(self.wf)
        self.upstream = FakeComfy()
        self.admission = mod.Admission(self.digest, 1)
        self.server = mod.make_server(0, ("127.0.0.1", self.upstream.server_address[1]), self.admission)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.upstream.close()

    def call(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            h = dict(headers or {})
            data = None
            if body is not None:
                data = json.dumps(body).encode() if not isinstance(body, bytes) else body
                h.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=data, headers=h)
            r = conn.getresponse()
            raw = r.read()
        finally:
            conn.close()
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = raw
        return r.status, parsed

    def test_the_approved_workflow_is_admitted_once_and_forwarded(self):
        # same workflow with its keys in another order still has the approved digest
        reordered = json.loads(json.dumps(self.wf, sort_keys=True), object_pairs_hook=lambda pairs: dict(reversed(pairs)))
        status, _ = self.call("POST", "/prompt", {"prompt": reordered, "client_id": "raytone-models"})
        self.assertEqual(status, 200)
        self.assertEqual(len(self.upstream.seen), 1)
        method, path, body = self.upstream.seen[0]
        self.assertEqual((method, path), ("POST", "/prompt"))
        self.assertEqual(json.loads(body)["prompt"], reordered)
        self.assertEqual(self.admission.count, 1)
        # a second submission of the same approved workflow is refused (max_tasks 1)
        status, answer = self.call("POST", "/prompt", {"prompt": self.wf, "client_id": "raytone-models"})
        self.assertEqual(status, 403)
        self.assertIn("already submitted", answer["error"])
        self.assertEqual(len(self.upstream.seen), 1)

    def test_any_change_to_the_workflow_is_refused(self):
        def changed(node, key, value):
            wf = json.loads(json.dumps(self.wf))
            wf[node]["inputs"][key] = value
            return wf

        variants = {
            "size": changed("7", "width", 1344),
            "frames": changed("7", "length", 124),
            "prompt": changed("7", "prompt", "a different prompt"),
            "seed": changed("11", "noise_seed", 8),
            "sigmas": changed("9", "sigmas", video.PI_SIGMAS[4]),
            "lora": changed("3", "lora_name", video.FILES["lora4"]),
            "extra node": {**self.wf, "17": {"class_type": "SaveImage", "inputs": {"filename_prefix": "x"}}},
            "empty": {},
        }
        for name, wf in variants.items():
            with self.subTest(name):
                self.assertNotEqual(video.workflow_sha256(wf), self.digest)
                status, answer = self.call("POST", "/prompt", {"prompt": wf, "client_id": "raytone-models"})
                self.assertEqual(status, 403)
                self.assertIn("no workflow" if name == "empty" else "not the task", answer["error"])
        self.assertEqual(self.admission.count, 0)
        self.assertEqual(self.upstream.seen, [])

    def test_only_the_approved_submission_body_is_accepted(self):
        for name, body in (
                ("extra_data", {"prompt": self.wf, "client_id": "x", "extra_data": {"a": 1}}),
                ("front", {"prompt": self.wf, "front": True}),
                ("no prompt", {"client_id": "x"}),
                ("prompt not a dict", {"prompt": [self.wf]}),
                ("not json", b"not json"),
                ("a list", [self.wf])):
            with self.subTest(name):
                status, _ = self.call("POST", "/prompt", body)
                self.assertEqual(status, 403)
        self.assertEqual(self.admission.count, 0)
        self.assertEqual(self.upstream.seen, [])
        # a submission without client_id is still the approved task
        status, _ = self.call("POST", "/prompt", {"prompt": self.wf})
        self.assertEqual(status, 200)
        self.assertEqual(self.admission.count, 1)

    def test_every_other_submission_route_is_refused(self):
        for method, path, body in (
                ("POST", "/api/prompt", {"prompt": self.wf}),
                ("POST", "/prompt/", {"prompt": self.wf}),
                ("POST", "/prompt?x=1", {"prompt": self.wf}),
                ("POST", "/queue", {"delete": ["p1"]}),
                ("POST", "/interrupt", {"prompt_id": "p1"}),
                ("POST", "/interrupt", {}),
                ("POST", "/free", {"unload_models": True}),
                ("POST", "/upload/image", b"x"),
                ("POST", "/history", {"delete": ["p1"]}),
                ("POST", "/settings", {"x": 1}),
                ("POST", "/", {"prompt": self.wf}),
                ("PUT", "/prompt", {"prompt": self.wf}),
                ("DELETE", "/queue", None),
                ("PATCH", "/prompt", {"prompt": self.wf}),
                ("GET", "/", None),
                ("GET", "/prompt", None),
                ("GET", "/api/object_info", None),
                ("GET", "/api/system_stats", None),
                ("GET", "/ws", None),
                ("GET", "/ws?clientId=x", None),
                ("GET", "/embeddings", None),
                ("GET", "/extensions", None),
                ("GET", "/favicon.ico", None),
                ("GET", "/history/", None),
                ("GET", "/history/../prompt", None),
                ("GET", "/history/a/b", None),
                ("GET", "/history/p1/extra", None),
                ("GET", "/object_info/", None),
                ("GET", "/object_info/../../etc/passwd", None),
                ("GET", "/object_info/LoraLoaderModelOnly/extra", None),
                ("GET", "/view", None),
                ("GET", "/view?filename=a.mp4&type=temp", None),
                ("GET", "/view?filename=a.mp4&type=input", None),
                ("GET", "/view?filename=a.mp4&subfolder=..&type=output&extra=1", None),
                ("GET", "/view?subfolder=video&type=output", None)):
            with self.subTest(f"{method} {path}"):
                status, _ = self.call(method, path, body)
                self.assertEqual(status, 403)
        self.assertEqual(self.admission.count, 0)
        self.assertEqual(self.upstream.seen, [])

    def test_read_only_routes_used_by_the_cli_are_forwarded(self):
        for path in ("/system_stats", "/object_info", "/object_info/LoraLoaderModelOnly",
                     "/object_info/MiniMaxH3SigmaShift", "/queue", "/history", "/history/p1",
                     "/history/abc-123_def", "/view?filename=pi-H3_00001.mp4&subfolder=video&type=output",
                     "/view?filename=a.mp4"):
            with self.subTest(path):
                status, answer = self.call("GET", path)
                self.assertEqual(status, 200)
                self.assertEqual(answer["path"], path)
        self.assertEqual([m for m, _, _ in self.upstream.seen], ["GET"] * 10)

    def test_an_admitted_submission_counts_even_when_comfyui_is_down(self):
        server = mod.make_server(0, ("127.0.0.1", closed_port()), mod.Admission(self.digest, 1), upstream_timeout=1)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/prompt", json.dumps({"prompt": self.wf}).encode(),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 503)
            conn.close()
            self.assertEqual(server.admission.count, 1)
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/prompt", json.dumps({"prompt": self.wf}).encode(),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 403)
            conn.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_the_adapter_uses_one_canonical_digest_with_core_video(self):
        for prompt in (PROMPT, "小红球在木桌上弹跳。", "quote \" and \\ backslash"):
            for steps in (2, 4):
                wf = video.workflow(prompt, size="480p", seconds=2, seed=7, steps=steps)
                self.assertEqual(mod.canonical_sha256(wf), video.workflow_sha256(wf))
        turbo = video.workflow(PROMPT, size="768p", seconds=5, seed=1, turbo=True)
        self.assertEqual(mod.canonical_sha256(turbo), video.workflow_sha256(turbo))
        self.assertRegex(self.digest, r"^[0-9a-f]{64}$")


class AdapterArgsTests(unittest.TestCase):
    SNAP = "/hf/hub/models--Comfy-Org--MiniMax-H3/snapshots/" + "bf92c4091e333e69b8ca1998e0a669f15cb0832b"
    SHA = "ab" * 32

    def test_guard_arguments_are_consumed_and_the_rest_reaches_comfyui(self):
        a, rest = mod.parse_args(["--models", self.SNAP, "--port", "8000", "--single-task", self.SHA,
                                  "--max-tasks", "1", "--lowvram"])
        self.assertEqual((a.port, a.single_task, a.max_tasks, rest), ("8000", self.SHA, 1, ["--lowvram"]))
        a, rest = mod.parse_args(["--models", self.SNAP])
        self.assertEqual((a.single_task, a.max_tasks, rest), (None, 1, []))

    def test_bad_guard_arguments_exit(self):
        for argv in (["--models", self.SNAP, "--single-task", self.SHA.upper()],
                     ["--models", self.SNAP, "--single-task", "ab" * 31],
                     ["--models", self.SNAP, "--single-task", self.SHA, "--max-tasks", "0"],
                     ["--models", self.SNAP, "--max-tasks", "1"],
                     ["--models", "/etc", "--single-task", self.SHA]):
            with self.subTest(argv):
                with self.assertRaises(SystemExit):
                    mod.parse_args(argv)
        for digest, tasks in ((self.SHA.upper(), 1), ("ab" * 31, 1), (self.SHA, 0), (self.SHA, True),
                              (self.SHA, "1")):
            with self.subTest((digest, tasks)):
                with self.assertRaises(ValueError):
                    mod.Admission(digest, tasks)

    def test_the_guard_listens_on_loopback_upstream_only(self):
        # the guarded ComfyUI command binds 127.0.0.1 on the internal port; the published port is
        # the proxy. The unguarded command keeps the original 0.0.0.0 behaviour.
        dirs = {k: "/cache/comfyui/" + k for k in ("output", "temp", "input", "user")}
        guarded = mod.comfy_command(dirs, "/cache/comfyui/extra_model_paths.yaml", "127.0.0.1", 8188, [])
        self.assertEqual(guarded[guarded.index("--listen") + 1], "127.0.0.1")
        self.assertEqual(guarded[guarded.index("--port") + 1], "8188")
        self.assertIn("main.py", guarded)
        self.assertIn("--extra-model-paths-config", guarded)
        self.assertEqual(guarded[0], os_python())
        src = ADAPTER.read_text(encoding="utf-8")
        self.assertIn('comfy_command(dirs, paths, "0.0.0.0", a.port, rest)', src)
        self.assertIn('comfy_command(dirs, paths, "127.0.0.1", INTERNAL_PORT, rest)', src)


def os_python():
    import sys
    return sys.executable


if __name__ == "__main__":
    unittest.main()
