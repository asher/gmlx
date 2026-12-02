"""``gmlx cluster bench``: the arms of each sweep pinned through the
server's routes, each arm's requests and ledger, the pin put back, the
document's top level as bench/serve-bench.py writes it, the profile it
saves and the planner then reads, and the streamed request it times.
CPU only: the Macs listen on loopback, the GGUF is minted for the test,
and a request runs the split's forward on a fixed prompt."""
from __future__ import annotations

import http.server
import itertools
import json
import threading
import time

import pytest

from gmlx.cluster import bench as B
from gmlx.cluster import cli, profile
from gmlx.cluster.pairing import ClusterHome
from split_macs import Spec, drive
from test_cluster_routes import AUTH, client, gguf, kept, served  # noqa: F401 - fixtures

pytestmark = pytest.mark.host_gb(64)

SERVE_BENCH_TOP = {"meta", "config", "models", "results"}


@pytest.fixture
def s(served):  # noqa: F811 - the routes test's fixture
    """alpha serves the tiny model as ``tiny``, beta paired with a copy."""
    return served


class _Api:
    """The bench's client over the test app; a request runs the split's
    forward of whatever the pool loads for it."""

    root = "http://testserver"

    def __init__(self, s):
        self.s = s
        self.posts: list = []
        self.prompts: list = []

    def get(self, path):
        r = self.s.client.get(path, headers=AUTH)
        assert r.status_code == 200, r.text
        return r.json()

    def post(self, path, body):
        self.posts.append((path, body))
        r = self.s.client.post(path, headers=AUTH, json=body)
        if r.status_code != 200:
            raise B.BenchError(f"POST {path}: HTTP {r.status_code}: "
                               f"{r.json()['error']['message']}")
        return r.json()

    def complete(self, model, prompt, max_tokens):
        assert model == "tiny"
        self.prompts.append(prompt)
        entry = self.s.alpha.acquire(self.s.path, Spec())
        t0 = time.perf_counter()
        if entry.split is not None:
            drive(entry.split.owner, entry.split.owner.make_cache())
        wall = time.perf_counter() - t0
        return B.request_row(ttft_s=wall / 3, decode_s=wall * 2 / 3, wall_s=wall,
                             prompt_tokens=7, completion_tokens=3)


def _pins(s):
    return s.client.get("/v1/cluster", headers=AUTH).json()["pins"]


def test_a_cut_sweep_pins_each_arm_and_puts_the_pin_back(s):
    api = _Api(s)
    doc = B.bench(api, "tiny", repeat=2, max_tokens=3)
    assert set(doc) == SERVE_BENCH_TOP
    # The model fits alpha, so the sweep runs over alpha and beta: the
    # planner's cut first (beta holds it whole: a thin coordinator), then
    # the other legal cuts.
    assert list(doc["results"]) == ["alpha,beta|1", "alpha,beta|2", "alpha,beta|3"]
    for key, arm in doc["results"].items():
        assert "error" not in arm, arm.get("error")
        assert arm["placed"] == {"nodes": arm["nodes"], "cuts": arm["cuts"]}
        assert key == f"alpha,beta|{arm['cuts'][0]}"
        assert len(arm["requests"]) == 2 and arm["decode_tok_s"]["n"] == 2
        (hop,) = arm["hops"]
        assert (hop["start"], hop["end"]) == (arm["cuts"][0], 4)
        # The warm request and the two timed ones.
        assert hop["prefill"]["count"] == 3 and hop["decode"]["count"] == 6
        nodes = arm["measured"]["nodes"]
        assert set(nodes) == {"alpha", "beta"}
        assert all(n["decode_layer_s"] > 0 and n["prefill_layer_s"] > 0 for n in nodes.values())
        assert arm["measured"]["links"]["beta"]["tcp"]["rtt_s"] > 0
    pins = [b for p, b in api.posts if p == "/v1/cluster/pin"]
    assert pins == [{"model": "tiny", "nodes": ["alpha", "beta"], "cuts": [c]}
                    for c in (1, 2, 3)] + [{"model": "tiny"}]
    assert _pins(s) == []
    # Each prompt is new to the prefix cache.
    assert len(set(api.prompts)) == len(api.prompts) == 9
    meta = doc["meta"]
    assert meta["node"] == "alpha" and meta["links"]["beta"]["up"] is True
    assert meta["links"]["beta"]["rtt_s"]["n"] == 2
    assert set(meta["best"]) == {"decode", "prefill"}
    assert doc["models"][0]["identity"] == gguf_id(s) and doc["models"][0]["n_layers"] == 4
    assert doc["config"]["sweep"] == "cuts" and doc["config"]["repeat"] == 2
    json.dumps(doc)


def gguf_id(s):
    from gmlx.cluster.identity import gguf_identity

    return gguf_identity(s.path)


def test_a_pin_set_before_the_bench_is_put_back(s):
    r = s.client.post("/v1/cluster/pin", headers=AUTH,
                      json={"model": "tiny", "nodes": ["alpha", "beta"], "cuts": [2]})
    assert r.status_code == 200
    doc = B.bench(_Api(s), "tiny", cuts=((1,),), repeat=1)
    assert list(doc["results"]) == ["alpha,beta|1"]
    assert doc["meta"]["pin_restored"] == {"nodes": ["alpha", "beta"], "cuts": [2]}
    assert _pins(s) == [{"file": "tiny.gguf", "nodes": ["alpha", "beta"], "cuts": [2]}]


def test_a_step_sweep_pins_once_and_runs_each_prompt_length(s):
    api = _Api(s)
    doc = B.bench(api, "tiny", sweep="prefill-step", steps=(16, 64), cuts=((2,),), repeat=1)
    assert list(doc["results"]) == ["step=16", "step=64"]
    assert [r["prompt_tokens"] for r in doc["results"].values()] == [16, 64]
    assert all(r["placed"]["cuts"] == [2] for r in doc["results"].values())
    pins = [b for p, b in api.posts if p == "/v1/cluster/pin"]
    assert pins == [{"model": "tiny", "nodes": ["alpha", "beta"], "cuts": [2]},
                    {"model": "tiny"}]
    assert doc["config"]["steps"] == [16, 64]
    assert len(api.prompts[2].split()) > len(api.prompts[0].split())


def test_cuts_no_split_takes_are_left_out_with_why(s):
    doc = B.bench(_Api(s), "tiny", cuts=((9,), (2,)), repeat=1)
    assert list(doc["results"]) == ["alpha,beta|2"]
    (left,) = doc["meta"]["skipped"]
    assert left["cuts"] == [9] and "not a legal cut" in left["why"]
    with pytest.raises(B.BenchError, match="no arm of the sweep fits"):
        B.bench(_Api(s), "tiny", cuts=((9,),), repeat=1)


def test_the_bench_says_why_it_cannot_run(s, monkeypatch):
    from gmlx.serve.patches import cluster as sc

    monkeypatch.setattr(sc, "_NODE", None)
    monkeypatch.setattr(sc, "_OFF", "serve --no-cluster")
    with pytest.raises(B.BenchError, match="the cluster is off on the server: serve --no-cluster"):
        B.bench(_Api(s), "tiny")


def test_a_saved_bench_profile_is_the_plan_the_server_makes(s):
    doc = B.bench(_Api(s), "tiny", repeat=1)
    saved = B.profile_doc(doc, chip="Apple M1")
    home = s.node.home
    path = profile.save(home, doc["models"][0]["identity"], saved)
    got = profile.load(home, doc["models"][0]["identity"])
    assert set(got["nodes"]) == {"alpha", "beta"}
    assert got["nodes"]["alpha"]["node_id"] == home.node_id()
    assert got["nodes"]["beta"]["node_id"] == home.find("beta").node_id
    assert got["nodes"]["alpha"]["chip"] == "Apple M1"
    assert got["links"]["beta"]["tcp"]["rtt_s"] > 0
    assert got["best"] == doc["meta"]["best"] and got["source"] == "bench"
    plan = s.client.post("/v1/cluster/plan", headers=AUTH,
                         json={"model": "tiny", "nodes": ["alpha", "beta"]}).json()
    assert plan["profile"] == str(path) and plan["plan"]["est_token_s"] > 0


# The command and its client.

def _config(tmp_path) -> str:
    p = tmp_path / "gmlx.yaml"
    p.write_text(json.dumps({"cluster": {"name": "alpha"}}))
    return str(p)


def test_the_command_refuses_bad_flags_and_a_server_it_cannot_reach(capsys, tmp_path):
    for argv, msg in ((["tiny", "--cuts", "3,2"], "--cuts: expected positive rising numbers"),
                      (["tiny", "--steps", "x"], "--steps: expected numbers"),
                      (["tiny", "--repeat", "0"], "--repeat: expected a positive number"),
                      (["tiny", "--sweep", "prefill-step", "--cuts", "1", "--cuts", "2"],
                       "give --cuts once")):
        assert cli.cmd_cluster(["bench", *argv]) == 2
        assert msg in capsys.readouterr().err
    assert cli.cmd_cluster(["bench", "tiny", "--url", "http://127.0.0.1:1",
                            "--config", _config(tmp_path)]) == 1
    assert "no gmlx server answers at http://127.0.0.1:1" in capsys.readouterr().err


@pytest.fixture
def sse_server():
    """A server that answers /v1/completions with a canned stream, and an
    error for anything else, recording each request."""
    seen: list = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("Authorization"), body))
            if self.path != "/v1/completions":
                self.send_response(409)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": {"message": "a pin is refused"}}).encode())
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in ({"choices": [{"text": ""}]}, {"choices": [{"text": "a"}]},
                          {"choices": [{"text": "b"}]}, {"choices": [{"text": "c"}]},
                          {"choices": [], "usage": {"prompt_tokens": 40,
                                                    "completion_tokens": 3}}):
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", seen
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_request_is_timed_from_its_stream(sse_server):
    url, seen = sse_server
    ticks = itertools.count()
    # Each reading of the clock is a quarter second after the last.
    api = B.Api(url, "k", clock=lambda: next(ticks) * 0.25)
    row = api.complete("tiny", B.prompt_of(40), 3)
    ((path, auth, body),) = seen
    assert path == "/v1/completions" and auth == "Bearer k"
    assert body["stream"] is True and body["max_tokens"] == 3 and body["temperature"] == 0.0
    assert (row["prompt_tokens"], row["completion_tokens"]) == (40, 3)
    # The clock is read at the start, at each of the three texts (the
    # empty chunk and the usage carry none) and at the end.
    assert (row["ttft_s"], row["decode_s"], row["wall_s"]) == (0.25, 0.5, 1.0)
    assert row["decode_tok_s"] == pytest.approx(2 / 0.5)
    assert row["prefill_tok_s"] == pytest.approx(40 / 0.25)
    with pytest.raises(B.BenchError, match="POST /v1/cluster/pin: HTTP 409: a pin is refused"):
        api.post("/v1/cluster/pin", {"model": "tiny"})


def test_save_profile_needs_the_server_on_this_mac(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    doc = {"meta": {"node_id": "f" * 32, "node": "studio", "profile": None, "skipped": [],
                    "best": {}},
           "models": [{"identity": "ab" * 32}], "results": {}}
    monkeypatch.setattr(B, "bench", lambda *a, **k: doc)
    assert ClusterHome().node_id() != "f" * 32
    assert cli.cmd_cluster(["bench", "tiny", "--url", "http://x", "--save-profile",
                            "--config", _config(tmp_path)]) == 1
    assert "is another Mac, studio" in capsys.readouterr().err
