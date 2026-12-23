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
            raise B.ApiError(f"POST {path}: HTTP {r.status_code}: "
                             f"{r.json()['error']['message']}", r.status_code, r.json())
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
        # The two timed requests, not the warm one.
        assert hop["prefill"]["count"] == 2 and hop["decode"]["count"] == 4
        nodes = arm["measured"]["nodes"]
        assert set(nodes) == {"alpha", "beta"}
        assert all(n["decode_layer_s"] > 0 and n["prefill_layer_s"] > 0 for n in nodes.values())
        assert arm["measured"]["links"]["beta"]["tcp"]["rtt_s"] > 0
    # Each pin expects the one before it and keeps its split from learning.
    pins = [b for p, b in api.posts if p == "/v1/cluster/pin"]
    assert pins == [_arm_pin(c, before) for c, before in ((1, None), (2, 1), (3, 2))] + [
        {"model": "tiny", "expect": {"nodes": ["alpha", "beta"], "cuts": [3],
                                     "learn": False, "bench": True}}]
    assert _pins(s) == []
    assert doc["meta"]["restore"] == "done"
    # Each prompt is new to the prefix cache.
    assert len(set(api.prompts)) == len(api.prompts) == 9
    meta = doc["meta"]
    assert meta["node"] == "alpha" and meta["links"]["beta"]["up"] is True
    assert meta["links"]["beta"]["rtt_s"]["n"] == 2
    assert set(meta["best"]) == {"decode", "prefill"}
    assert doc["models"][0]["identity"] == gguf_id(s) and doc["models"][0]["n_layers"] == 4
    assert doc["config"]["sweep"] == "cuts" and doc["config"]["repeat"] == 2
    json.dumps(doc)


def _arm_pin(cut, before):
    return {"model": "tiny", "nodes": ["alpha", "beta"], "cuts": [cut], "learn": False,
            "bench": True, "expect": None if before is None else {"nodes": ["alpha", "beta"],
                                                   "cuts": [before], "learn": False,
                                                   "bench": True}}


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
    assert pins == [_arm_pin(2, None),
                    {"model": "tiny", "expect": {"nodes": ["alpha", "beta"], "cuts": [2],
                                                 "learn": False, "bench": True}}]
    assert doc["config"]["steps"] == [16, 64]
    assert len(api.prompts[2].split()) > len(api.prompts[0].split())


def test_a_step_sweep_says_which_prompts_run_past_the_servers_step(s, monkeypatch):
    lines: list = []
    monkeypatch.setenv("PREFILL_STEP_SIZE", "32")
    doc = B.bench(_Api(s), "tiny", sweep="prefill-step", steps=(16, 64, 96), cuts=((2,),),
                  repeat=1, log=lines.append)
    assert doc["config"]["prefill_step"] == 32
    said = [ln for ln in lines if "prefill step" in ln]
    assert said == ["the server's prefill step is 32 tokens, so prompts of 64, 96 tokens run "
                    "as more than one chunk; a server started with a larger "
                    "server.prefill_step_size measures larger chunks"]
    monkeypatch.delenv("PREFILL_STEP_SIZE")
    lines.clear()
    B.bench(_Api(s), "tiny", sweep="prefill-step", steps=(16, 64), cuts=((2,),), repeat=1,
            log=lines.append)
    assert not [ln for ln in lines if "prefill step" in ln]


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


def test_a_saved_bench_profile_fits_one_line_over_the_arms_prefill():
    # Each arm of a step sweep is one length, and its point is its median
    # stage, which one slow stage of the arm does not move (its mean does);
    # the profile fits the line through the arms.
    fixed, per = 2e-3, 1e-6

    def arm(x):
        slow_mean = (fixed + per * x) * 4 / x
        node = profile.node_entry(prefill_layer_s=slow_mean, prefill_fixed_s=0.0,
                                  prefill_samples=2)
        return {"measured": {"nodes": {"alpha": {**node, "prefill_median_tokens": x,
                                                 "prefill_median_s": fixed + per * x}},
                             "links": {}}}

    doc = {"meta": {"node": "alpha", "node_id": "n1", "links": {}, "best": {}},
           "models": [{"file": "tiny.gguf", "model_type": "llama", "n_layers": 8}],
           "results": {f"step={x}": arm(x) for x in (256, 512, 1024, 2048)}}
    got = B.profile_doc(doc)["nodes"]["alpha"]
    assert got["prefill_fixed_s"] == pytest.approx(fixed)
    assert got["prefill_layer_s"] == pytest.approx(per)
    assert got["prefill_samples"] == 8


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


# The pin the bench puts back, and whose pin it changes.

def _reconfig(s, monkeypatch, models: dict):
    from gmlx.config import build_config
    from gmlx.serve import bridge_vlm as serving
    from gmlx.serve.patches import cluster as sc

    cfg = build_config({"models": {"tiny": {"path": s.path}, **models}})
    serving.clear_resolved_models()
    serving.register_resolved_models(cfg)
    monkeypatch.setattr(sc, "_CFG", cfg)


def _pin(s, model, **kw):
    r = s.client.post("/v1/cluster/pin", headers=AUTH, json={"model": model, **kw})
    assert r.status_code == 200, r.text
    return r.json()


class _Hooked(_Api):
    """``hook(n)`` runs before the n-th request (0-based); ``model`` and
    ``path`` name the configured model the bench runs."""

    def __init__(self, s, model="tiny", path=None, hook=None):
        super().__init__(s)
        self.model, self.path, self.hook, self.n = model, path or s.path, hook, 0

    def complete(self, model, prompt, max_tokens):
        assert model == self.model
        n, self.n = self.n, self.n + 1
        if self.hook is not None:
            self.hook(n)
        entry = self.s.alpha.acquire(self.path, Spec())
        if entry.split is not None:
            drive(entry.split.owner, entry.split.owner.make_cache())
        return B.request_row(ttft_s=0.01, decode_s=0.02, wall_s=0.03, prompt_tokens=7,
                             completion_tokens=3)


def test_the_pin_put_back_is_the_files_own_by_its_real_path(s, monkeypatch, tmp_path):
    import os
    import shutil

    # A model configured through a symlink: the pin is the real file's.
    link = os.path.join(os.path.dirname(s.path), "linked-name.gguf")
    os.symlink(s.path, link)
    other = tmp_path / "tiny.gguf"
    shutil.copyfile(s.path, other)
    try:
        _reconfig(s, monkeypatch, {"linked": {"path": link}, "other": {"path": str(other)}})
        _pin(s, "linked", nodes=["alpha", "beta"], cuts=[2])
        before = _pins(s)
        doc = B.bench(_Hooked(s, "linked", link), "linked", cuts=((1,),), repeat=1)
        assert doc["meta"]["pin_restored"] == {"nodes": ["alpha", "beta"], "cuts": [2]}
        assert _pins(s) == before
        # Another file of the same name keeps its pin to itself.
        _pin(s, "tiny")
        _pin(s, "other", nodes=["alpha", "beta"], cuts=[3])
        doc = B.bench(_Hooked(s), "tiny", cuts=((1,),), repeat=1)
        assert doc["meta"]["pin_restored"] is None
        assert s.node.splits.pinned(s.path) is None
        assert s.node.splits.pinned(str(other)).cuts == (3,)
    finally:
        os.unlink(link)


def test_a_pin_another_client_sets_during_the_bench_is_left(s):
    def user(n):
        if n == 0:
            _pin(s, "tiny", nodes=["alpha", "beta"], cuts=[3])

    said = []
    with pytest.raises(B.BenchError, match="was changed while the bench ran"):
        B.bench(_Hooked(s, hook=user), "tiny", cuts=((1,), (2,)), repeat=1, log=said.append)
    assert _pins(s) == [{"file": "tiny.gguf", "nodes": ["alpha", "beta"], "cuts": [3]}]
    assert any("it is left as it is" in line for line in said), said


def test_a_bench_inside_another_leaves_the_pin_the_other_left(s):
    """Bench A has pinned its arm when bench B starts; A puts its old pin
    back while B runs, so B's restore finds a pin it did not set."""
    _pin(s, "tiny", nodes=["alpha", "beta"], cuts=[1])

    def a_ends(n):
        if n == 0:
            _pin(s, "tiny")

    doc = B.bench(_Hooked(s, hook=a_ends), "tiny", cuts=((2,),), repeat=1)
    assert doc["meta"]["restore"] == "changed"
    assert _pins(s) == []


def test_ctrl_c_mid_arm_puts_the_pin_back(s):
    def hook(n):
        if n == 3:
            raise KeyboardInterrupt

    api = _Hooked(s, hook=hook)
    with pytest.raises(KeyboardInterrupt):
        B.bench(api, "tiny", cuts=((1,), (2,)), repeat=1)
    assert api.posts[-1] == ("/v1/cluster/pin", {
        "model": "tiny", "expect": {"nodes": ["alpha", "beta"], "cuts": [2],
                                    "learn": False, "bench": True}})
    assert _pins(s) == []


class _Lost(_Hooked):
    """The answer to the first pin ``match(body)`` picks never comes:
    ``exc`` is raised after the server took the pin, or before it reached
    the server with ``sent`` false; ``meanwhile`` runs in between."""

    def __init__(self, s, match, exc, *, sent=True, meanwhile=None):
        super().__init__(s)
        self.match, self.exc, self.sent, self.meanwhile = match, exc, sent, meanwhile
        self.lost = False

    def post(self, path, body):
        lose = path == "/v1/cluster/pin" and not self.lost and self.match(body)
        self.lost = self.lost or lose
        if lose and not self.sent:
            raise self.exc
        got = super().post(path, body)
        if lose:
            if self.meanwhile is not None:
                self.meanwhile()
            raise self.exc
        return got


def _cuts(cut):
    return lambda body: body.get("cuts") == [cut]


TIMED_OUT = B.TimedOut("POST /v1/cluster/pin: no answer in 600 s")


@pytest.mark.parametrize("exc, sent", [(KeyboardInterrupt(), True), (TIMED_OUT, True),
                                       (TIMED_OUT, False)],
                         ids=["ctrl-c", "timeout", "never-sent"])
def test_a_first_arm_pin_whose_answer_is_lost_is_settled_from_the_servers_pin(s, exc, sent):
    """Ctrl-C or the client's timeout while the server unloads the model:
    the pin it took is the bench's, put back at the end; one it never got
    leaves nothing to put back."""
    api = _Lost(s, _cuts(1), exc, sent=sent)
    said: list = []
    if isinstance(exc, KeyboardInterrupt) or not sent:
        with pytest.raises(type(exc)):
            B.bench(api, "tiny", cuts=((1,), (2,)), repeat=1, log=said.append)
    else:
        doc = B.bench(api, "tiny", cuts=((1,), (2,)), repeat=1, log=said.append)
        assert doc["meta"]["restore"] == "done" and list(doc["results"]) == [
            "alpha,beta|1", "alpha,beta|2"]
        assert all("error" not in r for r in doc["results"].values())
    assert _pins(s) == []
    assert not [ln for ln in said if "changed" in ln], said
    if not sent:
        # The server never had a pin of the bench, so none was put back.
        assert not [b for p, b in api.posts if p == "/v1/cluster/pin"]


def test_a_later_arm_pin_whose_answer_is_lost_is_put_back(s):
    said: list = []
    with pytest.raises(KeyboardInterrupt):
        B.bench(_Lost(s, _cuts(2), KeyboardInterrupt()), "tiny", cuts=((1,), (2,)), repeat=1,
                log=said.append)
    assert _pins(s) == []
    assert not [ln for ln in said if "changed" in ln], said


def test_a_pin_another_client_sets_while_an_answer_is_lost_is_left(s):
    def user():
        _pin(s, "tiny", nodes=["alpha", "beta"], cuts=[3])

    with pytest.raises(B.BenchError, match="was changed while the bench ran"):
        B.bench(_Lost(s, _cuts(1), TIMED_OUT, meanwhile=user), "tiny", cuts=((1,), (2,)),
                repeat=1)
    assert _pins(s) == [{"file": "tiny.gguf", "nodes": ["alpha", "beta"], "cuts": [3]}]


@pytest.mark.parametrize("sent", [True, False], ids=["taken", "never-sent"])
def test_a_put_back_whose_answer_is_lost_is_settled_from_the_servers_pin(s, sent):
    said: list = []
    api = _Lost(s, lambda body: "nodes" not in body, TIMED_OUT, sent=sent)
    if sent:
        doc = B.bench(api, "tiny", cuts=((1,),), repeat=1, log=said.append)
        assert doc["meta"]["restore"] == "done" and _pins(s) == []
    else:
        with pytest.raises(B.TimedOut):
            B.bench(api, "tiny", cuts=((1,),), repeat=1, log=said.append)
        (line,) = [ln for ln in said if "was not put back" in ln]
        assert "curl -X POST" in line and _pins(s) == [
            {"file": "tiny.gguf", "nodes": ["alpha", "beta"], "cuts": [1]}]


def test_a_bench_does_not_start_inside_another_benchs_arm(s):
    """Bench B starts while bench A's first arm is pinned; A then runs to
    its end and puts its pin back."""
    refused: list = []

    def b_starts(n):
        if n == 0:
            plan = s.client.post("/v1/cluster/plan", headers=AUTH, json={"model": "tiny"})
            assert plan.json()["pin"] == {"nodes": ["alpha", "beta"], "cuts": [1],
                                          "learn": False, "bench": True}
            with pytest.raises(B.BenchError) as e:
                B.bench(_Hooked(s), "tiny", cuts=((2,),), repeat=1)
            refused.append(str(e.value))

    doc = B.bench(_Hooked(s, hook=b_starts), "tiny", cuts=((1,), (3,)), repeat=1)
    assert doc["meta"]["restore"] == "done" and _pins(s) == []
    (why,) = refused
    assert why.startswith("another bench is running on tiny (its arm's pin is nodes "
                          "['alpha', 'beta'] and cuts [1])")
    assert "drop the pin with: curl -X POST" in why and '{"model": "tiny"}' in why


def test_a_busy_pin_is_sent_again_until_the_wait_ends(monkeypatch):
    """A model that stays in use: the pin is sent every _RETRY_S seconds
    and no more once ``wait`` has passed."""
    now = [0.0]

    class Busy:
        posts = 0

        def post(self, path, body):
            Busy.posts += 1
            assert Busy.posts < 100, "the pin is still sent past the wait"
            return {"busy": True, "pin": {"nodes": ["alpha", "beta"], "cuts": [1]}}

    from types import SimpleNamespace

    monkeypatch.setattr(B, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda dt: now.__setitem__(0, now[0] + dt)))
    pinner = B._Pinner(Busy(), "tiny", None, wait=1.0, say=lambda line: None)
    assert pinner.send({"nodes": ["alpha", "beta"], "cuts": [1]})["busy"]
    assert now[0] == pytest.approx(1.0) and Busy.posts == 1 + round(1.0 / B._RETRY_S)


def test_a_model_in_use_is_pinned_once_its_requests_end(s):
    """A request that holds the model when the next arm pins it, as one
    whose [DONE] came before its release: the pin is sent again until the
    model unloads, and the arm runs at its own placement."""
    held = []

    def hold(n):
        if n == 1:      # the first arm's timed request holds the model a while
            held.append(s.alpha.pool.acquire(s.path, None, "auto", build_spec=Spec()))
            threading.Timer(1.0, lambda: s.alpha.pool.release(held[0])).start()

    api = _Hooked(s, hook=hold)
    doc = B.bench(api, "tiny", cuts=((1,), (2,)), repeat=1, restore_wait=30)
    assert doc["meta"]["restore"] == "done"
    second = [b for p, b in api.posts if p == "/v1/cluster/pin" and b.get("cuts") == [2]]
    assert len(second) >= 2, second
    # Sent again, the pin expects itself.
    assert second[-1]["expect"] == {"nodes": ["alpha", "beta"], "cuts": [2],
                                    "learn": False, "bench": True}
    r = doc["results"]["alpha,beta|2"]
    assert "error" not in r and r["placed"]["cuts"] == [2]


def test_a_put_back_the_model_holds_past_the_wait_gives_the_command(s, capsys,
                                                                     monkeypatch, tmp_path):
    held = []

    def hold(n):
        if n == 1:      # the last timed request holds the model
            held.append(s.alpha.pool.acquire(s.path, None, "auto", build_spec=Spec()))

    said = []
    try:
        doc = B.bench(_Hooked(s, hook=hold), "tiny", cuts=((1,),), repeat=1,
                      restore_wait=0.3, log=said.append)
    finally:
        for e in held:
            s.alpha.pool.release(e)
    assert doc["meta"]["restore"] == "busy"
    (line,) = [ln for ln in said if "still in use" in ln]
    assert "curl -X POST" in line and "/v1/cluster/pin" in line and '"model": "tiny"' in line
    # The old pin is stored; only the unload waits.
    assert _pins(s) == []
    # The command exits 1 unless the pin was put back.
    monkeypatch.setattr(B, "bench", lambda *a, **k: doc)
    out = tmp_path / "b.json"
    assert cli.cmd_cluster(["bench", "tiny", "--url", "http://x", "--out", str(out),
                            "--config", _config(tmp_path)]) == 1
    assert json.loads(out.read_text())["meta"]["restore"] == "busy"


def test_a_busy_arm_pin_past_the_wait_stops_the_bench(s):
    held = [s.alpha.pool.acquire(s.path, None, "auto", build_spec=Spec())]
    try:
        with pytest.raises(B.BenchError, match="stayed in use"):
            B.bench(_Hooked(s), "tiny", cuts=((1,),), repeat=1, restore_wait=0.3)
    finally:
        s.alpha.pool.release(held[0])
    assert _pins(s) == []


# What each arm measures.

def test_each_step_arm_reads_only_its_own_timed_stages(s):
    doc = B.bench(_Hooked(s), "tiny", sweep="prefill-step", steps=(16, 32, 64), cuts=((2,),),
                  repeat=1)
    counts = [r["hops"][0]["prefill"]["count"] for r in doc["results"].values()]
    samples = [r["measured"]["nodes"]["beta"]["prefill_samples"]
               for r in doc["results"].values()]
    saved = B.profile_doc(doc, chip="Apple M1")
    assert (counts, samples, saved["nodes"]["beta"]["prefill_samples"]) == (
        [1, 1, 1], [1, 1, 1], 3)


def test_a_failed_request_is_kept_and_left_out_of_the_medians(s):
    class Flaky(_Hooked):
        def complete(self, model, prompt, max_tokens):
            if self.n == 2:
                self.n += 1
                raise B.RequestError("the stream reported an error: the link broke")
            return super().complete(model, prompt, max_tokens)

    said = []
    doc = B.bench(Flaky(s), "tiny", cuts=((2,),), repeat=3, log=said.append)
    r = doc["results"]["alpha,beta|2"]
    assert r["failed"] == 1 and r["requests"][1] == {
        "error": "the stream reported an error: the link broke"}
    assert r["decode_tok_s"]["n"] == 2 and "error" not in r
    assert any("the link broke" in line for line in said)


def test_an_arm_split_elsewhere_than_its_placement_is_an_error(s):
    _pin(s, "tiny", nodes=["alpha", "beta"], cuts=[2])
    api = _Hooked(s)
    arm = B.Arm("alpha,beta|1", ("alpha", "beta"), (1,), 16, pin=False)
    r = B.run_arm(api, "tiny", "tiny.gguf", arm, max_tokens=3, repeat=1)
    assert r["placed"] == {"nodes": ["alpha", "beta"], "cuts": [2]}
    assert "not at the arm's placement" in r["error"]
    assert B.best_of({"x": r}) == {}


def test_a_status_round_trip_in_milliseconds_is_kept_in_seconds():
    class Status:
        def get(self, path):
            return {"peers": [{"name": "beta", "up": True, "rtt_ms": 2.0, "node_id": "n"},
                              {"name": "gamma", "up": False, "detail": "down"}]}

    links = B.measure_links(Status(), 2)
    assert links["beta"]["rtt_s"] == {"median": 0.002, "min": 0.002, "max": 0.002, "n": 2}
    assert links["gamma"]["up"] is False


class _PlanApi:
    """Every legal cut of a 64-layer model fits from ``lo`` to ``hi``; the
    planner's own cut is 20."""

    def __init__(self, lo=1, hi=63):
        self.lo, self.hi, self.plans = lo, hi, 0

    def post(self, path, body):
        assert path == "/v1/cluster/plan"
        self.plans += 1
        cuts = list(body.get("cuts") or [20])
        fits = all(self.lo <= c <= self.hi for c in cuts)
        return {"plan": {"kind": "split", "fits": fits, "nodes": ["alpha", "beta"],
                         "cuts": cuts, "reasons": ["it fits" if fits else "beta is short"]}}


def _auto(api):
    base = {"plan": {"kind": "local", "fits": True, "nodes": ["alpha"], "cuts": [],
                     "reasons": []}, "cuts": list(range(1, 64))}
    arms, skipped = B.plan_arms(api, "big", base, "alpha", {"beta": {"up": True}},
                                sweep="cuts")
    return [a.cuts[0] for a in arms], skipped


def test_the_sweep_runs_the_planners_cut_and_five_more_over_the_cuts_that_fit():
    cuts, skipped = _auto(_PlanApi())
    assert cuts == [20, 1, 16, 32, 48, 63] and skipped == []
    api = _PlanApi(12, 40)
    cuts, skipped = _auto(api)
    assert cuts[0] == 20 and len(cuts) == 6 and (min(cuts), max(cuts)) == (12, 40)
    assert skipped == [] and api.plans < 30


# The client.

@pytest.fixture
def stream(request):
    """A server whose /v1/completions stream is ``request.param``: 'error'
    sends a text then an error event, 'drop' a text then closes without the
    last chunk, 'junk' a line that is not JSON, 'slow' nothing until the
    test ends."""
    mode = request.param
    release = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def chunk(text):
                data = text.encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            if mode == "slow":
                release.wait(60)
                self.close_connection = True
                return
            chunk('data: {"choices": [{"text": "a"}]}\n\n')
            if mode == "error":
                chunk('data: {"error": {"message": "the link broke"}}\n\n')
            elif mode == "junk":
                chunk("data: {not json\n\n")
            if mode != "drop":
                chunk("data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            self.close_connection = True

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        release.set()
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("stream, why", [
    ("error", "the stream reported an error: the link broke"),
    ("drop", "the stream"),
    ("junk", "not JSON"),
    ("slow", "0.3 s"),
], indirect=["stream"])
def test_a_stream_that_fails_fails_its_request(stream, why):
    api = B.Api(stream, None, timeout=0.3)
    with pytest.raises(B.RequestError, match=why):
        api.complete("tiny", B.prompt_of(16), 4)


def test_a_refused_profile_save_still_writes_the_results(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    doc = {"meta": {"node_id": "f" * 32, "node": "studio", "profile": None, "skipped": [],
                    "best": {}, "restore": "done", "links": {}},
           "models": [{"identity": "ab" * 32, "file": "tiny.gguf", "model_type": "llama",
                       "n_layers": 4}], "results": {}, "config": {}}
    monkeypatch.setattr(B, "bench", lambda *a, **k: doc)
    out = tmp_path / "bench.json"
    argv = ["bench", "tiny", "--url", "http://x", "--save-profile", "--out", str(out),
            "--config", _config(tmp_path)]
    assert cli.cmd_cluster(argv) == 1
    assert out.exists() and "the profile was not saved" in capsys.readouterr().err
    # A server that could not read the file gives no identity to save under.
    doc["meta"]["node_id"] = ClusterHome().node_id()
    doc["models"][0]["identity"] = None
    out.unlink()
    assert cli.cmd_cluster(argv) == 1
    assert out.exists() and "no name to be saved under" in capsys.readouterr().err
    # Saved with a valid measured arm, it exits 0.
    doc["models"][0]["identity"] = "ab" * 32
    doc["results"] = {"a": {
        "ttft_s": B.spread([0.1]), "prefill_tok_s": B.spread([100.0]),
        "decode_tok_s": B.spread([50.0]), "requests": [{}], "failed": 0,
        "measured": {"nodes": {"studio": profile.node_entry(
            decode_layer_s=1e-3, decode_samples=2)}, "links": {}},
    }}
    assert cli.cmd_cluster(argv) == 0


# H15: prompt_of leaves BOS + nonce headroom for prefill_step_size, and
# coordinator._phase classifies 1-token forwards as decode even under
# cb_phase == "prefill".

def test_prompt_of_margin_and_single_token_phase_is_decode(monkeypatch):
    import mlx.core as mx

    from gmlx.cluster import coordinator
    from gmlx.serve import cb_phase

    p = B.prompt_of(2048)
    nonce, *words = p.split()
    assert len(nonce) == 12
    assert len(words) == 2032
    # Worst-case 1 token per hex char + BOS + separator + 2032 words <= 2048.
    assert len(nonce) + 2 + len(words) <= 2048

    monkeypatch.setattr(cb_phase, "snapshot", lambda: ("prefill", None, False))
    assert coordinator._phase(mx.zeros((1, 1, 8))) == "decode"
    assert coordinator._phase(mx.zeros((1, 4, 8))) == "prefill"



# M18: run_arm retries a failed warm once and fails the arm without running
# timed rows if warm still errors; --save-profile refuses to overwrite an
# existing profile when no arm produced node measurements.

def test_failed_warm_retries_once_and_empty_bench_does_not_clobber_profile(
        monkeypatch, tmp_path, capsys):
    calls: list = []

    class _FailWarmApi:
        def get(self, path):
            return {"splits": []}

        def post(self, path, body):
            return {"pin": body}

        def complete(self, model, prompt, max_tokens):
            calls.append(prompt)
            raise B.RequestError("backend stalled")

    arm = B.Arm(key="a", nodes=("alpha", "beta"), cuts=(2,), prompt_tokens=64, pin=False)
    res = B.run_arm(_FailWarmApi(), "tiny", "tiny.gguf", arm, max_tokens=4, repeat=5,
                    pinner=None, say=lambda _: None)
    assert "error" in res and "warm request failed" in res["error"]
    assert res["requests"] == [] and len(calls) == 2

    # Existing valid profile must survive --save-profile when all arms errored.
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    home = ClusterHome()
    ident = "ab" * 32
    existing = {"file": "tiny.gguf", "model_type": "llama", "n_layers": 4,
                "updated": 1.0, "source": "bench", "best": {},
                "nodes": {"studio": profile.node_entry(decode_layer_s=2e-3, decode_samples=3)},
                "links": {}}
    saved_path = profile.save(home, ident, existing)
    before = saved_path.read_text()

    errored_doc = {
        "meta": {"node_id": home.node_id(), "node": "studio", "profile": None,
                 "skipped": [], "best": {}, "restore": "done", "links": {}},
        "models": [{"identity": ident, "file": "tiny.gguf", "model_type": "llama",
                    "n_layers": 4}],
        "results": {"a": res},
        "config": {},
    }
    monkeypatch.setattr(B, "bench", lambda *a, **k: errored_doc)
    rc = cli.cmd_cluster(["bench", "tiny", "--url", "http://x", "--save-profile",
                          "--config", _config(tmp_path)])
    assert rc == 1
    assert "left unchanged" in capsys.readouterr().err
    assert saved_path.read_text() == before


# bench --out removes its temporary file if os.replace fails.

def test_bench_out_cleans_up_temp_file_on_replace_failure(monkeypatch, tmp_path, capsys):
    import os

    doc = {
        "meta": {"node_id": "f" * 32, "node": "studio", "profile": None,
                 "skipped": [], "best": {}, "restore": "done", "links": {}},
        "models": [{"identity": "ab" * 32, "file": "tiny.gguf", "model_type": "llama",
                    "n_layers": 4}],
        "results": {}, "config": {},
    }
    monkeypatch.setattr(B, "bench", lambda *a, **k: doc)
    out = tmp_path / "bench.json"

    def fail_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    rc = cli.cmd_cluster(["bench", "tiny", "--url", "http://x", "--out", str(out),
                          "--config", _config(tmp_path)])
    assert rc == 1
    assert "was not written" in capsys.readouterr().err
    leftover = [p.name for p in tmp_path.iterdir() if p.name.startswith(".bench.json.")]
    assert leftover == []


# _Pinner.settle compares learn/bench flags so an arm matching an existing
# user pin is restored on timeout/Ctrl-C and refused when never applied;
# _restore prints its curl hint even if settle() fails or is interrupted.

def test_pinner_settle_tracks_bench_flags_and_restore_prints_curl_when_unreachable():
    before = {"nodes": ["alpha", "beta"], "cuts": [2]}
    arm_pin = {"nodes": ["alpha", "beta"], "cuts": [2]}
    extra = {"learn": False, "bench": True}
    posted: list[dict] = []

    class _ArrivedApi:
        root = "http://127.0.0.1:8080"
        key = None

        def __init__(self):
            self.server_pin = dict(before)

        def post(self, path, body):
            posted.append(body)
            if body.get("bench"):
                # Request arrived on server, then reply timed out.
                self.server_pin = {
                    "nodes": list(body["nodes"]), "cuts": list(body["cuts"]),
                    "learn": body.get("learn", True), "bench": True,
                }
                raise B.BenchError("timed out waiting for pin reply")
            self.server_pin = {
                "nodes": list(body["nodes"]), "cuts": list(body["cuts"]),
                "learn": body.get("learn", True), "bench": body.get("bench", False),
            }
            return {"pin": dict(self.server_pin), "busy": False}

    api = _ArrivedApi()
    say_lines: list[str] = []
    pinner = B._Pinner(api, "tiny", before, wait=0.0, say=say_lines.append)
    # Simulate _plan returning server_pin with bench=True, learn=False.
    orig_plan = B._plan
    B._plan = lambda _api, _model: {"pin": dict(api.server_pin)}
    try:
        with pytest.raises(B.BenchError):
            pinner.send(arm_pin, extra)
        assert pinner.unsure is True
        # _restore settles, sees moved=True because bench/learn changed, and puts back before.
        assert B._restore(pinner, before, say_lines.append) == "done"
        assert api.server_pin["bench"] is False and api.server_pin["learn"] is True
        assert len(posted) == 2

        # Pre-arrival failure on matching user pin: run_arm must raise instead of
        # mistaking the unchanged user pin for an applied bench pin.
        api.server_pin = dict(before)
        pinner2 = B._Pinner(api, "tiny", before, wait=0.0, say=say_lines.append)

        def _drop_before_arrival(path, body):
            raise B.BenchError("connection reset before send")

        api.post = _drop_before_arrival
        arm = B.Arm(key="2", nodes=("alpha", "beta"), cuts=(2,), prompt_tokens=64, pin=True)
        with pytest.raises(B.BenchError, match="connection reset"):
            B.run_arm(api, "tiny", "tiny.gguf", arm, max_tokens=4, repeat=1,
                      pinner=pinner2, say=say_lines.append)
        assert pinner2.moved is False

        # Unreachable server during _restore's settle() must print manual curl hint.
        pinner3 = B._Pinner(api, "tiny", before, wait=0.0, say=say_lines.append)
        pinner3.unsure = True
        pinner3.sent = arm_pin
        pinner3.sent_state = B._pin_state(arm_pin, extra)
        B._plan = lambda _api, _model: (_ for _ in ()).throw(B.BenchError("server down"))
        hints: list[str] = []
        with pytest.raises(B.BenchError, match="server down"):
            B._restore(pinner3, before, hints.append)
        assert any("curl -X POST" in line and "/v1/cluster/pin" in line for line in hints)

        # KeyboardInterrupt during the second settle() after send(before) fails
        # while unsure must also print the manual curl restore hint.
        pinner4 = B._Pinner(api, "tiny", before, wait=0.0, say=say_lines.append)
        pinner4.moved = True
        pinner4.last_state = B._pin_state(arm_pin, extra)
        api.post = _drop_before_arrival
        B._plan = lambda _api, _model: (_ for _ in ()).throw(KeyboardInterrupt)
        hints_kb: list[str] = []
        with pytest.raises(KeyboardInterrupt):
            B._restore(pinner4, before, hints_kb.append)
        assert any("curl -X POST" in line and "/v1/cluster/pin" in line for line in hints_kb)
    finally:
        B._plan = orig_plan


# --save-profile refuses a prefill-only (--max-tokens 1, 0 decode steps) run
# so it does not overwrite a valid saved profile on disk.

def test_save_profile_refuses_prefill_only_max_tokens_one_run(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    home = ClusterHome()
    ident = "cd" * 32
    existing = {"file": "tiny.gguf", "model_type": "llama", "n_layers": 4,
                "updated": 1.0, "source": "bench", "best": {},
                "nodes": {"studio": profile.node_entry(decode_layer_s=2e-3, decode_samples=3)},
                "links": {}}
    saved_path = profile.save(home, ident, existing)
    before = saved_path.read_text()

    prefill_only_doc = {
        "meta": {"node_id": home.node_id(), "node": "studio", "profile": None,
                 "skipped": [], "best": {}, "restore": "done", "links": {}},
        "models": [{"identity": ident, "file": "tiny.gguf", "model_type": "llama",
                    "n_layers": 4}],
        "results": {
            "2": {
                "nodes": ["studio", "beta"], "cuts": [2], "prompt_tokens": 512,
                "requests": [{"prompt_tokens": 512, "completion_tokens": 1}],
                "failed": 0, "since": 1,
                "ttft_s": B.spread([0.1]), "prefill_tok_s": B.spread([5120.0]),
                "decode_tok_s": B.spread(()), "completion_tokens": B.spread([1]),
                "hops": [],
                "measured": {
                    "nodes": {
                        "studio": {
                            "node_id": home.node_id(), "chip": "Apple M3",
                            "decode_layer_s": None, "decode_samples": 0,
                            "prefill_layer_s": 1e-4, "prefill_fixed_s": 0.0,
                            "prefill_samples": 1,
                        },
                    },
                    "links": {},
                },
            },
        },
        "config": {},
    }
    monkeypatch.setattr(B, "bench", lambda *a, **k: prefill_only_doc)
    rc = cli.cmd_cluster(["bench", "tiny", "--url", "http://x", "--max-tokens", "1",
                          "--save-profile", "--config", _config(tmp_path)])
    assert rc == 1
    assert "left unchanged" in capsys.readouterr().err
    assert saved_path.read_text() == before


def test_run_arm_reconfirms_busy_after_lost_pin_reply_settles(s):
    """When a pin reply is lost while the model stays busy, settle() confirms
    the pin was set and run_arm re-sends an idempotent pin so busy: True is
    not silently dropped."""
    entry = s.alpha.pool.acquire(s.path, None, "auto", build_spec=Spec())
    try:
        api = _Lost(s, _cuts(1), TIMED_OUT, sent=True)
        pinner = B._Pinner(api, "tiny", None, wait=0.0, say=lambda _line: None)
        arm = B.Arm("alpha,beta|1", ("alpha", "beta"), (1,), 64)
        with pytest.raises(B.BenchError, match="stayed in use by other requests"):
            B.run_arm(api, "tiny", "tiny.gguf", arm, max_tokens=4, repeat=1, pinner=pinner)
    finally:
        s.alpha.pool.release(entry)
        _pin(s, "tiny")
