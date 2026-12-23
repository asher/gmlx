"""The /v1/systemone route: model policy, status codes, body shapes,
admission, logging and the engine-thread job, on a diffusion model and on a
text model that answers with the letter readout. The readers are scripted
and the engine is a ResponseGenerator shell, so no model loads."""

from __future__ import annotations

import contextlib
import importlib
import logging
import math
import queue
import random
import re
import threading
import types
import zlib
from pathlib import Path

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

from fastapi.testclient import TestClient  # noqa: E402

import gmlx.gen.diffusion as diffusion  # noqa: E402
import gmlx.serve.bridge_vlm as serving  # noqa: E402
import gmlx.systemone.ar_reader as ar_reader  # noqa: E402
import gmlx.systemone.engine as engine_mod  # noqa: E402
from gmlx import lora_rows  # noqa: E402
from gmlx.config import SystemoneCfg, build_config  # noqa: E402
from gmlx.serve.engine_jobs import install_engine_jobs  # noqa: E402
from gmlx.serve.patches import _common as sp_common  # noqa: E402
from gmlx.serve.patches import systemone as route  # noqa: E402
from gmlx.serve.residency import _GenerationGuard  # noqa: E402
from gmlx.systemone.reads import Cancelled, ReadResult, SampleRead, SlotRead  # noqa: E402

_APP = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
_GEN = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
_RUNTIME = importlib.import_module("gmlx._vendor.mlx_vlm.server.runtime").runtime

_SPECIAL = {"<bos>": 2, "<|think|>": 98, "<|channel>": 100, "<channel|>": 101,
            "<|turn>": 105, "<turn|>": 106, "\n": 107}
_PIECE = re.compile(r"<[^<>\s]+>|\n| ?[^\s<]+| ")


class _Tok:
    """Word-level tokenizer: tags and newlines are single ids, a word with
    its leading space is one id."""

    bos_token = "<bos>"

    def __init__(self):
        self.by_id = {v: k for k, v in _SPECIAL.items()}

    def encode(self, text, add_special_tokens=True):
        ids = [2] if add_special_tokens else []
        for piece in _PIECE.findall(text):
            tid = _SPECIAL.get(piece)
            if tid is None:
                tid = 1000 + zlib.crc32(piece.encode()) % 50000
            self.by_id[tid] = piece
            ids.append(tid)
        return ids

    def decode(self, ids):
        return "".join(self.by_id.get(int(i), "?") for i in ids)

    def apply_chat_template(self, msgs, **kwargs):
        return _render(msgs, **kwargs)


def _render(msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=False):
    assert all(isinstance(m["content"], str) for m in msgs)
    think = "<|think|>\n" if enable_thinking else ""
    out = "<bos>"
    for m in msgs:
        body = (think if m["role"] == "system" else "") + m["content"]
        out += f"<|turn>{m['role']}\n{body}<turn|>\n"
    return out + "<|turn>model\n"


class _Cache:
    def __init__(self, ids):
        self.ids = list(ids)

    def extend(self, ids):
        self.ids += list(ids)


class _Reader:
    """Scripted reader: each slot's label distribution depends only on the
    seed and the slot position."""

    built = []
    mode = "ok"

    def __init__(self, model, *, prefill_step_size):
        self.calls = []
        _Reader.built.append(self)

    def prefill(self, ids):
        return _Cache(ids)

    def read(self, prompt, req, *, should_stop=None):
        if _Reader.mode == "slow":
            while not should_stop():
                threading.Event().wait(0.005)
            raise Cancelled("stopped")
        if _Reader.mode == "boom":
            raise RuntimeError("reader failed")
        self.calls.append(("read", tuple(req.seeds)))
        samples = []
        for seed in req.seeds:
            slots = []
            for slot in req.slots:
                rng = random.Random(seed * 1000 + slot.pos)
                logits = [rng.random() * 3 for _ in slot.label_ids]
                z = math.log(sum(math.exp(x) for x in logits))
                top = {lid: x - z for lid, x in zip(slot.label_ids, logits)}
                best = max(top, key=lambda k: top[k])
                slots.append(SlotRead(argmax_id=best, top=top))
            samples.append(SampleRead(seed=seed, canvas_in=(), slots=tuple(slots)))
        return ReadResult(samples=tuple(samples), prompt_len=len(prompt.ids),
                          timing_ms={})

    def think(self, prompt_ids, budget, *, stop_id, canvas_width, processor,
              backend, should_stop=None):
        self.calls.append(("think", budget, canvas_width))
        return [3000, 3001], {"tokens": 2, "closed": True, "ms": 1.0}


class _LetterReader:
    """Scripted letter reader: each letter's score is a hash of the prompt
    ids and the letter."""

    built = []
    seen_tails = []
    mode = "ok"

    def __init__(self, model, letter_ids):
        self.forwards = 0
        self.path = "rows"
        self.scopes = []
        _LetterReader.built.append(self)

    def check(self, rows_scope=None):
        return self.path

    def bind(self, rows_scope=None):
        self.scopes.append(rows_scope)
        return self

    def prefill(self, ids):
        self.forwards += 1
        yield
        return list(ids)

    def tails(self, prefix, prefix_ids, tails):
        while _LetterReader.mode == "slow":
            yield
        self.forwards += 1
        _LetterReader.seen_tails.extend(list(t) for t in tails)
        yield
        return [[zlib.crc32(repr((prefix_ids + t, i)).encode()) / 2**32 * 6
                 for i in range(52)] for t in tails]


class _Metrics:
    def __init__(self):
        self.events = []

    def begin_request(self, **kw):
        self.events.append(("begin", kw))

    def record_success(self, envelope):
        self.events.append(("success", envelope))

    def record_failure(self, **kw):
        self.events.append(("failure", kw))


def _engine_shell(diffusion_model=True):
    cls = _GEN.ResponseGenerator
    rg = object.__new__(cls)
    rg._stop = False
    rg.requests = queue.Queue()
    rg._cancel_lock = threading.Lock()
    rg._cancelled = set()
    rg._ready = threading.Event()
    rg._ready.set()
    rg._load_error = None
    rg.model = types.SimpleNamespace(
        diffusion=diffusion_model,
        config=types.SimpleNamespace(canvas_length=256))
    rg.processor = _Tok()
    rg.config = types.SimpleNamespace(eos_token_id=1)
    rg.tokenizer = types.SimpleNamespace()
    rg._tokenizer_lock = threading.Lock()
    rg.prefill_step_size = 512
    thread = threading.Thread(target=rg._run_diffusion, daemon=True)
    thread.start()
    return rg, thread


@pytest.fixture
def app(monkeypatch):
    saved_routes = sp_common._snapshot_routes(_APP.app)
    saved = (_APP.get_cached_model, _RUNTIME.response_generator,
             _RUNTIME.metrics)
    cls = _GEN.ResponseGenerator
    monkeypatch.setattr(cls, "_generate_diffusion", cls._generate_diffusion)
    install_engine_jobs()
    monkeypatch.setattr(engine_mod, "StructuredReader", _Reader)
    monkeypatch.setattr(ar_reader, "LetterReader", _LetterReader)
    monkeypatch.setattr(engine_mod, "engine_scope",
                        lambda model, seed: contextlib.nullcontext())
    monkeypatch.setattr(diffusion, "is_diffusion_model",
                        lambda m: bool(getattr(m, "diffusion", False)))
    _Reader.built.clear()
    _Reader.mode = "ok"
    _LetterReader.built.clear()
    _LetterReader.seen_tails.clear()
    _LetterReader.mode = "ok"
    engines = []
    state = types.SimpleNamespace(loaded=[], engines=engines)

    def use(rg_or_guard=None, *, diffusion_model=True, cfg=None):
        rg, thread = _engine_shell(diffusion_model)
        engines.append((rg, thread))
        _RUNTIME.response_generator = (rg if rg_or_guard is None
                                       else rg_or_guard(rg))
        state.rg = rg
        route.install_systemone_route(cfg or SystemoneCfg())
        return TestClient(_APP.app)

    def fake_get_cached_model(model, *a, **k):
        state.loaded.append(model)
        return None, None, None

    _APP.get_cached_model = fake_get_cached_model
    _RUNTIME.metrics = _Metrics()
    state.use = use
    state.metrics = _RUNTIME.metrics
    yield state
    for rg, thread in engines:
        rg._stop = True
        rg.requests.put(None)
        thread.join(timeout=5)
    sp_common._restore_routes(_APP.app, saved_routes)
    (_APP.get_cached_model, _RUNTIME.response_generator,
     _RUNTIME.metrics) = saved


def _ticket(**extra):
    body = {
        "model": "jev-latest",
        "state": {"ticket": "Everything is down and we have a demo at noon."},
        "questions": {
            "urgent": {"type": "noul",
                       "instructions": "Does the customer need a reply within the hour?"},
            "team": {"type": "choice",
                     "criteria": {"billing": "money", "infra": "outages"}},
            "severity": {"type": "score", "criteria": ["low", "mid", "high"]},
        },
    }
    body.update(extra)
    return body


# model policy

@pytest.fixture
def registry():
    serving.clear_resolved_models()

    def register(models, *, aliases=None, defaults=None, systemone=None):
        server = {"host": "127.0.0.1", "port": 8080}
        if defaults:
            server["defaults"] = {"model": defaults}
        if systemone:
            server["systemone"] = systemone
        cfg = build_config({
            "server": server,
            "profiles": {"fast": {"sampling": {"temperature": 0.1}}},
            "models": {m: {"path": f"/abs/{m}.gguf"} for m in models},
            "aliases": aliases or {},
        })
        serving.register_resolved_models(cfg)
    yield register
    serving.clear_resolved_models()


def test_without_a_config_the_model_field_passes_verbatim():
    assert route._pick_model("jev-latest", None, SystemoneCfg()) == "jev-latest"
    assert route._pick_model(None, None, SystemoneCfg()) == ""


def test_a_served_id_alias_or_profile_address_resolves(registry):
    registry(["dg", "other"], aliases={"diffuse": "dg@fast"})
    cfg = SystemoneCfg(model="other")
    assert route._pick_model("dg", None, cfg) == "dg"
    assert route._pick_model("diffuse", None, cfg) == "diffuse"
    assert route._pick_model("dg@fast", None, cfg) == "dg@fast"


def test_an_unknown_or_absent_model_falls_back_in_order(registry):
    registry(["dg", "other"], defaults="other")
    for field in ("jev-latest", None, ""):
        assert route._pick_model(field, None, SystemoneCfg(model="dg")) == "dg"
        assert route._pick_model(field, None, SystemoneCfg()) == ""
    serving.clear_resolved_models()
    registry(["dg"])
    assert route._pick_model("jev-latest", None, SystemoneCfg()) == ""


def test_the_body_profile_reaches_the_last_step(registry):
    registry(["dg"])
    with pytest.raises(serving.UnknownProfile):
        route._pick_model("jev-latest", "nope", SystemoneCfg())


def test_a_mistyped_name_keeps_its_404_and_an_absent_one_its_own_error(registry):
    registry(["dg", "other"])
    with pytest.raises(serving.ModelNotFound) as info:
        route._pick_model("dgg", None, SystemoneCfg())
    assert "dgg" in str(info.value)
    with pytest.raises(serving.NoModelSpecified):
        route._pick_model(None, None, SystemoneCfg())


def test_the_404_body_names_what_the_client_sent(app, registry):
    registry(["dg", "other"])
    client = app.use()
    r = client.post("/v1/systemone", json=_ticket(model="dgg"))
    assert r.status_code == 404, r.text
    assert "dgg" in r.text
    assert app.metrics.events[-1][0] == "failure"


def test_the_fallback_model_is_the_one_loaded_and_echoed(app, registry):
    registry(["dg", "other"], systemone={"model": "dg"})
    client = app.use()
    r = client.post("/v1/systemone", json=_ticket())
    assert r.status_code == 200, r.text
    assert app.loaded == ["dg"]
    assert r.json()["model"] == "dg"


def test_the_live_config_wins_over_the_installed_settings(app, registry):
    registry(["dg", "other"], systemone={"model": "dg", "max_questions": 2})
    client = app.use(cfg=SystemoneCfg(model="other"))
    r = client.post("/v1/systemone", json=_ticket())
    assert r.status_code == 422 and "at most 2" in r.text
    serving.clear_resolved_models()
    registry(["dg", "other"], systemone={"model": "other"})
    r = client.post("/v1/systemone", json=_ticket())
    assert r.status_code == 200 and app.loaded[-1] == "other"


# status codes

@pytest.mark.parametrize("kwargs,status,kind", [
    ({"content": b"{", "headers": {"content-type": "application/json"}},
     400, "invalid_request_error"),
    ({"json": [1, 2]}, 400, "invalid_request_error"),
    ({"json": _ticket(images=["data:image/png;base64,AA"])}, 400,
     "invalid_request_error"),
    ({"files": {"image": ("a.png", b"x")}}, 400, "invalid_request_error"),
    ({"json": {"state": "s", "questions": {}}}, 422, "validation_error"),
    ({"json": _ticket(seed="x")}, 422, "validation_error"),
    ({"json": {"questions": {"a": {"type": "noul"}}}}, 422, "validation_error"),
])
def test_bad_requests_get_their_status(app, kwargs, status, kind):
    client = app.use()
    r = client.post("/v1/systemone", **kwargs)
    assert r.status_code == status, r.text
    assert r.json()["error"]["type"] == kind
    assert [e[0] for e in app.metrics.events] == ["begin", "failure"]
    assert _Reader.built == []


def test_images_are_refused_by_name(app):
    r = app.use().post("/v1/systemone",
                       json=_ticket(images=["data:image/png;base64,AA"]))
    assert "text-only" in r.json()["error"]["message"]


def _letter_ticket(**extra):
    body = _ticket(**extra)
    body["questions"]["team"]["instructions"] = "Which team should take it?"
    body["questions"]["severity"]["instructions"] = "How severe is it?"
    return body


def test_a_decision_past_its_deadline_is_a_504(app, monkeypatch):
    monkeypatch.setattr(_GEN, "get_token_queue_timeout", lambda: 0.1)
    _Reader.mode = "slow"
    r = app.use().post("/v1/systemone", json=_ticket())
    assert r.status_code == 504
    assert r.json()["error"]["type"] == "timeout"


def test_an_engine_failure_is_a_500_naming_the_type(app):
    _Reader.mode = "boom"
    r = app.use().post("/v1/systemone", json=_ticket())
    assert r.status_code == 500
    body = r.json()["error"]
    assert body["type"] == "server_error" and "RuntimeError" in body["message"]
    assert app.metrics.events[-1][0] == "failure"


# body shapes

def test_answers_have_the_jev_shapes(app):
    r = app.use().post("/v1/systemone", json=_ticket())
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"model", "answers", "usage", "diagnostics"}
    urgent, team, severity = (body["answers"][k] for k in ("urgent", "team", "severity"))
    assert set(urgent) == {"type", "noul"} and 0.0 <= urgent["noul"] <= 1.0
    assert set(team) == {"type", "choice", "probabilities", "confidence"}
    assert abs(sum(team["probabilities"].values()) - 1.0) < 1e-6
    assert set(severity) == {"type", "score", "legend", "probabilities", "confidence"}
    assert severity["legend"] == {"0": "low", "1": "mid", "2": "high"}
    expect = sum(int(k) * p for k, p in severity["probabilities"].items())
    assert abs(severity["score"] - expect) < 1e-9
    assert body["diagnostics"]["engine"] == "gmlx"
    assert body["usage"]["input_tokens"] == body["diagnostics"]["prompt_tokens"]
    assert body["usage"]["output_tokens"] > 0


def test_ask_answers_only_the_asked_questions(app):
    r = app.use().post("/v1/systemone", json=_ticket(ask=["urgent", "team"]))
    assert r.status_code == 200, r.text
    assert list(r.json()["answers"]) == ["urgent", "team"]
    assert [e[0] for e in app.metrics.events] == ["begin", "success"]


def test_think_settings_without_auto_are_logged_as_ignored(app, caplog):
    caplog.set_level(logging.WARNING)
    client = app.use()
    r = client.post("/v1/systemone", json=_ticket(think_threshold=0.5, think_budget=8))
    assert r.status_code == 200, r.text
    warned = [rec.getMessage() for rec in caplog.records if "ignoring" in rec.getMessage()]
    assert len(warned) == 1 and "think_budget, think_threshold" in warned[0]
    caplog.clear()
    r = client.post("/v1/systemone", json=_ticket(think="auto", think_threshold=0.5))
    assert r.status_code == 200, r.text
    assert not [rec for rec in caplog.records if "ignoring" in rec.getMessage()]


def test_a_skipped_question_answers_null(app):
    body = _ticket()
    body["questions"]["why"] = {"type": "noul", "ask_if": {"urgent": ["never"]}}
    r = app.use().post("/v1/systemone", json=body)
    assert r.status_code == 422
    body["questions"]["why"]["ask_if"] = {"team": ["billing"]}
    r = app.use().post("/v1/systemone", json=body)
    answers = r.json()["answers"]
    team_label = answers["team"]["choice"]
    assert (answers["why"] is None) == (team_label != "billing")


def test_auto_samples_report_the_extension(app):
    r = app.use().post("/v1/systemone", json=_ticket(auto_threshold=0.0))
    policy = r.json()["diagnostics"]["samples"]["policy"]
    assert policy["mode"] == "auto" and policy["extended"] is True
    r = app.use().post("/v1/systemone", json=_ticket(auto_threshold=99.0))
    assert r.json()["diagnostics"]["samples"]["policy"]["extended"] is False


def test_the_same_seed_gives_the_same_answers(app):
    client = app.use()
    a = client.post("/v1/systemone", json=_ticket(seed=7, samples=3)).json()
    b = client.post("/v1/systemone", json=_ticket(seed=7, samples=3)).json()
    c = client.post("/v1/systemone", json=_ticket(seed=8, samples=3)).json()
    assert a["answers"] == b["answers"]
    assert a["diagnostics"]["samples"]["tops"] == b["diagnostics"]["samples"]["tops"]
    assert a["diagnostics"]["samples"]["tops"] != c["diagnostics"]["samples"]["tops"]


def test_think_runs_at_the_served_canvas(app):
    client = app.use(cfg=SystemoneCfg(canvas=32))
    r = client.post("/v1/systemone", json=_ticket(think=16))
    assert r.status_code == 200, r.text
    thinks = [c for c in _Reader.built[0].calls if c[0] == "think"]
    assert thinks == [("think", 16, 32)]


def test_the_server_think_default_reaches_a_request_that_omits_think(app):
    client = app.use(cfg=SystemoneCfg(canvas=32, think="auto", think_threshold=1.0,
                                      think_budget=24))
    r = client.post("/v1/systemone", json=_ticket())
    assert r.status_code == 200, r.text
    auto = r.json()["diagnostics"]["think_auto"]
    assert auto["thought"] is True and auto["budget"] == 24
    thinks = [c for c in _Reader.built[0].calls if c[0] == "think"]
    assert thinks == [("think", 24, 32)]
    r = client.post("/v1/systemone", json=_ticket(think=0))
    assert "think_auto" not in r.json()["diagnostics"]


# admission, logging, holds

def test_a_request_over_the_context_budget_is_refused_before_queueing(app, monkeypatch):
    monkeypatch.setattr(_GEN, "get_configured_context_limit", lambda: 400)
    client = app.use()
    r = client.post("/v1/systemone", json=_ticket())
    assert r.status_code == 200, r.text
    r = client.post("/v1/systemone", json=_ticket(think=4096))
    assert r.status_code == 400
    assert len(_Reader.built) == 1
    assert not any(c[0] == "think" for c in _Reader.built[0].calls)
    r = client.post("/v1/systemone", json=_ticket(think="auto", think_budget=4096))
    assert r.status_code == 400
    assert not any(c[0] == "think" for c in _Reader.built[0].calls)


def test_admission_counts_every_chunk_of_an_earlier_stage():
    from gmlx.systemone import TemplateResolver, jev_schema
    from gmlx.systemone.decide import chunk_groups
    from gmlx.systemone.schema import schedule

    enc = _Tok().encode
    resolver = TemplateResolver(lambda text: enc(text, add_special_tokens=False), 64)
    qs = {f"q{i}": {"type": "noul"} for i in range(1, 4)}
    qs["late"] = {"type": "noul", "depends_on": ["q1", "q2", "q3"]}
    schema = jev_schema({"state": "s", "questions": qs, "chunk_rows": 8})
    first = len(chunk_groups(schema, schedule(schema["questions"])[0], resolver))
    assert first > 1
    assert route._carried_canvases(schema, resolver) == first
    schema = jev_schema({"state": "s", "questions": qs, "chunk_rows": 8,
                         "sequential": True})
    assert route._carried_canvases(schema, resolver) == first
    schema = jev_schema({"state": "s", "questions": {"q1": {"type": "noul"}}})
    assert route._carried_canvases(schema, resolver) == 0


def test_the_logs_carry_the_prompt_count_and_one_decision_line(app, caplog):
    caplog.set_level(logging.INFO)
    r = app.use().post("/v1/systemone", json=_ticket())
    assert r.status_code == 200
    prefill = [rec.getMessage() for rec in caplog.records
               if "Prefill started" in rec.getMessage()]
    assert len(prefill) == 1
    n = int(re.search(r"prompt_tokens=(\d+)", prefill[0]).group(1))
    assert n >= r.json()["usage"]["input_tokens"] > 0
    lines = [rec.getMessage() for rec in caplog.records
             if rec.getMessage().startswith("systemone: ")]
    assert len(lines) == 1 and "urgent=" in lines[0] and "reads=" in lines[0]
    kinds = [e[0] for e in app.metrics.events]
    assert kinds == ["begin", "success"]
    envelope = app.metrics.events[-1][1]
    assert envelope["endpoint"] == "/v1/systemone"
    from gmlx.serve.patches.observability import _format_timing_line

    assert _format_timing_line(envelope).startswith("[req] ")


class _Hold:
    def __init__(self):
        self.released = 0

    def release(self):
        self.released += 1


def test_a_real_hold_is_released_and_a_missing_one_is_fine(app):
    hold = _Hold()
    r = app.use(lambda rg: _GenerationGuard(rg, hold)).post(
        "/v1/systemone", json=_ticket())
    assert r.status_code == 200, r.text
    assert hold.released == 1
    r = app.use(lambda rg: _GenerationGuard(rg, None)).post(
        "/v1/systemone", json=_ticket())
    assert r.status_code == 200, r.text


def test_the_route_registers_both_paths_idempotently(app):
    app.use()
    route.install_systemone_route(SystemoneCfg())
    paths = [getattr(r, "path", None) for r in _APP.app.router.routes]
    assert paths.count("/v1/systemone") == 1 and paths.count("/systemone") == 1
    assert paths.count("/v1/prewarm") == 1 and paths.count("/prewarm") == 1


# the letter readout on a text model

def test_a_text_model_answers_with_the_letter_readout(app, caplog):
    caplog.set_level(logging.INFO)
    r = app.use(diffusion_model=False).post("/v1/systemone", json=_letter_ticket())
    assert r.status_code == 200, r.text
    body = r.json()
    team, severity = body["answers"]["team"], body["answers"]["severity"]
    assert set(body["answers"]["urgent"]) == {"type", "noul"}
    assert set(team) == {"type", "choice", "probabilities", "confidence"}
    assert abs(sum(severity["probabilities"].values()) - 1.0) < 1e-6
    diagnostics = body["diagnostics"]
    assert diagnostics["readout"] == "letters" and diagnostics["passes"] == 3
    assert body["usage"] == {"input_tokens": diagnostics["prompt_tokens"],
                             "output_tokens": 0}
    assert _Reader.built == [] and len(_LetterReader.built) == 1
    assert app.metrics.events[-1][1]["backend"] == "letters"
    lines = [rec.getMessage() for rec in caplog.records
             if rec.getMessage().startswith("systemone: ")]
    assert len(lines) == 1 and "team=" in lines[0]


def test_options_are_lettered_plainly_except_on_openjev(app):
    client = app.use(diffusion_model=False)
    assert client.post("/v1/systemone", json=_letter_ticket()).status_code == 200
    texts = [app.rg.processor.decode(t) for t in _LetterReader.seen_tails]
    assert texts and any("A) billing: money" in t for t in texts)
    assert all("[A]" not in t for t in texts)
    _LetterReader.seen_tails.clear()
    client = app.use(diffusion_model=False)
    r = client.post("/v1/systemone", json=_letter_ticket(model="openjev"))
    assert r.status_code == 200, r.text
    texts = [app.rg.processor.decode(t) for t in _LetterReader.seen_tails]
    assert texts and any("[A] billing: money" in t for t in texts)
    assert all("A) " not in t for t in texts)


_SYSTEMONE = (Path(__file__).parents[1] / "fixtures"
              / "granite_switch_systemone.jinja").read_text()


def _with_systemone_template(rg):
    rg.processor.gguf_named_templates = {"systemone": _SYSTEMONE}
    rg.processor.gguf_decision = {"type": "granite-switch", "temperature": {},
                                  "score_bias": {}}


def test_a_model_with_a_systemone_template_reads_through_it(app, monkeypatch):
    kept = _Kept()
    monkeypatch.setattr(route, "_prefixes", lambda rg, reader, scales, tenant: kept)
    client = app.use(diffusion_model=False)
    _with_systemone_template(app.rg)
    state = _letter_ticket()["state"]
    r = client.post("/v1/prewarm", json={"model": "jev-latest", "state": state})
    assert r.status_code == 200, r.text
    warm = r.json()
    r = client.post("/v1/systemone", json=_letter_ticket())
    assert r.status_code == 200, r.text
    body = r.json()
    diagnostics = body["diagnostics"]
    assert diagnostics["readout"] == "template" and diagnostics["passes"] == 3
    assert diagnostics["prefix"]["reused"] is True
    assert diagnostics["prefix"]["tokens"] == warm["prompt_tokens"]
    texts = [app.rg.processor.decode(t) for t in _LetterReader.seen_tails]
    assert any("A: money\nB: outages\n" in t for t in texts)
    assert all("A) " not in t for t in texts)
    assert set(body["answers"]["urgent"]) == {"type", "noul"}


def test_the_letter_reader_is_built_once_per_model(app):
    client = app.use(diffusion_model=False)
    a = client.post("/v1/systemone", json=_letter_ticket()).json()
    b = client.post("/v1/systemone", json=_letter_ticket()).json()
    assert a["answers"] == b["answers"] and len(_LetterReader.built) == 1


def test_each_model_kind_parses_the_body_its_own_way(app):
    many = _letter_ticket()
    many["questions"]["team"]["criteria"] = {f"t{i}": None for i in range(60)}
    client = app.use(diffusion_model=False)
    r = client.post("/v1/systemone", json=many)
    assert r.status_code == 200, r.text
    assert len(r.json()["answers"]["team"]["probabilities"]) == 60
    r = client.post("/v1/systemone", json=_ticket())
    assert r.status_code == 422 and "instructions is required" in r.text
    assert app.metrics.events[-1][0] == "failure"
    r = app.use().post("/v1/systemone", json=many)
    assert r.status_code == 422 and "at most 26" in r.text


def test_an_image_state_is_refused_on_a_text_model(app):
    body = _letter_ticket(state={"screenshot": "data:image/png;base64,AAAA"})
    r = app.use(diffusion_model=False).post("/v1/systemone", json=body)
    assert r.status_code == 400 and "text-only" in r.text
    assert _LetterReader.built == []


def test_letter_reads_log_the_fields_they_ignore(app, caplog):
    caplog.set_level(logging.WARNING)
    body = _letter_ticket(steps=4, think="auto", seed=3)
    body["questions"]["team"]["alone"] = True
    r = app.use(diffusion_model=False).post("/v1/systemone", json=body)
    assert r.status_code == 200, r.text
    warned = [rec.getMessage() for rec in caplog.records if "ignoring" in rec.getMessage()]
    assert len(warned) == 1 and "alone, seed, steps, think" in warned[0]


def test_a_tokenizer_without_one_token_per_letter_is_a_400(app, monkeypatch):
    client = app.use(diffusion_model=False)
    monkeypatch.setattr(_Tok, "encode", lambda self, text, add_special_tokens=True: [5, 6])
    r = client.post("/v1/systemone", json=_letter_ticket())
    assert r.status_code == 400 and "letter" in r.text
    assert _LetterReader.built == []


def test_a_letter_decision_over_the_context_budget_is_refused_before_queueing(
        app, monkeypatch):
    client = app.use(diffusion_model=False)
    r = client.post("/v1/systemone", json=_letter_ticket())
    assert r.status_code == 200, r.text
    forwards = _LetterReader.built[0].forwards
    monkeypatch.setattr(_GEN, "get_configured_context_limit", lambda: 40)
    r = client.post("/v1/systemone", json=_letter_ticket())
    assert r.status_code == 400, r.text
    assert _LetterReader.built[0].forwards == forwards


def test_a_letter_decision_past_its_deadline_is_a_504(app, monkeypatch):
    monkeypatch.setattr(_GEN, "get_token_queue_timeout", lambda: 0.1)
    _LetterReader.mode = "slow"
    r = app.use(diffusion_model=False).post("/v1/systemone", json=_letter_ticket())
    assert r.status_code == 504


def test_the_rows_scope_publishes_the_request_scales():
    scope = lora_rows.rows_scope((1.0,))
    with scope(3):
        assert lora_rows.row_scales() is None
    lora_rows.configure("rows", 2)
    try:
        with scope(3):
            assert lora_rows.row_scales(0).tolist() == [1.0, 1.0, 1.0]
            assert lora_rows.row_scales(1).tolist() == [0.0, 0.0, 0.0]
        with pytest.raises(lora_rows.LoraRowsError):
            lora_rows.row_scales(0)
    finally:
        lora_rows.configure("static")


# prewarm

class _Kept:
    tier = "test"

    def __init__(self):
        self.kept = {}

    def lookup(self, ids):
        return self.kept.get(tuple(ids))

    def store(self, ids, cache):
        self.kept[tuple(ids)] = cache
        return True


def test_prewarm_keeps_the_prefix_for_the_next_decision(app, monkeypatch):
    kept = _Kept()
    monkeypatch.setattr(route, "_prefixes", lambda rg, reader, scales, tenant: kept)
    client = app.use(diffusion_model=False)
    state = _letter_ticket()["state"]
    r = client.post("/v1/prewarm", json={"model": "jev-latest", "state": state})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True and body["prompt_tokens"] > 0
    assert body["prefix"] == {"reused": False, "stored": True, "tier": "test"}
    r = client.post("/v1/systemone", json=_letter_ticket())
    prefix = r.json()["diagnostics"]["prefix"]
    assert prefix["reused"] is True and prefix["tokens"] == body["prompt_tokens"]
    r = client.post("/v1/prewarm", json={"state": state})
    assert r.json()["prefix"]["reused"] is True


def test_a_decision_prefix_is_kept_under_the_apc_tenant_of_the_request(app, monkeypatch):
    """A launch session socket sets the tenant headers, so a session neither
    reuses nor learns of the prefixes of other clients."""
    from gmlx.systemone.prefixes import prefix_salt

    tenants = []

    def prefixes(rg, reader, scales, tenant):
        tenants.append(tenant)
        return _Kept()
    monkeypatch.setattr(route, "_prefixes", prefixes)
    client = app.use(diffusion_model=False)
    state = _letter_ticket()["state"]
    for headers in ({}, {"x-apc-tenant": "launch-a"}, {"x-tenant-id": "launch-b"}):
        assert client.post("/v1/systemone", json=_letter_ticket(),
                           headers=headers).status_code == 200
        assert client.post("/v1/prewarm", json={"state": state},
                           headers=headers).status_code == 200
    assert tenants == [None, None, "launch-a", "launch-a", "launch-b", "launch-b"]
    assert prefix_salt() == prefix_salt(tenant=None)
    assert len({prefix_salt(), prefix_salt(tenant="launch-a"),
                prefix_salt(tenant="launch-b")}) == 3


def test_prewarm_without_a_prefix_store_does_no_work(app):
    r = app.use(diffusion_model=False).post("/v1/prewarm", json={"state": "s"})
    assert r.status_code == 200, r.text
    assert r.json()["ok"] is False and r.json()["prefix"]["tier"] == "off"
    assert _LetterReader.built[0].forwards == 0


@pytest.mark.parametrize("body,status", [
    ({}, 422),
    ({"state": {"screenshot": "data:image/png;base64,AAAA"}}, 400),
    ({"state": "s", "images": ["data:image/png;base64,AA"]}, 400),
])
def test_prewarm_checks_its_body(app, body, status):
    r = app.use(diffusion_model=False).post("/v1/prewarm", json=body)
    assert r.status_code == status, r.text
    assert _LetterReader.built == []


def test_prewarm_on_a_diffusion_model_is_a_400(app):
    r = app.use().post("/v1/prewarm", json={"state": "s"})
    assert r.status_code == 400 and "letter readout" in r.text


@pytest.mark.host_gb(64)
@pytest.mark.parametrize("path", ["/v1/systemone", "/v1/prewarm"])
def test_a_drain_met_at_the_handlers_resolve_is_a_503_that_frees_the_warm(app, path):
    """The follower's drain marks the split model between the warm and
    the route's resolve on its worker thread. The resolve does not wait:
    the warm's hold is still on the entry, and the teardown waits for it.
    The request is the retryable 503, its hold goes with it, and the
    coordinator retires the entry."""
    import gmlx.serve.patches as sp
    from test_residency import (busy_count, make_pool, post_within,
                                retire_held, split_resolver)

    _proxy, pool, teardowns = make_pool(64, {"/split.gguf": 8})
    client = app.use(diffusion_model=False)
    _APP.get_cached_model, got = split_resolver(pool, drain_at=2)
    sp.install_chat_load_offload()
    r = post_within(client, path, _letter_ticket(model="/split.gguf"),
                    unstick=lambda: retire_held(pool, got[0]))
    assert r.status_code == 503 and "is draining" in r.text, r.text
    assert int(r.headers["Retry-After"]) >= 1
    assert len(got) == 1 and busy_count(pool, "/split.gguf") == 0
    assert pool.retire_draining(got[0]) and teardowns == ["/split.gguf"]
    assert _LetterReader.built == []


# adapters and lora


@pytest.fixture
def adapted(app, tmp_path):
    """jev-latest with two adapters, resolved as the residency seam does."""
    import hashlib

    from gmlx.load.adapter import AdapterIdentity

    serving.clear_resolved_models()
    ids = []
    for name in ("a.gguf", "b.gguf"):
        (tmp_path / name).write_bytes(b"GGUF" + name.encode())
        data = (tmp_path / name).read_bytes()
        ids.append(AdapterIdentity(str(tmp_path / name),
                                   hashlib.sha256(data).hexdigest(), len(data)))
    serving.register_resolved_models(build_config({
        "server": {"host": "127.0.0.1", "port": 8080},
        "models": {"jev-latest": {"path": "/abs/jev.gguf", "adapters": [
            {"path": str(tmp_path / "a.gguf"), "strength": 0},
            str(tmp_path / "b.gguf")]}}}))

    def get_cached_model(model, *a, **k):
        app.loaded.append(model)
        serving.set_active_spec(serving.resolve_request_model(model)[1])
        return None, None, None

    _APP.get_cached_model = get_cached_model
    yield tuple(ids)
    serving.clear_resolved_models()


def test_equal_strengths_key_one_prefix_on_both_routes(app, adapted, monkeypatch):
    salts = []

    def prefixes(rg, reader, lora_salt, tenant):
        salts.append(lora_salt)
        return _Kept()
    monkeypatch.setattr(route, "_prefixes", prefixes)
    client = app.use(diffusion_model=False)
    object.__setattr__(app.rg.model, "gmlx_adapter_identities", adapted)
    state = _letter_ticket()["state"]
    same = ({"adapters": [{"id": "a.gguf", "strength": 0.5}]},
            {"lora": [{"id": 0, "scale": 0.5}, {"id": 1, "scale": 1}]})
    for fields in same:
        assert client.post("/v1/systemone", json=_letter_ticket(**fields)).status_code == 200
        r = client.post("/v1/prewarm", json={"state": state, **fields})
        assert r.status_code == 200, r.text
    assert len(salts) == 4 and len(set(salts)) == 1 and salts[0] != 0
    client.post("/v1/prewarm", json={"state": state, "lora": [{"id": 1, "scale": 0}]})
    client.post("/v1/prewarm", json={"state": state,
                                     "adapters": [{"id": "a", "strength": 0.25}]})
    assert salts[-2] == 0 and salts[-1] not in (0, salts[0])


@pytest.mark.parametrize("path", ["/v1/systemone", "/v1/prewarm"])
def test_a_bad_adapter_field_is_a_400_before_any_job(app, adapted, path):
    client = app.use(diffusion_model=False)
    body = (_letter_ticket(adapters=["c.gguf"]) if path == "/v1/systemone"
            else {"state": "s", "adapters": ["c.gguf"]})
    r = client.post(path, json=body)
    assert r.status_code == 400, r.text
    assert "adapter 'c.gguf' is not an adapter of model 'jev-latest'" in r.text
    assert _LetterReader.built == []


def test_an_adapted_decision_on_a_copy_without_identities_is_a_500(app, adapted):
    client = app.use(diffusion_model=False)
    r = client.post("/v1/systemone", json=_letter_ticket(adapters=["a.gguf"]))
    assert r.status_code == 500, r.text
    assert "has no loaded adapter identities; this is a gmlx defect" in r.text


def test_a_lora_field_on_a_diffusion_model_is_a_400(app):
    client = app.use()
    r = client.post("/v1/systemone", json=_ticket(lora=[{"id": 0, "scale": 1}]))
    assert r.status_code == 400, r.text
    assert "loads no adapters" in r.text
    assert client.post("/v1/systemone", json=_ticket(lora=[], adapters=None)).status_code == 200
