"""The stage ledger: each hop's stages from this Mac's clock and the
follower's stats block, their count and percentiles per phase, the CSV
file of GMLX_CLUSTER_LOG, and the stages a real split records. CPU only:
the link is loopback and the GGUF is minted for the test."""
from __future__ import annotations

import csv
import logging
import os

import pytest

from gmlx.cluster import ledger as L
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.protocol import Stats
from gmlx.config import ModelClusterCfg
from split_macs import Mac, Spec, drive, pair_both
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)


def _stage(**kw):
    base = dict(t0_ns=1000, t_eval_ns=5000, t_ser_ns=7000, t_sent_ns=7500, t_reply_ns=27500,
                t_done_ns=28500, bytes_out=64, bytes_in=32,
                stats=Stats(t_recv_ns=100, t_send_ns=12100, queue_ns=2000, compute_ns=8000))
    return L.stage_of(**{**base, **kw})


def test_a_stage_splits_the_hop_into_this_macs_time_the_followers_and_the_wire():
    s = _stage()
    assert (s.local_us, s.serialize_us, s.rtt_us) == (4.0, 2.0, 20.0)
    assert (s.follower_queue_us, s.follower_compute_us) == (2.0, 8.0)
    # The round trip less the 12 us from the request's receipt to the
    # reply's send there.
    assert s.wire_us == 8.0 and s.deserialize_us == 1.0
    assert (s.bytes_out, s.bytes_in) == (64, 32)
    alone = _stage(stats=None)
    assert alone.wire_us == alone.rtt_us == 20.0
    assert alone.follower_queue_us == alone.follower_compute_us == 0.0


def test_the_percentiles_are_nearest_rank():
    vals = list(range(1, 101))
    assert L.percentile(vals, 50) == 50 and L.percentile(vals, 95) == 95
    assert L.percentile([7.0], 95) == 7.0 and L.percentile([], 50) is None
    assert L.percentile([3, 1, 2], 50) == 2


@pytest.fixture
def no_log(monkeypatch):
    monkeypatch.delenv(L.ENV_LOG, raising=False)
    monkeypatch.setattr(L, "_SINK", L._Sink())


def test_a_ledger_keeps_its_last_stages_and_counts_every_one(no_log):
    led = L.HopLedger("beta", 2, 4, model="tiny.gguf", keep=3)
    for i in range(5):
        led.record("decode", _stage(t_done_ns=27500 + 1000 * (i + 1)))
    led.record("prefill", _stage())
    led.record("verify", _stage())          # a phase of no name of the ledger's
    got = led.summary()
    assert got["decode"]["count"] == 6 and got["decode"]["kept"] == 3
    assert got["prefill"]["count"] == 1
    # The kept decode stages: the fourth and fifth, then the unnamed one.
    assert got["decode"]["deserialize_us"] == {"p50": 4.0, "p95": 5.0}
    assert got["prefill"]["rtt_us"] == {"p50": 20.0, "p95": 20.0}
    assert set(got["decode"]) == {"count", "kept", *L.FIELDS}
    empty = L.HopLedger("beta", 0, 2).summary()["prefill"]
    assert empty["count"] == 0 and empty["local_us"] == {"p50": None, "p95": None}


def test_a_summary_reads_each_kept_stage_once(no_log, monkeypatch):
    """/health, /v1/metrics and the ledger route read the summary of every
    hop, so it makes one tuple per kept stage, not one per stage and
    field."""
    led = L.HopLedger("beta", 2, 4)
    for i in range(10):
        led.record("decode", _stage(t_done_ns=27500 + 1000 * (i + 1)))
    led.record("prefill", _stage())
    calls = []
    real = L.astuple
    monkeypatch.setattr(L, "astuple", lambda s: calls.append(s) or real(s))
    got = led.summary()
    assert len(calls) == 11
    assert got["decode"]["deserialize_us"] == {"p50": 5.0, "p95": 10.0}
    assert got["decode"]["bytes_out"] == {"p50": 64, "p95": 64}


def test_with_its_variable_set_every_stage_is_a_row_of_the_csv(no_log, tmp_path,
                                                               monkeypatch, caplog):
    led = L.HopLedger("beta", 2, 4, model="tiny.gguf")
    first = tmp_path / "a.csv"
    monkeypatch.setenv(L.ENV_LOG, str(first))
    led.record("prefill", _stage())
    led.record("decode", _stage())
    second = tmp_path / "b.csv"
    monkeypatch.setenv(L.ENV_LOG, str(second))
    led.record("decode", _stage())
    monkeypatch.setenv(L.ENV_LOG, str(first))
    led.record("decode", _stage())
    rows = list(csv.reader(first.open()))
    assert rows[0] == list(L._Sink.HEADER)
    assert [r[1:6] for r in rows[1:]] == [["tiny.gguf", "beta", "2", "4", "prefill"],
                                          ["tiny.gguf", "beta", "2", "4", "decode"],
                                          ["tiny.gguf", "beta", "2", "4", "decode"]]
    assert dict(zip(rows[0], rows[1]))["wire_us"] == "8.0"
    assert len(list(csv.reader(second.open()))) == 2
    # Unset, the variable closes the file.
    monkeypatch.delenv(L.ENV_LOG)
    led.record("decode", _stage())
    assert L._SINK._file is None
    # A file that cannot be written logs one line and leaves the stages
    # to the ledger.
    caplog.set_level(logging.WARNING, logger=L.__name__)
    monkeypatch.setenv(L.ENV_LOG, str(tmp_path / "no-such-folder" / "c.csv"))
    led.record("decode", _stage())
    led.record("decode", _stage())
    lines = [r.getMessage() for r in caplog.records if r.name == L.__name__]
    assert len(lines) == 1 and "cannot be written" in lines[0]
    assert led.summary()["decode"]["count"] == 6


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("ledger") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


def test_a_split_records_a_stage_per_forward_in_its_phase(make_node, gguf, no_log):
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    try:
        entry = alpha.acquire(gguf[0], Spec(cluster=ModelClusterCfg(split="always",
                                                                    cuts=(2,))))
        split = entry.split
        drive(split.owner, split.owner.make_cache())
        (h,) = split.hops
        got = h.ledger.summary()
        pre, dec = got["prefill"], got["decode"]
        assert (pre["count"], dec["count"]) == (1, 2)
        # Seven columns of the hidden state out and back at the prefill,
        # one at each decode step.
        assert pre["bytes_out"]["p50"] == 7 * dec["bytes_out"]["p50"] > 0
        assert pre["bytes_in"] == pre["bytes_out"] and dec["bytes_in"] == dec["bytes_out"]
        # The tokens of the hidden state sent: the prompt's, then one.
        assert (pre["tokens"]["p50"], dec["tokens"]["p95"]) == (7, 1)
        assert [s.tokens for s in h.ledger.stages("decode")] == [1, 1]
        for phase in (pre, dec):
            assert phase["wire_us"]["p95"] <= phase["rtt_us"]["p95"]
            assert phase["follower_compute_us"]["p50"] > 0
        assert (h.ledger.model, h.ledger.start, h.ledger.end) == ("tiny.gguf", 2, 4)
    finally:
        alpha.close()
        beta.close()


def test_a_reader_takes_only_the_stages_after_a_number_it_read(no_log):
    led = L.HopLedger("beta", 2, 4, keep=8)
    led.record("prefill", _stage())
    led.record("decode", _stage())
    mark = L.seq()
    other = L.HopLedger("gamma", 0, 2)
    other.record("decode", _stage())
    led.record("decode", _stage(t_done_ns=29500))
    assert L.seq() == mark + 2
    got = led.summary(mark)
    assert (got["prefill"]["count"], got["decode"]["count"]) == (0, 1)
    assert got["decode"]["deserialize_us"]["p50"] == 2.0
    assert len(led.stages("decode", mark)) == 1 and len(led.stages("decode")) == 2
    # Without a number, count is every stage recorded, as before.
    assert led.summary()["decode"]["count"] == 2


def test_a_log_file_of_another_header_is_left_and_the_rows_go_beside_it(no_log, tmp_path,
                                                                         monkeypatch):
    led = L.HopLedger("beta", 2, 4, model="tiny.gguf")
    theirs = tmp_path / "a.csv"
    theirs.write_text("time,other,columns\n1,2,3\n")
    (tmp_path / "a.csv.1").write_bytes(b"\xff\xfe not ours\n")
    monkeypatch.setenv(L.ENV_LOG, str(theirs))
    led.record("decode", _stage())
    monkeypatch.delenv(L.ENV_LOG)
    led.record("decode", _stage())
    assert theirs.read_text() == "time,other,columns\n1,2,3\n"
    rows = list(csv.reader((tmp_path / "a.csv.2").open()))
    assert rows[0] == list(L._Sink.HEADER) and len(rows) == 2
    # A file of this header takes more rows.
    monkeypatch.setenv(L.ENV_LOG, str(tmp_path / "a.csv.2"))
    led.record("decode", _stage())
    monkeypatch.delenv(L.ENV_LOG)
    led.record("decode", _stage())
    assert len(list(csv.reader((tmp_path / "a.csv.2").open()))) == 3


def test_a_stage_counts_the_tokens_of_every_row_and_not_the_residual_streams(no_log):
    import mlx.core as mx

    from gmlx.cluster import hop
    from gmlx.cluster import protocol as P

    class Echo:
        peer, draining, on_evicted = "beta", False, None

        def request(self, op, *, tensors=(), **kw):
            return P.Frame(op=op | P.REPLY, tensors=list(tensors), meta={})

        def close(self, reason=None):
            pass

    for shape, tokens in (((2, 7, 8), 14), ((1, 3, 4, 8), 3), ((3, 1, 8), 3)):
        seg = hop.Hop(Echo(), 1, 2, 4)
        seg.run(mx.zeros(shape, mx.float16), {}, None, phase="prefill")
        (stage,) = seg.ledger.stages("prefill")
        assert stage.tokens == tokens, shape


def test_ledger_csv_neutralizes_formulas_and_refuses_symlinks(no_log, tmp_path, monkeypatch):
    """GMLX_CLUSTER_LOG prefixes formula-triggering cells and refuses symlinks."""
    led = L.HopLedger("+peer", 1, 2, model="=CMD()")
    out = tmp_path / "log.csv"
    monkeypatch.setenv(L.ENV_LOG, str(out))
    led.record("decode", _stage())
    monkeypatch.delenv(L.ENV_LOG)
    led.record("decode", _stage())
    rows = list(csv.reader(out.open()))
    assert rows[1][1] == "'=CMD()"
    assert rows[1][2] == "'+peer"

    target = tmp_path / "real.txt"
    target.write_text("keep")
    link = tmp_path / "sym.csv"
    link.symlink_to(target)
    monkeypatch.setenv(L.ENV_LOG, str(link))
    led.record("decode", _stage())
    assert target.read_text() == "keep"
