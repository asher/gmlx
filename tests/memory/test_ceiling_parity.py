"""Ceiling box-table parity and kernel floor selfcheck isolation tests."""

from __future__ import annotations

import os

import pytest

from gmlx.memory import ceiling, kernel

GiB = 1 << 30
GB = 10**9


@pytest.mark.parametrize(
    "label, ram_gb, ws_gb, wired_mb, outside_gb, capped, server_res_gb, expect_margin, expect_term",
    [
        # 16 GB Mac default: no RAM reserve by default -> macos_gpu_limit
        ("mac-16-default", 16, 16 * 2 / 3, 0, 0.0, False, 0.0, 0.0, "macos_gpu_limit"),
        # 64 GB Mac default -> macos_gpu_limit
        ("mac-64-default", 64, 48.0, 0, 0.0, False, 0.0, 0.0, "macos_gpu_limit"),
        # 128 GB Mac default -> macos_gpu_limit
        ("mac-128-default", 128, 96.0, 0, 0.0, False, 0.0, 0.0, "macos_gpu_limit"),
        # 128 GB MacBook raised tight (114688 MB -> <32 GB outside): 5% margin
        ("macbook-128-raised", 128, 112.0, 114688, 0.0, False, 0.0, 0.05, "working_set"),
        # 128 GB MacBook raised + wired cap + 15 GB outside + 20 GB reserve -> ram_reserve binds
        ("macbook-128-capped-outside", 128, 112.0, 114688, 15.0, True, 20.0, 0.05, "ram_reserve"),
        # 512 GB Studio raised loose (450 GiB -> >32 GB outside): 0% margin
        ("studio-512-raised-loose", 512, 450.0, 450 * 1024, 0.0, False, 0.0, 0.0, "macos_gpu_limit"),
        # 512 GB Studio raised tight (490 GiB -> <32 GB outside): 5% margin
        ("studio-512-raised-tight", 512, 490.0, 490 * 1024, 0.0, False, 0.0, 0.05, "working_set"),
        # 512 GB Studio with explicit server.reserve_gb=60 -> ram_reserve binds
        ("studio-512-server-reserve", 512, 490.0, 490 * 1024, 0.0, False, 60.0, 0.05, "ram_reserve"),
    ],
)
def test_ceiling_box_table_parity(
    monkeypatch,
    label,
    ram_gb,
    ws_gb,
    wired_mb,
    outside_gb,
    capped,
    server_res_gb,
    expect_margin,
    expect_term,
):
    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    ram = float(ram_gb * GiB)
    ws = float(ws_gb * GiB)
    monkeypatch.setattr(kernel, "ram_bytes", lambda: ram)
    monkeypatch.setattr(kernel, "wired_limit_mb", lambda: wired_mb)
    monkeypatch.setattr(ceiling, "working_set_bytes", lambda: ws)
    monkeypatch.setattr(ceiling, "_CAP", capped)
    monkeypatch.setattr(ceiling, "_OUTSIDE_WIRED", float(outside_gb * GB) if capped else None)
    monkeypatch.setattr(ceiling, "_OUTSIDE_LIVE", None)
    ceiling.set_server_reserve_gb(server_res_gb)

    assert ceiling.margin(ws, ram, wired_mb) == pytest.approx(expect_margin)
    reserve = float(server_res_gb) * GB
    assert ceiling.reserve_bytes(ram) == pytest.approx(reserve)

    outside = float(outside_gb * GB) if capped else 0.0
    expected_cap = min(ws * (1.0 - expect_margin), ram - reserve - outside)
    assert ceiling.wired_cap_bytes() == pytest.approx(expected_cap), label

    info = ceiling.ceiling_in_force()
    assert info is not None
    assert info["ceiling_bytes"] == int(expected_cap)
    assert info["ceiling_term"] == expect_term
    assert info["macos_gpu_limit_bytes"] == int(ws)
    assert info["reserve_bytes"] == int(reserve)


def test_arm_kernel_floor_failure_does_not_mutate_os_environ(monkeypatch):
    """Failing kernel selfcheck records internal reason without touching env."""
    monkeypatch.delenv("GMLX_GOV_KERNEL_FLOOR_GB", raising=False)
    monkeypatch.setattr(kernel, "ram_bytes", lambda: float(128 * GiB))
    monkeypatch.setattr(kernel, "selfcheck", lambda: "layout mismatch")
    assert "GMLX_GOV_KERNEL_FLOOR_GB" not in os.environ

    armed, note = kernel.arm_kernel_floor()
    assert armed == 0.0
    assert note == "off (layout mismatch)"
    assert "GMLX_GOV_KERNEL_FLOOR_GB" not in os.environ
    assert kernel.armed_kernel_floor_bytes() == 0.0
    assert kernel.kernel_floor_bytes() == 0.0


def test_arm_kernel_floor_success_sets_armed_floor(monkeypatch):
    monkeypatch.delenv("GMLX_GOV_KERNEL_FLOOR_GB", raising=False)
    monkeypatch.setattr(kernel, "ram_bytes", lambda: float(128 * GiB))
    monkeypatch.setattr(kernel, "selfcheck", lambda: None)

    armed, note = kernel.arm_kernel_floor()
    assert armed == pytest.approx(4e9)
    assert note == "4.0 GB"
    assert kernel.armed_kernel_floor_bytes() == pytest.approx(4e9)
