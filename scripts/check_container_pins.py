#!/usr/bin/env python3
"""Check the pinned versions and digests in gmlx/container/files/Containerfile.

Parses the shipped Containerfile and compares every pinned base image, tool
and client against the current upstream release on Docker Hub, npm, PyPI,
GitHub Releases and the PyTorch CPU wheel index.

  python scripts/check_container_pins.py            # compare against upstream
  python scripts/check_container_pins.py --check    # exit 1 when any pin lags
  python scripts/check_container_pins.py --offline  # list current pins only
  python scripts/check_container_pins.py --json     # machine-readable report

Stdlib only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTAINERFILE = ROOT / "gmlx" / "container" / "files" / "Containerfile"
UA = {"User-Agent": "gmlx-check-container-pins/1.0"}

_FROM_RE = re.compile(r"^FROM\s+(\S+)(?:\s+AS\s+(\S+))?\s*$", re.IGNORECASE)
_ARG_RE = re.compile(r"^ARG\s+([A-Z0-9_]+)=(\S+)\s*$")
_NPM_RE = re.compile(r"npm install -g\s+(\S+)@\$\w+")
_PIP_RE = re.compile(r'pip install\b[^\n]*?\s+"?([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?==(\$\w+|\d[\w.]*)"?')
_GH_RE = re.compile(
    r'"https://github\.com/([^/]+/[^/]+)/releases/download/([^/]+)/([^"]+)"'
)


@dataclasses.dataclass
class Pin:
    name: str
    kind: str               # docker, npm, pypi, github, pytorch_cpu
    source: str             # image tag, npm pkg, pypi pkg, owner/repo, or torch
    current: str
    asset: str | None = None
    current_sha256: str | None = None
    latest: str | None = None
    latest_sha256: str | None = None
    error: str | None = None

    @property
    def outdated(self) -> bool:
        if self.latest is None:
            return False
        if self.kind == "docker":
            return self.current_sha256 != self.latest_sha256
        if self.current != self.latest:
            return True
        if self.current_sha256 and self.latest_sha256:
            return self.current_sha256 != self.latest_sha256
        return False


def parse_containerfile(text: str) -> list[Pin]:
    """Extract every pinned base image, package and release asset."""
    pins: list[Pin] = []
    stage: str | None = None
    stage_args: dict[str, str] = {}
    stage_lines: list[str] = []

    def flush() -> None:
        if stage is None:
            return
        body = "\n".join(stage_lines)
        ver = (stage_args.get("VERSION")
               or stage_args.get("UV_VERSION")
               or stage_args.get("PNPM_VERSION"))
        sha = stage_args.get("SHA256") or stage_args.get("UV_SHA256")

        gh = _GH_RE.search(body)
        if gh and ver:
            repo, _tag_tmpl, asset_tmpl = gh.groups()
            asset = asset_tmpl.replace("$VERSION", ver).replace("$UV_VERSION", ver)
            pins.append(Pin(stage, "github", repo, ver, asset=asset,
                            current_sha256=sha))
            return

        npm = _NPM_RE.search(body)
        if npm and ver:
            pins.append(Pin(stage, "npm", npm.group(1), ver))
            return

        for m in _PIP_RE.finditer(body):
            pkg, raw_ver = m.groups()
            if raw_ver == "$PIP_VERSION":
                continue
            if pkg == "torch" and "download.pytorch.org/whl/cpu" in body:
                pins.append(Pin(f"{stage}:torch", "pytorch_cpu", "torch", raw_ver))
            elif raw_ver == "$VERSION" and ver:
                pins.append(Pin(stage, "pypi", pkg, ver))

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m_from = _FROM_RE.match(line)
        if m_from:
            flush()
            ref, new_stage = m_from.groups()
            stage = new_stage
            stage_args = {}
            stage_lines = []
            if stage in ("common", "node") and "@sha256:" in ref:
                repo_tag, digest = ref.split("@", 1)
                tag = repo_tag.partition(":")[2] or "digest"
                pin_name = "base-debian" if stage == "common" else "base-node"
                pins.append(Pin(pin_name, "docker", repo_tag, tag, current_sha256=digest))
            continue
        m_arg = _ARG_RE.match(line)
        if m_arg:
            key, val = m_arg.groups()
            if stage is None and key == "PIP_VERSION":
                pins.append(Pin("pip", "pypi", "pip", val))
            elif stage is not None:
                stage_args[key] = val
            continue
        if stage is not None:
            stage_lines.append(line)
    flush()
    return pins


def _http_get(url: str, *, headers: dict[str, str] | None = None,
              method: str = "GET", timeout: float = 20.0) -> tuple[bytes, dict]:
    all_headers = dict(UA)
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        all_headers["Authorization"] = f"Bearer {token}"
    if headers:
        all_headers.update(headers)
    req = urllib.request.Request(url, headers=all_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read(), dict(resp.headers.items())


def resolve_latest(pin: Pin) -> None:
    """Populate ``pin.latest`` (and ``pin.latest_sha256`` when applicable)."""
    try:
        if pin.kind == "docker":
            if ":" not in pin.source:
                pin.error = "base image ref has no tag"
                return
            repo, tag = pin.source.split(":", 1)
            repo = repo.removeprefix("docker.io/")
            tok_raw, _ = _http_get(
                f"https://auth.docker.io/token?service=registry.docker.io"
                f"&scope=repository:{repo}:pull"
            )
            token = json.loads(tok_raw)["token"]
            _, hdrs = _http_get(
                f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}",
                method="HEAD",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": ("application/vnd.oci.image.index.v1+json, "
                               "application/vnd.docker.distribution.manifest.list.v2+json"),
                },
            )
            digest = next((v for k, v in hdrs.items()
                           if k.lower() == "docker-content-digest"), None)
            if not digest:
                pin.error = "missing Docker-Content-Digest header"
                return
            pin.latest = tag
            pin.latest_sha256 = digest
        elif pin.kind == "npm":
            raw, _ = _http_get(f"https://registry.npmjs.org/{pin.source}/latest")
            pin.latest = json.loads(raw)["version"]
        elif pin.kind == "pypi":
            raw, _ = _http_get(f"https://pypi.org/pypi/{pin.source}/json")
            pin.latest = json.loads(raw)["info"]["version"]
        elif pin.kind == "pytorch_cpu":
            raw, _ = _http_get("https://download.pytorch.org/whl/cpu/torch/")
            vers = sorted(
                set(re.findall(r"torch-(\d+\.\d+\.\d+)(?:\+cpu)?-", raw.decode(errors="replace"))),
                key=lambda s: tuple(int(p) for p in s.split(".")),
            )
            if not vers:
                pin.error = "no torch CPU wheels found"
                return
            pin.latest = vers[-1]
        elif pin.kind == "github":
            raw, _ = _http_get(f"https://api.github.com/repos/{pin.source}/releases/latest")
            rel = json.loads(raw)
            tag = str(rel.get("tag_name") or "")
            if not tag:
                pin.error = "missing tag_name in GitHub release"
                return
            latest = tag.removeprefix("v")
            pin.latest = latest
            if pin.asset:
                want = pin.asset.replace(pin.current, latest)
                for asset in rel.get("assets") or []:
                    if asset.get("name") == want:
                        digest = str(asset.get("digest") or "")
                        if digest.startswith("sha256:"):
                            pin.latest_sha256 = digest.removeprefix("sha256:")
                        break
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as e:
        pin.error = str(e)


def _format_table(pins: list[Pin], *, offline: bool) -> str:
    rows = [("PIN", "SOURCE", "CURRENT", "LATEST", "STATUS")]
    for p in pins:
        cur = f"{p.current} ({p.current_sha256[:19]}...)" if p.kind == "docker" and p.current_sha256 else p.current
        if offline:
            latest, status = "-", "pinned"
        elif p.error:
            latest, status = "-", f"error: {p.error}"
        elif p.kind == "docker":
            latest = f"{p.latest} ({(p.latest_sha256 or '')[:19]}...)"
            status = "outdated" if p.outdated else "current"
        else:
            latest = p.latest or "-"
            status = "outdated" if p.outdated else "current"
        rows.append((p.name, p.source, cur, latest, status))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]) - 1)]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(r, widths)) + "  " + r[-1] for r in rows]
    if not offline:
        updates = [p for p in pins if p.outdated and p.latest_sha256]
        if updates:
            lines.append("")
            lines.append("Updated digests:")
            for p in updates:
                lines.append(f"  {p.name}: {p.latest}  {p.latest_sha256}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--containerfile", type=Path, default=CONTAINERFILE,
                    help="Path to the Containerfile to inspect.")
    ap.add_argument("--offline", action="store_true",
                    help="Parse and list current pins without querying registries.")
    ap.add_argument("--check", action="store_true",
                    help="Exit 1 when any pin is behind upstream or fails to resolve.")
    ap.add_argument("--json", action="store_true", dest="as_json",
                    help="Print the report as JSON.")
    args = ap.parse_args(argv)

    pins = parse_containerfile(args.containerfile.read_text())
    if not args.offline:
        for pin in pins:
            resolve_latest(pin)

    if args.as_json:
        payload = [{**dataclasses.asdict(p), "outdated": p.outdated} for p in pins]
        print(json.dumps(payload, indent=2))
    else:
        print(_format_table(pins, offline=args.offline))

    if args.check and not args.offline:
        return 1 if any(p.outdated or p.error for p in pins) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
