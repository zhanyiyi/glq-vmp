"""Subprocess bridge to the built local `glq.exe` binary (read-only invocation)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional


DEFAULT_GLQ_DEBUG = Path(r"F:\0-工具集\ghidra-small\GLQ\target\debug\glq.exe")
DEFAULT_GLQ_RELEASE = Path(r"F:\0-工具集\ghidra-small\GLQ\target\release\glq.exe")


@dataclass
class GlqRunResult:
    cmd: List[str]
    returncode: int
    elapsed_ms: float
    stdout: str
    stderr: str
    parsed_json: Optional[Dict[str, Any]] = None


class GlqBridge:
    def __init__(self, glq_exe: Path = DEFAULT_GLQ_DEBUG, timeout_s: int = 120) -> None:
        self.glq_exe = Path(glq_exe)
        self.timeout_s = timeout_s
        if not self.glq_exe.exists():
            raise FileNotFoundError(f"glq.exe not found at {self.glq_exe}")

    def _run(self, args: List[str], parse_json: bool = False) -> GlqRunResult:
        cmd = [str(self.glq_exe)] + args
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_s,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        parsed = None
        if parse_json and proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
            except json.JSONDecodeError:
                parsed = None
        return GlqRunResult(
            cmd=cmd,
            returncode=proc.returncode,
            elapsed_ms=elapsed_ms,
            stdout=proc.stdout,
            stderr=proc.stderr,
            parsed_json=parsed,
        )

    def decompile(
        self,
        binary: Path,
        target: str,
        profile: str = "readable_v2",
        invcc: bool = False,
        json_out: bool = False,
        no_cache: bool = True,
    ) -> GlqRunResult:
        args = ["decompile", str(binary), target, "--profile", profile]
        if invcc:
            args.append("--invcc")
        if json_out:
            args.extend(["--json-compact", "--omit-spans"])
        if no_cache:
            args.append("--no-cache")
        return self._run(args, parse_json=json_out)

    def read(
        self,
        binary: Path,
        targets: List[str],
        audit: bool = False,
        fmt: str = "json",
        no_cache: bool = True,
    ) -> GlqRunResult:
        args = ["read", str(binary)] + targets + ["--format", fmt]
        if audit:
            args.append("--audit")
        if no_cache:
            args.append("--no-cache")
        return self._run(args, parse_json=(fmt == "json"))

    def dispatch(
        self, binary: Path, target: Optional[str] = None, fmt: str = "json"
    ) -> GlqRunResult:
        args = ["dispatch", str(binary)]
        if target:
            args.append(target)
        args.extend(["--format", fmt, "--no-cache"])
        return self._run(args, parse_json=(fmt == "json"))

    def decode_range_pcode(
        self, binary: Path, rva: int, length: int, json_out: bool = True
    ) -> GlqRunResult:
        args = [
            "decode",
            str(binary),
            f"0x{rva:x}",
            "--pcode",
            "--range",
            f"0x{rva:x}+0x{length:x}",
        ]
        if json_out:
            args.append("--json")
        return self._run(args, parse_json=json_out)
