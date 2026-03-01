"""Secure subprocess-based Python execution for CodeTestingExpert."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import textwrap
import time

from agent_moe.core.types import SandboxConfig, SandboxExecutionResult


class PythonSandbox:
    """Execute Python code in a temporary isolated working directory."""

    def __init__(self, config: SandboxConfig) -> None:
        self.config = config
        Path(config.working_dir).mkdir(parents=True, exist_ok=True)

    def execute(self, code: str) -> SandboxExecutionResult:
        """Run Python code with a timeout and bounded output."""

        if not self.config.enabled:
            return SandboxExecutionResult(
                stdout="",
                stderr="Sandbox execution disabled by configuration.",
                exit_code=1,
                timed_out=False,
                duration_seconds=0.0,
                metadata={"enabled": False},
            )

        started_at = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=self.config.working_dir) as tmp_dir:
            script_path = Path(tmp_dir) / "snippet.py"
            script_path.write_text(textwrap.dedent(code), encoding="utf-8")
            try:
                completed = subprocess.run(
                    [self.config.python_bin, "-I", str(script_path)],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout_seconds,
                    check=False,
                    env={"PYTHONNOUSERSITE": "1"},
                )
                duration = time.perf_counter() - started_at
                return SandboxExecutionResult(
                    stdout=completed.stdout[: self.config.max_output_chars],
                    stderr=completed.stderr[: self.config.max_output_chars],
                    exit_code=completed.returncode,
                    timed_out=False,
                    duration_seconds=duration,
                    metadata={"working_dir": tmp_dir},
                )
            except subprocess.TimeoutExpired as exc:
                duration = time.perf_counter() - started_at
                stdout = (exc.stdout or "")[: self.config.max_output_chars]
                stderr = (exc.stderr or "")[: self.config.max_output_chars]
                return SandboxExecutionResult(
                    stdout=stdout,
                    stderr=stderr,
                    exit_code=124,
                    timed_out=True,
                    duration_seconds=duration,
                    metadata={"working_dir": tmp_dir},
                )
