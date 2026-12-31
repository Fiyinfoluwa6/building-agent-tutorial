"""Run untrusted, model-written Python in a child process with limits.

This is defence in depth for tutorials, NOT a security boundary against a determined attacker.
In production use a container (gVisor/Firecracker/Docker with --network none --read-only) - see notebook 07.
"""
import subprocess
import sys
import tempfile


def run_python(code: str, timeout: int = 5, memory_mb: int = 256, max_output: int = 4000) -> str:
    def limits():  # runs in the child before exec (POSIX only)
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 2**20,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout))
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))

    with tempfile.TemporaryDirectory() as wd:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", code], cwd=wd, env={}, capture_output=True,
                               text=True, timeout=timeout, preexec_fn=limits)
        except subprocess.TimeoutExpired:
            return f"ERROR: timed out after {timeout}s"
    out = (p.stdout + (f"\nSTDERR:\n{p.stderr}" if p.stderr else "")).strip()
    return out[:max_output] if out else f"(no output, exit code {p.returncode})"
