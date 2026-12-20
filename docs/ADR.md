# Architecture Decision Records

## ADR-001: Use uv instead of pip/poetry
- Date: 2026-12-20
- Context: I need a fast, reproducible way to manage Python versions and dependencies.
- Decision: Use uv with a committed uv.lock.
- Rejected alternatives: pip + requirements.txt (no real lock file), poetry (slower, separate Python management).
- Consequences: Same versions on my machine, CI and Docker. Team members must install uv.
