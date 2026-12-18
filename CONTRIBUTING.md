# Contributing to `ml-leakage-audit-kit`

Thank you for contributing. This repository enforces strict empirical verification and zero-fluff engineering quality.

## Pull Request Checklist
1. Keep changes minimal, focused, and strictly scoped to a single issue or enhancement.
2. Run the full verification command locally before opening a PR:
   ```bash
   pytest -v && python3 examples/run_synthetic_audit.py
   ```
3. Ensure all existing and newly added automated tests pass with exit code `0`.
4. Do not commit secrets, `.env` files, or proprietary/client data.
5. Document any new assumptions or boundary conditions in `KNOWN_LIMITATIONS.md` or the relevant task spec.
