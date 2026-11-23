# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Python Style

Follow PEP 8 throughout:

- **Indentation**: 4 spaces (never tabs)
- **Line length**: 79 characters max for code, 72 for docstrings/comments
- **Blank lines**: 2 blank lines between top-level definitions; 1 between methods
- **Imports**: one import per line; group as stdlib → third-party → local, separated by blank lines; no wildcard imports (`from x import *`)
- **Naming**: `snake_case` for functions, variables, and modules; `PascalCase` for classes; `UPPER_CASE` for constants; avoid single-letter names except loop counters
- **Whitespace**: spaces around operators and after commas; no spaces inside brackets; no trailing whitespace
- **Strings**: prefer single quotes for short strings, double quotes when the string contains a single quote
- **Type hints**: use them on all function signatures (parameters and return types)
- **Docstrings**: every public function, class, and module gets a docstring; use triple double-quotes; one-line docstring for simple functions, multi-line for complex ones

## Code Quality

- Prefer explicit over implicit — avoid clever one-liners that sacrifice readability
- Use `is` / `is not` for comparisons to `None`; use `==` for value comparisons
- Use list/dict/set comprehensions where they aid clarity; avoid nesting more than one level deep
- Raise specific exceptions (e.g., `ValueError`, `TypeError`) rather than bare `Exception`
- Do not suppress exceptions silently (`except: pass`)
- Keep functions focused: one responsibility per function

## Linting / Formatting

- Run `ruff check .` to lint before committing (install with `pip install ruff` if missing)
- Run `ruff format .` to auto-format (ruff follows PEP 8 defaults)
- Fix all `ruff` errors before considering a change complete
