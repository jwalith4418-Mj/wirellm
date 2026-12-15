# Contributing to WireLLM

Thank you for considering contributing to **WireLLM**! Contributions of all kinds — bug reports, protocol edge-case fixtures, new inference engine presets, UI improvements, and documentation updates — are warmly welcome.

## Development Setup

```bash
git clone https://github.com/wendi0608/wirellm.git
cd wirellm
uv sync --extra dev
```

## Running Checks Before Opening a PR

Please make sure all tests, linter checks, and static type checks pass locally:

```bash
uv run pytest
uv run ruff check src tests
uv run mypy src
```

## Pull Request Guidelines

1. Open an issue first for major features or protocol changes so we can align on the approach.
2. Include unit or contract tests (especially for Anthropic / Gemini / OpenAI streaming or tool-calling edge cases).
3. Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages (e.g., `feat(anthropic): support tool_choice=any`, `fix(router): handle non-JSON 502 responses`).
4. Update `CHANGELOG.md` under an `Unreleased` section when adding user-visible changes.

## Good First Issues

- Add auto-discovery presets for additional local engines (e.g., SGLang, TabbyAPI, LocalAI).
- Add Markdown / JSONL trace export from the Traffic Inspector.
- Add protocol contract test fixtures for new reasoning or tool-calling response formats.
