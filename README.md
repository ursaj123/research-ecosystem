# Research Mentor Platform

AI-powered platform for learning research papers through hands-on implementation.

## Setup

1. Install dependencies:
   ```bash
   uv sync
   ```

2. Configure environment:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. Initialize database:
   ```bash
   uv run python -m src.models.database
   ```

4. Run tests:
   ```bash
   uv run pytest tests/
   ```

## Quick Start

### Generate an assignment:
```bash
uv run python -m src.agents.assignment_generator \
  --paper-url "https://arxiv.org/abs/1706.03762" \
  --paper-title "Attention Is All You Need"
```

### Start dashboard:
```bash
uv run streamlit run streamlit_app/app.py
```

### Start webhook server:
```bash
uv run uvicorn src.core.github_webhook:app --reload
```

## Architecture

```
src/
├── agents/          # AI agents (grading, generation, dialogue)
├── core/            # Core logic (webhook handler, orchestration)
├── models/          # Database models
└── utils/           # Helper functions

streamlit_app/       # User interface
tests/               # Test suite
data/                # Database and uploads
```

## Development

Run linters:
```bash
uv run ruff check src/
uv run black src/
```

Run tests with coverage:
```bash
uv run pytest tests/ --cov=src
```
