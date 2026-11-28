# Skills and occupations

Assignment 3 for Knowledge Graphs with Large Language Models, MSc in AI and
Data Science (2026–2027). Builds a skills knowledge graph from ESCO and job
postings, then evaluates an LLM judge for skill extraction.

## Setup

Install [uv](https://docs.astral.sh/uv/), clone the repository, and run from its root:

```bash
uv sync --locked
```

Copy `.env.example` to `.env` and keep `DATA_DIR=data` to use the included CSVs.
Python 3.13 is selected by `.python-version`.

## Run the notebook

```bash
uv run --locked jupyter lab
```

Open `notebooks/01_populate_esco_skills.ipynb` and run all cells using the
project's `.venv` kernel. In VS Code, select the `.venv` Python environment.
Keep the working directory inside the repository; data paths resolve relative
to `.env` in the repository root.

## Files

- `data/raw/`: ESCO skills and job postings CSVs.
- `notebooks/`: assignment notebooks.
- `ontologies/skills-and-occupations.rdf`: original RDF/OWL schema.
- `src/skills_and_occupations/`: pipeline code.
- `data/processed/` and `outputs/`: generated files, ignored by Git.
