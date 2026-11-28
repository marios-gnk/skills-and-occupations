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

```text
skills-and-occupations/
|-- data/
|   |-- raw/
|   |   |-- job_posts.csv
|   |   `-- skills_en.csv
|   `-- processed/                  # Generated data (ignored)
|-- notebooks/
|   `-- 01_populate_esco_skills.ipynb
|-- ontologies/
|   `-- skills-and-occupations.rdf  # Original RDF/OWL schema
|-- src/
|   `-- skills_and_occupations/     # Pipeline code
|-- outputs/                       # Generated outputs (ignored)
|-- .env.example
|-- .python-version
|-- pyproject.toml
|-- uv.lock
`-- README.md
```
