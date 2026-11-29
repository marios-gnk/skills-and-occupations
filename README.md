# Skills and occupations

Assignment 3 for Knowledge Graphs with Large Language Models, MSc in AI and
Data Science (2026–2027). Builds a skills knowledge graph from ESCO and job
postings, then evaluates an LLM judge for skill extraction.

Task 1 (ESCO skill population) is implemented. Tasks 2 and 3 are not yet
implemented.

## Setup

Install [uv](https://docs.astral.sh/uv/), clone the repository, and run from its root:

```bash
uv sync --locked
```

Copy `.env.example` to `.env` and keep `DATA_DIR=data` to use the included CSVs.
Python 3.13 is selected by `.python-version`.

## Task 1

Populate the ontology's `Skill` class from ESCO. Launch JupyterLab from the
repository root:

```bash
uv run --locked jupyter lab
```

Open `notebooks/01_populate_esco_skills.ipynb` and run all cells using the
project's `.venv` kernel. In VS Code, select the `.venv` Python environment.
Keep the working directory inside the repository; data paths resolve relative
to `.env` in the repository root.

Task 1 runs locally using the included ESCO CSV and ontology; no API keys are
required. Running all notebook cells creates
`outputs/skills-and-occupations-esco.rdf`, an RDF/XML copy of the ontology
populated with ESCO skill instances. The original
`ontologies/skills-and-occupations.rdf` is never overwritten. The notebook
creates `outputs/` automatically and validates the generated graph before
checking that the saved file reloads correctly.

With the included CSV and ontology, the output contains 13,939 skill instances
and 128,310 triples, including the original schema. Each skill keeps its ESCO
IRI and receives the local `Skill` type, English preferred and alternative
labels as `rdfs:label`, and descriptions and available definitions as
`rdfs:comment`.

For a clean reproducibility check, restart the notebook kernel and run all
cells in order. Rerunning the export replaces the generated RDF file. Outputs
are ignored by Git and are recreated by the notebook.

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

## AI Use Declaration

For Task 1, I used OpenAI Codex to review the notebook and assignment requirements,
identify next steps, and help implement alternative-label preprocessing, RDF
population, validation, and export to a separate file while preserving the original
ontology. Codex also checked the code by executing the notebook cells sequentially,
added explanatory comments, and helped document setup and results in this README.
Through follow-up questions, I discussed list unpacking, missing-value handling,
assertions, and file overwrite behavior to understand the implementation.
