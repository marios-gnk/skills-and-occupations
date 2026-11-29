# Skills and occupations

Assignment 3 — Knowledge Graphs with Large Language Models, MSc in AI and
Data Science (2026–2027). Builds a skills knowledge graph from ESCO and job posts.

## Setup

Install [uv](https://docs.astral.sh/uv/) and run from the repository root:

```bash
uv sync --locked
cp .env.example .env
uv run --locked jupyter lab
```

Keep `DATA_DIR=data` in `.env`; add `OPENAI_API_KEY` for Task 2 (or use its
interactive prompt). Use the Python 3.13 `.venv` kernel and run notebook cells
in order. Task 1 runs locally; extraction calls the paid OpenAI API.
Do not submit API keys.

## Task 1 — ESCO population (complete)

Run [01_populate_esco_skills.ipynb](notebooks/01_populate_esco_skills.ipynb).
Each skill retains its ESCO IRI and receives the local `Skill` type, English
preferred/alternative labels as `rdfs:label`, and descriptions/available
definitions as `rdfs:comment`.

The result contains **13,939 skills and 128,310 triples**, including the schema.
The notebook validates the graph and its RDF/XML reload, then saves to
`outputs/skills-and-occupations-esco.rdf`, preserving the original ontology.
Reruns replace the generated output.

## Task 2 — Job-post population (in progress)

Use [02_populate_skills_from_job_posts.ipynb](notebooks/02_populate_skills_from_job_posts.ipynb).
Preprocessing removes trailing website boilerplate, checks for blank/missing
posts, and removes duplicates. We sample **100 cleaned posts** with seed **42**.

We adopt the [ESCO/EQF skill definition](https://esco.ec.europa.eu/en/about-esco/faq):
the ability to apply knowledge and use know-how to complete tasks and solve
problems. Our scope includes job-relevant knowledge, consistent with the
[ESCO skills pillar](https://esco.ec.europa.eu/en/classification/skill).
We include technical, cognitive, interpersonal, and language abilities, plus
tools presented as applicant capabilities. We exclude qualifications,
experience durations, job metadata, vague personality traits, and incidental
mentions. Skills require textual evidence; occupation-based inference is excluded.

`GPTSkillExtractor` uses `gpt-4o` at temperature 0, preserves source wording,
and returns raw JSON text containing a `skills` array. Batch extraction,
response validation, entity incorporation, and accuracy evaluation are pending.

## Task 3 — Evaluation (pending)

Human labels and an LLM judge will use Task 2's skill criteria.

## AI use declaration

I used OpenAI Codex to assist with Task 1 implementation and validation,
Task 2's skill definition and extraction prompt, explanatory discussions,
and documentation.
