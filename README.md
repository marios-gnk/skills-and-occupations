# Skills and occupations

Assignment 3 — Knowledge Graphs with Large Language Models, MSc in AI and
Data Science (2026–2027). The project populates a skills graph from ESCO and
job posts, then evaluates an LLM judge for skill extraction.

## Setup and execution

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```bash
uv sync --locked
cp .env.example .env
uv run --locked jupyter lab
```

Create `.env` only if it does not already exist. Keep `DATA_DIR=data`; notebook 02
reads `OPENAI_API_KEY` from the environment or requests it interactively.
Select the Python 3.13 project `.venv` kernel and run notebooks **01 → 02 → 03 → 04**,
with cells in order. The repository includes the source CSVs and ontology.
No GPU is required. Internet is needed for dependency/model downloads and
notebooks 02 and 04's paid OpenAI calls (04 reuses saved annotations).

Generated files go to `outputs/` and are ignored by Git. Reruns replace them.

## Task 1 — ESCO population

[Notebook 01](notebooks/01_populate_esco_skills.ipynb) imports ESCO skills,
retaining their IRIs. English preferred/alternative labels become `rdfs:label`;
descriptions and available definitions become `rdfs:comment`. Instances receive
the local `Skill` type, with no other population properties.

The result contains **13,939 skills and 128,310 triples**, including the original
schema. Graph-preservation and RDF/XML reload checks precede completion.
The output is `outputs/skills-and-occupations-esco.rdf`.

## Task 2 — Extraction and incorporation

[Notebook 02](notebooks/02_extract_job_post_skills.ipynb) removes trailing
website boilerplate, checks missing/blank posts, removes duplicates, and samples
**20 posts with seed 42** to limit extraction costs.

The [ESCO/EQF definition](https://esco.ec.europa.eu/en/about-esco/faq) treats skills
as abilities to apply knowledge and know-how to complete tasks and solve problems.
Our scope includes technical, cognitive, interpersonal, and language abilities,
job-relevant knowledge, and tools presented as applicant capabilities. Qualifications,
experience durations, metadata, vague traits, and incidental mentions are excluded.

`GPTSkillExtractor` uses **gpt-4o, temperature 0**, preserving source wording.
Its export, `outputs/job-post-extracted-skills.jsonl`, records each post ID and
skill list, including empty lists. A failed export contains only completed posts.

[Notebook 03](notebooks/03_incorporate_job_post_skills.ipynb) incorporates all terms
automatically on CPU. Normalization removes generic prefixes and standardizes
case, spacing, and hyphens while retaining original terms. **all-MiniLM-L6-v2**
compares each term against all original ESCO skills using labels and description
chunks; each skill receives its highest chunk similarity.

The best candidate is accepted only when cosine similarity **> 0.80** and its
lead over the second-best distinct skill **> 0.05**. These heuristic thresholds
require a strong, unambiguous match. Otherwise, a new `Skill` receives a stable
IRI derived from the normalized term and the original wording as its label.

The completed run produced **359 term decisions: 98 synonym assignments and
261 new-skill assignments**. For example:

- “Proficiency in object oriented programming” matched “use object-oriented
  programming” (similarity 0.949; margin 0.076).
- “Knowledge of Google App Engine” became a new skill because its best score
  (0.538) and margin (0.004) failed both thresholds.

Thresholds are uncalibrated: missed equivalents can create duplicates, and false
matches can merge different skills. New entities do not demonstrate novelty across
ESCO.

Notebook 03 preserves the original graph and writes:

- `skills-and-occupations-job-posts.rdf`: the incorporated graph.
- `job-post-skill-decisions.json`: original/normalized terms, source post IDs,
  candidate labels/scores, thresholds, and decision methods.
- `job-post-new-skills.json`: decisions that created new skill entities.

## Task 3 — Evaluation

[Notebook 04](notebooks/04_llm_evaluator.ipynb) samples **50 of 372 extracted
term occurrences without replacement (seed 42)**. The author labels each term
under Task 2's criteria (1 = skill or job-relevant knowledge, 0 = excluded),
with AI assistance on borderline cases. Labels are saved in
`human_annotations.csv`. **GPT-4o, temperature 0**, judges the same terms in one
request using the rubric, without human labels or source posts. Combined labels
are saved in `human_and_llm_annotations.csv`; existing files are loaded to avoid
repeating annotation or paid calls.

Descriptive statistics and side-by-side bar plots show **43/50 (86%) human
positive labels** versus **41/50 (82%) LLM positive labels**. Both label 39 terms
positive and 5 negative; 6 judgments differ. Observed agreement is **88%**;
chance-expected agreement from the marginal proportions is **73.04%**.
**Cohen’s κ = (0.88 − 0.7304) / (1 − 0.7304) = 0.555**.

## AI use declaration

OpenAI Codex assisted with pipeline implementation, validation, design discussions,
and documentation.