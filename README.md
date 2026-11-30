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
posts, and removes duplicates. We sample **20 cleaned posts** with seed **42** to reduce OpenAI API extraction costs.

We adopt the [ESCO/EQF skill definition](https://esco.ec.europa.eu/en/about-esco/faq):
the ability to apply knowledge and use know-how to complete tasks and solve
problems. Our scope includes job-relevant knowledge, consistent with the
[ESCO skills pillar](https://esco.ec.europa.eu/en/classification/skill).
We include technical, cognitive, interpersonal, and language abilities, plus
tools presented as applicant capabilities. We exclude qualifications,
experience durations, job metadata, vague personality traits, and incidental
mentions. Skills require textual evidence; occupation-based inference is excluded.

`GPTSkillExtractor` uses `gpt-4o` at temperature 0 and returns a validated
Python list of skill terms. Run the final export cell to extract skills from
all sampled posts and write `outputs/job-post-extracted-skills.jsonl`.
Each line contains only `post_id` and `skills` (including empty lists), with
no post text. Reruns replace the file and repeat the paid extraction calls;
there is no resume mechanism. If a run fails, the file contains only the
completed posts; rerun extraction successfully before using those results.
The repository already bundles a completed 20-post export and the ESCO RDF in
`examples/incorporation_inputs/`, so reviewers can skip extraction entirely.

### Incorporation in Google Colab

Open [03_incorporate_job_post_skills.ipynb](notebooks/03_incorporate_job_post_skills.ipynb)
in Colab and select **Runtime → Change runtime type → T4 GPU**.

1. Run the setup cell. It copies the bundled inputs from a local checkout when
   available, or downloads them from GitHub into `/content/incorporation_inputs/`.
2. Run the remaining cells in order. Inspect the one-term smoke-test result
   before running the full incorporation cell.
3. Download results from `/content/outputs/` using the Colab Files panel or
   VS Code's Colab file explorer before the runtime ends.

**Google Drive is not required:** no mounting, folder creation, or manual input
upload is needed. The notebook also works through VS Code's Colab extension.
Runtime storage is temporary; download results before disconnecting.

The default `INPUT_BASE_URL` points to this repository's `main` branch. For a
fork or different branch, change that URL in the setup cell. The notebook and
`examples/incorporation_inputs/` must be committed and pushed before someone
can download the bundled inputs from GitHub. This folder is a fixed demonstration
snapshot. Running notebooks 01 and 02 writes only to ignored `outputs/` and does
not change the snapshot. To publish new demonstration inputs, deliberately copy
the two generated files from `outputs/` to `examples/incorporation_inputs/`,
then commit and push the updated snapshot. All generated `outputs/` files are ignored.

The Colab notebook installs its dependencies and Ollama, downloads
`qwen2.5:7b`, and verifies GPU-backed inference. It requires no local repository
installation, `.env`, or OpenAI credentials. Internet access is needed for
initial downloads; incorporation makes no OpenAI API calls.

Each unique term first retrieves the **ten closest ESCO skills** using
`sentence-transformers/all-MiniLM-L6-v2` embeddings. Labels and overlapping
description chunks are embedded once per Colab runtime on CPU, leaving GPU
memory for Qwen. Each skill is ranked by its highest cosine similarity to the
term. The existing JSONL file needs no changes or fresh extraction.

Qwen checks only the retrieved skills, in similarity order. The first equivalent
skill receives the term as an English `rdfs:label`. Similarity scores and exact
labels never authorize a synonym by themselves. Uncertain judgments are skipped
and counted. If none qualify, the term remains a distinct candidate for review;
this means **no equivalent found in the shortlist**, not proof of novelty across
ESCO. Increase `TOP_K` (default `10`) to widen the search. `BATCH_SIZE` controls
how many candidates Qwen sees per request. No post context is included, so
ambiguous terms may require manual review. No new graph instances are created.

Decisions, retrieved candidate IRIs, and similarity scores are written to
`/content/outputs/job-post-skill-decisions.json` after each term. At completion, the notebook writes
`/content/outputs/skills-and-occupations-job-posts.rdf` and
`/content/outputs/job-post-distinct-skill-candidates.json`. The original ESCO RDF is
preserved. Reruns start fresh; progress files are not automatically resumed.
Only transfer outputs from completed runs.

Run the offline validation tests without paid calls or model downloads:

```bash
uv run --locked python -m unittest discover -s tests
```

Accuracy evaluation and an actual T4 smoke test remain to be performed.

## Task 3 — Evaluation (pending)

Human labels and an LLM judge will use Task 2's skill criteria.

## AI use declaration

I used OpenAI Codex to assist with Task 1 implementation and validation,
Task 2's extraction and Colab incorporation notebooks, explanatory discussions,
and documentation.
