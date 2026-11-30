"""Test notebook logic without OpenAI requests, Ollama, or Colab."""
import ast
import json
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import Mock
from IPython.core.inputtransformer2 import TransformerManager

import numpy as np
import pandas as pd
from rdflib import Graph, Literal, Namespace, RDF, RDFS, URIRef

ROOT = Path(__file__).resolve().parents[1]


def load_functions(filename, namespace):
    notebook = json.loads((ROOT / 'notebooks' / filename).read_text())
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        tree = ast.parse(TransformerManager().transform_cell(source))
        compile(tree, f'cell-{index}', 'exec')
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), filename, 'exec'), namespace)
    return notebook


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.ns = {'np': np, 'json': json, 'Path': Path, 'requests': Mock(),
                   'MODEL': 'qwen2.5:7b', 'OLLAMA_URL': 'http://127.0.0.1:11434',
                   'SYNONYM_RULE': 'Require equivalent capability.',
                   'INPUT_BASE_URL': 'https://example.test/inputs', 'shutil': shutil, 'urlretrieve': Mock()}
        self.notebook = load_functions('03_incorporate_job_post_skills.ipynb', self.ns)
        load_functions('02_populate_skills_from_job_posts.ipynb', self.ns)
        self.skills = [{'uri': f'urn:{i}', 'labels': [str(i)], 'definitions': ['A capability.']} for i in range(5)]

    def test_shared_inputs_work_from_local_clone_without_download(self):
        local_inputs = ROOT / 'examples' / 'incorporation_inputs'
        target = self.folder / 'inputs'
        self.ns['prepare_inputs'](target, local_inputs)
        self.ns['urlretrieve'].assert_not_called()
        for name in ('job-post-extracted-skills.jsonl', 'skills-and-occupations-esco.rdf'):
            source = local_inputs / name
            self.assertEqual((target / source.name).read_bytes(), source.read_bytes())
        records = [json.loads(line) for line in (target / 'job-post-extracted-skills.jsonl').read_text().splitlines()]
        self.assertEqual(len(records), 20)
        self.assertTrue(all(set(record) == {'post_id', 'skills'} for record in records))
        graph = Graph().parse(target / 'skills-and-occupations-esco.rdf', format='xml')
        self.assertGreater(len(graph), 0)

    def test_remote_download_and_actionable_failure(self):
        def download(url, destination):
            Path(destination).write_text('downloaded')
        self.ns['urlretrieve'].side_effect = download
        target = self.folder / 'download'
        self.ns['prepare_inputs'](target)
        self.assertEqual(self.ns['urlretrieve'].call_count, 2)
        self.assertTrue((target / 'job-post-extracted-skills.jsonl').is_file())
        self.assertFalse(list(target.glob('*.part')))
        self.ns['urlretrieve'].side_effect = OSError('404')
        with self.assertRaisesRegex(RuntimeError, 'committed and pushed'):
            self.ns['prepare_inputs'](self.folder / 'failed')
        self.assertFalse(list((self.folder / 'failed').glob('*')))

    def test_export_and_load_preserve_ids_terms_and_empty_posts(self):
        posts = pd.DataFrame({'cleaned_text': ['one', 'two']}, index=[12, 31])
        extractor = Mock()
        extractor.extract_skills.side_effect = [['Python', 'analysis, reporting'], []]
        target = self.folder / 'export.jsonl'
        self.ns['export_extracted_skills'](posts, extractor, target)
        records = [json.loads(line) for line in target.read_text().splitlines()]
        self.assertEqual(records, [{'post_id': 12, 'skills': ['Python', 'analysis, reporting']},
                                   {'post_id': 31, 'skills': []}])
        self.assertEqual(self.ns['load_extractions'](target), {'Python': [12], 'analysis, reporting': [12]})

    def test_repeated_terms_keep_source_posts_and_invalid_input_fails(self):
        target = self.folder / 'export.jsonl'
        target.write_text('{"post_id":1,"skills":["Python","Python"]}\n{"post_id":2,"skills":["Python"]}\n')
        self.assertEqual(self.ns['load_extractions'](target), {'Python': [1, 2]})
        for invalid in ['{', '{"post_id":1,"skills":"Python"}', '{"post_id":1,"skills":[5]}']:
            target.write_text(invalid)
            with self.assertRaises(ValueError): self.ns['load_extractions'](target)

    def test_first_match_follows_candidate_ranking_not_response_order_and_stops(self):
        def judge(term, batch):
            return {s['uri']: {'verdict': 'equivalent', 'reason': 'Same meaning.'} for s in reversed(batch)}
        self.ns['judge_batch'] = Mock(side_effect=judge)
        match = self.ns['find_first_match']('term', self.skills, 2)
        self.assertEqual(match['skill_uri'], 'urn:0')
        self.ns['judge_batch'].assert_called_once()

    def test_uncertain_is_skipped_and_unmatched_scans_only_candidate_list(self):
        def judge(term, batch):
            return {s['uri']: {'verdict': 'uncertain', 'reason': 'Ambiguous.'} for s in batch}
        self.ns['judge_batch'] = Mock(side_effect=judge)
        match = self.ns['find_first_match']('term', self.skills, 2)
        self.assertEqual(match['status'], 'distinct_candidate')
        self.assertEqual(match['uncertain_comparisons'], 5)
        self.assertEqual(self.ns['judge_batch'].call_count, 3)

    def test_retrieval_ranks_distinct_skills_by_best_chunk_and_limits_top_k(self):
        encoder = Mock()
        encoder.encode.return_value = np.array([[1., 0.]], dtype=np.float32)
        embeddings = np.array([[.2, .98], [.95, .31], [.9, .44], [.8, .6]], dtype=np.float32)
        owners = np.array([0, 1, 1, 2])
        candidates = self.ns['retrieve_candidates']('term', self.skills, encoder, embeddings, owners, 2)
        self.assertEqual([c['uri'] for c in candidates], ['urn:1', 'urn:2'])
        self.assertAlmostEqual(candidates[0]['similarity'], .95, places=5)
        # Similarity never supplies a synonym verdict.
        self.assertTrue(all('verdict' not in candidate for candidate in candidates))
        self.assertEqual(len(self.ns['retrieve_candidates']('term', self.skills, encoder, embeddings, owners, 50)), 3)

    def test_index_covers_labels_and_final_description_chunk(self):
        encoder = Mock()
        encoder.encode.side_effect = lambda texts, **kwargs: np.ones((len(texts), 2))
        skills = [{'uri': 'urn:long', 'labels': ['skill label'],
                   'definitions': [' '.join(['word'] * 200 + ['final-evidence'])]}]
        embeddings, owners = self.ns['build_embedding_index'](skills, encoder)
        texts = encoder.encode.call_args.args[0]
        self.assertEqual(texts[0], 'skill label')
        self.assertTrue(any('final-evidence' in text for text in texts))
        self.assertTrue(all(owner == 0 for owner in owners))
        self.assertEqual(len(embeddings), len(texts))

    def test_synonym_wrapper_sends_only_retrieved_candidates_to_qwen(self):
        candidates = [{**self.skills[3], 'similarity': .9}, {**self.skills[1], 'similarity': .8}]
        self.ns.update(esco_skills=self.skills, encoder=Mock(), esco_embeddings=Mock(),
                       embedding_owners=Mock(), TOP_K=2, BATCH_SIZE=20)
        self.ns['retrieve_candidates'] = Mock(return_value=candidates)
        self.ns['judge_batch'] = Mock(return_value={
            'urn:3': {'verdict': 'distinct', 'reason': 'Different capability.'},
            'urn:1': {'verdict': 'equivalent', 'reason': 'Same capability.'},
        })
        result = self.ns['find_synonym']('term')
        self.assertEqual(result['skill_uri'], 'urn:1')
        self.assertFalse(result['search_exhaustive'])
        self.ns['judge_batch'].assert_called_once_with('term', candidates)
        self.assertEqual(len(result['candidates']), 2)

    def response(self, judgments, finish='stop'):
        response = Mock()
        response.json.return_value = {'done': True, 'done_reason': finish,
                                     'message': {'content': json.dumps({'judgments': judgments})}}
        self.ns['requests'].post.return_value = response

    def test_model_payload_and_valid_response(self):
        self.response([{'skill_uri': 'urn:0', 'verdict': 'equivalent', 'reason': 'Same capability.'}])
        result = self.ns['judge_batch']('term', self.skills[:1])
        self.assertEqual(result['urn:0']['verdict'], 'equivalent')
        payload = self.ns['requests'].post.call_args.kwargs['json']
        evidence = json.loads(payload['messages'][1]['content'])
        self.assertEqual(set(evidence), {'term', 'existing_skills'})
        self.assertEqual(payload['model'], 'qwen2.5:7b')

    def test_invalid_missing_duplicate_and_truncated_judgments_stop(self):
        valid = {'skill_uri': 'urn:0', 'verdict': 'distinct', 'reason': 'Different capability.'}
        for judgments, finish in [([], 'stop'), ([valid, valid], 'stop'), ([valid], 'length'),
                                  ([{**valid, 'skill_uri': 'urn:unknown'}], 'stop')]:
            self.response(judgments, finish)
            with self.assertRaises(ValueError): self.ns['judge_batch']('term', self.skills[:1])

    def test_export_preserves_original_rdf_and_handles_empty_inputs(self):
        kg = Namespace('urn:kg:')
        original = Graph()
        original.add((URIRef('urn:0'), RDF.type, kg.Skill))
        original.add((URIRef('urn:0'), RDFS.label, Literal('original', lang='en')))
        source = self.folder / 'esco.rdf'
        original.serialize(destination=source, format='xml')
        source_bytes = source.read_bytes()
        code = ''.join(self.notebook['cells'][-1]['source'])
        for terms in [{'new label': [12]}, {}]:
            namespace = {**self.ns, 'Graph': Graph, 'URIRef': URIRef, 'RDFS': RDFS, 'Literal': Literal,
                         'ESCO_PATH': source, 'OUTPUT_DIR': self.folder, 'terms_by_post': terms,
                         'smoke_results': {'new label': {'status': 'synonym', 'skill_uri': 'urn:0',
                                                        'reason': 'Equivalent.', 'uncertain_comparisons': 0}}}
            exec(code, namespace)
            enriched = Graph().parse(self.folder / 'skills-and-occupations-job-posts.rdf')
            self.assertTrue(set(original).issubset(set(enriched)))
            self.assertEqual(len(enriched), len(original) + bool(terms))
            self.assertEqual(source.read_bytes(), source_bytes)
            self.assertEqual(len(json.loads((self.folder / 'job-post-skill-decisions.json').read_text())), len(terms))


if __name__ == '__main__':
    unittest.main()
