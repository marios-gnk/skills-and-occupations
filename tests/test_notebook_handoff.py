"""Test notebook logic offline without API calls or embedding-model downloads."""
import ast
import json
import re
import unicodedata
from uuid import NAMESPACE_URL, uuid5
from pathlib import Path
import tempfile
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
        self.ns = {'np': np, 'json': json, 'Path': Path,
                   're': re, 'unicodedata': unicodedata, 'uuid5': uuid5, 'NAMESPACE_URL': NAMESPACE_URL,
                   'KG': Namespace('urn:kg:'), 'EMBEDDING_MODEL': 'test-encoder',
                   'Graph': Graph, 'URIRef': URIRef, 'RDF': RDF, 'RDFS': RDFS, 'Literal': Literal}
        self.notebook = load_functions('03_incorporate_job_post_skills.ipynb', self.ns)
        load_functions('02_extract_job_post_skills.ipynb', self.ns)
        self.skills = [{'uri': f'urn:{i}', 'labels': [str(i)], 'definitions': ['A capability.']} for i in range(5)]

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

    def test_retrieval_ranks_distinct_skills_by_best_chunk_and_limits_top_k(self):
        encoder = Mock()
        encoder.encode.return_value = np.array([[1., 0.]], dtype=np.float32)
        embeddings = np.array([[.2, .98], [.95, .31], [.9, .44], [.8, .6]], dtype=np.float32)
        owners = np.array([0, 1, 1, 2])
        candidates = self.ns['retrieve_candidates']('term', self.skills, encoder, embeddings, owners, 2)
        self.assertEqual([c['uri'] for c in candidates], ['urn:1', 'urn:2'])
        self.assertAlmostEqual(candidates[0]['similarity'], .95, places=5)
        # Retrieval returns scores; threshold decisions happen separately.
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
        self.assertTrue(any('final evidence' in text for text in texts))
        self.assertTrue(all(owner == 0 for owner in owners))
        self.assertEqual(len(embeddings), len(texts))

    def test_normalization_preserves_technology_and_specialization(self):
        normalize = self.ns['normalize_term']
        self.assertEqual(normalize(' Working knowledge of JavaScript '), 'javascript')
        self.assertEqual(normalize('Proficiency in object-oriented programming'), 'object oriented programming')
        self.assertNotEqual(normalize('Java'), normalize('JavaScript'))
        self.assertEqual(normalize('Knowledge of C++'), 'c++')
        self.assertEqual(normalize('Knowledge of relational database design'), 'relational database design')

    def candidates(self, first, second):
        return [{**self.skills[0], 'similarity': first},
                {**self.skills[1], 'similarity': second}]

    def test_both_strict_thresholds_required_and_new_iris_stable(self):
        decide = self.ns['decide_match']
        self.assertEqual(decide('Java', self.candidates(.9, .7), .8, .05)['status'], 'synonym')
        for scores in [(.8, .6), (.9, .89), (.7, .2)]:
            self.assertEqual(decide('Java', self.candidates(*scores), .8, .05)['status'], 'new_skill')
        # Exactly equal margins must fail too (binary-exact numbers avoid float rounding).
        self.assertEqual(decide('Java', self.candidates(.875, .75), .8, .125)['status'], 'new_skill')
        one = decide('Knowledge of Java', self.candidates(.7, .6), .8, .05)
        two = decide('Proficiency in Java', self.candidates(.7, .6), .8, .05)
        self.assertEqual(one['skill_uri'], two['skill_uri'])
        self.assertNotEqual(one['skill_uri'], decide('JavaScript', self.candidates(.7, .6), .8, .05)['skill_uri'])
        with self.assertRaises(ValueError):
            decide('Java', self.candidates(float('nan'), .6), .8, .05)

    def test_incorporation_preserves_input_and_records_both_outcomes(self):
        kg = self.ns['KG']
        original = Graph()
        original.add((URIRef('urn:0'), RDF.type, kg.Skill))
        original.add((URIRef('urn:0'), RDFS.label, Literal('original', lang='en')))
        source = self.folder / 'esco.rdf'
        original.serialize(destination=source, format='xml')
        before = source.read_bytes()
        self.ns['retrieve_candidates'] = Mock(side_effect=[self.candidates(.9, .7), self.candidates(.7, .6)])
        enriched, decisions = self.ns['incorporate_terms'](
            source, {'Proficiency in Java': [12, 31], 'New capability': [42]},
            self.skills, Mock(), Mock(), Mock(), .8, .05)
        self.assertTrue(set(original).issubset(set(enriched)))
        self.assertEqual([d['status'] for d in decisions], ['synonym', 'new_skill'])
        self.assertEqual(decisions[0]['post_ids'], [12, 31])
        self.assertEqual(decisions[0]['term'], 'Proficiency in Java')
        self.assertIn((URIRef('urn:0'), RDFS.label, Literal('Proficiency in Java', lang='en')), enriched)
        uri = URIRef(decisions[1]['skill_uri'])
        self.assertIn((uri, RDF.type, kg.Skill), enriched)
        self.assertIn((uri, RDFS.label, Literal('New capability', lang='en')), enriched)
        self.assertEqual(source.read_bytes(), before)
        empty_graph, empty_decisions = self.ns['incorporate_terms'](
            source, {}, self.skills, Mock(), Mock(), Mock(), .8, .05)
        self.assertEqual(set(empty_graph), set(original))
        self.assertEqual(empty_decisions, [])
        # Exercise the actual export cell, including empty exports and RDF reload.
        self.ns['incorporate_terms'] = Mock(return_value=(enriched, decisions))
        namespace = {**self.ns, 'ESCO_PATH': source, 'OUTPUT_DIR': self.folder,
                     'terms_by_post': {}, 'esco_skills': self.skills, 'encoder': Mock(),
                     'esco_embeddings': Mock(), 'embedding_owners': Mock(),
                     'SIMILARITY_THRESHOLD': .8, 'MARGIN_THRESHOLD': .05, 'TOP_K': 3}
        exec(''.join(self.notebook['cells'][-1]['source']), namespace)
        loaded = Graph().parse(self.folder / 'skills-and-occupations-job-posts.rdf')
        self.assertEqual(set(loaded), set(enriched))
        saved = json.loads((self.folder / 'job-post-skill-decisions.json').read_text())
        self.assertEqual(saved, decisions)
        new = json.loads((self.folder / 'job-post-new-skills.json').read_text())
        self.assertEqual(new, [decisions[1]])


if __name__ == '__main__':
    unittest.main()
