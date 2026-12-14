import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers

from app.models.schemas import TripRequest
from app.services.rag_service import RagConfig, TokenLengthGuard, load_documents, retrieve_for_trip, build_index, TravelRag
from app.api.routes import knowledge
from test_rag import TestEmbeddings


class LongGuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.knowledge = Path(__file__).resolve().parents[1]/'knowledge'

    def test_thirty_guides_are_long_and_explicitly_editorial(self):
        records=[json.loads(line) for line in (self.knowledge/'travel_guides_long.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(records),30)
        self.assertEqual(len({r['id'] for r in records}),30)
        self.assertEqual(len({r['city'] for r in records}),6)
        for r in records:
            self.assertTrue(3000<=len(re.findall(r'[\u4e00-\u9fff]',r['text']))<=8000)
            self.assertEqual(r['content_kind'],'editorial_learning_guide')
            self.assertTrue(r['reference_urls'])
            self.assertIn('/api/knowledge/documents/'+r['id'],r['url'])

    def test_expanded_set_preserves_original_five(self):
        old=[json.loads(x) for x in (self.knowledge/'travel_notes.jsonl').read_text(encoding='utf-8-sig').splitlines()]
        new=[json.loads(x) for x in (self.knowledge/'travel_notes_expanded.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(new),35)
        for record in old:
            self.assertIn(record,new)

    def test_fixed_chunk_offsets_hashes_and_ids_match_original(self):
        file=self.knowledge/'travel_guides_long.jsonl'
        texts={r['id']:r['text'] for r in map(json.loads,file.read_text(encoding='utf-8').splitlines())}
        cfg=RagConfig()
        self.assertEqual((cfg.chunk_size,cfg.chunk_overlap),(360,50))
        chunks=load_documents(file,cfg)
        again=load_documents(file,cfg)
        self.assertEqual([c.metadata['chunk_id'] for c in chunks],[c.metadata['chunk_id'] for c in again])
        for c in chunks:
            m=c.metadata
            self.assertLessEqual(len(c.page_content),360)
            self.assertEqual(c.page_content,texts[m['id']][m['start_index']:m['end_index']])
            self.assertEqual(m['content_kind'],'editorial_learning_guide')
            self.assertEqual(len(m['document_sha256']),64)

    def test_token_guard_counts_before_truncation_without_mutating_model(self):
        tokenizer=Tokenizer(models.WordLevel({'[UNK]':0},unk_token='[UNK]'))
        tokenizer.pre_tokenizer=pre_tokenizers.Whitespace()
        tokenizer.enable_truncation(3)
        guard=TokenLengthGuard(tokenizer,3)
        self.assertEqual(guard.check(['a b c'])['max_tokens'],3)
        with self.assertRaisesRegex(ValueError,'拒绝静默截断'):
            guard.check(['a b c d'])
        self.assertEqual(len(tokenizer.encode('a b c d').ids),3)

    def test_structured_request_constraints_enter_query(self):
        req=TripRequest(city='北京',start_date='2026-12-10',end_date='2026-12-13',travel_days=4,
                        transportation='地铁',accommodation='已订住宿',budget_limit_yuan=5000)
        with patch('app.services.rag_service.get_travel_rag') as factory:
            retrieve_for_trip(req)
            query=factory.return_value.retrieve.call_args.args[1]
        for item in ['旅行4天','5000','地铁','已订住宿']:
            self.assertIn(item,query)

    def test_editorial_provenance_survives_retrieval_and_original_api(self):
        base=Path(__file__).resolve().parent/'.tmp'; base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            root=Path(directory)
            source=root/'knowledge.jsonl'
            source.write_text(json.dumps(dict(id='guide',title='古城',city='潮州',text='古城主题资料',
                retrieved_at='2026-12-07',url='http://localhost:8000/api/knowledge/documents/guide',
                content_kind='editorial_learning_guide',reference_urls=['https://example.org/reference'],
                verification_note='未现场核实'),ensure_ascii=False),encoding='utf-8')
            cfg=RagConfig(root=root/'index',knowledge=source,model='test-only',min_score=.1)
            build_index(cfg,TestEmbeddings())
            rag=TravelRag(cfg,TestEmbeddings())
            try:
                result=rag.retrieve('潮州','古城')
                self.assertEqual(result.sources[0].content_kind,'editorial_learning_guide')
                self.assertTrue(result.warnings)
            finally:
                rag.close()
            # 文档 API 以实际活动索引记录的源文件为准，不受新默认源路径影响。
            app=FastAPI(); app.include_router(knowledge.router,prefix='/api')
            changed=RagConfig(root=cfg.root,knowledge=root/'not-used.jsonl',model='test-only')
            with patch.object(knowledge,'get_travel_rag',return_value=SimpleNamespace(config=changed)),TestClient(app) as client:
                self.assertEqual(client.get('/api/knowledge/documents/guide').json()['content_kind'],'editorial_learning_guide')
                self.assertEqual(client.get('/api/knowledge/documents/missing').status_code,404)


if __name__=='__main__':
    unittest.main()
