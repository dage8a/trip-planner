"""SSE 离线回归；不连接模型、高德或向量模型。"""
import asyncio
import json
from queue import Empty
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import trip
from app.models.schemas import TripPlan
from app.services.trip_validation import report
from app.services.planning_events import (
    CURRENT, PlanningContext, PlanningStopped, EventAwareLLM, checkpoint, progress, generate_plan_text,
)
from app.services.trip_stream import StreamJob, PlanningRunner, PlanningBusy, stream_events, sse
from structured_fixtures import sample_plan


REQUEST = {'city': '潮州', 'start_date': '2026-12-07', 'end_date': '2026-12-07',
           'travel_days': 1, 'transportation': '公交', 'accommodation': '不需要住宿'}


def verified_plan():
    plan = TripPlan.model_validate(sample_plan())
    plan.validation = report([])
    return plan


class FakePlanner:
    def plan_trip(self, request):
        progress('weather', '正在查天气')
        return verified_plan()


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.runner = PlanningRunner()

    def tearDown(self):
        self.runner.executor.shutdown(wait=True)

    def test_worker_emits_stages_then_verified_final(self):
        job = self.runner.start(None, FakePlanner)
        result = job.future.result(timeout=3)
        events = list(job.events.queue)
        self.assertEqual([e[0] for e in events], ['stage', 'stage', 'final'])
        self.assertTrue(result.data.validation.passed)
        self.assertEqual(events[-1][1]['response']['data']['city'], '潮州')

    def test_unvalidated_plan_never_published_as_final(self):
        worker = SimpleNamespace(plan_trip=lambda _: TripPlan.model_validate(sample_plan()))
        job = self.runner.start(None, lambda: worker)
        with self.assertRaises(ValueError): job.future.result(timeout=3)
        self.assertEqual(list(job.events.queue)[-1][0], 'error')
        self.assertNotIn('final', [e[0] for e in job.events.queue])

    def test_error_event_does_not_leak_exception_secret(self):
        def factory(): raise RuntimeError('secret_api_key=FAKE_SECRET')
        job = self.runner.start(None, factory)
        with self.assertRaises(RuntimeError): job.future.result(timeout=3)
        text = json.dumps(list(job.events.queue))
        self.assertNotIn('FAKE_SECRET', text)
        self.assertIn('PLANNING_FAILED', text)

    def test_cancellation_does_not_release_busy_slot_until_worker_returns(self):
        entered, release = Event(), Event()
        def blocking(_):
            entered.set()
            release.wait(3)
            checkpoint()
            return verified_plan()
        job = self.runner.start(None, lambda: SimpleNamespace(plan_trip=blocking))
        try:
            self.assertTrue(entered.wait(2))
            job.cancelled.set()
            with self.assertRaises(PlanningBusy): self.runner.start(None, FakePlanner)
        finally: release.set()
        with self.assertRaises(PlanningStopped): job.future.result(timeout=3)
        self.assertFalse(self.runner.busy)
        self.assertNotIn('final', [e[0] for e in job.events.queue])

    def test_bounded_queue_preserves_terminal_result(self):
        job = StreamJob()
        for i in range(200): job.publish('draft', {'text': str(i)})
        job.publish('final', {'response': {'success': True}})
        job.publish('draft', {'text': 'late'})
        self.assertEqual(job.events.qsize(), 64)
        self.assertEqual(list(job.events.queue)[-1][0], 'final')

    def test_real_supervisor_streams_repair_drafts_but_only_one_validated_final(self):
        from app.agents.trip_planner_agent import MultiAgentTripPlanner
        from app.models.schemas import TripRequest
        from structured_fixtures import Model, Worker
        from test_supervisor_step1 import delegate, finish
        bad = sample_plan()
        bad['days'][0]['date'] = '2026-12-08'
        drafts = iter([bad, sample_plan()])
        class StreamingModel(Model):
            def stream_invoke(self, messages):
                text = json.dumps(next(drafts), ensure_ascii=False)
                yield text[:100]
                yield text[100:]
        planner = MultiAgentTripPlanner.__new__(MultiAgentTripPlanner)
        planner.llm = StreamingModel([delegate('attractions', '查景点'), finish(), finish()])
        planner.attraction_agent, planner.weather_agent, planner.hotel_agent = (Worker('attractions'), Worker('weather'), Worker('hotels'))
        planner.planner_agent = SimpleNamespace(system_prompt='规划系统指令', clear_history=lambda: None)
        request = TripRequest(**REQUEST, use_rag=False)
        job = self.runner.start(request, lambda: planner)
        result = job.future.result(timeout=3)
        self.assertEqual(result.data.validation.repair_attempts, 1)
        events = list(job.events.queue)
        self.assertEqual(sum(e == 'final' for e, _ in events), 1)
        self.assertEqual({d['attempt'] for e, d in events if e == 'draft'}, {1, 2})
        validations = [d['passed'] for e,d in events if e == 'stage' and d.get('stage') == 'validation']
        self.assertEqual(validations, [False, True])

    def test_checkpoint_and_llm_wrapper_stop_new_calls(self):
        cancelled = Event()
        llm = Mock()
        token = CURRENT.set(PlanningContext(lambda *a: None, cancelled, monotonic()+3))
        try:
            cancelled.set()
            with self.assertRaises(PlanningStopped): EventAwareLLM(llm).invoke([])
            llm.invoke.assert_not_called()
        finally: CURRENT.reset(token)

    def test_draft_is_snapshot_and_legacy_keeps_run_path(self):
        messages = []
        llm = SimpleNamespace(stream_invoke=lambda _: iter(['北', '京', '行程']))
        planner = SimpleNamespace(llm=llm, planner_agent=SimpleNamespace(system_prompt='system', run=Mock(return_value='legacy')))
        token = CURRENT.set(PlanningContext(lambda e,d: messages.append((e,d)), Event(), monotonic()+3))
        try:
            self.assertEqual(generate_plan_text(planner, 'query', 2), '北京行程')
            self.assertEqual(messages[-1][1]['text'], '北京行程')
            self.assertTrue(messages[-1][1]['unverified'])
        finally: CURRENT.reset(token)
        token = CURRENT.set(PlanningContext(lambda *a: None, Event(), monotonic()+3, False))
        try: self.assertEqual(generate_plan_text(planner, 'q', 1), 'legacy')
        finally: CURRENT.reset(token)

    def test_endpoint_stream_frames_and_request_validation(self):
        app = FastAPI()
        app.include_router(trip.router, prefix='/api')
        with patch.object(trip, 'runner', self.runner), patch.object(trip, 'get_trip_planner_agent', return_value=FakePlanner()) as factory:
            with TestClient(app) as client:
                bad = client.post('/api/trip/plan/stream', json={})
                self.assertEqual(bad.status_code, 422)
                factory.assert_not_called()
                response = client.post('/api/trip/plan/stream', json=REQUEST)
        self.assertEqual(response.status_code, 200)
        self.assertIn('text/event-stream', response.headers['content-type'])
        self.assertIn('event: accepted', response.text)
        self.assertIn('event: stage', response.text)
        self.assertIn('event: final', response.text)
        self.assertIn('no-transform', response.headers['cache-control'])

    def test_sse_json_escapes_newlines_in_payload(self):
        frame = sse('stage', {'message': '第一行\n第二行'}, 1)
        self.assertEqual(frame.count('\ndata: '), 1)
        self.assertEqual(json.loads(frame.split('data: ')[1])['message'], '第一行\n第二行')


class AsyncStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_progress_is_yielded_before_completion_and_disconnect_cancels(self):
        job = StreamJob()
        job.publish('stage', {'message': '正在查询'})
        disconnected = False
        class Connection:
            async def is_disconnected(self): return disconnected
        stream = stream_events(job, Connection())
        self.assertIn('accepted', await stream.__anext__())
        self.assertIn('正在查询', await stream.__anext__())
        disconnected = True
        with self.assertRaises(StopAsyncIteration): await stream.__anext__()
        self.assertTrue(job.cancelled.is_set())

    async def test_timeout_is_terminal(self):
        job = StreamJob(deadline=monotonic()-1)
        class Connection:
            async def is_disconnected(self): return False
        stream = stream_events(job, Connection())
        frames = [frame async for frame in stream]
        self.assertEqual(len(frames), 2)
        self.assertIn('TIMEOUT', frames[-1])
        self.assertTrue(job.cancelled.is_set())

    async def test_idle_heartbeat(self):
        job = StreamJob()
        class Connection:
            async def is_disconnected(self): return False
        stream = stream_events(job, Connection())
        await stream.__anext__()
        with patch('app.services.trip_stream.HEARTBEAT_SECONDS', 0):
            self.assertTrue((await stream.__anext__()).startswith(': heartbeat'))
        await stream.aclose()
        self.assertTrue(job.cancelled.is_set())
