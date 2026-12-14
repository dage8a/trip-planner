"""真实本机 HTTP 流验证，不调用任何外部 API。"""
import socket
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
import uvicorn
from fastapi import FastAPI
from app.api.routes import trip
from app.services.planning_events import progress, checkpoint, PlanningStopped
from app.services.trip_stream import PlanningRunner
from test_trip_stream import REQUEST, verified_plan


class RecordingRunner(PlanningRunner):
    def start(self, *args, **kwargs):
        self.last_job = super().start(*args, **kwargs)
        return self.last_job


class RealHTTPStreamTests(unittest.TestCase):
    def setUp(self):
        self.entered, self.release = Event(), Event()
        self.runner = RecordingRunner()
        def planning(_):
            self.entered.set()
            progress('weather', '天气查询进行中')
            if not self.release.wait(6): raise RuntimeError('test wait expired')
            checkpoint()
            return verified_plan()
        app = FastAPI()
        app.include_router(trip.router, prefix='/api')
        self.patches = [patch.object(trip, 'runner', self.runner),
                        patch.object(trip, 'get_trip_planner_agent', return_value=SimpleNamespace(plan_trip=planning))]
        for p in self.patches: p.start()
        self.sock = socket.socket()
        self.sock.bind(('127.0.0.1', 0))
        self.url = f'http://127.0.0.1:{self.sock.getsockname()[1]}'
        self.server = uvicorn.Server(uvicorn.Config(app, lifespan='off', log_level='error', access_log=False))
        self.thread = Thread(target=self.server.run, kwargs={'sockets': [self.sock]}, daemon=True)
        self.thread.start()
        deadline = monotonic()+6
        while not self.server.started and monotonic() < deadline: sleep(.02)
        self.assertTrue(self.server.started)

    def tearDown(self):
        self.release.set()
        self.server.should_exit = True
        self.thread.join(6)
        self.runner.executor.shutdown(wait=True)
        self.sock.close()
        for p in reversed(self.patches): p.stop()

    def test_stage_arrives_before_completion_and_health_stays_responsive(self):
        with httpx.Client(timeout=4, trust_env=False) as client:
            with client.stream('POST', self.url+'/api/trip/plan/stream', json=REQUEST) as response:
                lines = response.iter_lines()
                for line in lines:
                    if '天气查询进行中' in line: break
                else: self.fail('No live stage received')
                self.assertTrue(self.entered.is_set())
                self.assertFalse(self.release.is_set())
                self.assertFalse(self.runner.last_job.future.done())
                # 阻塞的规划还未返回，健康检查仍可响应，并发规划受到有界限制。
                self.assertEqual(client.get(self.url+'/api/trip/health').status_code, 200)
                busy = client.post(self.url+'/api/trip/plan/stream', json=REQUEST)
                self.assertEqual(busy.status_code, 429)
                self.release.set()
                self.assertIn('event: final', '\n'.join(lines))

    def test_closing_http_stream_cancels_subsequent_steps(self):
        with httpx.Client(timeout=4, trust_env=False) as client:
            with client.stream('POST', self.url+'/api/trip/plan/stream', json=REQUEST) as response:
                for line in response.iter_lines():
                    if '天气查询进行中' in line: break
            self.assertTrue(self.runner.last_job.cancelled.wait(3))
            self.assertTrue(self.runner.busy)
            self.release.set()
            with self.assertRaises(PlanningStopped): self.runner.last_job.future.result(timeout=3)

