"""有界单 Worker 执行同步规划；SSE 使用请求私有队列，不阻塞 ASGI 事件循环。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
from queue import Queue, Empty, Full
from threading import Event, Lock
from time import monotonic
import uuid

from .planning_events import CURRENT, PlanningContext, PlanningStopped, PlanningValidationError, checkpoint, progress
from ..models.schemas import TripPlanResponse

logger = logging.getLogger(__name__)
HEARTBEAT_SECONDS = 10
STREAM_TIMEOUT_SECONDS = 600


class PlanningBusy(Exception):
    pass


@dataclass
class StreamJob:
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    events: Queue = field(default_factory=lambda: Queue(maxsize=64))
    cancelled: Event = field(default_factory=Event)
    deadline: float = field(default_factory=lambda: monotonic()+STREAM_TIMEOUT_SECONDS)
    future: object = None
    publish_lock: Lock = field(default_factory=Lock)
    terminal: bool = False

    def publish(self, event, data):
        with self.publish_lock:
            if self.terminal:
                return
            payload = {'request_id': self.request_id, **data}
            if event in {'final', 'error'}:
                self.terminal = True
            while True:
                try:
                    self.events.put_nowait((event, payload))
                    return
                except Full:
                    try:
                        self.events.get_nowait()
                    except Empty:
                        continue


class PlanningRunner:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='trip-planning')
        self.lock = Lock()
        self.busy = False

    def start(self, request, factory, *, streaming=True):
        with self.lock:
            if self.busy:
                raise PlanningBusy()
            self.busy = True
        job = StreamJob()
        try:
            job.future = self.executor.submit(self._work, job, request, factory, streaming)
        except Exception:
            with self.lock:
                self.busy = False
            raise
        return job

    def _work(self, job, request, factory, streaming):
        # legacy 请求只转发阶段，不启用草稿 token 流，保持原有规划输出路径。
        def publish(event, data):
            if streaming or event != 'draft':
                job.publish(event, data)
        token = CURRENT.set(PlanningContext(publish, job.cancelled, job.deadline, streaming))
        try:
            progress('initializing', '正在连接旅行规划服务')
            planner = factory()
            checkpoint()
            plan = planner.plan_trip(request)
            checkpoint()
            if streaming and (not plan.validation or not plan.validation.passed):
                raise ValueError('流式接口只接受验证通过的最终行程')
            result = TripPlanResponse(success=True, message='旅行计划生成成功', data=plan)
            job.publish('final', {'response': result.model_dump(mode='json')})
            return result
        except PlanningStopped as exc:
            code = {'timeout': 'TIMEOUT', 'model_budget': 'MODEL_BUDGET'}.get(str(exc), 'CANCELLED')
            message = {'TIMEOUT':'规划超时，请缩短行程或稍后重试', 'MODEL_BUDGET':'已达到24次模型调用上限，停止继续生成',
                       'CANCELLED':'已取消后续规划'}[code]
            job.publish('error', {'code': code, 'message': message})
            raise
        except PlanningValidationError as exc:
            labels = {'empty_day':'部分日期没有安排活动', 'invalid_plan_json':'输出字段不符合约定',
                      'unsupported_attraction':'景点与地图证据不一致', 'weather_value_mismatch':'天气值与证据不符',
                      'budget_items_mismatch':'预算明细合计不一致', 'budget_total_mismatch':'预算总额不一致'}
            reasons = list(dict.fromkeys(labels.get(c, '行程规则检查未通过') for c in exc.codes))
            job.publish('error', {'code':'VALIDATION_FAILED','issue_codes':exc.codes,
                                 'message':'未生成最终行程：'+'；'.join(reasons)+'。请调整需求后重试。'})
            raise
        except Exception as exc:
            logger.error('Trip planning failed request_id=%s type=%s', job.request_id, type(exc).__name__)
            job.publish('error', {'code': 'PLANNING_FAILED', 'message': '本次规划未能完成，请重试或缩小行程范围'})
            raise
        finally:
            CURRENT.reset(token)
            # 断线不会提前释放名额，避免尚在运行的同步请求与下一位用户共享状态。
            with self.lock:
                self.busy = False


runner = PlanningRunner()


def sse(event, data, event_id):
    return f'id: {event_id}\nevent: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'


async def stream_events(job, connection):
    sequence, heartbeat = 1, monotonic()
    try:
        yield sse('accepted', {'request_id': job.request_id, 'message': '已接收规划请求'}, sequence)
        while True:
            if await connection.is_disconnected():
                break
            if monotonic() >= job.deadline:
                job.cancelled.set()
                sequence += 1
                yield sse('error', {'request_id': job.request_id, 'code': 'TIMEOUT', 'message': '规划超时，请稍后重试'}, sequence)
                break
            try:
                event, data = job.events.get_nowait()
            except Empty:
                if monotonic()-heartbeat >= HEARTBEAT_SECONDS:
                    yield ': heartbeat\n\n'
                    heartbeat = monotonic()
                await asyncio.sleep(.05)
                continue
            sequence += 1
            yield sse(event, data, sequence)
            if event in {'final', 'error'}:
                break
    finally:
        job.cancelled.set()
