"""普通请求与 SSE 共用有界 Worker，避免同步模型/MCP 调用阻塞事件循环。"""
import asyncio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from ...models.schemas import TripRequest, TripPlanResponse
from ...agents.trip_planner_agent import get_trip_planner_agent
from ...services.trip_stream import runner, PlanningBusy, stream_events
from ...services.planning_events import PlanningStopped

router = APIRouter(prefix='/trip', tags=['旅行规划'])


def start_job(request, *, streaming):
    try:
        return runner.start(request, get_trip_planner_agent, streaming=streaming)
    except PlanningBusy:
        raise HTTPException(429, '当前有规划任务执行中，请稍后重试', headers={'Retry-After': '5'})


@router.post('/plan', response_model=TripPlanResponse, summary='生成旅行计划（一次性返回）')
async def plan_trip(request: TripRequest):
    job = start_job(request, streaming=False)
    try:
        return await asyncio.wrap_future(job.future)
    except asyncio.CancelledError:
        job.cancelled.set()
        raise
    except PlanningStopped:
        raise HTTPException(504, f'规划已停止，请重试。请求编号：{job.request_id}')
    except Exception:
        raise HTTPException(500, f'规划未能完成，请重试。请求编号：{job.request_id}')


@router.post('/plan/stream', summary='流式生成旅行计划',
             response_class=StreamingResponse,
             responses={200: {'content': {'text/event-stream': {}}}, 429: {'description': '服务忙'}})
async def plan_trip_stream(request: TripRequest, connection: Request):
    job = start_job(request, streaming=True)
    return StreamingResponse(
        stream_events(job, connection), media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no',
                 'X-Request-ID': job.request_id},
        background=BackgroundTask(job.cancelled.set),
    )


@router.get('/health', summary='服务存活检查，不初始化模型或 MCP')
async def health_check():
    return {'status': 'healthy', 'service': 'trip-planner', 'planning_busy': runner.busy}
