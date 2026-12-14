"""请求局部进度与协作式取消，不修改共享 Agent 的回调字段。"""
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Event
from time import monotonic
from typing import Callable


class PlanningStopped(Exception):
    pass


class PlanningValidationError(RuntimeError):
    def __init__(self, codes):
        self.codes = list(dict.fromkeys(codes))
        super().__init__('行程校验未通过，已达到生成上限：' + ', '.join(self.codes))


@dataclass
class PlanningContext:
    publish: Callable
    cancelled: Event
    deadline: float
    stream_drafts: bool = True
    llm_calls: int = 0
    max_llm_calls: int = 24


CURRENT = ContextVar('planning_context', default=None)


def checkpoint():
    context = CURRENT.get()
    if context:
        if context.cancelled.is_set():
            raise PlanningStopped('cancelled')
        if monotonic() >= context.deadline:
            raise PlanningStopped('timeout')


def progress(stage, message, **data):
    checkpoint()
    context = CURRENT.get()
    if context:
        context.publish('stage', {'stage': stage, 'message': message, **data})


class EventAwareLLM:
    def __init__(self, llm):
        self.llm = llm

    def __getattr__(self, name):
        return getattr(self.llm, name)

    def invoke(self, *args, **kwargs):
        checkpoint()
        self._count_call()
        result = self.llm.invoke(*args, **kwargs)
        checkpoint()
        return result

    def stream_invoke(self, *args, **kwargs):
        checkpoint()
        self._count_call()
        source = self.llm.stream_invoke(*args, **kwargs)
        try:
            for text in source:
                checkpoint()
                yield text
        finally:
            close = getattr(source, 'close', None)
            if callable(close):
                close()

    @staticmethod
    def _count_call():
        context = CURRENT.get()
        if context:
            if context.llm_calls >= context.max_llm_calls:
                raise PlanningStopped('model_budget')
            context.llm_calls += 1
            print(f'[Usage] LLM call {context.llm_calls}/{context.max_llm_calls}')


def generate_plan_text(planner, query, attempt):
    """仅将最终规划器正文作为未验证草稿流出；不暴露 Supervisor 推理或工具原始数据。"""
    context = CURRENT.get()
    stream = getattr(planner.llm, 'stream_invoke', None)
    if context is None or not context.stream_drafts or not callable(stream):
        return planner.planner_agent.run(query)
    messages = [{'role': 'system', 'content': planner.planner_agent.system_prompt},
                {'role': 'user', 'content': query}]
    parts, total, last = [], 0, 0.0
    for text in stream(messages):
        checkpoint()
        parts.append(text)
        total += len(text)
        if total > 256000:
            raise ValueError('规划输出过长')
        now = monotonic()
        if now-last >= .15:
            # 快照允许有界队列丢弃旧草稿事件，不会因丢失 delta 破坏前端草稿。
            context.publish('draft', {'attempt': attempt, 'text': ''.join(parts)[:12000], 'unverified': True})
            last = now
    result = ''.join(parts)
    context.publish('draft', {'attempt': attempt, 'text': result[:12000], 'unverified': True})
    return result
