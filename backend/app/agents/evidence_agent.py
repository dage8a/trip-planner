"""在现有 SimpleAgent 工具循环中记录实际返回；不接受模型自报的工具成功。"""
import json
import re
from hello_agents import SimpleAgent
from ..models.agent_contracts import ToolEvidence
from ..services.planning_events import checkpoint, progress, PlanningStopped


def decode_tool_result(raw):
    """兼容 HelloAgents 外层文字、JSON 字符串与 MCP text/structuredContent。"""
    if isinstance(raw, str):
        text = re.sub(r"^工具 '[^']+' 执行结果:\s*\n", '', raw.strip(), count=1)
        try:
            return decode_tool_result(json.loads(text))
        except (ValueError, TypeError, RecursionError):
            return None
    if isinstance(raw, dict):
        if (raw.get('isError') or raw.get('error') or raw.get('success') is False or
                raw.get('status') is False or str(raw.get('status')).lower() in {'0', 'error', 'failed', 'failure'}):
            return None
        if 'structuredContent' in raw:
            return decode_tool_result(raw['structuredContent'])
        if raw.get('type') == 'text' and 'text' in raw:
            return decode_tool_result(raw['text'])
        if isinstance(raw.get('content'), list):
            return decode_tool_result(raw['content'])
        return raw
    if isinstance(raw, list):
        return [value for item in raw if (value := decode_tool_result(item)) is not None]
    return None


class EvidenceAgent(SimpleAgent):
    MAX_CAPTURED_CALLS = 6

    def start_capture(self, run_id):
        self._evidence_run_id = run_id
        self.tool_evidence = []
        if not hasattr(self, '_request_tool_cache'):
            self._request_tool_cache = {}

    def clear_evidence_cache(self):
        self._request_tool_cache = {}

    def _execute_tool_call(self, tool_name, parameters):
        checkpoint()
        if not hasattr(self, 'tool_evidence'):
            self.start_capture('expert')
        if len(self.tool_evidence) >= self.MAX_CAPTURED_CALLS:
            return '工具调用次数已达上限，请仅总结已有证据，缺失内容标记为未知。'
        evidence_id = f'{self._evidence_run_id}-T{len(self.tool_evidence) + 1}'
        arguments = {}
        data = None
        try:
            tool = self.tool_registry.get_tool(tool_name) if self.tool_registry else None
            if tool is None:
                raise ValueError('工具不存在')
            arguments = self._parse_tool_parameters(tool_name, parameters)
            cache_key = (tool_name, json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str))
            if cache_key in self._request_tool_cache:
                progress('tool_cache', '复用本次请求已查询的地图证据')
                data = self._request_tool_cache[cache_key]
            else:
                limit = getattr(self, '_request_call_limit', self.MAX_CAPTURED_CALLS)
                if len(self.tool_evidence) >= limit:
                    return '本任务的工具额度已用完，请总结已有证据，未知字段保持未知。'
                progress('tool', '正在查询地图服务')
                data = decode_tool_result(tool.run(arguments))
                self._request_tool_cache[cache_key] = data
            checkpoint()
        except PlanningStopped:
            raise
        except Exception as exc:
            # 不将可能含密钥 URL 的异常内容传回模型或日志。
            result = f'工具运行失败：{type(exc).__name__}'
        else:
            result = (json.dumps(data, ensure_ascii=False, default=str) if data is not None
                      else '工具未返回可解析的 JSON 证据，不能据此编造事实。')
        self.tool_evidence.append(ToolEvidence(
            evidence_id=evidence_id, tool_name=tool_name,
            arguments=arguments, data=data, ok=data is not None,
        ))
        return f'工具 {tool_name}，服务端证据编号 [{evidence_id}]：\n{result}'
