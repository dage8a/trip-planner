"""离线测试用真实形状的工具记录、专家输出与候选行程。"""
from copy import deepcopy
import json
from app.models.agent_contracts import ToolEvidence


POINT = {'longitude': 116.633, 'latitude': 23.665}


def tool_data(role, missing_location=False):
    if role == 'weather':
        return {'forecasts': [{'city': '潮州市', 'casts': [{
            'date': '2026-12-07', 'dayweather': '晴', 'nightweather': '多云',
            'daytemp': '0', 'nighttemp': '-2', 'daywind': '北', 'daypower': '1-3',
        }]}]}
    return {'pois': [{'id': 'hotel-1' if role == 'hotels' else 'poi-1',
                      'name': '测试酒店' if role == 'hotels' else '广济桥', 'cityname': '潮州市',
                      'address': '潮州市古城区', 'location': '' if missing_location else '116.633,23.665'}]}


def payload(role, evidence_id, missing_location=False, summary='真实工具记录测试替身'):
    item = {'status': 'partial' if missing_location else 'complete', 'summary': summary,
            'places': [], 'weather': [], 'missing_fields': []}
    if role == 'weather':
        item['weather'] = [{'city': '潮州市', 'date': '2026-12-07', 'evidence_id': evidence_id}]
    else:
        item['places'] = [{'name': '测试酒店' if role == 'hotels' else '广济桥', 'city': '潮州市',
                           'poi_id': 'hotel-1' if role == 'hotels' else 'poi-1',
                           'location': None if missing_location else POINT,
                           'evidence_id': evidence_id}]
    return item


def sample_plan(day='2026-12-07'):
    return {'city': '潮州', 'start_date': day, 'end_date': day,
            'days': [{'date': day, 'day_index': 0, 'description': '古城步行', 'transportation': '公交',
                      'accommodation': '不需要住宿', 'hotel': None,
                      'attractions': [{'name': '广济桥', 'poi_id': 'poi-1', 'address': '潮州市古城区',
                                       'location': POINT.copy(), 'visit_duration': 90,
                                       'description': '桥梁建筑', 'ticket_price': 20}],
                      'meals': [{'type': 'lunch', 'name': '午餐', 'estimated_cost': 30}]}],
            'weather_info': [], 'overall_suggestions': '离线测试',
            'budget': {'total_attractions': 20, 'total_hotels': 0, 'total_meals': 30,
                       'total_transportation': 10, 'total': 60}}


class Model:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.states = []

    def invoke(self, messages):
        state = json.loads(messages[-1]['content'])
        self.states.append(state)
        answer = next(self.responses)
        if callable(answer):
            answer = answer(state)
        return json.dumps(answer, ensure_ascii=False) if isinstance(answer, dict) else answer


class Worker:
    def __init__(self, role=None, responses=None):
        self.role = role
        self.responses = list(responses or [None])
        self.queries = []
        self.history = ['上一个用户的旧会话']
        self.tool_evidence = []

    def clear_history(self):
        self.history.clear()

    def start_capture(self, run_id):
        self.run_id = run_id
        self.tool_evidence = []

    def run(self, query):
        self.queries.append(query)
        answer = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(answer, Exception):
            raise answer
        if self.role:
            missing = answer == 'missing_location'
            evidence_id = self.run_id + '-T1'
            self.tool_evidence = [ToolEvidence(
                evidence_id=evidence_id,
                tool_name='amap_maps_weather' if self.role == 'weather' else 'amap_maps_text_search',
                arguments={'city': '潮州'}, data=tool_data(self.role, missing), ok=True,
            )]
            if answer is None or missing:
                answer = payload(self.role, evidence_id, missing,
                                 summary='候选甲缺少坐标' if missing else '候选甲的工具坐标结果')
        if isinstance(answer, dict):
            return json.dumps(deepcopy(answer), ensure_ascii=False)
        return answer
