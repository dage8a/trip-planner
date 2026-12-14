import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.agents.evidence_agent import EvidenceAgent, decode_tool_result
from app.agents.trip_planner_agent import MultiAgentTripPlanner
from app.api.routes import trip
from app.models.agent_contracts import ToolEvidence
from app.models.schemas import TripRequest, TripPlan
from app.services.trip_validation import ground_expert, validate_plan, validate_ready
from structured_fixtures import Worker, Model, sample_plan, tool_data, payload


def delegate(role='attractions', task='检索景点'):
    return {'action': 'delegate', 'agent': role, 'task': task, 'reason': '测试反馈驱动调度'}


def finish():
    return {'action': 'finish', 'agent': None, 'task': '', 'reason': '尝试生成或修正'}


def grounded(role='attractions', missing=False):
    evidence = ToolEvidence(evidence_id='T1', tool_name='amap_maps_weather' if role == 'weather' else 'amap_maps_text_search',
                            arguments={'city': '潮州'}, data=tool_data(role, missing), ok=True)
    return ground_expert(role, '测试', json.dumps(payload(role, 'T1', missing)), [evidence], '潮州')


class GroundingTests(unittest.TestCase):
    def test_plain_text_is_rejected(self):
        self.assertEqual(ground_expert('attractions', '查景点', '我查到了广济桥', [], '潮州').status, 'invalid')

    def test_fake_source_cannot_become_a_fact(self):
        result = ground_expert('attractions', '查景点', json.dumps(payload('attractions', 'forged')), [], '潮州')
        self.assertEqual(result.places, [])
        self.assertIn('unbacked_evidence', [i.code for i in result.issues])

    def test_coordinates_are_taken_from_actual_tool_not_model(self):
        candidate = payload('attractions', 'T1')
        candidate['places'][0]['location'] = {'longitude': 120, 'latitude': 30}
        evidence = grounded().tool_evidence
        result = ground_expert('attractions', '查景点', json.dumps(candidate), evidence, '潮州')
        self.assertEqual(result.places[0].location.longitude, 116.633)

    def test_missing_coordinates_trigger_readiness_failure(self):
        result = grounded(missing=True)
        self.assertEqual(result.status, 'partial')
        self.assertFalse(validate_ready([result]).passed)

    def test_wrong_city_or_wrong_tool_is_rejected(self):
        evidence = grounded().tool_evidence
        evidence[0].arguments['city'] = '北京'
        evidence[0].data['pois'][0]['cityname'] = '北京市'
        result = ground_expert('attractions', '查', json.dumps(payload('attractions', 'T1')), evidence, '潮州')
        self.assertEqual(result.places, [])
        evidence[0].tool_name = 'amap_maps_weather'
        result = ground_expert('attractions', '查', json.dumps(payload('attractions', 'T1')), evidence, '潮州')
        self.assertIn('wrong_evidence_tool', [i.code for i in result.issues])

    def test_nested_forecast_preserves_zero_and_date(self):
        result = grounded('weather')
        self.assertEqual(result.weather[0].day_temp, 0)
        self.assertEqual(result.weather[0].night_temp, -2)
        self.assertEqual(result.weather[0].date, '2026-12-07')

    def test_no_forecast_data_is_not_invented(self):
        evidence = grounded('weather').tool_evidence
        evidence[0].data = {'forecasts': []}
        self.assertEqual(ground_expert('weather', '查', json.dumps(payload('weather', 'T1')), evidence, '潮州').weather, [])

    def test_decode_mcp_prefix_text_blocks_and_errors(self):
        data = tool_data('attractions')
        self.assertEqual(decode_tool_result("工具 'maps_text_search' 执行结果:\n" + json.dumps(data)), data)
        self.assertEqual(decode_tool_result({'content': [{'type': 'text', 'text': json.dumps(data)}]}), [data])
        self.assertIsNone(decode_tool_result({'isError': True, 'content': [{'text': json.dumps(data)}]}))
        self.assertIsNone(decode_tool_result('Connection closed'))
        self.assertIsNone(decode_tool_result({'success': False, **data}))

    def test_real_simple_agent_loop_records_tools_and_evidence_ids(self):
        agent = EvidenceAgent.__new__(EvidenceAgent)
        agent._history = []
        agent.system_prompt = '测试专家'
        agent.enable_tool_calling = True
        tool = SimpleNamespace(run=lambda params: json.dumps(tool_data('attractions')), get_parameters=lambda: [])
        agent.tool_registry = SimpleNamespace(get_tool=lambda name: tool, get_tools_description=lambda: 'amap_maps_text_search')
        answers = iter(['[TOOL_CALL:amap_maps_text_search:city=潮州]', json.dumps(payload('attractions', 'attractions-1-T1'))])
        agent.llm = SimpleNamespace(invoke=lambda *args, **kwargs: next(answers))
        agent.start_capture('attractions-1')
        response = agent.run('查询景点')
        result = ground_expert('attractions', '查', response, agent.tool_evidence, '潮州')
        self.assertEqual(result.status, 'complete')
        self.assertEqual(len(agent.tool_evidence), 1)
        self.assertEqual(result.places[0].evidence_id, 'attractions-1-T1')
        self.assertNotIn('tool_evidence', result.model_dump())

    def test_tool_exception_does_not_expose_secret(self):
        agent = EvidenceAgent.__new__(EvidenceAgent)
        agent.tool_registry = SimpleNamespace(get_tool=lambda name: SimpleNamespace(run=lambda params: (_ for _ in ()).throw(RuntimeError('secret-key'))))
        agent._parse_tool_parameters = lambda name, params: {}
        agent.start_capture('test')
        self.assertNotIn('secret-key', agent._execute_tool_call('maps_text_search', ''))
        self.assertFalse(agent.tool_evidence[0].ok)


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.request = TripRequest(city='潮州', start_date='2026-12-07', end_date='2026-12-07', travel_days=1,
                                   transportation='公交', accommodation='不需要住宿', use_rag=False)
        self.data = sample_plan()
        self.observations = [grounded()]

    def codes(self):
        return [i.code for i in validate_plan(TripPlan.model_validate(self.data), self.request, self.observations).issues if i.severity == 'error']

    def test_valid_plan_passes_and_missing_weather_only_warns(self):
        checked = validate_plan(TripPlan.model_validate(self.data), self.request, self.observations)
        self.assertTrue(checked.passed)
        self.assertIn('weather_not_available', [i.code for i in checked.issues])

    def test_wrong_day_date_index_and_empty_days_are_blocked(self):
        self.data['days'][0]['date'] = '2026-12-08'
        self.data['days'][0]['day_index'] = 2
        self.assertIn('day_dates_mismatch', self.codes())
        self.assertIn('day_index_mismatch', self.codes())
        self.data['days'] = []
        self.assertIn('day_dates_mismatch', self.codes())

    def test_invented_or_changed_coordinates_are_blocked(self):
        self.data['days'][0]['attractions'][0]['location']['longitude'] = 120
        self.assertIn('unsupported_attraction', self.codes())

    def test_weather_cannot_be_extrapolated_or_changed(self):
        fact = grounded('weather').weather[0].model_dump(exclude={'evidence_id'})
        self.observations.append(grounded('weather'))
        self.data['weather_info'] = [fact]
        self.assertEqual(self.codes(), [])
        fact['day_temp'] = 15
        self.assertIn('weather_value_mismatch', self.codes())
        fact['date'] = '2026-12-08'
        self.assertIn('unsupported_weather_date', self.codes())

    def test_ambiguous_regional_weather_requires_city(self):
        first = grounded('weather')
        second = deepcopy(first)
        second.weather[0].city = '汕头'
        self.observations.extend([first, second])
        self.data['weather_info'] = [first.weather[0].model_dump(exclude={'evidence_id', 'city'})]
        self.assertIn('unsupported_weather_date', self.codes())

    def test_budget_arithmetic_and_limit_are_checked(self):
        self.data['budget']['total_meals'] = 20
        self.data['budget']['total'] = 45
        self.request.budget_limit_yuan = 50
        self.assertIn('budget_items_mismatch', self.codes())
        self.assertIn('budget_total_mismatch', self.codes())
        self.assertIn('budget_exceeded', self.codes())

    def test_unwanted_and_unbacked_hotel_is_rejected(self):
        self.data['days'][0]['hotel'] = {'name': '凭空酒店', 'estimated_cost': 100}
        self.assertIn('unwanted_hotel', self.codes())
        self.assertIn('unsupported_hotel', self.codes())

    def test_request_dates_and_budget_are_validated_before_model(self):
        data = self.request.model_dump()
        data['travel_days'] = 2
        with self.assertRaises(ValidationError):
            TripRequest.model_validate(data)
        data['travel_days'] = 1
        data['budget_limit_yuan'] = float('nan')
        with self.assertRaises(ValidationError):
            TripRequest.model_validate(data)

    def test_partial_weather_coverage_is_explicit(self):
        self.request.end_date = '2026-12-08'
        self.request.travel_days = 2
        self.data['end_date'] = '2026-12-08'
        day = deepcopy(self.data['days'][0])
        day['date'], day['day_index'] = '2026-12-08', 1
        self.data['days'].append(day)
        self.data['budget'].update(total_attractions=40, total_meals=60, total=110)
        weather = grounded('weather')
        self.observations.append(weather)
        self.data['weather_info'] = [weather.weather[0].model_dump(exclude={'evidence_id'})]
        checked = validate_plan(TripPlan.model_validate(self.data), self.request, self.observations)
        self.assertTrue(checked.passed)
        self.assertIn('weather_partial_coverage', [i.code for i in checked.issues])


class RepairLoopTests(unittest.TestCase):
    def setUp(self):
        self.request = TripRequest(city='潮州', start_date='2026-12-07', end_date='2026-12-07', travel_days=1,
                                   transportation='公交', accommodation='不需要住宿', use_rag=False)
        self.planner = MultiAgentTripPlanner.__new__(MultiAgentTripPlanner)
        self.planner.attraction_agent = Worker('attractions')
        self.planner.weather_agent = Worker('weather')
        self.planner.hotel_agent = Worker('hotels')
        self.planner.planner_agent = Worker(responses=[sample_plan()])

    def execute(self, actions):
        self.planner.llm = Model(actions)
        return self.planner.plan_trip(self.request)

    def test_missing_coordinates_cause_feedback_then_followup(self):
        self.planner.attraction_agent = Worker('attractions', ['missing_location', None])
        plan = self.execute([delegate(), finish(), delegate(task='补查广济桥坐标'), finish()])
        self.assertTrue(plan.validation.passed)
        self.assertEqual(self.planner.llm.states[2]['feedback']['issues'][0]['code'], 'missing_coordinates')

    def test_invalid_date_is_repaired_with_previous_draft_and_feedback(self):
        bad = sample_plan()
        bad['days'][0]['date'] = '2026-12-08'
        self.planner.planner_agent = Worker(responses=[bad, sample_plan()])
        plan = self.execute([delegate(), finish(), finish()])
        self.assertEqual(plan.validation.repair_attempts, 1)
        self.assertEqual(self.planner.llm.states[2]['feedback']['type'], 'validation_failed')
        self.assertIn('previous_draft', self.planner.planner_agent.queries[1])

    def test_budget_over_limit_can_be_repaired(self):
        self.request.budget_limit_yuan = 50
        fixed = sample_plan()
        fixed['days'][0]['meals'][0]['estimated_cost'] = 20
        fixed['budget']['total_meals'] = 20
        fixed['budget']['total'] = 50
        self.planner.planner_agent = Worker(responses=[sample_plan(), fixed])
        self.assertEqual(self.execute([delegate(), finish(), finish()]).budget.total, 50)

    def test_invalid_json_can_be_repaired(self):
        self.planner.planner_agent = Worker(responses=['not JSON', sample_plan()])
        self.assertEqual(self.execute([delegate(), finish(), finish()]).validation.repair_attempts, 1)

    def test_repeated_invalid_plan_stops_without_returning_fake_plan(self):
        bad = sample_plan()
        bad['days'] = []
        self.planner.planner_agent = Worker(responses=[bad])
        with self.assertRaisesRegex(RuntimeError, '生成上限'):
            self.execute([delegate(), finish(), finish(), finish()])
        self.assertEqual(len(self.planner.planner_agent.queries), 3)

    def test_unbacked_weather_is_removed_by_repair(self):
        bad = sample_plan()
        bad['weather_info'] = [{'date': '2026-12-07', 'day_temp': 20}]
        self.planner.planner_agent = Worker(responses=[bad, sample_plan()])
        self.assertEqual(self.execute([delegate(), finish(), finish()]).weather_info, [])

    def test_plan_validation_survives_intervening_expert_call(self):
        bad = sample_plan()
        bad['days'][0]['date'] = '2026-12-08'
        self.planner.planner_agent = Worker(responses=[bad, sample_plan()])
        plan = self.execute([delegate(), finish(), delegate('weather', '查询天气'), finish()])
        self.assertTrue(plan.validation.passed)
        self.assertIn('day_dates_mismatch', self.planner.planner_agent.queries[1])
        self.assertEqual(self.planner.llm.states[3]['plan_validation']['type'], 'validation_failed')

    def test_model_cannot_forge_validation_report(self):
        data = sample_plan()
        data['validation'] = {'passed': False, 'issues': [], 'repair_attempts': 99}
        self.planner.planner_agent = Worker(responses=[data])
        plan = self.execute([delegate(), finish()])
        self.assertTrue(plan.validation.passed)
        self.assertEqual(plan.validation.repair_attempts, 0)

    def test_real_endpoint_preserves_validation_report(self):
        self.planner.llm = Model([delegate(), finish()])
        app = FastAPI()
        app.include_router(trip.router, prefix='/api')
        with patch.object(trip, 'get_trip_planner_agent', return_value=self.planner), TestClient(app) as client:
            response = client.post('/api/trip/plan', json=self.request.model_dump())
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['data']['validation']['passed'])


if __name__ == '__main__':
    unittest.main()
