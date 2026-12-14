"""未知天气不能导致整份行程失败，也不能自动变成真实零度。无外部 API 调用。"""
import json
import math
import unittest
from datetime import date, timedelta
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.models.schemas import WeatherInfo, TripPlan, TripRequest
from app.agents.trip_planner_agent import MultiAgentTripPlanner
from app.api.routes import trip
from app.services.rag_service import RagEvidence, attach_evidence


def sample_plan():
    start = date(2026, 12, 9)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(8)]
    return {
        "city": "潮汕", "start_date": dates[0], "end_date": dates[-1],
        "days": [{"date": day, "day_index": i, "description": "回归测试日程", "transportation": "公交", "accommodation": "经济型酒店", "attractions": [], "meals": []} for i, day in enumerate(dates)],
        "weather_info": [{"date": day, "day_weather": "晴" if i == 0 else "暂无预报", "night_weather": "晴" if i == 0 else "暂无预报", "day_temp": 0 if i == 0 else None, "night_temp": -2 if i == 0 else None} for i, day in enumerate(dates)],
        "overall_suggestions": "仅有工具覆盖日期的天气，其余日期出行前再核实。",
    }


class WeatherNullableTests(unittest.TestCase):
    def test_eight_day_plan_accepts_seven_unknown_forecast_days(self):
        plan = TripPlan.model_validate(sample_plan())
        self.assertEqual(len(plan.days), 8)
        self.assertEqual(plan.weather_info[0].day_temp, 0)
        self.assertTrue(all(item.day_temp is None and item.night_temp is None for item in plan.weather_info[1:]))

    def test_numeric_strings_units_negative_decimal_and_real_zero(self):
        cases = [(0, 0), ("0", 0), ("0°C", 0), (-5, -5), ("−5℃", -5), ("12.5 °C", 12.5), (".5C", 0.5), (25, 25)]
        for value, expected in cases:
            with self.subTest(value=value):
                item = WeatherInfo(date="2026-12-09", day_temp=value, night_temp=value)
                self.assertEqual(item.day_temp, expected)
                self.assertEqual(item.night_temp, expected)

    def test_unknown_or_malformed_temperatures_never_become_zero(self):
        for value in [None, "", "未知", "暂无预报", "null", "N/A", "10~15°C", "NaN", float("nan"), math.inf, True, {}, []]:
            with self.subTest(value=value):
                item = WeatherInfo(date="2026-12-09", day_temp=value, night_temp=value)
                self.assertIsNone(item.day_temp)
                self.assertIsNone(item.night_temp)

    def test_missing_temperature_defaults_to_null(self):
        item = WeatherInfo(date="2026-12-09")
        self.assertIsNone(item.day_temp)
        self.assertIsNone(item.night_temp)

    def test_null_weather_text_is_displayable(self):
        item = WeatherInfo(date="2026-12-09", day_weather=None, night_weather=None, wind_direction=None, wind_power=None)
        self.assertEqual(item.day_weather, "")
        self.assertEqual(item.wind_direction, "")

    def test_json_roundtrip_preserves_null_and_zero(self):
        serialized = json.loads(TripPlan.model_validate(sample_plan()).model_dump_json())
        self.assertEqual(serialized["weather_info"][0]["day_temp"], 0)
        self.assertIsNone(serialized["weather_info"][1]["day_temp"])
        self.assertEqual(len(TripPlan.model_validate(serialized).weather_info), 8)

    def test_real_planner_parser_and_rag_evidence_accept_nullable_weather(self):
        planner = MultiAgentTripPlanner.__new__(MultiAgentTripPlanner)
        request = TripRequest(city="潮汕", start_date="2026-12-09", end_date="2026-12-16", travel_days=8, transportation="公交", accommodation="经济型酒店")
        plan = planner._parse_response("```json\n" + json.dumps(sample_plan(), ensure_ascii=False) + "\n```", request)
        plan = attach_evidence(plan, RagEvidence(status="no_match", message="检索测试"))
        self.assertIsNone(plan.weather_info[-1].day_temp)
        self.assertEqual(plan.rag.status, "no_match")

    def test_trip_endpoint_returns_200_and_nullable_json(self):
        app = FastAPI()
        app.include_router(trip.router, prefix="/api")
        class Planner:
            def plan_trip(self, request):
                return MultiAgentTripPlanner.__new__(MultiAgentTripPlanner)._parse_response(json.dumps(sample_plan()), request)
        with patch.object(trip, "get_trip_planner_agent", return_value=Planner()):
            response = TestClient(app).post("/api/trip/plan", json={"city": "潮汕", "start_date": "2026-12-09", "end_date": "2026-12-16", "travel_days": 8, "transportation": "公交", "accommodation": "经济型酒店"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])
        self.assertIsNone(response.json()["data"]["weather_info"][-1]["day_temp"])


if __name__ == "__main__":
    unittest.main()
