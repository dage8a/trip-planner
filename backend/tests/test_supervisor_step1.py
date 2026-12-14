"""使用可编排的模型替身验证动态调度，不请求真实 LLM 或地图。"""
import json
import unittest

from app.agents.trip_planner_agent import MultiAgentTripPlanner
from app.models.schemas import TripRequest


def delegate(agent, task):
    return {"action": "delegate", "agent": agent, "task": task, "reason": "根据当前结果决定"}


def finish():
    return {"action": "finish", "agent": None, "task": "", "reason": "已有必要景点信息；未查询领域保持未知"}


from structured_fixtures import Model, Worker, sample_plan


class SupervisorStep1Tests(unittest.TestCase):
    def setUp(self):
        self.request = TripRequest(city="潮州", start_date="2026-12-07", end_date="2026-12-07", travel_days=1,
                                   transportation="公交", accommodation="不需要住宿", use_rag=False)
        self.planner = MultiAgentTripPlanner.__new__(MultiAgentTripPlanner)
        self.planner.attraction_agent = Worker('attractions')
        self.planner.weather_agent = Worker('weather')
        self.planner.hotel_agent = Worker('hotels')
        self.planner.planner_agent = Worker(responses=[sample_plan()])

    def execute(self, decisions):
        self.planner.llm = Model(decisions)
        return self.planner.plan_trip(self.request)

    def test_supervisor_can_skip_weather_and_hotels(self):
        self.execute([delegate("attractions", "查询古城景点"), finish()])
        self.assertEqual(len(self.planner.attraction_agent.queries), 1)
        self.assertEqual(self.planner.weather_agent.queries, [])
        self.assertEqual(self.planner.hotel_agent.queries, [])
        self.assertIn("本次未查询酒店", self.planner.planner_agent.queries[0])

    def test_model_can_choose_a_different_expert_order(self):
        self.execute([delegate("weather", "先检查预报覆盖"), delegate("attractions", "结合天气选景点"), finish()])
        self.assertEqual(self.planner.llm.states[1]["results"][0]["agent"], "weather")
        self.assertEqual(self.planner.llm.states[2]["results"][1]["agent"], "attractions")

    def test_followup_decision_sees_feedback_and_retains_both_expert_results(self):
        self.planner.attraction_agent = Worker('attractions', ['missing_location', None])
        def decide_followup(state):
            self.assertIn("缺少坐标", state["results"][0]["summary"])
            return delegate("attractions", "补查候选甲的坐标")
        self.execute([delegate("attractions", "寻找候选甲"), decide_followup, finish()])
        self.assertEqual(len(self.planner.attraction_agent.queries), 2)
        self.assertEqual(self.planner.llm.states[1]['results'][0]['status'], 'partial')
        self.assertEqual(self.planner.llm.states[2]['results'][1]['status'], 'complete')
        self.assertIn('116.633', self.planner.planner_agent.queries[0])

    def test_worker_failure_is_visible_to_supervisor(self):
        self.planner.weather_agent = Worker('weather', [RuntimeError('test failure')])
        self.execute([delegate("weather", "查询天气"), delegate("attractions", "继续查景点"), finish()])
        result = self.planner.llm.states[1]["results"][0]
        self.assertEqual(result["status"], "failed")
        self.assertIn("RuntimeError", result["summary"])

    def test_invalid_json_can_be_repaired_using_feedback(self):
        self.execute(["not json", delegate("attractions", "查询景点"), finish()])
        self.assertEqual(self.planner.llm.states[1]["feedback"]["type"], "invalid_decision")

    def test_two_invalid_decisions_stop_without_dispatching_arbitrary_agent(self):
        bad = {"action": "delegate", "agent": "shell", "task": "unexpected", "reason": ""}
        with self.assertRaisesRegex(RuntimeError, "连续两次"):
            self.execute([bad, bad])
        self.assertEqual(self.planner.attraction_agent.queries, [])
        self.assertEqual(self.planner.hotel_agent.queries, [])

    def test_duplicate_returned_task_is_not_executed_again(self):
        decision = delegate("attractions", "查询景点")
        self.execute([decision, decision, finish()])
        self.assertEqual(len(self.planner.attraction_agent.queries), 1)
        self.assertEqual(self.planner.llm.states[2]["feedback"]["type"], "duplicate_task")

    def test_per_agent_limit_and_global_supervisor_limit(self):
        decisions = [delegate("attractions", f"不同任务{i}") for i in range(8)]
        with self.assertRaisesRegex(RuntimeError, "协调上限"):
            self.execute(decisions)
        self.assertEqual(len(self.planner.attraction_agent.queries), 2)
        self.assertEqual(self.planner.llm.states[3]["feedback"]["type"], "agent_limit")

    def test_finish_without_attraction_data_requests_more_work(self):
        self.execute([finish(), delegate("attractions", "补充景点依据"), finish()])
        self.assertEqual(self.planner.llm.states[1]["feedback"]["issues"][0]["code"], "missing_attractions")
        self.assertEqual(len(self.planner.planner_agent.queries), 1)

    def test_old_conversation_history_is_cleared(self):
        self.execute([delegate("attractions", "查询景点"), finish()])
        for worker in [self.planner.attraction_agent, self.planner.weather_agent, self.planner.hotel_agent, self.planner.planner_agent]:
            self.assertEqual(worker.history, [])
        self.assertNotIn("上一个用户", json.dumps(self.planner.llm.states, ensure_ascii=False))

    def test_fenced_json_decision_is_supported(self):
        answer = "```json\n" + json.dumps(delegate("attractions", "查询景点")) + "\n```"
        self.execute([answer, finish()])
        self.assertEqual(len(self.planner.attraction_agent.queries), 1)


if __name__ == "__main__":
    unittest.main()
