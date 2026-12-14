"""确定性规则验证：核对本次工具记录，不把格式正确等同于事实正确。"""
from datetime import date, timedelta
import json
import math
from ..models.agent_contracts import (
    ExpertPayload, ExpertResult, PlaceFact, ForecastFact, Point,
    ValidationIssue, ValidationReport,
)


def parse_json_object(text):
    if not isinstance(text, str):
        raise TypeError('必须返回 JSON 文本')
    text = text.strip()
    if text.startswith('```'):
        lines = text.splitlines()
        if len(lines) < 3 or lines[-1].strip() != '```':
            raise ValueError('JSON 代码块未闭合')
        text = '\n'.join(lines[1:-1])
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('必须返回 JSON 对象')
    return value


def issue(code, message, agent='planner', field='', severity='error'):
    return ValidationIssue(code=code, message=message, agent=agent, field=field, severity=severity)


def report(issues, repair_attempts=0):
    return ValidationReport(passed=not any(i.severity == 'error' for i in issues),
                            issues=issues, repair_attempts=repair_attempts)


def city_key(value):
    return str(value or '').strip().removesuffix('市')


def in_destination(city, destination):
    return city_key(city) in ({'潮州', '汕头', '揭阳'} if city_key(destination) == '潮汕' else {city_key(destination)})


def rows(data, inherited_city=''):
    """遍历 pois / forecasts / casts 等嵌套对象，同时保留父级城市。"""
    if isinstance(data, dict):
        city = data.get('cityname') or data.get('city') or inherited_city
        yield data, city
        for value in data.values():
            if isinstance(value, (dict, list)):
                yield from rows(value, city)
    elif isinstance(data, list):
        for value in data:
            yield from rows(value, inherited_city)


def point_of(row):
    value = row.get('location')
    try:
        if isinstance(value, str):
            longitude, latitude = value.split(',')
        elif isinstance(value, dict):
            longitude = value.get('longitude', value.get('lng'))
            latitude = value.get('latitude', value.get('lat'))
        else:
            return None
        point = Point(longitude=longitude, latitude=latitude)
        return None if point.longitude == 0 and point.latitude == 0 else point
    except (ValueError, TypeError):
        return None


def number(value):
    try:
        result = float(value)
        return result if not isinstance(value, bool) and math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def ground_expert(role, task, response, evidence, destination):
    """只保留能与服务端调用记录匹配的事实，坐标/温度始终取自原工具。"""
    try:
        payload = ExpertPayload.model_validate(parse_json_object(response))
    except (ValueError, TypeError):
        return ExpertResult(agent=role, task=task, status='invalid',
                            issues=[issue('invalid_expert_json', '专家必须按契约返回 JSON，请重新输出或补查。', role)],
                            tool_evidence=evidence)
    result = ExpertResult(agent=role, task=task, status='partial', summary=payload.summary,
                          tool_evidence=evidence)
    by_id = {item.evidence_id: item for item in evidence if item.ok}
    candidates = payload.weather if role == 'weather' else payload.places
    if (role == 'weather' and payload.places) or (role != 'weather' and payload.weather):
        result.issues.append(issue('wrong_expert_domain', '专家返回了其他角色的数据，请按本角色输出。', role))
    for candidate in candidates:
        source = by_id.get(candidate.evidence_id)
        if source is None:
            result.issues.append(issue('unbacked_evidence', '引用编号不属于实际成功的工具调用。', role))
            continue
        is_weather = role == 'weather'
        supported_tool = ('maps_weather' in source.tool_name if is_weather else
                          any(name in source.tool_name for name in ('maps_text_search', 'maps_search_detail', 'maps_around_search')))
        if not supported_tool:
            result.issues.append(issue('wrong_evidence_tool', '证据工具类型与专家数据不匹配。', role))
            continue
        matched = None
        for row, inherited_city in rows(source.data, source.arguments.get('city', '')):
            city = inherited_city
            if not city or not in_destination(city, destination) or city_key(city) != city_key(candidate.city):
                continue
            if is_weather:
                if row.get('date') != candidate.date or not any(k in row for k in ('daytemp', 'day_temp', 'nighttemp', 'night_temp')):
                    continue
                matched = ForecastFact(
                    city=city, date=row['date'], evidence_id=candidate.evidence_id,
                    day_temp=number(row.get('daytemp', row.get('day_temp'))),
                    night_temp=number(row.get('nighttemp', row.get('night_temp'))),
                    day_weather=str(row.get('dayweather', row.get('day_weather')) or ''),
                    night_weather=str(row.get('nightweather', row.get('night_weather')) or ''),
                    wind_direction=str(row.get('daywind', row.get('wind_direction')) or ''),
                    wind_power=str(row.get('daypower', row.get('wind_power')) or ''),
                )
            else:
                if row.get('name') != candidate.name:
                    continue
                if candidate.poi_id and str(row.get('id', row.get('poi_id', ''))) != candidate.poi_id:
                    continue
                matched = PlaceFact(
                    name=row['name'], city=city, poi_id=str(row.get('id', row.get('poi_id', ''))),
                    address=str(row.get('address') or ''), location=point_of(row), evidence_id=candidate.evidence_id,
                )
            break
        if matched is None:
            result.issues.append(issue('fact_not_in_tool_result', '名称、城市或预报日期未能与工具记录匹配。', role))
            continue
        if is_weather:
            result.weather.append(matched)
        else:
            result.places.append(matched)
            if matched.location is None:
                result.issues.append(issue('missing_coordinates', f'{matched.name} 缺少有效工具坐标，请查询 POI 详情。', role))
            elif candidate.location != matched.location:
                result.issues.append(issue('coordinates_from_tool', f'{matched.name} 坐标已按工具记录规范化。', role, severity='warning'))
    if payload.missing_fields:
        result.issues.append(issue('expert_reported_missing', '；'.join(payload.missing_fields), role, severity='warning'))
    if not result.places and not result.weather:
        result.status = 'unavailable'
        result.issues.append(issue('no_grounded_facts', '没有能与工具记录匹配的数据；不要生成具体事实。', role))
    else:
        result.status = 'partial' if any(i.severity == 'error' for i in result.issues) else 'complete'
    return result


def collected_facts(observations, role):
    merged = {}
    for observation in observations:
        if observation.agent != role:
            continue
        facts = observation.weather if role == 'weather' else observation.places
        for fact in facts:
            key = ((city_key(fact.city), fact.date) if role == 'weather' else
                   (city_key(fact.city), fact.poi_id or fact.name))
            if role != 'weather' and key in merged and merged[key].location and not fact.location:
                continue
            merged[key] = fact
    return list(merged.values())


def validate_ready(observations):
    places = collected_facts(observations, 'attractions')
    if not places:
        return report([issue('missing_attractions', '没有工具支持的景点资料，请委派景点专家。', 'attractions')])
    if not any(p.location for p in places):
        return report([issue('missing_coordinates', '现有景点均缺少有效坐标，请补查景点详情。', 'attractions')])
    return report([])


def validate_plan(plan, request, observations):
    errors = []
    def add(code, message, agent='planner', field='', severity='error'):
        errors.append(issue(code, message, agent, field, severity))
    start = date.fromisoformat(request.start_date)
    expected_dates = [(start + timedelta(days=i)).isoformat() for i in range(request.travel_days)]
    if plan.city != request.city or plan.start_date != request.start_date or plan.end_date != request.end_date:
        add('request_mismatch', '目的地或起止日期与用户请求不一致。')
    if [d.date for d in plan.days] != expected_dates:
        add('day_dates_mismatch', '每日日期必须按顺序完整覆盖请求日期，不能重复或缺失。', field='days')
    if [d.day_index for d in plan.days] != list(range(request.travel_days)):
        add('day_index_mismatch', 'day_index 必须从 0 连续编号。', field='days')
    attractions = collected_facts(observations, 'attractions')
    hotels = collected_facts(observations, 'hotels')
    forecasts = collected_facts(observations, 'weather')
    seen = set()
    for index, day in enumerate(plan.days):
        if not day.attractions:
            add('empty_day', f'{day.date} 没有景点。', field=f'days.{index}.attractions')
        if sum(p.visit_duration for p in day.attractions) > 600:
            add('day_too_full', f'{day.date} 景点游览时长超过 10 小时，请减少景点。')
        for place in day.attractions:
            match = next((p for p in attractions if p.name == place.name and
                          (not place.poi_id or p.poi_id == place.poi_id) and p.location and
                          abs(p.location.longitude - place.location.longitude) <= 0.00001 and
                          abs(p.location.latitude - place.location.latitude) <= 0.00001), None)
            if not match:
                add('unsupported_attraction', f'{place.name} 的名称/坐标与景点工具证据不一致；补查或使用已有有效候选。', 'attractions')
            identity = place.poi_id or place.name
            if identity in seen:
                add('duplicate_visit', f'{place.name} 在行程中重复安排。', severity='warning')
            seen.add(identity)
            if place.visit_duration <= 0 or (place.ticket_price is not None and place.ticket_price < 0):
                add('invalid_attraction_cost_or_duration', f'{place.name} 的时长或门票估算不合法。')
        if any(m.estimated_cost < 0 for m in day.meals):
            add('negative_meal_cost', '餐饮估算不能为负数。')
        if day.hotel:
            if request.accommodation.strip() in {'不需要住宿', '无需住宿', '不住宿'}:
                add('unwanted_hotel', '用户明确不需要住宿，请删除酒店推荐。')
            matching = [p for p in hotels if p.name == day.hotel.name]
            if not matching:
                add('unsupported_hotel', f'{day.hotel.name} 不在酒店专家的工具证据中。', 'hotels')
            if day.hotel.location and not any(p.location and
                    abs(p.location.longitude - day.hotel.location.longitude) <= 0.00001 and
                    abs(p.location.latitude - day.hotel.location.latitude) <= 0.00001 for p in matching):
                add('unsupported_hotel_coordinates', '酒店坐标与工具证据不符。', 'hotels')
            if day.hotel.estimated_cost < 0:
                add('negative_hotel_cost', '酒店估算不能为负数。')
    seen_weather = set()
    for item in plan.weather_info:
        matches = [f for f in forecasts if f.date == item.date and
                   (not item.city or city_key(f.city) == city_key(item.city))]
        if item.date not in expected_dates or len(matches) != 1:
            add('unsupported_weather_date', f'{item.date} 天气缺少对应城市/日期证据；不要外推预报。', 'weather')
            continue
        match = matches[0]
        key = city_key(match.city), item.date
        if key in seen_weather:
            add('duplicate_weather', '同一城市同一天的天气重复。')
        seen_weather.add(key)
        fields = ('day_temp', 'night_temp', 'day_weather', 'night_weather', 'wind_direction', 'wind_power')
        if any(getattr(item, field) != getattr(match, field) for field in fields):
            add('weather_value_mismatch', f'{item.date} 天气值与工具记录不一致；请按原值输出。', 'weather')
    if not plan.weather_info:
        add('weather_not_available', '未提供有证据支持的旅行日期天气，出发前需另行核实。', severity='warning')
    elif set(expected_dates) - {item.date for item in plan.weather_info}:
        add('weather_partial_coverage', '天气只覆盖部分旅行日期，其余日期仍未知。', severity='warning')
    budget = plan.budget
    if budget is None:
        add('missing_budget', '请提供预算汇总，所有金额均为人民币估算。')
    else:
        expected = {
            'total_attractions': sum(p.ticket_price or 0 for d in plan.days for p in d.attractions),
            'total_hotels': sum(d.hotel.estimated_cost for d in plan.days if d.hotel),
            'total_meals': sum(m.estimated_cost for d in plan.days for m in d.meals),
        }
        if any(getattr(budget, key) != value for key, value in expected.items()):
            add('budget_items_mismatch', '预算分类汇总与每日费用不一致。', field='budget')
        total = sum(expected.values()) + budget.total_transportation
        if budget.total_transportation < 0 or budget.total != total:
            add('budget_total_mismatch', '预算总额必须等于门票、住宿、餐饮和交通估算之和。', field='budget')
        if request.budget_limit_yuan is not None and total > request.budget_limit_yuan:
            add('budget_exceeded', f'估算总额 {total} 元超过用户上限 {request.budget_limit_yuan:g} 元，请调整行程。', field='budget')
        add('costs_are_estimates', '预算为估算，未验证实时票价、房价或库存。', severity='warning')
    if any(p.ticket_price is None for d in plan.days for p in d.attractions):
        add('unknown_ticket_cost', '存在未知门票，预算未包含这些费用，不代表免费或完整预算已确认。', severity='warning')
    return report(errors)
