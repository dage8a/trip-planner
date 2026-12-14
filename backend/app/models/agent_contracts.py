"""专家与验证器的内部契约；工具证据编号只由服务端生成。"""
from datetime import date
from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

Role = Literal['attractions', 'weather', 'hotels']


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class Point(Contract):
    longitude: float = Field(ge=-180, le=180)
    latitude: float = Field(ge=-90, le=90)


class PlaceFact(Contract):
    name: str = Field(min_length=1, max_length=200)
    city: str = Field(min_length=1, max_length=100)
    poi_id: str = ''
    address: str = ''
    location: Optional[Point] = None
    evidence_id: str = Field(min_length=1)


class ForecastFact(Contract):
    city: str = Field(min_length=1, max_length=100)
    date: str
    day_weather: str = ''
    night_weather: str = ''
    day_temp: Optional[float] = None
    night_temp: Optional[float] = None
    wind_direction: str = ''
    wind_power: str = ''
    evidence_id: str = Field(min_length=1)

    @field_validator('date')
    @classmethod
    def iso_date(cls, value):
        return date.fromisoformat(value).isoformat()


class ExpertPayload(Contract):
    status: Literal['complete', 'partial', 'unavailable']
    summary: str = Field(max_length=2000)
    places: list[PlaceFact] = Field(default_factory=list, max_length=30)
    weather: list[ForecastFact] = Field(default_factory=list, max_length=40)
    missing_fields: list[str] = Field(default_factory=list, max_length=30)


class ToolEvidence(Contract):
    evidence_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    data: Any = None
    ok: bool = False


class ValidationIssue(Contract):
    code: str
    message: str
    agent: Literal['attractions', 'weather', 'hotels', 'planner'] = 'planner'
    field: str = ''
    severity: Literal['error', 'warning'] = 'error'


class ValidationReport(Contract):
    passed: bool
    issues: list[ValidationIssue] = Field(default_factory=list)
    repair_attempts: int = 0


class ExpertResult(Contract):
    agent: Role
    task: str
    status: Literal['complete', 'partial', 'unavailable', 'invalid', 'failed']
    summary: str = ''
    places: list[PlaceFact] = Field(default_factory=list)
    weather: list[ForecastFact] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)
    tool_evidence: list[ToolEvidence] = Field(default_factory=list, exclude=True)
