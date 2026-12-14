"""只读检索接口：可直接验证 RAG，不调用模型或高德。"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from ...services.rag_service import RagEvidence, get_travel_rag

router = APIRouter(prefix="/knowledge", tags=["旅行知识库"])


class KnowledgeQuery(BaseModel):
    city: str = Field(min_length=1, max_length=40)
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)


@router.get("/status")
def knowledge_status():
    try:
        return get_travel_rag().status()
    except Exception as exc:
        raise HTTPException(503, "索引配置异常，请运行 build_rag.py status 排查") from exc


@router.post("/search", response_model=RagEvidence)
def knowledge_search(request: KnowledgeQuery):
    return get_travel_rag().retrieve(request.city, request.query, request.top_k)


@router.get("/documents/{document_id}")
def knowledge_document(document_id: str):
    """返回本地原创资料与性质说明；只按 ID 查找，不将输入拼成文件路径。"""
    import json
    from pathlib import Path
    config = get_travel_rag().config
    source = config.knowledge
    manifest = config.root / "active.json"
    if manifest.exists():
        source = Path(json.loads(manifest.read_text(encoding="utf-8")).get("knowledge_file", str(source)))
    for line in source.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("id") == document_id:
                return record
    raise HTTPException(404, "未找到该文档；请确认当前知识文件与索引版本一致")
