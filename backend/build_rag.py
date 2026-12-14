"""在 backend 中运行：python build_rag.py build / search / status。"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from app.services.rag_service import RagConfig, TravelRag, build_index


def main():
    parser = argparse.ArgumentParser(description="旅行 RAG 建库与检索诊断（不调用 LLM 或地图）")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="原子重建索引，失败保留旧索引")
    build.add_argument("--knowledge", type=Path)
    build.add_argument("--chunk-size", type=int)
    build.add_argument("--overlap", type=int)
    build.add_argument("--offline", action="store_true")
    commands.add_parser("status", help="查看索引状态，不加载模型")
    search = commands.add_parser("search", help="使用已缓存模型执行真实检索")
    search.add_argument("--city", required=True)
    search.add_argument("--query", required=True)
    args = parser.parse_args()
    rag = None
    try:
        config = RagConfig.from_env()
        if args.command == "build":
            print("正在建立索引；首次需要下载约 90MB 中文 BGE ONNX 模型，请保持联网。", flush=True)
            changes = {}
            if args.knowledge: changes["knowledge"] = args.knowledge.resolve()
            if args.chunk_size is not None: changes["chunk_size"] = args.chunk_size
            if args.overlap is not None: changes["chunk_overlap"] = args.overlap
            config = replace(config, **changes)
            if args.offline:
                from app.services.rag_service import make_embeddings
                result = build_index(config, make_embeddings(config, allow_download=False))
            else:
                result = build_index(config)
        else:
            rag = TravelRag(config)
            result = rag.status() if args.command == "status" else rag.retrieve(args.city, args.query).model_dump()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result.get("status") in {"not_ready", "unavailable"} else 0
    except Exception as exc:
        print(f"RAG 操作失败（{type(exc).__name__}）：{exc}", file=sys.stderr)
        print("请确认安装 requirements-rag.txt、模型下载完整，并且仅有一个后端进程读取本地 Qdrant。", file=sys.stderr)
        return 1
    finally:
        if rag is not None:
            rag.close()


if __name__ == "__main__":
    raise SystemExit(main())
