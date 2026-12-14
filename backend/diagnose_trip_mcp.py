"""Run from the trip planner backend with its venv Python. No LLM or POI calls."""
import asyncio
import importlib.metadata
import os
from pathlib import Path
import shutil
import sys


def main():
    from dotenv import dotenv_values
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    backend=Path.cwd()
    env_path=backend/'.env'
    values=dotenv_values(env_path) if env_path.exists() else {}
    key=(values.get('AMAP_API_KEY') or os.getenv('AMAP_API_KEY') or '').strip()
    print('Python:',sys.executable)
    print('Backend .env found:',env_path.exists())
    print('AMAP_API_KEY configured:',bool(key))
    for package in ['hello-agents','fastmcp','mcp','uv']:
        try:print(package,importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:print(package,'NOT INSTALLED')
    candidate=Path(sys.executable).parent/'uvx.exe'
    uvx=str(candidate) if candidate.is_file() else shutil.which('uvx')
    print('uvx:',uvx or 'NOT FOUND')
    if not uvx or not key:
        print('STOP: run from backend, check uv installation and AMAP_API_KEY in backend/.env.')
        return 1

    async def inspect():
        transport=StdioTransport(command=uvx,args=['--with','pydantic==2.10.6','amap-mcp-server==0.1.11'],
            env={'AMAP_MAPS_API_KEY':key,'PYTHONUTF8':'1'},keep_alive=False)
        async with Client(transport,timeout=30) as client:
            tools=await client.list_tools()
            print('MCP connected. Tool count:',len(tools))
            for tool in tools:print('TOOL:',tool.name)
            names={tool.name for tool in tools}
            print('maps_text_search found:','maps_text_search' in names)
            print('maps_weather found:','maps_weather' in names)
            print('Tool discovery only; API key permissions and real map responses were NOT tested.')

    if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    try:
        asyncio.run(asyncio.wait_for(inspect(),timeout=60))
        return 0
    except Exception as exc:
        message=str(exc).replace(key,'[REDACTED]') if key else str(exc)
        print('MCP ERROR TYPE:',type(exc).__name__)
        print('MCP ERROR:',message)
        cause=exc.__cause__ or exc.__context__
        if cause:
            print('CAUSE:',type(cause).__name__,str(cause).replace(key,'[REDACTED]'))
        print('No model call or map search was made by this diagnostic script.')
        return 1

if __name__=='__main__':
    raise SystemExit(main())
