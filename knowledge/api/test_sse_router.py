import asyncio
import json
import os
from typing import Dict, Any

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from knowledge.core.paths import get_front_page_dir


def create_app() -> FastAPI:
    app = FastAPI(title="test sse Service", description="测试SSE 服务端推送给客户端")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )
    front_page_dir = get_front_page_dir()
    if front_page_dir and os.path.exists(front_page_dir):
        app.mount("/front", StaticFiles(directory=front_page_dir))
    register_routes(app)
    return app

def register_routes(app: FastAPI):

    @app.get("/test_sse.html")
    async def test_sse_page():
        return FileResponse(os.path.join(get_front_page_dir(), "test_sse.html"))

    @app.get("/stream-json")
    async def stream_json():
        return StreamingResponse(json_event_generator(), media_type="text/event-stream")


async def json_event_generator():
    data_list = [
        {"status": "processing", "progress": 20},
        {"status": "processing", "progress": 60},
        {"status": "completed", "result": "AI生成完毕"}
    ]
    for data in data_list:
        await asyncio.sleep(1)
        # 将字典转为 JSON 字符串放入 data 字段中
        # yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
        yield _sse_pack(data.get("status"), json.dumps(data, ensure_ascii=False))

def _sse_pack(event: str, data: Dict[str, Any]) -> str:
    """打包 SSE 消息格式"""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"

if __name__ == "__main__":
    # setup_logging()
    uvicorn.run(app=create_app(), host="0.0.0.0", port=8002)