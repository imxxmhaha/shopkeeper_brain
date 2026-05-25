import asyncio
import json
import os
import uuid
import logging

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from starlette.staticfiles import StaticFiles

from knowledge.core.paths import get_front_page_dir


# 定义接收数据的模型
class Item(BaseModel):
    content: str = None


# 【修复点1】使用全局字典来存储不同客户端的队列，key 是连接ID
# 这样不同的浏览器标签页或客户端互不干扰
active_queues: dict[str, asyncio.Queue] = {}


def create_app() -> FastAPI:
    app = FastAPI(title="test SSE Queue Demo", description="测试SSE queue 服务端推送给客户端")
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
    @app.get("/test_sse2.html")
    async def test_sse_page():
        return FileResponse(os.path.join(get_front_page_dir(), "test_sse2.html"))

    @app.get("/connect")
    async def connect(request: Request):
        """SSE 连接端点：前端通过 URL 参数传入 connection_id"""
        # 1. 从 URL 参数中获取前端生成的 connection_id
        connection_id = request.query_params.get("connection_id")

        if not connection_id:
            raise HTTPException(status_code=400, detail="缺少 connection_id 参数")

        # 2. 为该 ID 创建独立的队列
        queue = asyncio.Queue()
        active_queues[connection_id] = queue
        print(f"客户端 {connection_id} 建立连接")

        async def event_generator():
            try:
                while True:
                    # 检查客户端是否断开连接
                    if await request.is_disconnected():
                        print(f"客户端 {connection_id} 主动断开连接")
                        break

                    try:
                        # 阻塞等待队列数据，30秒没等到就抛异常去发心跳
                        data = await asyncio.wait_for(queue.get(), timeout=30)

                        # 如果是结束信号
                        if data.get("type") == "STOP":
                            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                            break

                        # 正常业务数据
                        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

                    except asyncio.TimeoutError:
                        # 超时后发送 SSE 标准注释格式的心跳，防止代理服务器断开长连接
                        yield ": heartbeat\n\n"

            # 显式捕获底层 ASGI 注入的取消信号
            except asyncio.CancelledError:
                print(f"客户端 {connection_id} 主动断开连接 (底层异常捕获)")
                # 重新抛出异常，告诉框架这个任务是被正常取消的
                raise

            finally:
                # 无论正常退出还是异常退出，都要清理全局字典，防止内存泄漏
                if connection_id in active_queues:
                    del active_queues[connection_id]
                    print(f"客户端 {connection_id} 队列已清理")

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/produce")
    async def produce(request: Request, item: Item = None):
        """生产数据接口：通过 URL 参数或 Header 找到对应的队列"""
        # 优先从 URL 参数获取，兼容前端 fetch 的 query 传参
        connection_id = request.query_params.get("connection_id")
        # 如果 URL 没有，再尝试从 Header 获取
        if not connection_id:
            connection_id = request.headers.get("X-Connection-ID")

        if not connection_id or connection_id not in active_queues:
            raise HTTPException(status_code=400, detail="SSE 连接未建立或已失效，请先建立连接")

        # 精准找到当前连接的队列并放入数据
        queue = active_queues[connection_id]

        content = item.content if item and item.content else f"业务数据_{str(uuid.uuid4())[:3]}"
        msg = {"id": str(uuid.uuid4()), "content": content, "status": "processing"}

        await queue.put(msg)
        return {"status": "sent", "content": content}

    @app.post("/stop")
    async def stop(request: Request):
        """发送结束标志接口：向指定队列放入 STOP 信号"""
        connection_id = request.query_params.get("connection_id")

        # 校验连接ID是否存在且有效
        if not connection_id or connection_id not in active_queues:
            raise HTTPException(status_code=400, detail="SSE 连接未建立或已失效，无法发送结束标志")

        # 获取对应的队列，并放入结束信号
        queue = active_queues[connection_id]
        await queue.put({"type": "STOP", "msg": "流程结束"})

        return {"status": "stop signal sent", "message": "结束标志已发送，SSE 通道将自动关闭"}


if __name__ == "__main__":
    uvicorn.run(app=create_app(), host="0.0.0.0", port=8000)
