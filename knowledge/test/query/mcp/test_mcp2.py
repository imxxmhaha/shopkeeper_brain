import asyncio
import os

from agents import Agent, Runner
from agents.mcp import MCPServerStreamableHttp
from agents.model_settings import ModelSettings

from knowledge.processor.query_process.config import get_config

config = get_config()


async def main() -> None:
    mcp_client = MCPServerStreamableHttp(
        name="Streamable HTTP Python Server",
        params={
            "url": config.mcp_dashscope_base_url,
            "headers": {"Authorization": config.openai_api_key} , # 认证权限 api_key
            "timeout": 10,
        },
        cache_tools_list=True,
        max_retry_attempts=3,
    )
    try:
        # 2. 建立mcp连接
        await mcp_client.connect()

        # 3. 执行工具
        execute_tool_result = await mcp_client.call_tool(tool_name="bailian_web_search",
                                                         arguments={"query": "万用表怎么测量电阻", "count": 3})
        print(execute_tool_result)

    finally:
        await mcp_client.cleanup()


asyncio.run(main())
