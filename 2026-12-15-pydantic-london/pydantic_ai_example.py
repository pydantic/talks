import os

import logfire
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset
from pydantic_ai_harness import CodeMode
from rich.console import Console
from rich.markdown import Markdown

logfire.configure(service_name='pydantic-ai-example', scrubbing=False)
logfire.instrument_pydantic_ai()

# the same Logfire API key runs the sandboxes and pays for inference through Pydantic AI Gateway
os.environ.setdefault('PYDANTIC_AI_GATEWAY_API_KEY', os.environ['LOGFIRE_API_KEY'])

agent = Agent(
    'gateway/openai:gpt-6.1-sol',
    toolsets=[MCPToolset('https://teamchat-mcp.pydantic.workers.dev/mcp')],
    capabilities=[CodeMode(monty_sandbox=logfire.agent_sandboxes)],
)
result = agent.run_sync("""\
In the last 14 days, which threads in #help-infra went more than 4 hours without
a reply from anyone on the Platform team? Answer with a short markdown table of
the five slowest, and one sentence on when the slowdown started.
""")
Console().print(Markdown(result.output))
