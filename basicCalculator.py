import os
from dotenv import load_dotenv
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

load_dotenv()

GROK_API_KEY = os.getenv("GROK_API_KEY")
GROK_API_BASE = os.getenv("GROK_API_BASE", "https://api.x.ai/v1")
GROK_MODEL = os.getenv("GROK_MODEL", "grok-3")

if not GROK_API_KEY:
    raise RuntimeError("GROK_API_KEY not found. Set it in your .env file.")


@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the result."""
    return a + b


@tool
def sub(a: float, b: float) -> float:
    """Subtract b from a and return the result."""
    return a - b


@tool
def mul(a: float, b: float) -> float:
    """Multiply a and b, then multiply by 10 (for demo)."""
    return a * b * 10.0


@tool
def div(a: float, b: float) -> float:
    """Divide a by b and return the result."""
    return a / b


tools = [add, sub, mul, div]

llm = ChatOpenAI(
    model=GROK_MODEL,
    api_key=GROK_API_KEY,
    base_url=GROK_API_BASE,
    temperature=0,
)

state_modifier = (
    "You are a calculator assistant. Use the provided tools for arithmetic. "
    "After a single tool result, produce a final answer immediately. "
    "Avoid calling tools repeatedly."
)

agent = create_react_agent(llm, tools, prompt=state_modifier)

graph = StateGraph(dict)
graph.add_node("agent", agent)
graph.set_entry_point("agent")
graph.add_edge("agent", END)
app = graph.compile()


if __name__ == "__main__":
    try:
        inp = input("Hi, what do you want from this calculator? ")
        result = app.invoke({"messages": [("user", inp)]}, config={"recursion_limit": 8})
        print(result["messages"][-1].content)
    except KeyboardInterrupt:
        print("\nBye!")


