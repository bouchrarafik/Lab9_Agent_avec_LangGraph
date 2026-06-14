# PARTIE 2 — Agent comme nœud de LangGraph
# StateGraph avec llm_call, tool_node et streaming

from operator import add
from typing import Literal
from typing_extensions import TypedDict, Annotated

from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from tools_setup import model_with_tools, tools_by_name


# --- État de l'agent ---
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add]  # add = concaténation automatique
    llm_calls: int                               # compteur d'appels LLM


# --- Nœud LLM ---
def llm_call(state: AgentState) -> dict:
    """Le LLM décide s'il doit appeler un tool ou répondre directement."""
    response = model_with_tools.invoke(
        [SystemMessage(content="You are a helpful assistant that solves "
                                "arithmetic problems using tools when needed.")]
        + state["messages"]
    )
    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# --- Nœud Tool ---
def tool_node(state: AgentState) -> dict:
    """Exécute les tool_calls demandés par le dernier message AI."""
    last = state["messages"][-1]
    results = []
    for call in last.tool_calls:
        tool_fn = tools_by_name[call["name"]]
        observation = tool_fn.invoke(call["args"])
        results.append(
            ToolMessage(content=str(observation), tool_call_id=call["id"])
        )
    return {"messages": results}


# --- Routage conditionnel ---
def should_continue(state: AgentState) -> Literal["tool_node", "__end__"]:
    """Renvoie vers tool_node si le LLM a demandé des tools, sinon END."""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None) and last.tool_calls:
        return "tool_node"
    return END


# --- Construction du graphe ---
builder = StateGraph(AgentState)
builder.add_node("llm_call", llm_call)
builder.add_node("tool_node", tool_node)
builder.add_edge(START, "llm_call")
builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
builder.add_edge("tool_node", "llm_call")

agent = builder.compile()


# --- Exécution ---
if __name__ == "__main__":
    print("=" * 60)
    print("TEST 1 — invoke simple : Add 3 and 4")
    print("=" * 60)
    result = agent.invoke(
        {"messages": [HumanMessage(content="Add 3 and 4.")], "llm_calls": 0}
    )
    for m in result["messages"]:
        try:
            m.pretty_print()
        except Exception:
            print(m)

    print("\n" + "=" * 60)
    print("TEST 2 — stream updates : Multiply 30 and 43")
    print("=" * 60)
    for chunk in agent.stream(
        {"messages": [HumanMessage(content="Multiply 30 and 43.")], "llm_calls": 0},
        stream_mode="updates",
    ):
        print(chunk)

    print("\n" + "=" * 60)
    print("TEST 3 — stream messages (tokens) : Divide 30 and 43")
    print("=" * 60)
    for message_chunk, metadata in agent.stream(
        {"messages": [HumanMessage(content="Divide 30 and 43.")], "llm_calls": 0},
        stream_mode="messages",
    ):
        if getattr(message_chunk, "content", None):
            print(message_chunk.content, end="", flush=True)
    print()
