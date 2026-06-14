# PARTIE 4 — TP FINAL : Agent complet (Tools + HITL + Checkpoint + Fork)
#
# Fonctionnalités :
#   - LLM avec tools arithmétiques
#   - Interruption humaine avant exécution des tools (approve/reject)
#   - Sauvegarde complète de l'historique (InMemorySaver)
#   - Retour dans le passé et modification d'état (fork)

from operator import add
from typing import Literal
from typing_extensions import TypedDict, Annotated

from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

from tools_setup import model_with_tools, tools_by_name


# --- État ---
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add]
    llm_calls: int


# --- Nœud LLM ---
def llm_call(state: AgentState) -> dict:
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
    last = state["messages"][-1]
    results = []
    for call in last.tool_calls:
        tool_fn = tools_by_name[call["name"]]
        observation = tool_fn.invoke(call["args"])
        results.append(
            ToolMessage(content=str(observation), tool_call_id=call["id"])
        )
    return {"messages": results}


# --- Routage : vers approve si tool_calls présents ---
def should_continue(state: AgentState) -> Literal["approve", "__end__"]:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None) and last.tool_calls:
        return "approve"
    return END


# --- Nœud d'approbation humaine ---
# Retourne un Command qui redirige vers tool_node (approuvé) ou END (rejeté)
def approve_node(state: AgentState) -> Command[Literal["tool_node", "__end__"]]:
    """Interrompt et demande à l'humain d'approuver ou rejeter l'appel au tool."""
    decision = interrupt({
        "question": "Approve tool execution?",
        "tool_calls": state["messages"][-1].tool_calls,
    })
    # decision = True  → exécuter le tool
    # decision = False → arrêter sans exécuter
    return Command(goto="tool_node" if decision else END)


# --- Construction du graphe ---
checkpointer = InMemorySaver()

builder = StateGraph(AgentState)
builder.add_node("llm_call", llm_call)
builder.add_node("approve", approve_node)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "llm_call")
builder.add_conditional_edges("llm_call", should_continue, ["approve", END])
# approve_node utilise Command(goto=...) — pas besoin d'arête statique
builder.add_edge("tool_node", "llm_call")

agent = builder.compile(checkpointer=checkpointer)


# ============================================================
if __name__ == "__main__":

    # ----------------------------------------------------------
    # SCÉNARIO 1 — Approbation (resume=True)
    # ----------------------------------------------------------
    print("=" * 60)
    print("SCÉNARIO 1 — Add 3 and 4  (approbation)")
    print("=" * 60)

    config = {"configurable": {"thread_id": "thread-1"}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="Add 3 and 4.")], "llm_calls": 0},
        config=config,
    )
    print("Interrupt payload:", result["__interrupt__"][0].value)

    resume = agent.invoke(Command(resume=True), config=config)
    print("Réponse finale:", resume["messages"][-1].content)

    # Inspection du checkpoint
    snap = agent.get_state(config)
    print("Prochain nœud attendu:", snap.next)

    history = list(agent.get_state_history(config))
    print(f"Nombre de checkpoints : {len(history)}")
    print("ID du checkpoint le plus récent:", history[0].config["configurable"]["checkpoint_id"])

    # ----------------------------------------------------------
    # SCÉNARIO 2 — Rejet (resume=False)
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("SCÉNARIO 2 — Multiply 30 and 41  (rejet)")
    print("=" * 60)

    config_reject = {"configurable": {"thread_id": "thread-1-reject"}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="Multiply 30 and 41.")], "llm_calls": 0},
        config=config_reject,
    )
    print("Interrupt payload:", result["__interrupt__"][0].value)

    resume = agent.invoke(Command(resume=False), config=config_reject)
    print("Réponse finale:", resume["messages"][-1].content)

    # ----------------------------------------------------------
    # SCÉNARIO 3 — Fork (retour dans le passé)
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("SCÉNARIO 3 — Fork : rembobiner au checkpoint précédent")
    print("=" * 60)

    history = list(agent.get_state_history(config_reject))
    print(f"Checkpoints disponibles pour thread-1-reject : {len(history)}")

    if len(history) > 1:
        # Prendre un ancien checkpoint (index 1 = avant-dernier état)
        picked = history[1]
        print("Checkpoint choisi:", picked.config["configurable"]["checkpoint_id"])

        # Modifier l'état à ce checkpoint et relancer depuis ce point
        new_config = agent.update_state(
            picked.config,
            values={"messages": [HumanMessage(content="Multiply 30 and 41.")], "llm_calls": 0},
        )
        forked = agent.invoke(None, new_config)
        print("Résultat fork — dernier message:", forked["messages"][-1].content)
    else:
        print("Pas assez de checkpoints pour le fork dans ce scénario.")
