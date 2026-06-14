# PARTIE 3 — Workflow LangGraph avec validation humaine (HITL)
# Le workflow génère un texte puis s'interrompt pour approbation humaine.

import time
import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint, task
from langgraph.types import interrupt, Command


# --- Task : génère un brouillon d'essai ---
@task
def write_essay(topic: str) -> str:
    """Simule la génération d'un texte (délai 1s)."""
    time.sleep(1)
    return f"Essay draft about {topic}: [generated content here...]"


# --- Entrypoint : orchestre le workflow avec interruption humaine ---
@entrypoint(checkpointer=InMemorySaver())
def workflow(topic: str) -> dict:
    draft = write_essay(topic).result()

    # Interruption : on attend une décision humaine (True/False)
    approved = interrupt({"draft": draft, "action": "approve or reject"})

    return {"draft": draft, "approved": approved}


if __name__ == "__main__":
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    # --- Première exécution : s'arrête sur interrupt ---
    print("=" * 60)
    print("PREMIÈRE EXÉCUTION — génère le brouillon et s'interrompt")
    print("=" * 60)
    for item in workflow.stream("cats", config):
        print(item)

    # --- Deuxième exécution : reprend avec resume=True (approuvé) ---
    print("\n" + "=" * 60)
    print("DEUXIÈME EXÉCUTION — reprise avec approbation (resume=True)")
    print("=" * 60)
    for item in workflow.stream(Command(resume=True), config):
        print(item)
