# PARTIE 1 — LLM local avec outils (Tools)
# ChatOllama + trois outils arithmétiques liés au modèle

from langchain_core.tools import tool
from langchain_ollama import ChatOllama

model = ChatOllama(model="llama3.2:3b")


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@tool
def divide(a: int, b: int) -> float:
    """Divide two integers. Raises ZeroDivisionError if b is 0."""
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero.")
    return a / b


tools = [add, multiply, divide]
tools_by_name = {t.name: t for t in tools}
model_with_tools = model.bind_tools(tools)
