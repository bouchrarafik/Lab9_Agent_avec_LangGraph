# Point d'entrée principal — lance chaque partie du TP
# Exécuter : python main.py

import sys


def run_part(name: str, module_path: str):
    print("\n" + "=" * 60)
    print(f"  {name}")
    print("=" * 60)
    import importlib.util, os
    spec = importlib.util.spec_from_file_location("module", module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


if __name__ == "__main__":
    base = __file__.replace("main.py", "")

    parts = {
        "1": ("PARTIE 2 — Agent LangGraph + streaming", f"{base}agent_node.py"),
        "2": ("PARTIE 3 — Workflow HITL",               f"{base}workflow_hitl.py"),
        "3": ("PARTIE 4 — TP Final (Tools + HITL + Fork)", f"{base}tp_final.py"),
    }

    choice = sys.argv[1] if len(sys.argv) > 1 else None

    if choice in parts:
        run_part(*parts[choice])
    else:
        print("Usage : python main.py <1|2|3>")
        print()
        print("  1 → Partie 2 : Agent LangGraph + streaming")
        print("  2 → Partie 3 : Workflow HITL (interrupt / resume)")
        print("  3 → Partie 4 : TP Final (Tools + HITL + Checkpoint + Fork)")
        print()
        print("Les tools sont définis dans tools_setup.py (Partie 1).")
        print("Exécuter chaque fichier directement :")
        print("  python agent_node.py")
        print("  python workflow_hitl.py")
        print("  python tp_final.py")
