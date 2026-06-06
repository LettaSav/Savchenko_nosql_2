import os
import sys
import json
import subprocess
from dotenv import load_dotenv

load_dotenv()

STATE_FILE = ".run_state.json"

STEPS = [
    {
        "id": 1,
        "name": "Prepare Data",
        "desc": "Download ArXiv dataset and convert to Parquet",
        "cmd": [sys.executable, "scripts/01_prepare_data.py"],
        "deps": [],
    },
    {
        "id": 2,
        "name": "Generate Embeddings",
        "desc": "Encode abstracts with SPECTER2 model",
        "cmd": [sys.executable, "scripts/02_embed.py"],
        "deps": [1],
    },
    {
        "id": 3,
        "name": "Upload to Pinecone",
        "desc": "Create index and upload vectors with metadata",
        "cmd": [sys.executable, "scripts/03_load_to_pinecone.py"],
        "deps": [1, 2],
    },
    {
        "id": 4,
        "name": "Semantic Search",
        "desc": "Run semantic search and compare metrics",
        "cmd": [sys.executable, "scripts/04_search.py"],
        "deps": [3],
    },
    {
        "id": 5,
        "name": "Chunking Strategies",
        "desc": "Fixed-size and semantic chunking to Pinecone",
        "cmd": [sys.executable, "scripts/05_chunking.py"],
        "deps": [3],
    },
    {
        "id": 6,
        "name": "Hybrid Search (BM25 + Vector)",
        "desc": "Reciprocal Rank Fusion of BM25 and Pinecone",
        "cmd": [sys.executable, "scripts/06_hybrid_search.py"],
        "deps": [3],
    },
]


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {"completed": []}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def check_deps(step, state):
    for dep in step["deps"]:
        if dep not in state["completed"]:
            return False, dep
    return True, None


def run_step(step, state):
    ok, missing = check_deps(step, state)
    if not ok:
        print(f"\n[!] Cannot run step {step['id']}: step {missing} must be completed first.")
        return False

    print(f"\n{'='*60}")
    print(f"  Step {step['id']}: {step['name']}")
    print(f"  {step['desc']}")
    print(f"{'='*60}\n")

    try:
        result = subprocess.run(step["cmd"], cwd=os.getcwd())
        if result.returncode == 0:
            if step["id"] not in state["completed"]:
                state["completed"].append(step["id"])
                save_state(state)
            print(f"\n[OK] Step {step['id']} completed successfully.")
            return True
        else:
            print(f"\n[FAIL] Step {step['id']} exited with code {result.returncode}.")
            return False
    except Exception as e:
        print(f"\n[ERROR] {e}")
        return False


def print_menu(state):
    print("\n" + "="*60)
    print("  ArXiv Papers — Pinecone Semantic Search Pipeline")
    print("="*60)
    print("\nAvailable steps:\n")
    for step in STEPS:
        status = "[x]" if step["id"] in state["completed"] else "[ ]"
        print(f"  {step['id']}. {status} {step['name']}")
        print(f"        {step['desc']}")
    print()
    print("  a    Auto-pilot: run all remaining steps")
    print("  r    Reset progress")
    print("  0    Exit")
    print()


def main():
    if not os.environ.get("PINECONE_API_KEY"):
        print("[ERROR] PINECONE_API_KEY not set. Check your .env file.")
        sys.exit(1)

    state = load_state()

    while True:
        print_menu(state)
        choice = input("Select step [0-6 / a / r]: ").strip().lower()

        if choice == "0":
            print("Goodbye! Progress saved.")
            break
        elif choice == "r":
            state = {"completed": []}
            save_state(state)
            print("[OK] Progress reset.")
        elif choice == "a":
            remaining = [s for s in STEPS if s["id"] not in state["completed"]]
            if not remaining:
                print("[OK] All steps already completed.")
                continue
            print(f"\n[AUTO-PILOT] Running {len(remaining)} remaining step(s)...")
            for step in remaining:
                ok = run_step(step, state)
                if not ok:
                    print(f"[!] Auto-pilot stopped at step {step['id']}.")
                    break
        elif choice.isdigit() and 1 <= int(choice) <= 6:
            step_id = int(choice)
            step = next(s for s in STEPS if s["id"] == step_id)
            run_step(step, state)
        else:
            print("[!] Invalid choice. Try again.")


if __name__ == "__main__":
    main()