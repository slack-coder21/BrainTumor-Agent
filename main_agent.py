from __future__ import annotations

import argparse
from pathlib import Path

from agent.brain_tumor_agent import BrainTumorAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BrainTumor-Agent command line demo")
    parser.add_argument("--image", help="MRI image path to analyze")
    parser.add_argument(
        "--ask",
        default="analyze this MRI image and generate an assistant report",
        help="User request for the agent",
    )
    parser.add_argument("--save", action="store_true", help="Save analyzed case to SQLite memory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    agent = BrainTumorAgent()
    image_path = Path(args.image) if args.image else None
    output = agent.chat(args.ask, image_path)
    print(f"Intent: {output.get('intent')}")
    print(output.get("message", ""))
    if "report" in output:
        print("\nReport:")
        print(output["report"])
    if args.save:
        print(agent.save_case())


if __name__ == "__main__":
    main()
