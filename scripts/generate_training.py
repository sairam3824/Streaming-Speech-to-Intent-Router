#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


def load_intents(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)["intents"]


def existing_pairs(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    pairs = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            pairs.add((item["intent"], item["text"].strip().lower()))
    return pairs


def anthropic_paraphrases(intent: str, metadata: dict, count: int) -> list[str]:
    from anthropic import Anthropic

    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    examples = "\n".join(f"- {example}" for example in metadata.get("examples", []))
    prompt = f"""
Generate {count} short, natural spoken-command paraphrases for this voice intent.

Intent: {intent}
Description: {metadata.get("description", "")}
Seed examples:
{examples}

Rules:
- Return JSON only: an array of strings.
- Keep each command under 18 words.
- Include casual phrasing, clipped speech, and Siri-like commands.
- Do not include numbering or intent labels.
"""
    message = client.messages.create(
        model="claude-3-5-sonnet-latest",
        max_tokens=1800,
        temperature=0.8,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in message.content if getattr(block, "type", "") == "text")
    return json.loads(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intents", default="intents.yaml")
    parser.add_argument("--output", default="data/intents.jsonl")
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    intents = load_intents(Path(args.intents))
    seen = existing_pairs(output)

    with output.open("a", encoding="utf-8") as handle:
        for intent, metadata in intents.items():
            seed_texts = metadata.get("examples", [])
            generated = anthropic_paraphrases(intent, metadata, args.count)
            for text in [*seed_texts, *generated]:
                normalized = text.strip()
                key = (intent, normalized.lower())
                if not normalized or key in seen:
                    continue
                handle.write(json.dumps({"intent": intent, "text": normalized}, ensure_ascii=True) + "\n")
                seen.add(key)
            print(f"{intent}: cached {sum(1 for item in seen if item[0] == intent)} examples")


if __name__ == "__main__":
    main()
