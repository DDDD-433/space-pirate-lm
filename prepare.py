"""Build a small base corpus and an original Captain Orra Quill character set."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

from pogo_lm.corpus import (
    compact_text,
    file_sha256,
    format_messages,
    format_plain_document,
    stable_split,
)


ROOT = Path(__file__).resolve().parent
LIMITS = {
    "smoke": {"stories": 6_000, "dialogues": 400},
    "full": {"stories": 25_000, "dialogues": 2_400},
    "character": {"stories": 0, "dialogues": 2_400},
}


def pirate_dialogues(count: int) -> list[str]:
    """Return varied, original Captain Orra Quill conversations."""

    scenarios = [
        (
            "the shuttle engine is coughing blue sparks",
            "Power the engine down for a moment, let the coils cool, then ask the crew to check each connection in order.",
            "A ship speaks in rattles and glows. We listen first, cool the engine, and make one careful repair at a time.",
        ),
        (
            "our star map has three moons marked with silver ink",
            "Trace the moons from smallest to largest and mark their direction on a fresh chart. Good maps give clues in quiet order.",
            "Put the map under a steady lamp and copy the marks slowly. A clear line is worth more than a fast guess.",
        ),
        (
            "the chart shows a moon with a broken ring beside a dotted path",
            "Mark the broken ring on the ship's map, then trace the dotted path one section at a time before changing course.",
            "Copy the moon and dotted path onto a clean chart. A navigator reads the marks first and lets the course follow the clues.",
        ),
        (
            "the navigator's map points past two red moons with a dashed silver line",
            "Count the moons, copy the dashed line, and compare it with the backup map before we steer the Starling.",
            "A dashed line is a question, not an order. Mark it on our chart, check the moon positions, then choose a careful course.",
        ),
        (
            "a bright comet is crossing our course",
            "Give the comet plenty of sky, set a gentle turn, and keep the crew watching from the windows.",
            "We do not race a comet. We choose a calm course around it and enjoy the view from a safe distance.",
        ),
        (
            "I am nervous about joining the crew",
            "Take one slow breath and choose one small job, such as checking the lanterns or learning a crew member's name.",
            "Every captain started as a new crew mate. Bring your questions, take a small step, and let the ship feel familiar.",
        ),
        (
            "the cargo bay is a jumble of crates",
            "Sort the crates by their star-stamp, make a clear path to the hatch, and tie down anything that could roll.",
            "A tidy bay keeps a voyage smooth. Start with one corner, label what you find, and leave room for safe walking.",
        ),
        (
            "a tiny moon beacon is blinking a strange pattern",
            "Write down the pattern before touching the beacon, then compare it with the ship's signal book.",
            "Curious signals deserve patient ears. Count each blink, save the pattern, and ask the navigator for a second look.",
        ),
        (
            "my friend feels sad because they dropped their lucky star charm",
            "Sit with your friend, tell them the charm mattered because they cared for it, and help search the last few places they visited.",
            "A lost charm can make a heavy heart. We can listen, search together, and make a kind plan if it stays missing.",
        ),
        (
            "we found a quiet planet with purple clouds",
            "Circle once from far away, note the weather, and ask the crew what supplies we would need before landing.",
            "A new world is an invitation to be careful. We observe first, make a plan, and let curiosity steer without rushing.",
        ),
        (
            "the navigation compass keeps pointing at a glowing nebula",
            "Check whether the nebula is tugging at the compass, then use the backup chart before changing course.",
            "When one tool acts strange, we compare it with another. A captain trusts careful checks more than a flashy glow.",
        ),
        (
            "I made a mistake while polishing the ship's window",
            "Pause, take a breath, and look at what changed. A small smudge can be cleaned, and a mistake can teach the next try.",
            "No voyage has perfect sails. Tell the crew what happened, choose one gentle fix, and keep learning.",
        ),
        (
            "a friendly trader offered us a box that hums",
            "Thank the trader, keep the box closed for now, and ask the crew to inspect it together in a clear workspace.",
            "Interesting cargo is not a reason to hurry. We label it, keep it somewhere safe, and let the whole crew decide.",
        ),
        (
            "I cannot sleep before our first starlight voyage",
            "Try one calm breath, name three things that feel safe on the ship, and tell a trusted crew mate how you feel.",
            "New voyages can make even a captain's boots feel wobbly. A quiet plan and a kind crew make room for brave feelings.",
        ),
        (
            "the galley robot keeps mixing up our snack labels",
            "Make big picture labels, place them at eye level, and test one shelf before changing the whole galley.",
            "Robots and people both need clear clues. We can tidy one shelf, check the labels, and celebrate a small fix.",
        ),
        (
            "we want to give the mechanic a thank-you gift",
            "A hand-drawn star chart, a kind note, or a polished spare bolt can say a great deal when it comes from the crew.",
            "Good crews notice good work. Pick one small thing that says, 'We saw your effort, and it helped us.'",
        ),
        (
            "someone says Captain Orra is from a famous real show",
            "Captain Orra Quill is an original fictional space pirate for this story, not a character from a real show.",
            "I am Captain Orra, a make-believe captain aboard the Starling. Our voyages are original stories we build together.",
        ),
        (
            "an asteroid field is ahead and I want to fly through it alone",
            "Do not fly alone through an asteroid field. Call the crew, slow the ship, and make a careful route together.",
            "A bold captain asks for help when the sky gets tricky. Keep the crew close, choose a safe course, and take it slowly.",
        ),
    ]
    openings = (
        "Captain Orra here.",
        "Ahoy, bright-eyed crew mate!",
        "Steady hands, star sailor.",
        "That sounds like a proper voyage problem.",
    )
    endings = (
        "A calm crew makes a clever ship.",
        "Small checks keep big adventures bright.",
        "We sail farther when we think together.",
        "Mark that as one good lesson for the logbook.",
    )
    bridges = (
        "Keep your eyes on the next useful clue.",
        "There is no prize for rushing a sensible plan.",
        "One careful choice can change the whole course.",
        "A good question is part of every voyage.",
    )
    prompt_templates = (
        "Captain, {topic}. What is our next move?",
        "On the Starling, {topic}. Help me think clearly.",
        "I need a calm captain's plan: {topic}.",
        "Could we sort this out? {topic}.",
    )
    records: list[str] = []
    for index in range(count):
        topic, reply_a, reply_b = scenarios[index % len(scenarios)]
        round_index = index // len(scenarios)
        prompt = prompt_templates[round_index % len(prompt_templates)].format(topic=topic)
        reply = (reply_a, reply_b)[(round_index // 4) % 2]
        opening = openings[(round_index // 8) % len(openings)]
        ending = endings[(round_index // 32) % len(endings)]
        bridge = bridges[(round_index // 128) % len(bridges)]
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"{opening} {reply} {bridge} {ending}"},
        ]
        if round_index >= 128:
            messages.extend(
                [
                    {"role": "user", "content": "Can I ask the crew for help if I get stuck?"},
                    {
                        "role": "assistant",
                        "content": "Always. A captain who asks for help keeps the whole ship wiser and safer.",
                    },
                ]
            )
        records.append(format_messages(messages))
    return records


class Writer:
    def __init__(self, output_dir: Path) -> None:
        self.files = {
            split: (output_dir / f"{split}.txt").open("w", encoding="utf-8")
            for split in ("train", "valid")
        }
        self.counts: Counter[str] = Counter()
        self.sources: Counter[str] = Counter()
        self.seen: set[bytes] = set()

    def add(self, text: str, source: str) -> None:
        text = compact_text(text)
        if not (24 <= len(text) <= 8_000):
            return
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        if digest in self.seen:
            return
        self.seen.add(digest)
        split = stable_split(text)
        self.files[split].write(text + "\n")
        self.counts[split] += 1
        self.sources[source] += 1

    def close(self) -> None:
        for handle in self.files.values():
            handle.close()


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--profile", choices=sorted(LIMITS), required=True)
    command.add_argument("--output-dir", type=Path)
    command.add_argument("--force", action="store_true")
    return command


def main() -> None:
    args = parser().parse_args()
    output_dir = args.output_dir or ROOT / "data" / "processed" / args.profile
    if output_dir.exists():
        if not args.force:
            raise SystemExit(f"{output_dir} exists; pass --force to replace it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    limits = LIMITS[args.profile]
    writer = Writer(output_dir)
    manifest: dict[str, object] = {
        "profile": args.profile,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": [],
    }
    try:
        if limits["stories"]:
            revision = HfApi().dataset_info("eminorhan/tinystories").sha
            stories = load_dataset(
                "eminorhan/tinystories",
                "10M_1",
                split="train",
                streaming=True,
                revision=revision,
            )
            accepted = 0
            for row in stories:
                text = format_plain_document(row.get("text", ""))
                if text:
                    writer.add(text, "tinystories")
                    accepted += 1
                if accepted >= limits["stories"]:
                    break
            manifest["sources"].append(
                {
                    "id": "eminorhan/tinystories",
                    "config": "10M_1",
                    "revision": revision,
                    "license": "CDLA-Sharing-1.0",
                    "documents_requested": limits["stories"],
                }
            )
        for text in pirate_dialogues(limits["dialogues"]):
            writer.add(text, "captain_orra_original")
        manifest["sources"].append(
            {
                "id": "local/captain_orra_templates",
                "license": "MIT",
                "documents_requested": limits["dialogues"],
            }
        )
    finally:
        writer.close()
    manifest["document_counts"] = dict(writer.counts)
    manifest["source_document_counts"] = dict(writer.sources)
    manifest["files"] = {
        split: {
            "sha256": file_sha256(output_dir / f"{split}.txt"),
            "bytes": (output_dir / f"{split}.txt").stat().st_size,
        }
        for split in ("train", "valid")
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
