"""Ten questions whose answers are in the sample documents."""

from __future__ import annotations

from pathlib import Path

from rag.config import settings

# Each phrase is a contiguous fact in the named file. The source check
# looks for that wording in the answer and in the file.
QUESTIONS = [
    {
        "id": 1,
        "question": "Where is Microsoft headquartered?",
        "source": "Microsoft.txt",
        "phrase": "headquartered in Redmond, Washington",
    },
    {
        "id": 2,
        "question": "Who founded Microsoft?",
        "source": "Microsoft.txt",
        "phrase": "founded by Bill Gates and Paul Allen",
    },
    {
        "id": 3,
        "question": "How much did Microsoft pay to acquire GitHub?",
        "source": "Microsoft.txt",
        "phrase": "acquisition of GitHub for $7.5 billion",
    },
    {
        "id": 4,
        "question": "When was Google founded?",
        "source": "Google.txt",
        "phrase": "founded on September 4, 1998",
    },
    {
        "id": 5,
        "question": "Who founded Google?",
        "source": "Google.txt",
        "phrase": "Larry Page and Sergey Brin",
    },
    {
        "id": 6,
        "question": "Who became CEO of Google after the Alphabet restructuring?",
        "source": "Google.txt",
        "phrase": "Sundar Pichai became CEO of Google",
    },
    {
        "id": 7,
        "question": "Where is Nvidia headquartered?",
        "source": "Nvidia.txt",
        "phrase": "headquartered in Santa Clara, California",
    },
    {
        "id": 8,
        "question": "Who founded Nvidia, and in which year?",
        "source": "Nvidia.txt",
        "phrase": "Founded in 1993 by Jensen Huang",
    },
    {
        "id": 9,
        "question": "Who founded SpaceX, and in which year?",
        "source": "SpaceX.txt",
        "phrase": "founded by Elon Musk in 2002",
    },
    {
        "id": 10,
        "question": "Who founded Tesla?",
        "source": "Tesla.txt",
        "phrase": "Martin Eberhard and Marc Tarpenning",
    },
]


def source_path(source_name: str) -> Path:
    return settings.docs_dir / source_name


def read_source(source_name: str) -> str:
    return source_path(source_name).read_text(encoding="utf-8")
