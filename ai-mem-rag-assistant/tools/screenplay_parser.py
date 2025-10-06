"""Utilities for parsing screenplay files into structured LangChain Documents.

Supports Fountain (.fountain), Final Draft (.fdx), and screenplay-oriented PDFs
by extracting scene-level chunks enriched with metadata that downstream RAG
components can use for contextualized analysis and citation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import math
import re
import xml.etree.ElementTree as ET

from langchain.document_loaders import PyPDFLoader
from langchain.schema import Document


# Common regex patterns used across screenplay formats
_SLUGLINE_RE = re.compile(
    r"^(INT|EXT|INT/EXT|EST|I/E|INT\.|EXT\.|INT/EXT\.|EST\.|I/E\.)[A-Z0-9 .\-#/]+",
    re.IGNORECASE,
)
_CHARACTER_RE = re.compile(r"^[A-Z0-9 '()#\-\.]+$")
_PARENTHEICAL_RE = re.compile(r"^\([^)]*\)$")
_BLANK_RE = re.compile(r"^\s*$")


@dataclass
class SceneData:
    """Container for structured information about a screenplay scene."""

    scene_id: int
    heading: str
    content_lines: List[str] = field(default_factory=list)
    characters: List[str] = field(default_factory=list)
    dialogue_blocks: Dict[str, List[str]] = field(default_factory=dict)
    start_page: Optional[int] = None
    end_page: Optional[int] = None
    location: Optional[str] = None
    time_of_day: Optional[str] = None

    def append_line(self, line: str) -> None:
        self.content_lines.append(line)

    @property
    def consolidated_text(self) -> str:
        return "\n".join(line for line in self.content_lines if line is not None)

    @property
    def line_count(self) -> int:
        return len([line for line in self.content_lines if line.strip()])

    @property
    def word_count(self) -> int:
        return len(re.findall(r"\b\w+\b", self.consolidated_text))

    @property
    def dialogue_line_count(self) -> int:
        return sum(len(blocks) for blocks in self.dialogue_blocks.values())

    @property
    def dialogue_word_count(self) -> int:
        total = 0
        for blocks in self.dialogue_blocks.values():
            for block in blocks:
                total += len(re.findall(r"\b\w+\b", block))
        return total

    @property
    def page_range(self) -> str:
        if self.start_page is None and self.end_page is None:
            return "pp. ?"
        if self.start_page is None:
            return f"pp. ?-{self.end_page}"
        if self.end_page is None or self.end_page == self.start_page:
            return f"p. {self.start_page}"
        return f"pp. {self.start_page}-{self.end_page}"

    @property
    def citation_label(self) -> str:
        return f"Scene {self.scene_id}: {self.heading} ({self.page_range})"

    def to_document(self, source_name: str) -> Document:
        """Convert the scene to a LangChain Document with rich metadata."""

        char_list = sorted(dict.fromkeys(self.characters))
        dialogue_counts = {
            char: len(blocks)
            for char, blocks in sorted(self.dialogue_blocks.items())
        }
        dialogue_density = (
            round(self.dialogue_line_count / max(self.line_count, 1), 3)
            if self.line_count
            else 0.0
        )

        metadata = {
            "source": source_name,
            "document_type": "screenplay_scene",
            "scene_id": self.scene_id,
            "scene_heading": self.heading,
            "scene_location": self.location or "Unknown",
            "scene_time_of_day": self.time_of_day or "Unspecified",
            "page_range": self.page_range,
            "line_count": self.line_count,
            "word_count": self.word_count,
            "dialogue_lines": self.dialogue_line_count,
            "dialogue_words": self.dialogue_word_count,
            "dialogue_density": dialogue_density,
            "characters": ", ".join(char_list),
            "dialogue_breakdown": ", ".join(
                f"{char}: {count}"
                for char, count in dialogue_counts.items()
            ),
            "citation_label": f"{source_name} | {self.citation_label}",
        }

        return Document(page_content=self.consolidated_text, metadata=metadata)


def load_screenplay_documents(file_path: str) -> List[Document]:
    """Parse a screenplay file into a list of Documents with metadata."""

    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".fountain":
        scenes = _parse_fountain(path)
    elif ext == ".fdx":
        scenes = _parse_fdx(path)
    elif ext == ".pdf":
        scenes = _parse_pdf(path)
    else:
        raise ValueError(f"Unsupported screenplay extension: {ext}")

    documents: List[Document] = [scene.to_document(path.name) for scene in scenes]
    documents.extend(_build_analysis_documents(scenes, path.name))
    return documents


def _parse_fountain(path: Path) -> List[SceneData]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    scenes: List[SceneData] = []
    current_scene: Optional[SceneData] = None
    current_character: Optional[str] = None
    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()

        if _SLUGLINE_RE.match(line):
            current_scene = _start_new_scene(
                scenes,
                heading=line,
            )
            current_character = None
            continue

        if current_scene is None:
            # Skip content before the first scene heading
            continue

        if _BLANK_RE.match(raw_line):
            current_scene.append_line("")
            current_character = None
            continue

        if _is_character_line(line):
            current_character = line
            current_scene.characters.append(current_character)
            current_scene.append_line(current_character)
            continue

        if current_character and not _PARENTHEICAL_RE.match(line):
            # Treat as dialogue belonging to the last character
            current_scene.dialogue_blocks.setdefault(current_character, []).append(line)

        current_scene.append_line(raw_line.rstrip())

    _apply_approx_page_numbers(scenes)
    return scenes


def _parse_fdx(path: Path) -> List[SceneData]:
    tree = ET.parse(path)
    root = tree.getroot()
    content = root.find("Content")

    scenes: List[SceneData] = []
    current_scene: Optional[SceneData] = None
    current_character: Optional[str] = None

    if content is None:
        return scenes

    for element in content:
        if element.tag != "Paragraph":
            continue

        paragraph_type = element.attrib.get("Type", "")
        text = "".join(element.itertext()).strip()

        if paragraph_type == "Scene Heading" and text:
            current_scene = _start_new_scene(scenes, heading=text)
            _populate_scene_location(current_scene)
            current_character = None
            continue

        if current_scene is None:
            continue

        if paragraph_type == "Character" and text:
            current_character = text
            current_scene.characters.append(current_character)
            current_scene.append_line(text)
            continue

        if paragraph_type == "Dialogue" and current_character and text:
            current_scene.dialogue_blocks.setdefault(current_character, []).append(text)
            current_scene.append_line(text)
            continue

        if paragraph_type == "Parenthetical":
            current_scene.append_line(text)
            continue

        if text:
            current_scene.append_line(text)

    _apply_approx_page_numbers(scenes)
    return scenes


def _parse_pdf(path: Path) -> List[SceneData]:
    loader = PyPDFLoader(str(path))
    pages = loader.load()

    scenes: List[SceneData] = []
    current_scene: Optional[SceneData] = None
    current_character: Optional[str] = None

    for page_idx, page in enumerate(pages, start=1):
        lines = page.page_content.splitlines()
        for raw_line in lines:
            line = raw_line.strip()

            if _SLUGLINE_RE.match(line):
                current_scene = _start_new_scene(
                    scenes,
                    heading=line,
                    start_page=page_idx,
                )
                current_character = None
                continue

            if current_scene is None:
                continue

            if not line:
                current_scene.append_line("")
                current_character = None
                continue

            if _is_character_line(line):
                current_character = line
                current_scene.characters.append(current_character)
                current_scene.append_line(line)
                continue

            if current_character and not _PARENTHEICAL_RE.match(line):
                current_scene.dialogue_blocks.setdefault(current_character, []).append(line)

            current_scene.append_line(raw_line.rstrip())

        if current_scene is not None:
            current_scene.end_page = page_idx

    _fill_missing_page_numbers(scenes)
    return scenes


def _start_new_scene(
    scenes: List[SceneData],
    heading: str,
    start_page: Optional[int] = None,
) -> SceneData:
    scene_id = len(scenes) + 1
    location, time_of_day = _split_slugline(heading)
    scene = SceneData(
        scene_id=scene_id,
        heading=heading,
        location=location,
        time_of_day=time_of_day,
        start_page=start_page,
        end_page=start_page,
    )
    scenes.append(scene)
    return scene


def _split_slugline(heading: str) -> Tuple[str, Optional[str]]:
    parts = [part.strip() for part in heading.split(" - ") if part.strip()]
    if not parts:
        return heading.strip(), None
    if len(parts) == 1:
        return parts[0], None
    location = " - ".join(parts[:-1])
    time_of_day = parts[-1]
    return location, time_of_day


def _populate_scene_location(scene: SceneData) -> None:
    location, time_of_day = _split_slugline(scene.heading)
    scene.location = location
    scene.time_of_day = time_of_day


def _is_character_line(line: str) -> bool:
    return bool(
        line
        and len(line) <= 40
        and _CHARACTER_RE.fullmatch(line)
        and not _SLUGLINE_RE.match(line)
    )


def _apply_approx_page_numbers(scenes: List[SceneData]) -> None:
    """Estimate page numbers based on cumulative line counts (55 lines per page)."""

    lines_per_page = 55
    cumulative_lines = 0

    for scene in scenes:
        start_page = math.floor(cumulative_lines / lines_per_page) + 1
        cumulative_lines += max(scene.line_count, 1)
        end_page = math.floor((cumulative_lines - 1) / lines_per_page) + 1
        scene.start_page = start_page
        scene.end_page = end_page


def _fill_missing_page_numbers(scenes: List[SceneData]) -> None:
    """Ensure scenes parsed from PDFs have both start and end page numbers."""

    current_page = 1
    for scene in scenes:
        if scene.start_page is None:
            scene.start_page = current_page
        if scene.end_page is None:
            scene.end_page = scene.start_page
        current_page = scene.end_page


def _build_analysis_documents(
    scenes: Iterable[SceneData],
    source_name: str,
) -> List[Document]:
    scenes_list = list(scenes)
    if not scenes_list:
        return []

    documents: List[Document] = []
    documents.append(_character_analysis_doc(scenes_list, source_name))
    documents.append(_pacing_analysis_doc(scenes_list, source_name))
    documents.append(_structure_analysis_doc(scenes_list, source_name))
    return [doc for doc in documents if doc is not None]


def _character_analysis_doc(
    scenes: List[SceneData], source_name: str
) -> Optional[Document]:
    stats: Dict[str, Dict[str, object]] = {}
    for scene in scenes:
        for character, blocks in scene.dialogue_blocks.items():
            entry = stats.setdefault(
                character,
                {
                    "dialogue_lines": 0,
                    "dialogue_words": 0,
                    "scenes": set(),
                },
            )
            entry["dialogue_lines"] += len(blocks)
            entry["dialogue_words"] += sum(
                len(re.findall(r"\b\w+\b", block)) for block in blocks
            )
            entry["scenes"].add(scene.scene_id)

    if not stats:
        return None

    lines = [f"Character presence overview for {source_name}:"]
    for character, data in sorted(
        stats.items(), key=lambda item: item[1]["dialogue_words"], reverse=True
    ):
        scene_ids = ", ".join(str(sid) for sid in sorted(data["scenes"]))
        lines.append(
            f"- {character}: {data['dialogue_words']} dialogue words across {data['dialogue_lines']} blocks (scenes {scene_ids})"
        )

    content = "\n".join(lines)
    metadata = {
        "source": source_name,
        "document_type": "screenplay_character_analysis",
        "citation_label": f"{source_name} | Character density overview",
    }
    return Document(page_content=content, metadata=metadata)


def _pacing_analysis_doc(
    scenes: List[SceneData], source_name: str
) -> Optional[Document]:
    if not scenes:
        return None

    line_counts = [scene.line_count for scene in scenes if scene.line_count]
    if not line_counts:
        return None

    avg_lines = round(sum(line_counts) / len(line_counts), 2)
    longest = max(scenes, key=lambda scene: scene.line_count)
    shortest = min(scenes, key=lambda scene: scene.line_count)

    content = "\n".join(
        [
            f"Pacing snapshot for {source_name}:",
            f"- Scenes analysed: {len(scenes)}",
            f"- Average scene length (lines): {avg_lines}",
            f"- Longest scene: Scene {longest.scene_id} ({longest.heading}) with {longest.line_count} lines ({longest.page_range})",
            f"- Shortest scene: Scene {shortest.scene_id} ({shortest.heading}) with {shortest.line_count} lines ({shortest.page_range})",
        ]
    )

    metadata = {
        "source": source_name,
        "document_type": "screenplay_pacing_analysis",
        "citation_label": f"{source_name} | Pacing overview",
    }
    return Document(page_content=content, metadata=metadata)


def _structure_analysis_doc(
    scenes: List[SceneData], source_name: str
) -> Optional[Document]:
    total_scenes = len(scenes)
    if total_scenes == 0:
        return None

    act_size = max(total_scenes // 3, 1)
    act1 = scenes[:act_size]
    act2 = scenes[act_size : 2 * act_size]
    act3 = scenes[2 * act_size :]

    def _act_summary(act_scenes: List[SceneData], act_label: str) -> str:
        if not act_scenes:
            return f"- {act_label}: No scenes identified"
        start = act_scenes[0]
        end = act_scenes[-1]
        dominant_locations = _top_locations(act_scenes)
        return (
            f"- {act_label}: Scenes {start.scene_id}-{end.scene_id}; key locations {dominant_locations};"
            f" opener {start.heading}; closer {end.heading}"
        )

    content = "\n".join(
        [
            f"Structural beats approximation for {source_name}:",
            _act_summary(act1, "Act I"),
            _act_summary(act2, "Act II"),
            _act_summary(act3, "Act III"),
        ]
    )

    metadata = {
        "source": source_name,
        "document_type": "screenplay_structure_analysis",
        "citation_label": f"{source_name} | Structure overview",
    }
    return Document(page_content=content, metadata=metadata)


def _top_locations(scenes: Iterable[SceneData], top_n: int = 3) -> str:
    counter: Dict[str, int] = {}
    for scene in scenes:
        if scene.location:
            counter[scene.location] = counter.get(scene.location, 0) + 1
    if not counter:
        return "Unknown"
    ranked = sorted(counter.items(), key=lambda item: item[1], reverse=True)[:top_n]
    return ", ".join(location for location, _ in ranked)
