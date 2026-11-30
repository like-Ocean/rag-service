"""Render a PNG matrix from one or more eval_chunking JSON reports."""

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def load_results(paths: list[Path]) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        results.update({key: value for key, value in report.items() if key != "metadata"})
    if not results:
        raise ValueError("No chunking strategy results found in the input reports")
    return results


def _cell_color(score: float) -> tuple[int, int, int]:
    score = max(0.0, min(1.0, score))
    return (
        int(255 - 45 * score),
        int(231 - 10 * (1 - score)),
        int(219 - 49 * score),
    )


def render_matrix(results: dict[str, dict[str, Any]], output: Path) -> None:
    parsed: list[tuple[str, int, dict[str, Any]]] = []
    for key, value in results.items():
        strategy, size_text = key.rsplit("@", 1)
        parsed.append((strategy, int(size_text), value))
    strategies = sorted({strategy for strategy, _size, _value in parsed})
    sizes = sorted({size for _strategy, size, _value in parsed})

    label_width = 250
    cell_width = 240
    row_height = 72
    header_height = 90
    margin = 36
    width = margin * 2 + label_width + cell_width * len(sizes)
    height = margin * 2 + header_height + row_height * len(strategies)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    small_font = ImageFont.load_default(size=13)

    draw.text((margin, margin), "Chunking benchmark: Recall / evidence / complete", fill="#172554", font=font)
    draw.text(
        (margin, margin + 28),
        "Cell color represents complete evidence hit rate; metrics use top-k from the run.",
        fill="#475569",
        font=small_font,
    )

    grid_top = margin + header_height
    draw.text((margin, grid_top - 31), "Strategy", fill="#334155", font=small_font)
    for column, size in enumerate(sizes):
        x = margin + label_width + column * cell_width
        draw.text((x + 8, grid_top - 31), f"{size} approximate tokens", fill="#334155", font=small_font)

    lookup = {(strategy, size): value for strategy, size, value in parsed}
    for row, strategy in enumerate(strategies):
        y = grid_top + row * row_height
        draw.text((margin, y + 20), strategy, fill="#0f172a", font=small_font)
        for column, size in enumerate(sizes):
            x = margin + label_width + column * cell_width
            result = lookup.get((strategy, size))
            rect = (x, y + 4, x + cell_width - 8, y + row_height - 4)
            if result is None:
                draw.rectangle(rect, fill="#f1f5f9", outline="#cbd5e1")
                draw.text((x + 8, y + 22), "not run", fill="#64748b", font=small_font)
                continue
            complete = float(result.get("complete_evidence_hit_rate_at_k", 0.0))
            draw.rectangle(rect, fill=_cell_color(complete), outline="#94a3b8")
            recall = float(result.get("recall_at_k", 0.0))
            facts = float(result.get("required_fact_coverage_at_k", 0.0))
            count = int(result.get("chunks", 0))
            draw.text(
                (x + 8, y + 12),
                f"Recall {recall:.3f}  Facts {facts:.3f}",
                fill="#0f172a",
                font=small_font,
            )
            draw.text(
                (x + 8, y + 38),
                f"Complete {complete:.3f}  Chunks {count}",
                fill="#0f172a",
                font=small_font,
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render_matrix(load_results(args.inputs), args.output)
    print(f"Rendered {args.output}")


if __name__ == "__main__":
    main()
