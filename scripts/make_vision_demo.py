"""Create synthetic ranking fixtures. No real photos, identities or accuracy claims."""

import json
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1] / "data" / "vision-demo"
COLORS = {"남색": "#253b61", "검정": "#26262b"}
MOTIFS = ("금색 원 장식", "빨간 대각선 띠", "흰색 마름모 두 개", "하늘색 세로 줄무늬")
DESIGNS = [(color, motif) for color in COLORS for motif in MOTIFS]


def fixture(color: str, motif: str, *, query: bool) -> Image.Image:
    card = Image.new("RGBA", (320, 208))
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle((1, 1, 318, 206), radius=20, fill=COLORS[color])
    draw.rounded_rectangle((9, 9, 310, 198), radius=14, outline="#888990", width=2)
    for y in (47, 80):
        draw.line([(12, y), (134, y), (154, y + 9), (308, y + 9)], "#0e1421", 6)
    if motif == MOTIFS[0]:
        draw.ellipse((208, 110, 276, 178), fill="#eab647")
    elif motif == MOTIFS[1]:
        draw.polygon([(34, 197), (150, 96), (195, 96), (79, 197)], "#dc3c46")
    elif motif == MOTIFS[2]:
        for x in (121, 199):
            draw.polygon([(x, 109), (x + 31, 145), (x, 181), (x - 31, 145)], "white")
    else:
        for x in range(26, 300, 38):
            draw.rectangle((x, 99, x + 11, 191), fill="#8fdcf5")

    if query:
        card = card.resize((274, 178)).rotate(-16, Image.Resampling.BICUBIC, expand=True)
    canvas = Image.new("RGB", (400, 340), "#ded9cf" if query else "#fbfbfb")
    canvas.paste(card, (55, 24) if query else (40, 66), card)
    return canvas


def main() -> None:
    for folder in ("queries", "candidates"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)

    candidates, queries = [], []
    for index, (color, motif) in enumerate(DESIGNS, start=1):
        path = f"candidates/c{index}.png"
        fixture(color, motif, query=False).save(ROOT / path)
        candidates.append(
            {
                "itemId": f"c{index}",
                "imagePath": path,
                "title": "카드지갑",
                "attributes": {"color": color},
                "visualText": f"{color} 카드지갑, {motif}",
            }
        )

    order = list(range(len(DESIGNS)))
    rng = Random(42)
    while any(i == j for i, j in enumerate(order)):
        rng.shuffle(order)
    for number, index in enumerate(order, start=1):
        color, motif = DESIGNS[index]
        name = f"q{number:02d}"
        path = f"queries/{name}.png"
        fixture(color, motif, query=True).save(ROOT / path)
        search = {"searchId": name, "title": "카드지갑", "imagePath": path}
        if number % 2:
            search["attributes"] = {"color": color}
        queries.append(
            {
                "search": search,
                "positiveIds": [candidates[index]["itemId"]],
                "imageType": "ACTUAL",
                "consent": True,
                "redacted": True,
            }
        )

    for name, index in (("q09", 1), ("q10", 6)):
        color, motif = DESIGNS[index]
        queries.append(
            {
                "search": {
                    "searchId": name,
                    "title": "카드지갑",
                    "description": motif,
                    "attributes": {"color": color},
                },
                "positiveIds": [candidates[index]["itemId"]],
            }
        )
    queries.append({"search": {"searchId": "q11", "title": "초록색 장우산"}, "positiveIds": []})
    dataset = ROOT / "dataset.json"
    dataset.write_text(
        json.dumps({"candidates": candidates, "queries": queries}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(dataset)


if __name__ == "__main__":
    main()
