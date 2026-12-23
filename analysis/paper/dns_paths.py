"""Figure 4, prediction-error paths in Square-teleport over online steps 9,001–10,000."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from analysis.paper.figures import _panel_paths, _window
from analysis.paper.oracle import _oracle, _run, _setup
from env.pusht.pusht_env import MARKER_COLOR, marker_box

SIZE = 84  # panel width in points
HEIGHT = 218
INK = HexColor("#22262b")


def _ramp(*colors):
    stops = [tuple(bytes.fromhex(color)) for color in colors]
    for j in range(256):
        p = j / 255 * 3
        i = min(2, int(p))
        yield tuple(round(a * (1 - p + i) + b * (p - i)) for a, b in zip(stops[i], stops[i + 1]))


def _panel(agent, square):
    scale = 4
    image = Image.new("RGB", (512 * scale, 512 * scale), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((7 * scale, 7 * scale, 504 * scale, 504 * scale), outline="#555555", width=17)
    marker = marker_box(_setup("square_teleport")["teleport"]["marker"])
    draw.rectangle(tuple(scale * v for v in marker.bounds), fill=MARKER_COLOR)
    for path, points, colors in (
        (agent, 0.30, list(_ramp("84b9f3", "338ced", "1b64be", "0e3d7e"))),
        (square, 1.0, list(_ramp("f8ac80", "f47230", "c44a0e", "7a2804"))),
    ):
        width = round(points * scale * 512 / SIZE)
        r = width / 2
        for j, (a, b, x, y) in enumerate(path.reshape(-1, 4).tolist()):
            if (a, b) == (x, y):
                continue
            color = colors[min(255, int(256 * j / max(1, len(path) - 1)))]
            u, v = x * scale, y * scale
            draw.line((a * scale, b * scale, u, v), fill=color, width=width)
            draw.ellipse((u - r, v - r, u + r, v + r), fill=color)
    return image.resize((700, 700), Image.Resampling.LANCZOS)


def _label(pdf, x, y, text, size=8, bold=False):
    pdf.setFillColor(INK)
    pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    pdf.drawCentredString(x, y, text)


def _legend(pdf):
    for x, name, color, width in ((73, "agent", "#1b64be", 1), (121, "square", "#c44a0e", 1.8),
                                  (173, "teleport marker", "#00a03c", 0)):
        if width:
            pdf.setStrokeColor(HexColor(color))
            pdf.setLineWidth(width)
            pdf.line(x, HEIGHT - 5.5, x + 12, HEIGHT - 5.5)
        else:
            pdf.setFillColor(HexColor(color))
            pdf.rect(x, HEIGHT - 8, 5, 5, fill=True, stroke=False)
        pdf.setFont("Helvetica", 8)
        pdf.setFillColor(INK)
        pdf.drawString(x + (16 if width else 9), HEIGHT - 8.3, name)


def _draw(pdf, groups, oracle):
    pdf.setTitle("Prediction-error exploration on Square-Teleport")
    pdf.setAuthor("cv-curiosity")
    _legend(pdf)
    data = {}
    for row, (arm, group) in enumerate(groups.items()):
        bottom = HEIGHT - 24 - row * 98 - SIZE
        pdf.saveState()
        pdf.translate(10, bottom + SIZE / 2)
        pdf.rotate(90)
        _label(pdf, 0, 0, arm, 9, True)
        pdf.restoreState()
        panels = []
        for seed in range(3):
            run = _run(group, "prederror", "square_teleport", seed, dns=arm == "DNS")
            window = _window(run)
            agent, (square,), contact, jumps = _panel_paths(window, n=1, teleport=True)
            panel = {"seed": seed, "contact_percent": 100 * contact, "teleports": jumps}
            if oracle:
                panel["oracle"] = _oracle(run, "square_teleport", 10000)
            panels.append(panel)
            x = 22 + 97 * seed
            if row == 0:
                _label(pdf, x + SIZE / 2, HEIGHT - 20, f"Seed {seed}", 8.5)
            pdf.drawImage(ImageReader(_panel(agent, square)), x, bottom, SIZE, SIZE)
            u, v = window["states"][-1, -1, 2:4].tolist()
            pdf.setFillColor(HexColor("#7a2804"))
            pdf.setStrokeColor(HexColor("#ffffff"))
            pdf.setLineWidth(0.5)
            pdf.circle(x + SIZE * u / 512, bottom + SIZE - SIZE * v / 512, 1.85, fill=1)
            _label(pdf, x + SIZE / 2, bottom - 8, f"Contact {100 * contact:.1f}%")
        data[arm] = {"panels": panels,
                     "mean_contact_percent": sum(p["contact_percent"] for p in panels) / 3}
        if oracle:
            solved = sum(p["oracle"]["solved"] for p in panels)
            data[arm]["mean_oracle_percent"] = 100 * solved / 450
    return data


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cem", type=Path, help="group with the original CEM runs")
    parser.add_argument("dns", type=Path, help="group with DNS exploration")
    parser.add_argument("--oracle", action="store_true", help="also recount 10k oracle successes")
    parser.add_argument("--out", type=Path, default=Path("results/paper-figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / "dns-prediction-error-paths"
    pdf = canvas.Canvas(str(stem.with_suffix(".pdf")), pagesize=(302, HEIGHT), invariant=True)
    data = _draw(pdf, {"CEM": args.cem, "DNS": args.dns}, args.oracle)
    pdf.save()
    stem.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    _main()
