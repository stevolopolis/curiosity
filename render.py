"""Render 10 saved held-out segments per environment, stratified over curriculum stages.

Replay exactly as online.stream.probe_segments: float32 start/actions, seed 0, original
dynamics and 10 Hz control. Hide the fixed reference in the display.
Save individual GIFs and five ten-sample overviews.
No learned model, training run, or goal-pair trajectories are used.
"""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json, hashlib, html, zipfile, argparse, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
from omegaconf import OmegaConf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="Directory for the GIFs, gallery and manifest")
parser.add_argument(
    "--repo",
    type=Path,
    default=Path(__file__).resolve().parents[1],
    help="Source checkout; required when running the exported render.py",
)
args = parser.parse_args()
REPO = args.repo.resolve()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
if Path(__file__).resolve() != OUT / "render.py":
    (OUT / "render.py").write_text(Path(__file__).read_text())
SOURCE_COMMIT = subprocess.check_output(
    ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
).strip()
sys.path.insert(0, str(REPO))
from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import stage_world, EPISODE_SEED

ENVIRONMENTS = {
    "square": "Square",
    "square_circle": "Square + circle",
    "square_circle_kick": "Square + circle (random kicks)",
    "square_growing": "Growing square",
    "square_circle_triangle": "Square + circle becoming triangle",
}
font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"


def font(size, bold=False):
    return ImageFont.truetype(
        str(font_dir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size
    )


def replay(world, segment):
    observation, state = world.prepare(EPISODE_SEED, np.asarray(segment["start"], np.float32))
    frames, states = [observation["visual"]], [np.asarray(state).copy()]
    contacts, kicks = [False], [False]
    for action in np.asarray(segment["actions"], np.float32):
        observation, _, _, info = world.step(action)
        frames.append(observation["visual"])
        states.append(np.asarray(info["state"]).copy())
        contacts.append(bool(any(info["agent_contacts"])))
        kicks.append(bool(np.any(np.asarray(info["kicks"])[:, 1] > 0)))
    return frames, np.asarray(states), contacts, kicks


def save_gif(frames, path, durations):
    quantized = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for im in frames]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        disposal=2,
        optimize=False,
    )
    with Image.open(path) as check:
        total = 0
        for i in range(check.n_frames):
            check.seek(i)
            total += check.info["duration"]
        assert total == sum(durations), (path, total)
        assert check.size == frames[0].size


def endpoint(canvas, frame, xy, size, label, color):
    x, y = xy
    d = ImageDraw.Draw(canvas)
    d.text((x, y), label, font=font(14, True), fill=color)
    picture = Image.fromarray(frame).resize((size, size), Image.Resampling.NEAREST)
    canvas.paste(picture, (x, y + 24))
    d.rectangle((x, y + 24, x + size - 1, y + 24 + size - 1), outline=color, width=3)


def individual(frame, start, stop, title, label, t, contact, kick):
    canvas = Image.new("RGB", (736, 360), "white")
    d = ImageDraw.Draw(canvas)
    d.text((12, 10), title, font=font(17, True), fill="#152231")
    d.text((12, 36), label, font=font(15), fill="#465362")
    endpoint(canvas, start, (12, 64), 224, "START | 0.0 s", "#1769c2")
    endpoint(canvas, frame, (256, 64), 224, f"MOTION | {t:.1f} s", "#465362")
    endpoint(canvas, stop, (500, 64), 224, "STOP | 2.5 s", "#c83232")
    status = "KICK" if kick else "contact" if contact else "no contact"
    d.text(
        (12, 328),
        f"{status} | 1x speed | Stop is the observed endpoint, not an assigned goal",
        font=font(14),
        fill="#aa3b08" if kick else "#465362",
    )
    return canvas


def tile(frame, start, stop, sample, stage, source, contact, kick):
    canvas = Image.new("RGB", (256, 444), "white")
    d = ImageDraw.Draw(canvas)
    d.text((10, 7), f"Sample {sample:02d}  |  stage {stage}", font=font(15, True), fill="#152231")
    d.text((10, 29), f"held-out index {source}", font=font(13), fill="#64717f")
    canvas.paste(Image.fromarray(frame), (16, 52))
    status = "KICK" if kick else "agent-object contact" if contact else "no contact"
    d.text((10, 282), status, font=font(13), fill="#aa3b08" if kick else "#64717f")
    endpoint(canvas, start, (16, 307), 104, "START 0.0 s", "#1769c2")
    endpoint(canvas, stop, (136, 307), 104, "STOP 2.5 s", "#c83232")
    d.rectangle((0, 0, 255, 443), outline="#e3e8ed")
    return canvas


manifest = {
    "repo": str(REPO),
    "commit": SOURCE_COMMIT,
    "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "fixed_reference_visible": False,
    "selection_seed": 20261205,
    "selection": "Uniform random without replacement within each stage; "
    "10 total per environment, round-robin stages.",
    "source_split": "heldout.segments (prediction-loss evaluation), "
    "not goals.eval (planning success)",
    "replay_seed": EPISODE_SEED,
    "fps": 10,
    "duration_note": "25 actions = 2.5 simulated seconds. GIF holds first frame 0.4 s "
    "and final frame 0.6 s; total loop 3.4 s.",
    "legend": "Blue border/label: start; red border/label: observed stop. "
    "Blue disk: agent; gray: movable objects. No goal is assigned to these clips.",
    "endpoint_panels": {"start_frame": 0, "stop_frame": 25, "persistent": True},
    "environments": {},
    "files": [],
}
gallery = []
reference_changed_any_frame = False
for env_index, (name, title) in enumerate(ENVIRONMENTS.items()):
    cfg_path = REPO / "conf/online/environment" / f"{name}.yaml"
    cfg = OmegaConf.load(cfg_path)
    source = cfg_path.parent / cfg.heldout
    stages = json.loads(source.read_text())["stages"]
    stage_count = len(stages)
    rng = np.random.default_rng(20261205 + env_index)
    indices = {
        stage: iter(rng.permutation(len(record["segments"])).tolist())
        for stage, record in enumerate(stages)
    }
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    world = PushTWrapper(with_velocity=True, goal_color="White")
    reference_world = PushTWrapper(with_velocity=True)
    assert world.render_size == 224
    clips = []
    records = []
    for i in range(10):
        stage = i % stage_count
        source_index = next(indices[stage])
        world_info = stage_world(cfg, stage)
        world.update_env(world_info)
        reference_world.update_env(world_info)
        segment = stages[stage]["segments"][source_index]
        frames, states, contacts, kicks = replay(world, segment)
        repeat, repeat_states, repeat_contacts, repeat_kicks = replay(world, segment)
        ref_frames, ref_states, ref_contacts, ref_kicks = replay(reference_world, segment)
        assert np.array_equal(states, ref_states)
        assert contacts == ref_contacts and kicks == ref_kicks
        reference_changed_any_frame |= any(
            not np.array_equal(a, b) for a, b in zip(frames, ref_frames)
        )
        assert np.array_equal(states, repeat_states)
        assert all(np.array_equal(a, b) for a, b in zip(frames, repeat))
        assert contacts == repeat_contacts and kicks == repeat_kicks
        assert len(frames) == 26 and world.control_hz == 10
        assert np.isfinite(states).all()
        durations = [400] + [100] * 24 + [600]
        label = f"Sample {i+1:02d} | stage {stage} | held-out index {source_index}"
        rendered = [
            individual(frame, frames[0], frames[-1], title, label, k / 10, contacts[k], kicks[k])
            for k, frame in enumerate(frames)
        ]
        path = dest / f"sample_{i+1:02d}.gif"
        save_gif(rendered, path, durations)
        record = {
            "sample": i + 1,
            "stage": stage,
            "source_index": source_index,
            "file": str(path.relative_to(OUT)),
            "contact_steps": sum(contacts),
            "kick_steps": sum(kicks),
            "replay_exact_repeat": True,
            "reference_hiding_preserves_states": True,
            "state_sha256": hashlib.sha256(states.tobytes()).hexdigest(),
            "objects": world_info["objects"],
        }
        records.append(record)
        clips.append((frames, contacts, kicks, record))
        manifest["files"].append(record["file"])
    overview = []
    for f in range(26):
        canvas = Image.new("RGB", (1280, 966), "#f4f7fa")
        d = ImageDraw.Draw(canvas)
        d.text((16, 9), title + " — 10 held-out motion clips", font=font(23, True), fill="#152231")
        d.text(
            (16, 42),
            f"Blue border = start | red border = stop | no assigned goal | t = {f/10:.1f} s",
            font=font(16),
            fill="#465362",
        )
        for i, (frames, contacts, kicks, record) in enumerate(clips):
            canvas.paste(
                tile(
                    frames[f], frames[0], frames[-1], i + 1, record["stage"],
                    record["source_index"], contacts[f], kicks[f]
                ),
                ((i % 5) * 256, 78 + (i // 5) * 444),
            )
        overview.append(canvas)
    grid = OUT / f"{name}_overview.gif"
    save_gif(overview, grid, durations)
    overview[12].save(OUT / f"{name}_preview.png")
    manifest["files"] += [grid.name, f"{name}_preview.png"]
    manifest["environments"][name] = {
        "title": title,
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "samples": records,
    }
    figures = "".join(
        f'<figure><a href="{r["file"]}"><img loading="lazy" src="{r["file"]}" '
        f'alt="{html.escape(title)} sample {r["sample"]}"></a>'
        f'<figcaption>Stage {r["stage"]} · source index {r["source_index"]}</figcaption></figure>'
        for r in records
    )
    gallery.append(
        f'<section id="{name}"><h2>{html.escape(title)}</h2>'
        f'<img class="overview" loading="lazy" src="{grid.name}" alt="Ten clips">'
        '<details><summary>Open all 10 individual GIFs</summary>'
        f'<div class="clips">{figures}</div></details></section>'
    )
    print(
        name,
        "10 GIFs; stages",
        [r["stage"] for r in records],
        "total contact steps",
        sum(r["contact_steps"] for r in records),
        "kick steps",
        sum(r["kick_steps"] for r in records),
        flush=True,
    )
    world.close()
    reference_world.close()
nav = " · ".join(
    f'<a href="#{name}">{html.escape(title)}</a>' for name, title in ENVIRONMENTS.items()
)
page = (
    """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Held-out motion samples</title><style>
body{font:16px system-ui,sans-serif;margin:30px auto;max-width:1400px;padding:0 20px;
color:#152231;background:#f4f7fa}p{line-height:1.6;max-width:1000px}a{color:#246999}
section{margin:40px 0}.overview{width:100%;border-radius:10px}
.clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}
figure{margin:12px 0;background:white;padding:10px;border-radius:10px}figure img{width:100%}
summary{cursor:pointer;padding:18px 0;font-weight:600}figcaption{color:#526170;font-size:14px}
</style><h1>Held-out motion samples</h1><p>
50 original held-out action sequences: 10 per environment, sampled across all curriculum stages.
These are prediction-loss evaluation clips, not trained-policy rollouts or planning-success tasks.
Stages are fixed within each clip.</p><p>Blue borders and labels mark the start state;
red borders and labels mark the observed stop state. Both stay visible during motion.
The blue disk is the agent; gray shapes are movable objects.
The fixed reference marker is hidden. These clips have no assigned goal:
they replay saved actions from a saved start state. Each clip contains 2.5 seconds of motion
at real speed, with short holds at the endpoints. Source indices are zero-based.
The circle becomes a triangle in the final environment.</p><nav>"""
    + nav
    + "</nav>"
    + "".join(gallery)
    + '<p><a href="manifest.json">Source indices and replay verification</a> · '
    '<a href="heldout_samples.zip">Download all 50 GIFs and overviews</a></p></html>'
)
assert reference_changed_any_frame, "Reference-hiding check must change at least one image"
(OUT / "index.html").write_text(page)
manifest["files"] += ["render.py", "index.html", "manifest.json", "heldout_samples.zip"]
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
with zipfile.ZipFile(OUT / "heldout_samples.zip", "w", zipfile.ZIP_DEFLATED) as archive:
    for relative in manifest["files"]:
        if relative != "heldout_samples.zip":
            archive.write(OUT / relative, relative)
assert len(list(OUT.glob("*/sample_*.gif"))) == 50
print("DONE: 50 individual GIFs, 5 overviews, gallery, manifest, ZIP", flush=True)
