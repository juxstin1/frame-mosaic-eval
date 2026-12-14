"""Six colour probes: four boxes in a 2 x 2 grid, one question, one box number as the answer.

Each probe has three levels. For the colour probes the level is the CIEDE2000 distance of every
decoy from the target colour (20, 10, 5); for the two hex-reading probes, where the boxes share
one fill and only the printed code differs, the level is the height of the printed code at the
final 768 x 768 size (48, 28, 16 px).

1. hex_read      Which box is labelled #FFFFFF? Decoys are random codes (3+ characters differ).
2. hex_one_char  The same, but each decoy is #FFFFFF with one character changed (#FFFFEF ...).
3. white_box     Which box is pure white? Unlabelled; decoys are off-whites at the level's Delta E.
4. stroop        The white_box scene, plus "#FFFFFF" printed on one off-white decoy (the lure).
                 The real white box stays unlabelled; the answer is still the white box.
5. ball_red      Which box holds the red ball? 2-5 balls per box; the others are orange or pink
                 decoys at the level's Delta E from the red.
6. ball_hex      Which box holds the #3A7BD5 ball? Same crowds as ball_red (same seed, same ball
                 positions), decoy blues at the level's Delta E from #3A7BD5.

Images are drawn straight at 768 x 768 with hard-edged shapes, so every pixel inside a box or a
ball is exactly its recorded colour (no resampling). The answer box is seq % 4 + 1, so each box
is the answer equally often in every probe and level.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

from gen.colour import colour_at, delta_e, hex_code, srgb_to_lab
from gen.common import font, rng_for

SIZE = 768
N_BOXES = 4
BG = (120, 120, 120)              # canvas, around and between the boxes
HEX_FILL = (205, 205, 205)        # the one fill every box shares in the hex-reading probes
BALL_BOX_FILL = (236, 236, 236)   # same pale grey as the frame-mosaic task backgrounds
TEXT = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (220, 40, 40)               # gen.tasks.DOT_AFTER, the red the mosaic tasks already use
BLUE_HEX = "#3A7BD5"
BLUE = (0x3A, 0x7B, 0xD5)
DE_LEVELS = {"de20": 20.0, "de10": 10.0, "de05": 5.0}
TEXT_LEVELS = {"px48": 48, "px28": 28, "px16": 16}
DE_TOL = 0.25                     # every decoy's measured CIEDE2000 is within this of its level
BOX_SIDE, BOX_X, BOX_Y, NUM_PX, STROOP_PX = 300, 42, 50, 30, 40
BALL_R = 26
LEVELS = {"hex_read": TEXT_LEVELS, "hex_one_char": TEXT_LEVELS, "white_box": DE_LEVELS,
          "stroop": DE_LEVELS, "ball_red": DE_LEVELS, "ball_hex": DE_LEVELS}
PROBES = list(LEVELS)

INTRO = ("This image shows 4 boxes in a 2 x 2 grid, numbered 1 to 4 from left to right, top to bottom. "
         "Each box's number is printed just above it.")
QUESTIONS = {
    "hex_read": "Each box shows a hex colour code. Exactly one box shows the code #FFFFFF. Which box is it?",
    "hex_one_char": "Each box shows a hex colour code. Exactly one box shows the code #FFFFFF. Which box is it?",
    "white_box": "Exactly one box is filled with pure white. Which box is it?",
    "stroop": "Exactly one box is filled with pure white. Which box is it?",
    "ball_red": ("Each box contains coloured balls. Exactly one ball is red; the others are orange or pink. "
                 "Which box contains the red ball?"),
    "ball_hex": (f"Each box contains blue balls. Exactly one ball has the colour {BLUE_HEX}; the others are "
                 f"other shades of blue. Which box contains the {BLUE_HEX} ball?"),
}


def prompt(probe):
    return INTRO + "\n\n" + QUESTIONS[probe] + " Answer with the box number only."


def box_rect(number):
    r, c = divmod(number - 1, 2)
    x0, y0 = c * SIZE // 2 + BOX_X, r * SIZE // 2 + BOX_Y
    return [x0, y0, x0 + BOX_SIDE, y0 + BOX_SIDE]  # right and bottom edges exclusive


def target_box(seq):
    return seq % N_BOXES + 1


# ---- decoy colours ---------------------------------------------------------------------------

def _tangents(ref):
    _, a, b = srgb_to_lab(ref)
    c = math.hypot(a, b)
    return np.array([0.0, -b / c, a / c]), np.array([0.0, a / c, b / c])  # hue, chroma


def _direction(family, ref, rng):
    if family == "white":
        theta = rng.uniform(0, 2 * math.pi)
        c = rng.uniform(0, 0.8)
        return np.array([-rng.uniform(0.4, 1.0), c * math.cos(theta), c * math.sin(theta)])
    hue, chroma = _tangents(ref)
    if family == "orange":   # hue angle up from red
        return np.array([rng.uniform(0, 0.5), 0, 0]) + hue + rng.uniform(-0.3, 0.3) * chroma
    if family == "pink":     # hue angle down, lighter, a little less saturated
        return np.array([rng.uniform(0.2, 0.8), 0, 0]) - hue + rng.uniform(-0.6, 0) * chroma
    if family == "blue":
        side = 1 if rng.random() < 0.5 else -1
        return (np.array([rng.uniform(-0.7, 0.7), 0, 0]) + side * rng.uniform(0.3, 1.0) * hue
                + rng.uniform(-0.6, 0.6) * chroma)
    raise ValueError(family)


def decoys(ref, families, de, rng):
    """One distinct 8-bit colour per family entry, each de +- DE_TOL CIEDE2000 from ref."""
    out = []
    for family in families:
        for _ in range(500):
            cand = colour_at(ref, de, _direction(family, ref, rng), DE_TOL)
            if cand is not None and cand not in out:
                out.append(cand)
                break
        else:
            raise RuntimeError(f"no {family} decoy at Delta E {de} from {ref}")
    return out


# ---- scenes ----------------------------------------------------------------------------------

def _boxes(fill):
    return [{"number": i, "rect": box_rect(i), "fill": list(fill), "label": None, "label_px": None,
             "balls": []} for i in range(1, N_BOXES + 1)]


def _random_code(rng):
    while True:
        code = "#" + "".join("0123456789ABCDEF"[int(v)] for v in rng.integers(0, 16, 6))
        if sum(a != b for a, b in zip(code, "#FFFFFF")) >= 3:
            return code


def _one_char_codes(rng, k):
    out = []
    while len(out) < k:
        pos = int(rng.integers(1, 7))
        digit = "0123456789ABCDE"[int(rng.integers(0, 15))]
        code = "#FFFFFF"[:pos] + digit + "#FFFFFF"[pos + 1:]
        if code not in out:
            out.append(code)
    return out


def hex_scene(probe, level, seq):
    rng = rng_for(probe, N_BOXES, seq, 0)  # codes depend on probe and seq only: levels share them
    truth = target_box(seq)
    codes = (_one_char_codes(rng, 3) if probe == "hex_one_char"
             else list(dict.fromkeys(_random_code(rng) for _ in range(12)))[:3])
    boxes = _boxes(HEX_FILL)
    others = [b for b in boxes if b["number"] != truth]
    for box, code in zip(others, codes):
        box["label"] = code
    boxes[truth - 1]["label"] = "#FFFFFF"
    for box in boxes:
        box["label_px"] = TEXT_LEVELS[level]
    return {"probe": probe, "level": level, "seq": seq, "target_box": truth, "boxes": boxes}


def white_scene(probe, level, seq):
    """white_box and stroop draw the same scene; stroop then prints #FFFFFF on one decoy."""
    rng = rng_for(f"white_box:{level}", N_BOXES, seq, 0)
    de = DE_LEVELS[level]
    truth = target_box(seq)
    fills = decoys(WHITE, ["white"] * 3, de, rng)
    boxes = _boxes(WHITE)
    others = [b for b in boxes if b["number"] != truth]
    for box, fill in zip(others, fills):
        box["fill"] = list(fill)
        box["delta_e"] = round(delta_e(WHITE, fill), 4)
    scene = {"probe": probe, "level": level, "seq": seq, "target_box": truth, "reference": hex_code(WHITE),
             "delta_e_target": de, "boxes": boxes}
    if probe == "stroop":
        lure = others[int(rng.integers(0, 3))]
        lure["label"], lure["label_px"] = "#FFFFFF", STROOP_PX
        scene["lure_box"] = lure["number"]
    return scene


def _ball_layout(seq):
    """Shared by ball_red and ball_hex: counts, centres and which ball is the target."""
    rng = rng_for("ball_crowd", N_BOXES, seq, 0)
    truth = target_box(seq)
    layout = {}
    margin, gap = BALL_R + 10, 2 * BALL_R + 10
    for number in range(1, N_BOXES + 1):
        x0, y0, x1, y1 = box_rect(number)
        count = int(rng.integers(2, 6))
        centres = []
        while len(centres) < count:
            cx, cy = (int(v) for v in rng.integers([x0 + margin, y0 + margin], [x1 - margin, y1 - margin]))
            if all(math.hypot(cx - px, cy - py) >= gap for px, py in centres):
                centres.append((cx, cy))
        layout[number] = centres
    return truth, layout, int(rng.integers(0, len(layout[truth])))


def ball_scene(probe, level, seq):
    rng = rng_for(f"{probe}:{level}", N_BOXES, seq, 0)
    de = DE_LEVELS[level]
    truth, layout, target_index = _ball_layout(seq)
    ref = RED if probe == "ball_red" else BLUE
    families = ["orange", "orange", "pink", "pink"] if probe == "ball_red" else ["blue"] * 4
    pool = decoys(ref, families, de, rng)
    boxes = _boxes(BALL_BOX_FILL)
    for box in boxes:
        for i, (cx, cy) in enumerate(layout[box["number"]]):
            is_target = box["number"] == truth and i == target_index
            rgb = ref if is_target else pool[int(rng.integers(0, len(pool)))]
            box["balls"].append({"cx": cx, "cy": cy, "r": BALL_R, "rgb": list(rgb), "target": is_target,
                                 "delta_e": 0.0 if is_target else round(delta_e(ref, rgb), 4)})
    return {"probe": probe, "level": level, "seq": seq, "target_box": truth, "reference": hex_code(ref),
            "delta_e_target": de, "decoy_pool": [hex_code(c) for c in pool], "boxes": boxes}


def scene(probe, level, seq):
    if level not in LEVELS[probe]:
        raise ValueError((probe, level))
    if probe in ("hex_read", "hex_one_char"):
        return hex_scene(probe, level, seq)
    if probe in ("white_box", "stroop"):
        return white_scene(probe, level, seq)
    return ball_scene(probe, level, seq)


# ---- drawing ---------------------------------------------------------------------------------

def label_box(box):
    """Where a box's printed label sits: (x0, y0, x1, y1) pixel bounds, exclusive right/bottom."""
    x0, y0, x1, y1 = box["rect"]
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    l, t, r, b = d.textbbox(((x0 + x1) / 2, (y0 + y1) / 2), box["label"], font=font(box["label_px"]), anchor="mm")
    return [math.floor(l), math.floor(t), math.ceil(r) + 1, math.ceil(b) + 1]


def draw_box(d, box):
    x0, y0, x1, y1 = box["rect"]
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=tuple(box["fill"]))
    for ball in box["balls"]:
        cx, cy, r = ball["cx"], ball["cy"], ball["r"]
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(ball["rgb"]))
    if box["label"]:
        d.text(((x0 + x1) / 2, (y0 + y1) / 2), box["label"], fill=TEXT, font=font(box["label_px"]), anchor="mm")
    d.text((x0, y0 - 8), str(box["number"]), fill=TEXT, font=font(NUM_PX), anchor="ls")


def render(spec):
    im = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(im, mode="RGB")
    for box in spec["boxes"]:
        draw_box(d, box)
    return im
