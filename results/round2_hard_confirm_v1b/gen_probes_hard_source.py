"""Hard colour probes: nine boxes in a 3 x 3 grid, one question, one box number as the answer.

The first colour-probe arm (gen/probes.py) put every Claude model at or near 100%: its hardest
levels (16 px text, CIEDE2000 5) were still easy, "pure white" could be found as the brightest
box, and in the ball crowds the target was the only ball of its colour. This arm keeps the format
(drawn straight at 768 x 768, numbers above the boxes, one integer answer) and changes four things:

- Nine boxes instead of four, so a guess is right 1 time in 9.
- Each probe is a ladder that runs on past the point where we expect models to fail.
- The target colour is a different random colour in every scene, given only as a hex code, and it
  is a random member of a cloud of similar colours (see colour_cloud). There is no extreme or
  central colour to pick and no odd one out: every colour in a scene appears exactly once.
- The hex codes to read differ from the target by one look-alike character (8/B, 0/D, E/F ...).

Probes (level names: pxNN is text height in pixels; deNN is the colour gap in CIEDE2000, with
de005 = 0.5; STAGE_LEVELS lists each ladder):

1. hex_lookalike    Which box shows code #T? Decoys are #T with one character swapped for a
                    look-alike. Level: printed text height.
2. fill_hex         Which box is filled with #T? Nine fills from one colour cloud. Level: the
                    smallest gap between any two fills; the target's nearest neighbour is within
                    NEAR_MAX times that gap, so every level has a real near-miss.
3. fill_hex_stroop  The fill_hex scene with every box labelled with a hex code that is not its
                    own fill; one decoy is labelled #T (the lure).
4. ball_hex         Which box holds the #T ball? 1-3 balls per box, every ball a different colour
                    from one cloud. Level: smallest gap between any two balls.
5. white_jnd        Which box is pure white? Eight off-whites, each exactly the level's gap from
                    white. A detection threshold: no hex knowledge needed.

Every pixel inside a box or ball is exactly its recorded colour. The answer box is seq % 9 + 1.
"""
import itertools
import math

import numpy as np
from PIL import Image, ImageDraw

from gen.colour import ciede2000_many, delta_e, hex_code, lab_to_srgb, srgb_to_lab
from gen.common import font, rng_for

SIZE = 768
GRID = 3
N_BOXES = GRID * GRID
CELL = SIZE // GRID
BOX_SIDE, BOX_X, BOX_Y, NUM_PX = 196, 30, 44, 24
BG = (120, 120, 120)
HEX_FILL = (205, 205, 205)
BALL_BOX_FILL = (236, 236, 236)
TEXT, WHITE = (0, 0, 0), (255, 255, 255)
STROOP_PX = 20
BALL_R = 14
DE_TOL = 0.05        # white_jnd decoys: measured CIEDE2000 within this of the level
NEAR_MAX = 1.5       # cloud scenes: the target's nearest neighbour is at most this x the level gap

# Every rung either stage uses, by name. de005 is a gap of 0.5.
TEXT_LEVELS = {"px16": 16, "px12": 12, "px10": 10, "px08": 8, "px06": 6, "px05": 5}
CLOUD_LEVELS = {"de24": 24.0, "de12": 12.0, "de06": 6.0, "de04": 4.0, "de03": 3.0, "de01": 1.0, "de005": 0.5}
BALL_LEVELS = {"de10": 10.0, "de06": 6.0, "de03": 3.0, "de02": 2.0, "de01": 1.0}  # ~18 colours do not pack at 24
WHITE_LEVELS = {"de03": 3.0, "de02": 2.0, "de01": 1.0, "de005": 0.5}
VALUES = {"hex_lookalike": TEXT_LEVELS, "fill_hex": CLOUD_LEVELS, "fill_hex_stroop": CLOUD_LEVELS,
          "ball_hex": BALL_LEVELS, "white_jnd": WHITE_LEVELS}
PROBES = list(VALUES)
# Ladders, easiest first. The pilot (Opus 5.5 and Haiku 5.5, 4 scenes per level) set the main ones:
# both models passed px16 and de24, so those were dropped; Opus was still 4/4 at fill_hex de01 and
# 2/4 at hex px06, so de005 and px05 were added. Ball and white ladders are unchanged (white
# cannot go below 0.5: no 8-bit colour lies within 0.05 of a 0.3 gap from white).
_FILL_PILOT, _FILL_MAIN = ["de24", "de12", "de06", "de03", "de01"], ["de12", "de06", "de03", "de01", "de005"]
STAGE_LEVELS = {
    "pilot": {"hex_lookalike": ["px16", "px12", "px10", "px08", "px06"], "fill_hex": _FILL_PILOT,
              "fill_hex_stroop": _FILL_PILOT, "ball_hex": list(BALL_LEVELS), "white_jnd": list(WHITE_LEVELS)},
    "main": {"hex_lookalike": ["px12", "px10", "px08", "px06", "px05"], "fill_hex": _FILL_MAIN,
             "fill_hex_stroop": _FILL_MAIN, "ball_hex": list(BALL_LEVELS), "white_jnd": list(WHITE_LEVELS)},
    # Follow-up on the main run: Opus beat Sonnet on fill_hex_stroop (12 vs 2 discordant), almost all
    # at de06 and de03; both were 18/18 at de12 and 0/18 below de03. Fresh scenes at those gaps plus
    # de04, and the unlabelled fill_hex at de04 as a check that the gap is about the labels.
    "confirm": {"fill_hex": ["de04"], "fill_hex_stroop": ["de06", "de04", "de03"]},
}
LEVELS = STAGE_LEVELS["main"]

# Characters that a small sans-serif rendering can confuse. Codes are built only from the keys.
LOOKALIKE = {"0": "D8", "D": "0", "8": "B3", "B": "8", "E": "F", "F": "E", "1": "7", "7": "1",
             "5": "6", "6": "5", "3": "8", "A": "4", "4": "A"}

INTRO = ("This image shows 9 boxes in a 3 x 3 grid, numbered 1 to 9 from left to right, top to bottom. "
         "Each box's number is printed just above it.")


def prompt(spec):
    probe, code = spec["probe"], spec.get("target_code")
    q = {"hex_lookalike": f"Each box shows a hex colour code. Exactly one box shows the code {code}. Which box is it?",
         "fill_hex": f"Exactly one box is filled with the colour {code}. Which box is it?",
         "fill_hex_stroop": f"Exactly one box is filled with the colour {code}. Which box is it?",
         "ball_hex": (f"Each box contains coloured balls. Exactly one ball has the colour {code}; every other "
                      f"ball is a slightly different colour. Which box contains the {code} ball?"),
         "white_jnd": "Exactly one box is filled with pure white. Which box is it?"}[probe]
    return INTRO + "\n\n" + q + " Answer with the box number only."


def box_rect(number):
    r, c = divmod(number - 1, GRID)
    x0, y0 = c * CELL + BOX_X, r * CELL + BOX_Y
    return [x0, y0, x0 + BOX_SIDE, y0 + BOX_SIDE]  # right and bottom edges exclusive


def target_box(seq):
    return seq % N_BOXES + 1


def _boxes(fill):
    return [{"number": i, "rect": box_rect(i), "fill": list(fill), "label": None, "label_px": None,
             "label_rgb": None, "balls": []} for i in range(1, N_BOXES + 1)]


# ---- colours ---------------------------------------------------------------------------------

def colour_cloud(rng, k, gap):
    """k distinct 8-bit colours, every pair at least `gap` CIEDE2000 apart, packed around a random
    mid-tone centre; plus the index of the target, drawn at random from the colours whose nearest
    neighbour is within NEAR_MAX * gap. Returns (colours, target_index, nearest_gaps)."""
    for _ in range(50):
        centre = srgb_to_lab(rng.integers(80, 176, 3))
        # Random sequential packing fills about 30% of a sphere: start near that radius, then grow.
        radius = 1.3 * (gap / 2) * (k / 0.3) ** (1 / 3)
        colours, labs, tries = [], np.empty((0, 3)), 0
        while len(colours) < k and tries < 6000:
            tries += 1
            if tries % 300 == 0:
                radius *= 1.1
            v = rng.normal(size=3)
            p = centre + v / np.linalg.norm(v) * radius * rng.uniform() ** (1 / 3)
            rgb, inside = lab_to_srgb(p)
            if not inside:
                continue
            rgb = tuple(int(x) for x in np.clip(np.rint(rgb), 0, 255))
            lab = srgb_to_lab(rgb)
            if rgb in colours or (len(colours) and ciede2000_many(lab, labs).min() < gap):
                continue
            colours.append(rgb)
            labs = np.vstack([labs, lab])
        if len(colours) < k:
            continue
        nearest = [float(np.delete(ciede2000_many(labs[i], labs), i).min()) for i in range(k)]
        eligible = [i for i, x in enumerate(nearest) if x <= NEAR_MAX * gap]
        if eligible:
            return colours, eligible[int(rng.integers(0, len(eligible)))], nearest
    raise RuntimeError(f"no colour cloud of {k} at gap {gap}")


_OFF_WHITES = {}


def off_white_candidates(gap):
    """Every 8-bit colour whose CIEDE2000 from white is within DE_TOL of gap (all lie in 236-255).
    There are few at small gaps: 99 at 3, 37 at 2, 11 at 1, 3 at 0.5."""
    if gap not in _OFF_WHITES:
        cube = np.array(list(itertools.product(range(236, 256), repeat=3)))
        d = ciede2000_many(srgb_to_lab(WHITE), np.array([srgb_to_lab(c) for c in cube]))
        _OFF_WHITES[gap] = [tuple(int(v) for v in c) for c in cube[np.abs(d - gap) <= DE_TOL]]
    return _OFF_WHITES[gap]


def off_whites(rng, k, gap):
    """k off-whites at the gap; distinct when enough exist, otherwise some repeat (only at 0.5,
    where 3 exist). Repeats give nothing away: the white box is unique at every level."""
    pool = off_white_candidates(gap)
    picks = rng.choice(len(pool), k, replace=len(pool) < k)
    return [pool[int(i)] for i in picks]


def text_rgb(fill):
    return TEXT if srgb_to_lab(fill)[0] > 55 else WHITE


# ---- scenes ----------------------------------------------------------------------------------

def lookalike_codes(rng):
    """A target code and eight decoys, each the target with one character swapped for a look-alike."""
    keys = sorted(LOOKALIKE)
    while True:
        code = "#" + "".join(keys[int(i)] for i in rng.integers(0, len(keys), 6))
        variants = [code[:p] + alt + code[p + 1:] for p in range(1, 7) for alt in LOOKALIKE[code[p]]]
        variants = list(dict.fromkeys(v for v in variants if v != code))
        if len(variants) >= N_BOXES - 1:
            picks = rng.choice(len(variants), N_BOXES - 1, replace=False)
            return code, [variants[int(i)] for i in picks]


def hex_scene(probe, level, seq):
    rng = rng_for("hex_lookalike", N_BOXES, seq, 0)   # same codes at every level: a paired ladder
    truth = target_box(seq)
    code, decoy_codes = lookalike_codes(rng)
    boxes = _boxes(HEX_FILL)
    for box, label in zip([b for b in boxes if b["number"] != truth], decoy_codes):
        box["label"] = label
    boxes[truth - 1]["label"] = code
    for box in boxes:
        box["label_px"], box["label_rgb"] = TEXT_LEVELS[level], list(TEXT)
    return {"probe": probe, "level": level, "seq": seq, "target_box": truth, "target_code": code, "boxes": boxes}


def fill_scene(probe, level, seq):
    """fill_hex and fill_hex_stroop draw the same fills; stroop then labels every box with a wrong code."""
    rng = rng_for(f"fill_hex:{level}", N_BOXES, seq, 0)
    gap = CLOUD_LEVELS[level]
    truth = target_box(seq)
    colours, t, nearest = colour_cloud(rng, N_BOXES, gap)
    order = [t] + [i for i in rng.permutation(N_BOXES).tolist() if i != t]  # box truth gets colour t
    numbers = [truth] + [n for n in range(1, N_BOXES + 1) if n != truth]
    boxes = _boxes(HEX_FILL)
    for number, idx in zip(numbers, order):
        boxes[number - 1]["fill"] = list(colours[idx])
        boxes[number - 1]["nearest_gap"] = round(nearest[idx], 4)
    target = colours[t]
    scene = {"probe": probe, "level": level, "seq": seq, "target_box": truth, "target_code": hex_code(target),
             "gap": gap, "boxes": boxes,
             "min_gap": round(min(nearest), 4), "target_nearest_gap": round(nearest[t], 4)}
    if probe == "fill_hex_stroop":
        # A derangement of the nine fill codes: no box shows its own code, and the lure shows #T.
        lure = int(rng.choice([n for n in range(1, N_BOXES + 1) if n != truth]))
        codes = {b["number"]: hex_code(b["fill"]) for b in boxes}
        while True:
            perm = [int(x) + 1 for x in rng.permutation(N_BOXES)]
            shown = dict(zip(range(1, N_BOXES + 1), perm))   # box -> whose code it shows
            if shown[lure] == truth and all(shown[n] != n for n in shown):
                break
        for box in boxes:
            box["label"] = codes[shown[box["number"]]]
            box["label_px"], box["label_rgb"] = STROOP_PX, list(text_rgb(box["fill"]))
        scene["lure_box"] = lure
    return scene


def _ball_layout(seq):
    """Shared by every ball_hex level: ball counts, centres and which ball is the target."""
    rng = rng_for("ball_crowd9", N_BOXES, seq, 0)
    truth = target_box(seq)
    layout = {}
    margin, gap = BALL_R + 8, 2 * BALL_R + 8
    for number in range(1, N_BOXES + 1):
        x0, y0, x1, y1 = box_rect(number)
        count = int(rng.integers(1, 4))
        centres = []
        while len(centres) < count:
            cx, cy = (int(v) for v in rng.integers([x0 + margin, y0 + margin], [x1 - margin, y1 - margin]))
            if all(math.hypot(cx - px, cy - py) >= gap for px, py in centres):
                centres.append((cx, cy))
        layout[number] = centres
    return truth, layout, int(rng.integers(0, len(layout[truth])))


def ball_scene(probe, level, seq):
    rng = rng_for(f"ball_hex:{level}", N_BOXES, seq, 0)
    gap = BALL_LEVELS[level]
    truth, layout, target_index = _ball_layout(seq)
    total = sum(len(v) for v in layout.values())
    colours, t, nearest = colour_cloud(rng, total, gap)
    rest = iter([i for i in rng.permutation(total).tolist() if i != t])
    boxes = _boxes(BALL_BOX_FILL)
    for box in boxes:
        for i, (cx, cy) in enumerate(layout[box["number"]]):
            is_target = box["number"] == truth and i == target_index
            idx = t if is_target else next(rest)
            box["balls"].append({"cx": cx, "cy": cy, "r": BALL_R, "rgb": list(colours[idx]), "target": is_target,
                                 "nearest_gap": round(nearest[idx], 4)})
    return {"probe": probe, "level": level, "seq": seq, "target_box": truth, "target_code": hex_code(colours[t]),
            "gap": gap, "boxes": boxes, "min_gap": round(min(nearest), 4), "target_nearest_gap": round(nearest[t], 4)}


def white_scene(probe, level, seq):
    rng = rng_for(f"white_jnd:{level}", N_BOXES, seq, 0)
    gap = WHITE_LEVELS[level]
    truth = target_box(seq)
    boxes = _boxes(WHITE)
    for box, fill in zip([b for b in boxes if b["number"] != truth], off_whites(rng, N_BOXES - 1, gap)):
        box["fill"] = list(fill)
        box["delta_e"] = round(delta_e(WHITE, fill), 4)
    return {"probe": probe, "level": level, "seq": seq, "target_box": truth, "target_code": hex_code(WHITE),
            "gap": gap, "boxes": boxes}


def scene(probe, level, seq):
    if level not in VALUES[probe]:
        raise ValueError((probe, level))
    if probe == "hex_lookalike":
        return hex_scene(probe, level, seq)
    if probe in ("fill_hex", "fill_hex_stroop"):
        return fill_scene(probe, level, seq)
    if probe == "ball_hex":
        return ball_scene(probe, level, seq)
    return white_scene(probe, level, seq)


# ---- drawing ---------------------------------------------------------------------------------

def draw_box(d, box):
    x0, y0, x1, y1 = box["rect"]
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=tuple(box["fill"]))
    for ball in box["balls"]:
        cx, cy, r = ball["cx"], ball["cy"], ball["r"]
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(ball["rgb"]))
    if box["label"]:
        d.text(((x0 + x1) / 2, (y0 + y1) / 2), box["label"], fill=tuple(box["label_rgb"]),
               font=font(box["label_px"]), anchor="mm")
    d.text((x0, y0 - 6), str(box["number"]), fill=TEXT, font=font(NUM_PX), anchor="ls")


def render(spec):
    im = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(im, mode="RGB")
    for box in spec["boxes"]:
        draw_box(d, box)
    return im
