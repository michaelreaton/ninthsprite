#!/usr/bin/env python3
"""Draw the graphics of Eight Is a Crowd.

Everything is drawn here, as text or arithmetic. Writes, into the build directory:
  tiles.chr   both pattern tables (sprites, then background)
  title.nam   background of the title screen
  field.nam   background of the game
  assets.inc  tile numbers for the assembler

Usage: assets.py <build directory>
"""
import random
import sys
from pathlib import Path

OUT = Path(sys.argv[1])

# --- Font: 5x7, one number per row, the same letters the emulator window uses.
FONT = {
    "A": (14, 17, 17, 31, 17, 17, 17), "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14), "D": (30, 17, 17, 17, 17, 17, 30),
    "E": (31, 16, 16, 30, 16, 16, 31), "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 14), "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (31, 4, 4, 4, 4, 4, 31), "J": (1, 1, 1, 1, 17, 17, 14),
    "K": (17, 18, 20, 24, 20, 18, 17), "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17), "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14), "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13), "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30), "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14), "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 21, 10), "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4), "Z": (31, 1, 2, 4, 8, 16, 31),
    "0": (14, 17, 19, 21, 25, 17, 14), "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31), "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2), "5": (31, 16, 16, 30, 1, 1, 30),
    "6": (14, 16, 16, 30, 17, 17, 14), "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14), "9": (14, 17, 17, 15, 1, 1, 14),
    ".": (0, 0, 0, 0, 0, 6, 6), ",": (0, 0, 0, 0, 6, 4, 8),
    "!": (4, 4, 4, 4, 4, 0, 4), "/": (1, 2, 2, 4, 8, 8, 16),
    "'": (4, 4, 8, 0, 0, 0, 0), "-": (0, 0, 0, 31, 0, 0, 0),
}


def art(text):
    """Turn rows of digits and dots into rows of colour numbers."""
    return [[0 if c == "." else int(c) for c in row] for row in text.split()]


def encode(tile):
    """Encode an 8x8 tile as two bit planes."""
    planes = []
    for bit in (1, 2):
        for row in tile:
            planes.append(sum(0x80 >> x for x in range(8) if row[x] & bit))
    return bytes(planes)


# --- Sprites. In the field they are 8x16; in the pond the game switches to 8x8.
def critter(sprout, eyes, feet):
    return f"""
    ........ ........ ........ ........
    {sprout}
    .111111. 11111111 {eyes} {eyes}
    11111111 11122111 11111111 .111111.
    {feet} ........"""


FRIEND, YOU = ".....22. ....2...", "..2..22. ...22..."
SPRITES = [
    # Sprite 0: one solid row that touches the line under the scoreboard.
    "........ " * 15 + "11111111",
    critter(FRIEND, "13113111", ".2....2."),
    critter(FRIEND, "13113111", "..2..2.."),
    critter("........ .....22.", "11111111", "2......2"),
    critter(YOU, "11311311", ".2....2."),
    critter(YOU, "11311311", "..2..2.."),
    critter("........ ..2..22.", "11111111", "2......2"),
    # Reflections: upside down and half as tall.
    """........ .111111. 11111111 13113111 .111111. ...22... ........ ........
       ........ .111111. 11111111 11311311 .111111. ..2.22.. ........ ........""",
]
sprite_table = b"".join(
    encode(rows[i:i + 8]) for rows in map(art, SPRITES) for i in (0, 8)
)

# --- Background tiles with fixed numbers: text, then icons.
background = [art("........ " * 8)] * 64
for letter, rows in FONT.items():
    background[ord(letter) - 32] = [
        [3 if row & (16 >> x) else 0 for x in range(5)] + [0] * 3 for row in rows
    ] + [[0] * 8]

ICONS = {
    "HEART": ".11.11.. 1111111. 1111111. .11111.. ..111... ...1.... ........ ........",
    "PIP_OFF": "........ ........ ...22... ..2..2.. ..2..2.. ...22... ........ ........",
    "PIP_ON": "........ ..3333.. .333333. .333333. .333333. .333333. ..3333.. ........",
    "EYE_OPEN": """........ ....3333 ..33...3 .3...333 .3...333 ..33...3 ....3333 ........
                   ........ 3333.... 3...33.. 333...3. 333...3. 3...33.. 3333.... ........""",
    "EYE_SHUT": """........ ........ ........ .3...... ..33.... ....3333 ..3...3. ........
                   ........ ........ ........ ......3. ....33.. 3333.... .3...3.. ........""",
    "SEED": "...3.... ...3.... .3.3.3.. ..333... 3333333. ..333... .3.3.3.. 22222222",
}
constants = {}
for name, text in ICONS.items():
    constants[name] = len(background)
    rows = art(text)
    background += [rows[i:i + 8] for i in range(0, len(rows), 8)]

# --- Scenes: draw 256x240 pixels, then cut them into tiles.
WIDTH, HEIGHT = 256, 240
FIELD_TOP, FIELD_BOTTOM = 32, 160
SKY, MOON, SCORE, SHORE = range(4)


def scene(title):
    pixels = [[0] * WIDTH for _ in range(HEIGHT)]
    palette = [[SKY] * 16 for _ in range(15)]
    palette[0] = palette[1] = [SCORE] * 16
    palette[10] = [SHORE] * 16
    rng = random.Random(9)

    for _ in range(46):
        x, y = rng.randrange(20, 236), rng.randrange(FIELD_TOP, 120)
        pixels[y][x] = rng.choice((2, 3))

    if not title:
        for cell_y in range(2, 5):
            for cell_x in range(11, 14):
                palette[cell_y][cell_x] = MOON
        for y in range(FIELD_TOP, 80):
            for x in range(176, 224):
                dx, dy = x - 200, y - 55
                if dx * dx + dy * dy <= 17 * 17:
                    crater = any((dx - a) ** 2 + (dy - b) ** 2 <= r * r
                                 for a, b, r in ((-6, -5, 4), (5, 3, 5), (-4, 8, 3)))
                    pixels[y][x] = 3 if crater else 1

    for x in range(WIDTH):  # Two rows of hills.
        far = 128 - abs((x + 40) % 128 - 64) // 3
        near = 150 - abs((x + 100) % 96 - 48) // 4
        for y in range(far, FIELD_BOTTOM):
            if y >= near or (x + y) % 2 == 0:
                pixels[y][x] = 1

    for lane in range(8):  # Wires, one per lane.
        for x in range(WIDTH):
            pixels[FIELD_TOP + lane * 16 + 15][x] = 2
    for left in (10, 242):  # Poles with cross-arms.
        for y in range(FIELD_TOP, FIELD_BOTTOM):
            for x in range(left, left + 4):
                pixels[y][x] = 2
        for lane in range(8):
            for x in range(left - 4, left + 8):
                pixels[FIELD_TOP + lane * 16 + 13][x] = 2

    for x in range(WIDTH):  # The bank, and the line that sprite 0 touches.
        height = rng.randrange(1, 5)
        for y in range(160, 168):
            pixels[y][x] = 3 if y == 160 + height else 2 if y > 160 + height else 0
            if y > 165:
                pixels[y][x] = 1
        pixels[29][x] = 2

    if title:
        for row, text in enumerate(("EIGHT IS", "A CROWD")):
            left = 128 - len(text) * 6
            for i, letter in enumerate(text):
                for y, bits in enumerate(FONT.get(letter, (0,) * 7)):
                    for x in range(5):
                        if bits & (16 >> x):
                            for k in range(4):
                                px = left + i * 12 + x * 2 + k % 2
                                pixels[FIELD_TOP + row * 16 + y * 2 + k // 2][px] = 3
    return pixels, palette


numbers = {}
for number, tile in enumerate(background):
    numbers.setdefault(encode(tile), number)


def cut(pixels, palette):
    names = bytearray()
    for row in range(30):
        for column in range(32):
            tile = [pixels[row * 8 + y][column * 8:column * 8 + 8] for y in range(8)]
            key = encode(tile)
            if key not in numbers:
                numbers[key] = len(background)
                background.append(tile)
            names.append(numbers[key])
    for row in range(8):
        for column in range(8):
            value = 0
            for i, (y, x) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                if row * 2 + y < 15:
                    value |= palette[row * 2 + y][column * 2 + x] << (i * 2)
            names.append(value)
    return bytes(names)


OUT.mkdir(parents=True, exist_ok=True)
(OUT / "title.nam").write_bytes(cut(*scene(True)))
(OUT / "field.nam").write_bytes(cut(*scene(False)))
assert len(background) <= 256, f"{len(background)} background tiles"
(OUT / "tiles.chr").write_bytes(
    sprite_table.ljust(4096, b"\0")
    + b"".join(map(encode, background)).ljust(4096, b"\0")
)
(OUT / "assets.inc").write_text(
    "".join(f"TILE_{name} = {number}\n" for name, number in constants.items())
)
print(f"{len(background)} of 256 background tiles used")
