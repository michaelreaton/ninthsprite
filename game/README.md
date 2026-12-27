# Eight Is a Crowd

A small game for the NES, written for this emulator. Find nine seeds a night,
for nine nights, without being seen by the searchlight.

<p align="center">
  <img src="../docs/images/eight-is-a-crowd.gif" alt="Friends gather on a wire, and the white player disappears just as a searchlight passes" width="512">
</p>

```sh
cargo run --release -p ninthsprite -- game/eight-is-a-crowd.nes
```

<kbd>F</kbd> starts, the arrows walk and hop, <kbd>A</kbd> calls the nearest
friend one wire closer. You can hold eight friends on your wire. They stay as
long as you do, and one comes along if you leave a full wire. The nights get
faster.

It is 24 KiB and uses the simplest kind of cartridge, with no extra chips.
Everything unusual on the screen comes from changing the picture chip's settings
while it is drawing.

## You really are the ninth sprite

The picture chip can draw eight sprites on a line. It takes the first eight it
finds, drops the rest, and sets a flag to say so. Most games fight this by
shuffling the order, so that sprites flicker instead of vanishing.

Here the order is fixed and you come last. With eight friends on your wire the
chip doesn't draw you. Once the wires are drawn, the game reads the flag, and
that alone decides whether the searchlight can catch you. The game never works
out the answer itself. The eye at the top of the screen shows the flag.

The flag has a famous flaw. After finding eight sprites, the chip looks for a
ninth with faulty arithmetic, which is only right for the very next sprite in
memory. So the friends on your wire are stored directly before you, and unused
sprites are kept off the screen.

## The searchlight isn't a picture

Nothing on the screen is drawn as a light. The chip has a setting that tints the
picture blue and another that removes the colour. The game changes that setting
on every line from the top wire to the grass: blue for the night, grey for the
light. Black is a colour too, so in the grey lines even the empty sky lights up.

## The pond isn't there

The lower part of the screen has nothing in memory. While the chip draws each
line of the pond, the game tells it to fetch a line from the scene above
instead, from the bottom up, skipping every other line, and shifted a little
sideways for the ripples. That is why the text, the moon and the searchlight
have reflections too.

Between the wires and the pond the game also halves the height of all sprites,
so the friends' reflections are squashed to match.

This takes four writes to the chip per line, at the right moment. A line lasts
113⅔ processor cycles, so the code counts thirds and waits one cycle longer on
two lines out of three.

## Reset isn't off

The reset button doesn't clear the console's memory. Play a round, press
<kbd>R</kbd>, and the title screen welcomes you back with your best score. Switch
the power off with <kbd>P</kbd> and it has forgotten you.

## The crowd is the music

Each wire is a note. The tune steps through the wires, and the more friends on a
wire, the longer it rings, so it changes as they move. A second sound quickens
as the light comes closer. Ninth Sprite has no sound output yet, so to hear it
you need another emulator.

## Files

| File | What it is |
| --- | --- |
| `crowd.s` | The game, in 6502 assembly |
| `assets.py` | Draws all the graphics |
| `nrom.cfg` | Memory layout of the cartridge |
| `eight-is-a-crowd.nes` | The finished game |
| `eight-is-a-crowd.lbl` | Names of addresses, used by the tests |
| `build.sh` | Builds it |

To build it you need Python 3 and [cc65](https://cc65.github.io), which Debian
and Ubuntu have as the package `cc65`:

```sh
game/build.sh
```

The result goes to `game/build`. The automated checks build it on every change
and compare it with the file here, byte for byte.

[Tests](../crates/nes-core/tests/eight_is_a_crowd.rs) play the game and check
that you vanish with eight friends, that the light catches you without them, and
that only the reset button keeps your score. The
[example movie](../docs/examples/eight-is-a-crowd.nesreplay), which finds all 81
seeds, was played by a script.

The game has been tested in Ninth Sprite only, not on a real console or in other
emulators.
