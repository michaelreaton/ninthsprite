# Using the app

```sh
cargo run --release -p ninthsprite -- <game.nes> [movie]
```

![The app window: the game on the left with the keys below it, and a panel on the right with the frame counter, processor registers and the next instructions](images/app.png)

## Keys

| Key | What it does |
| --- | --- |
| Arrow keys | D-pad |
| <kbd>A</kbd> / <kbd>S</kbd> | A / B button |
| <kbd>D</kbd> / <kbd>F</kbd> | Select / Start |
| <kbd>Space</kbd> | Pause and continue |
| <kbd>N</kbd> | Run one frame |
| <kbd>I</kbd> | Run one instruction |
| <kbd>Z</kbd> | Go back one frame; hold it to rewind |
| <kbd>R</kbd> | Press the reset button |
| <kbd>P</kbd> | Switch the power off and on, then pause |
| <kbd>F5</kbd> / <kbd>F9</kbd> | Save / load a state |
| <kbd>F2</kbd> | Save a recording of your input |

Rewind keeps the last 600 frames, which is ten seconds. There is one save state,
and it is gone when you close the window.

**Reset and power are different**, as they are on the console. Reset restarts
the game but leaves its memory alone. Eight Is a Crowd uses that: after a reset
it still knows your best score.

## The side panel

- **Frame, scanline and dot** say how far the picture has been drawn. A picture
  has 262 lines of 341 dots, and you see 240 lines of 256.
- **CPU** shows the processor's registers and flags.
- **Controllers** shows the buttons the game was given.
- **Next instructions** is the code about to run. Pause and press <kbd>I</kbd> to
  walk through it.
- **Code reached from reset** is a rough translation of the start of the game
  into something closer to C.

For breakpoints and memory, use the [debugger](debugger.md).

## Recording and movies

Everything you do is recorded from the moment the game is switched on.
<kbd>F2</kbd> writes it next to the ROM, with the extension
`.recorded.nesreplay`. Rewinding or loading a state takes the recording back as
well, so what you save is one clean run.

Give the file as the second argument to watch it:

```sh
cargo run --release -p ninthsprite -- game/eight-is-a-crowd.nes docs/examples/eight-is-a-crowd.nesreplay
```

A recording holds buttons only, so it can't continue past a reset. After
<kbd>R</kbd>, press <kbd>P</kbd> to start a new one.

## Options

| Option | What it does |
| --- | --- |
| `--screenshot <file.png>` | Save a picture of the window and exit, without opening it |
| `--frames <count>` | How many frames to run before the screenshot |
| `--allow-impossible-inputs` | Accept left and right together, which a real D-pad can't do |

The picture above was made with:

```sh
cargo run --release -p ninthsprite -- game/eight-is-a-crowd.nes docs/examples/eight-is-a-crowd.nesreplay --screenshot app.png --frames 1000
```
