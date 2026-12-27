<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.svg">
    <img src="docs/images/banner-light.svg" alt="Ninth Sprite: eight coloured creatures in a row, and a dotted outline where the ninth should be" width="640">
  </picture>
</p>

<p align="center">
  An NES emulator, written in Rust, for looking closely at how games work.
</p>

<p align="center">
  <img src="docs/images/eight-is-a-crowd.gif" alt="Eight Is a Crowd running in Ninth Sprite: friends gather on a wire, and the white player disappears just as a searchlight passes" width="512">
</p>

<p align="center">
  <em>Eight Is a Crowd, the game that comes with it. Watch the white one when the light arrives.</em>
</p>

## Why "Ninth Sprite"?

The NES can draw eight sprites on a line of the picture. A ninth is simply left
out, which is why characters flicker in busy scenes.

The bundled game turns that into its one rule. You are the ninth sprite. Call
eight friends onto your wire and the console stops drawing you, so the
searchlight can't see you. The game doesn't work out whether you are hidden. It
asks the picture chip.

[How the game works](game/README.md), including the parts of the picture that
aren't in memory at all.

## Try it

You need [Rust](https://rustup.rs) 1.85 or newer.

```sh
git clone https://github.com/michaelreaton/ninthsprite
cd ninthsprite
cargo run --release -p ninthsprite -- game/eight-is-a-crowd.nes
```

Press <kbd>F</kbd> to start, the arrow keys to move and <kbd>A</kbd> to call a
friend. To watch a whole game being won instead, add the recording:

```sh
cargo run --release -p ninthsprite -- game/eight-is-a-crowd.nes docs/examples/eight-is-a-crowd.nesreplay
```

[Getting started](docs/getting-started.md) covers what Linux needs and where to
find more games.

## What it does

- **Plays games** on twelve cartridge types, the most common ones included.
- **Rewinds** ten seconds, steps one frame or one instruction at a time, and
  shows the processor's registers and upcoming code next to the picture.
- **Records and replays input exactly.** The same game and the same buttons give
  the same picture every time. It also plays FM2, FCM and BK2 movies.
- **Debugs from the command line** with breakpoints, watchpoints and conditions.
- **Searches for input.** Name a value in memory and it looks for the button
  presses that get there.

## How accurate is it?

On the 180 entries of the public
[nes-test-roms](https://github.com/christopherpow/nes-test-roms) list:

| Result | Entries |
| --- | ---: |
| The ROM reports a pass | 152 |
| The ROM reports a failure | **0** |
| Picture only, identical to the reference | 11 |
| Picture only, different from the reference | 17 |

The last two rows are ROMs that draw something and leave the judging to you. The
reference pictures come from another emulator, so a difference needs a look
rather than being an error by itself. [Accuracy](docs/accuracy.md) lists all 17
and shows how to run the tests yourself.

## What it doesn't do

- **There is no sound yet.** The sound chip is emulated and tested, because
  games depend on its timing, but nothing is played.
- Keyboard only, and only the first controller.
- No Famicom Disk System games in the app. The command-line tools can inspect
  disks.
- European (PAL) games run at 60 frames per second instead of 50.
- It has not been compared with a real console, only with test ROMs.

## Documentation

| Page | What it covers |
| --- | --- |
| [Getting started](docs/getting-started.md) | Install, run, find games |
| [Using the app](docs/app.md) | Keys, rewind, save states, the side panel |
| [Debugger](docs/debugger.md) | Breakpoints and a worked example |
| [Movies and search](docs/movies-and-search.md) | Record, replay, search for input |
| [Accuracy](docs/accuracy.md) | What is tested, and how |
| [Architecture](docs/architecture.md) | How the code is laid out |
| [Contributing](CONTRIBUTING.md) | Build, test, send a change |

## Licence

Not settled yet. `Cargo.toml` names MIT or Apache-2.0, but there is no licence
file and the choice hasn't been confirmed. Until there is one, please ask before
reusing the code. Work by others that this project uses is listed in
[THIRD-PARTY.md](THIRD-PARTY.md).

No commercial game is included, and none is needed to build, test or try
Ninth Sprite. It is not connected with Nintendo.
