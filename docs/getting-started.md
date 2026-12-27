# Getting started

## Install

Ninth Sprite is built from source with [Rust](https://rustup.rs) 1.85 or newer.

```sh
git clone https://github.com/michaelreaton/ninthsprite
cd ninthsprite
cargo build --release
```

The release build takes a few minutes, because it optimizes the whole program at
once. It leaves three programs in `target/release`:

| Program | What it is |
| --- | --- |
| `ninthsprite` | The app with a window |
| `nes-runner` | Inspects ROMs, runs tests, and has the [debugger](debugger.md) |
| `search-harness` | Replays movies and [searches for input](movies-and-search.md) |

The commands on these pages use `cargo run`, which builds a program if needed
and then starts it.

**Linux:** you need a C compiler to build (`sudo apt install build-essential` on
Debian and Ubuntu), and a working Vulkan or OpenGL driver to open the window.

**macOS and Windows:** the automated tests run there too, but the window itself
has only been tried on Linux.

## Run the bundled game

```sh
cargo run --release -p ninthsprite -- game/eight-is-a-crowd.nes
```

Press <kbd>F</kbd> to start. Find nine seeds a night, for nine nights.

| Key | What it does |
| --- | --- |
| <kbd>←</kbd> <kbd>→</kbd> | Walk |
| <kbd>↑</kbd> <kbd>↓</kbd> | Hop to the next wire |
| <kbd>A</kbd> | Call the nearest friend one wire closer |

The dots at the top count the friends on your wire. At eight, the eye closes and
the searchlight passes over you. The next page explains
[all the keys](app.md).

## Other games

Ninth Sprite reads `.nes` files. Many people write new NES games and give them
away. These two are free software and were checked with this emulator:

- [Thwaite](https://github.com/pinobatch/thwaite-nes): defend a village from
  fireworks.
- [Concentration Room](https://github.com/pinobatch/croom-nes): find matching
  cards.

For anything else, use a copy you made from a cartridge you own. This project
doesn't include commercial games or help you find them.

If a game doesn't start, look at its mapper, which is the kind of cartridge it
was made for:

```sh
cargo run --release -p nes-runner -- inspect game/eight-is-a-crowd.nes
```

Mappers 0, 1, 2, 3, 4, 5, 7, 11, 22, 28, 34 and 40 work. Others are refused with
a message.
