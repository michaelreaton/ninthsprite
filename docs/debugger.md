# Debugger

The debugger runs a game without a window and stops where you tell it to.

```sh
cargo run --release -p nes-runner -- debug game/eight-is-a-crowd.nes
```

## Example: catch the ninth sprite

In [Eight Is a Crowd](../game/README.md) the player is safe when the picture chip
reports more than eight sprites on a line. The game stores that answer at address
`0008`, as `20` or `00`. So where does it come from?

Ask to stop when `20` is written there, then run:

```text
nes> bp 0008 w if A == 0x20
breakpoint 1 set at 0008 if A == 0x20
nes> run 5000000
stop=Breakpoint(1) PC=C047 A=20 X=A1 Y=00 P=65 SP=FD accesses=3
```

Look at the code that leads up to it, and at the picture chip:

```text
nes> dis C040 3
C040  LDA 0x2002
C043  AND #0x20
C045  STA 0x08
nes> ppu
PPUCTRL=B0 PPUMASK=9E PPUSTATUS=60 OAMADDR=00 V=1280 T=0000 fine_x=0 latch=false PPU=160:282 FRAME=5 framebuffer_frame=5
```

`2002` is the chip's status register and `20` is its sprite overflow bit.
`PPU=160:282` says the picture has reached line 160, just below the last wire.
That is the whole rule: once every wire is drawn, ask the chip if it ran out of
room.

## Commands

Addresses are hexadecimal. Counts are decimal.

| Command | What it does |
| --- | --- |
| `run [count]` | Run until something stops it, for at most this many instructions (100,000 if you don't say) |
| `step [count]` | Run instructions |
| `scanline`, `frame` | Run until the next line or the next picture |
| `cycle`, `dot` | Move the hardware on by one processor cycle or one picture dot, without running an instruction |
| `bp <address> [x\|r\|w] [if <condition>]` | Stop when the address is executed (`x`), read or written |
| `bl`, `del <id>` | List or delete breakpoints |
| `reg` | Registers and the position in the picture |
| `mem <address> [count]` | Memory |
| `dis [address] [count]` | Disassemble |
| `stack [count]` | Top of the stack |
| `trace [count]` | The last instructions that ran |
| `access` | Memory the last instruction touched |
| `ppu`, `ctrl`, `dma`, `mapper [bank]` | State of the picture chip, controllers, sprite copy and cartridge |
| `save`, `restore` | Remember this moment and return to it |
| `framehash` | A fingerprint of the picture, to compare runs |
| `set pc <address>` | Continue somewhere else |
| `reset` | Start the game again, leaving memory as it is |
| `quit` | Leave |

A condition compares a register or a memory byte with a number:
`A == 0x20`, `X < 8`, `[0x0017] == 0`.

Commands can also come from a file or a pipe, which is handy for repeating an
experiment:

```sh
printf 'frame\nreg\nquit\n' | cargo run --release -p nes-runner -- debug game/eight-is-a-crowd.nes
```

## Without the debugger

`disassemble` prints instructions from an address. `analyze` follows the code
from the reset vector and prints a rough translation:

```sh
cargo run --release -p nes-runner -- disassemble game/eight-is-a-crowd.nes C000 8
cargo run --release -p nes-runner -- analyze game/eight-is-a-crowd.nes
```
