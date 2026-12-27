# Architecture

Ninth Sprite is a Rust workspace of eight small packages. The emulator itself is
two of them. Everything else is a different way of using it.

```mermaid
flowchart TD
    app[ninthsprite<br>the app] --> harness[search-harness<br>movies and search]
    app --> debugger[nes-debugger<br>breakpoints, stepping]
    runner[nes-runner<br>command line, tests] --> debugger
    harness --> debugger
    debugger --> disasm[nes-disasm<br>disassembly]
    debugger --> core[nes-core<br>the console]
    disasm --> core
    core --> cartridge[nes-cartridge<br>ROM files and mappers]
```

Only the main dependencies are drawn. The eighth package, `rom-paths`, tells the
tests where to find ROMs you supply.

## The console

`nes-core` has one central type, `NesMachine`. It owns the state of the whole
console and the picture being drawn.

| File | What it holds |
| --- | --- |
| `machine.rs` | Ties the chips together: memory, interrupts, sprite copies, running a frame |
| `cpu.rs` | The processor, including its undocumented instructions |
| `ppu.rs`, `sprite_eval.rs` | The picture chip, and how it picks the sprites for each line |
| `apu.rs` | The sound chip |
| `controller.rs`, `replay.rs` | Buttons and recordings |
| `jit.rs`, `jit_block.rs` | An optional, faster way to run the processor |

Mappers, the extra chips inside cartridges, are in `mapper.rs` in
`nes-cartridge`.

### Time

The chips run in step. For every processor cycle the picture chip draws three
dots (3.2 on PAL consoles). Each memory access of an instruction happens in its
own cycle, so a game that changes a register halfway through a line gets the
change at the right dot. [Eight Is a Crowd](../game/README.md) depends on that
for most of its picture.

Doing this literally is slow, because most accesses don't touch the picture. So
the picture and sound chips are allowed to fall behind, and catch up just before
anything could notice: when a register is read or written, or when an interrupt
is due. The result is the same as running them dot by dot, and tests compare the
two.

### State

`NesState` is plain data of a fixed size. Copying it is a save state. Rewind, the
debugger's `save` and the search are all built on that copy.

Nothing in it depends on the clock, the computer or randomness, which is why a
replay always gives the same result.

### Two processors

The interpreter in `cpu.rs` is the reference. With the `jit` feature, code from
the cartridge can be translated to machine code instead, on 64-bit ARM and x86.
It is there to make long searches faster, and is off unless you ask for it. The
tests run both and compare them.

```sh
cargo run --release -p nes-runner --features jit -- benchmark game/eight-is-a-crowd.nes 600 --engine jit
```

## The app

`ninthsprite` is one file. It opens the window, reads the keyboard, runs one
frame per 1/60 of a second and draws the picture and the side panel as pixels.
It has no emulation code of its own.

## Adding a mapper

Mappers are the most useful thing to add. In `crates/nes-cartridge/src/mapper.rs`
each one says how addresses in the cartridge map to its memory, and what happens
when a game writes to it. Pick a simple neighbour such as mapper 2 or 7 as a
model, and the [NESdev Wiki](https://www.nesdev.org/wiki/Mapper) as the
reference.
