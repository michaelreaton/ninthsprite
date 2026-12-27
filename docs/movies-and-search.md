# Movies and search

Given the same game and the same buttons, Ninth Sprite always produces the same
pictures. That makes a list of buttons a complete recording, and it lets a
program try out thousands of futures from the same moment.

## Replay a movie

```sh
cargo run --release -p search-harness -- replay game/eight-is-a-crowd.nes docs/examples/eight-is-a-crowd.nesreplay
```

This plays the movie without a window and ends with a line like this (shortened):

```text
format=NesReplay … frames=5320 instructions=57344817 cpu_cycles=158432264 frame_hash=1255dc900a21717b…
```

`frame_hash` is a fingerprint of the last picture. If it matches on two
computers, both ended in the same place. To watch the movie instead,
[give it to the app](app.md#recording-and-movies).

Four formats can be played:

| Format | From |
| --- | --- |
| `.nesreplay` | Ninth Sprite |
| `.fm2` | FCEUX |
| `.bk2` | BizHawk |
| `.fcm` | FCE Ultra |

A movie names the game it was made for, and is refused with a different one. A
movie from another emulator can also drift out of step, because it relies on
that emulator's timing.

`inspect-movie` checks a movie against a game without playing it, and
`import-fm2` turns an FM2 movie into a `.nesreplay`.

## Search for input

`branch` starts from a moment in a movie, tries different buttons on every frame
and keeps the most promising attempts, until a value in memory is what you asked
for.

In Eight Is a Crowd the first night begins at frame 292, and address `000E` holds
the player's horizontal position. How quickly can you get to position `A0`?

```sh
cargo run --release -p search-harness -- branch game/eight-is-a-crowd.nes docs/examples/eight-is-a-crowd.nesreplay 292 60 000E a0 found.nesreplay --beam 16
```

```text
format=NesReplay branch_frame=292 score=0 expanded=2298 replacement_frames=25 candidate_frames=5320 watch=000E value=A0 output=found.nesreplay
```

`score=0` means it found a way, and `replacement_frames=25` that it took 25
frames. The new movie is in `found.nesreplay`: the original with those frames
replaced.

The arguments are the game, the movie, the frame to start from, how many frames
to look ahead, the address, the value to reach and the output file. `--beam` is
how many attempts are kept after each frame. More finds better answers and takes
longer.

This works best when the value moves steadily towards the goal, like a position
or a timer. If nothing changes until the very end, the search can't tell which
attempts are getting warmer.

`search` does the same from the moment the console is switched on.

## Super Mario Bros. tools

Most of the other commands study one game, *Super Mario Bros.*, and need your own
copy of it. They map its levels, time the levels in a movie and search for faster
routes. List them with:

```sh
cargo run --release -p search-harness -- help
```

They are research tools. Expect terse output and long runs.
