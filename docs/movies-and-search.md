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

## Scan and search for memory glitches

`glitch-scan` inspects a ROM's decoded 6502 code without running it. It flags
indexed stores into internal RAM (`$0000-$07FF`) whose index is not proved to
stay within the inferred buffer extent, recovers inline jump-table dispatch
sites without stopping at the first non-PRG entry, tracks standalone indirect
jumps (`JMP ($ram_ptr)`), and traces multi-hop chains from confirmed unbounded
RAM writes to unguarded dispatch selectors or indirect-jump pointers.

```sh
cargo run --release -p search-harness -- glitch-scan game/eight-is-a-crowd.nes
```

```text
schema=nes-glitch-scan schema_version=1 decoded=1174 ram_indexed_stores=49 proven_safe=12 flagged_unsafe=37 confirmed_dedicated_leads=24 confirmed_scratch=0 unproven_register=13 dispatch_sites=0 unguarded_ram_dispatches=0 indirect_jmps=0 chains=0 watched_index_cells=5 watched_selector_cells=0 json=none
```

`glitch-search` takes the static targets from `glitch-scan` and runs a seeded,
time-bounded dynamic search. It profiles baseline behaviour (including hardware
controller-data RAM addresses via `$4016`/`$4017` reads and idle-volatile bytes),
hill-climbs watched buffer indices toward overflow, tracks multi-hop corruption
depth and corrupted byte escalation, probes `Start`/pause sequences when RAM
execution is reached, and replays every reported witness from power-on on a
fresh interpreter to verify it.

```sh
cargo run --release -p search-harness -- glitch-search game/eight-is-a-crowd.nes --rollout 64 --max-horizon 192 --max-seconds 20 --workers 4 --seed 777
```

```text
schema=nes-glitch-search schema_version=1 level=level_a_static_unsafe_write static_unsafe_stores=37 static_chains=0 episodes=240 escalation_trials=0 frames=15360 wall_ms=20214 seed=777 workers=4 state_buckets=67 novel_writes=98 oob_writes=18918 anomalies=0 max_chain_depth=0 ram_execs=0 ctrl_execs=0 legality=strict-no-contradictory-directions
  nothing found within search budget.
```

Every run reports the highest milestone achieved (`none`,
`level_a_static_unsafe_write`, `level_b_corruption_witnessed`,
`level_c_ram_execution_witnessed`, or
`level_c_controller_execution_witnessed`), high-watermarks for watched index
cells and stores, and an explicit `not_covered` list stating what the search
budget and input settings did not explore.

A flagged store is a place to look, not a bug. The scan flags every store it
can't prove safe, which in a large game is most of them: it flags 730 of the 776
indexed RAM stores in *Super Mario Bros.* The summary splits those into
confirmed dedicated-index leads (138 in *Super Mario Bros.*, ranked first by
tier and smallest spill offset), shared zero-page scratch stores (59), and
unproven-register stores (533). Omitted scratch and unproven stores are still
recorded in `--json` and are **not** proved safe.

`--max-seconds` stops the search on the clock, so a busy or slower computer gets
less done. To repeat a search exactly, use the same `--seed` with
`--max-episodes <N>` and a time limit it won't reach. The number of workers
doesn't change the result. One seed finding nothing says little, so try several.

To start from an existing movie instead of power-on, pass `--movie <file>` and
`--start-frame <N>`. Adding `--seed-span <N> --seed-stride <K>` profiles and
seeds evenly spaced checkpoints across `N` frames of the movie. Pass
`--output <witness.nesreplay>` to save the highest-ranked verified witness and
`--json <report.json>` for the full structured report.

## Super Mario Bros. tools

Most of the other commands study one game, *Super Mario Bros.*, and need your own
copy of it. They map its levels, time the levels in a movie and search for faster
routes. List them with:

```sh
cargo run --release -p search-harness -- help
```

They are research tools. Expect terse output and long runs.
