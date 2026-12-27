# Accuracy

An emulator is accurate when games can't tell it from the console. People have
written small ROMs that check this, each one testing some detail of the hardware
and reporting whether it behaved. Ninth Sprite is tested against the
[nes-test-roms](https://github.com/christopherpow/nes-test-roms) collection.

## Results

The collection comes with a list of 180 entries. All of them are run, at the
version pinned in `tools/fetch-test-roms.sh`:

| Result | Entries | Meaning |
| --- | ---: | --- |
| PASS | 152 | The ROM says the test passed |
| FAIL | 0 | The ROM says the test failed |
| SAME | 11 | The ROM only draws a picture, and it is identical to the reference |
| DIFF | 17 | The ROM only draws a picture, and it differs from the reference |

Four of the passes are weaker than they look. The `apu_mixer` ROMs are judged by
ear, so for those a pass only means the ROM ran to its end.

The reference pictures were recorded by the authors of the collection with
another emulator. A difference can be a mistake here, a mistake there, or a
detail such as a colour or the moment the picture was taken. These 17 haven't
been tracked down one by one:

| Folder | ROMs |
| --- | --- |
| `other` | `blargg_litewall-2`, `litewall5`, `midscanline`, `RasterChromaLuma`, `RasterDemo`, `RasterTest1`, `RasterTest2`, `read2004`, `Retrocoders - Years behind` |
| `full_palette` | `full_palette`, `full_palette_smooth` |
| `nmi_sync` | `demo_ntsc`, `demo_pal` |
| `dpcmletterbox`, `exram`, `scanline`, `stress` | `dpcmletterbox`, `mmc5exram`, `scanline`, `NEStress` |

## Run it yourself

```sh
tools/fetch-test-roms.sh
tools/run-conformance.sh
```

The first command downloads the test ROMs, which are not part of this
repository. The second takes several minutes, prints every FAIL and DIFF, and
ends with the totals:

```text
listed=180 pass=152 fail=0 picture_same=11 picture_diff=17
```

One line per ROM is written to `target/conformance.txt`. The same script runs
for every change on GitHub, and a single FAIL stops the change.

To look at one ROM by itself:

```sh
cargo run --release -p nes-runner -- run-test test-roms/nes-test-roms/cpu_reset/registers.nes
```

## Other checks

- **The nestest log.** A well-known ROM runs through the processor's
  instructions, and every one is compared with a published log.
- **Processor test cases.** `run-vectors` compares single instructions, cycle by
  cycle, with the [65x02](https://github.com/SingleStepTests/65x02) test cases.
  The script above downloads the file for one instruction:

  ```sh
  cargo run --release -p nes-runner -- run-vectors test-roms/65x02/6502/v1/00.json 100
  ```

- **The bundled game.** [Its tests](../crates/nes-core/tests/eight_is_a_crowd.rs)
  play a whole game that depends on the sprite limit and on changes in the
  middle of the picture.
- **Two ways to the same answer.** The fast paths described under
  [Architecture](architecture.md#time) are compared with the plain ones.

## Limits

No comparison with a real console has been made. Test ROMs cover the details
somebody thought of testing, so a game can still find something they miss. If
one does, please [report it](../CONTRIBUTING.md).
