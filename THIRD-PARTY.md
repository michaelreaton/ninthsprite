# Work by others

## Included

**Colour table from Optcarrot.** `TV_BASE_PALETTE` and `TV_EMPHASIS_FACTORS` in
[crates/nes-runner/src/test_suite.rs](crates/nes-runner/src/test_suite.rs) come
from [Optcarrot](https://github.com/mame/optcarrot). They are used only to
compare pictures with the reference fingerprints in nes-test-roms.

> The MIT License (MIT)
>
> Copyright (c) 2016 Yusuke Endoh
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

The Rust libraries it is built with are listed in [Cargo.lock](Cargo.lock) and
are downloaded by Cargo, each under its own licence.

## Downloaded for tests, not included

- [nes-test-roms](https://github.com/christopherpow/nes-test-roms), a collection
  of test ROMs by many authors. It has no licence of its own.
- [65x02](https://github.com/SingleStepTests/65x02), processor test cases, MIT.

## Where the knowledge comes from

Hardware behaviour was taken mainly from the
[NESdev Wiki](https://www.nesdev.org/wiki/Nesdev_Wiki) and from what the test
ROMs above check.

The dynamic glitch-search instrumentation in
[crates/search-harness/src/glitch_search.rs](crates/search-harness/src/glitch_search.rs)
(tracking novel `(writer_pc, ram_addr)` pairs and indexed-store high-watermarks
to guide exploration) was inspired by ideas from Mikola Lysenko's
[ratnes](https://github.com/mikolalysenko/ratnes) (MIT Licence). No code or
movie data from `ratnes` is included in this repository.

Earlier private versions contained parts based on other emulators. Those parts
were rewritten from documentation and test ROMs before this repository was
published. This wasn't a formal clean-room process: whoever rewrote them had seen
some of the other emulators' code.
