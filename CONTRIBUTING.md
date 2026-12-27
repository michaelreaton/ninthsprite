# Contributing

Bug reports and changes are welcome. A good bug report names the game or test
ROM and the frame where it goes wrong. A [recording](docs/app.md#recording-and-movies)
is even better. Please don't attach commercial ROMs, or link to them.

Ninth Sprite is available under the [MIT or Apache 2.0 licence](README.md#licence).
Unless you say otherwise, anything you contribute is offered under the same
terms. For a larger change, please open an issue first.

## Build and test

```sh
cargo test --release --workspace
```

This needs nothing else. Tests that need a ROM we can't include are listed as
`ignored`. To run those that use free test ROMs, download them first:

```sh
tools/fetch-test-roms.sh
cargo test --release --workspace -- --ignored with_test_roms
```

A few tests, named `…with_smb1`, use your own copy of Super Mario Bros. They
find it through environment variables, listed in
[crates/rom-paths/src/lib.rs](crates/rom-paths/src/lib.rs).

If you changed how the console behaves, run the whole
[accuracy list](docs/accuracy.md) too.

## Before you send it

These run for every pull request:

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
```

A few habits that keep the project healthy:

- **Fix the cause, not the test ROM.** Behaviour should come from how the
  hardware works, with a source such as the
  [NESdev Wiki](https://www.nesdev.org/wiki/Nesdev_Wiki) named in a comment.
- **Write your own code.** Don't copy or translate code from other emulators,
  even open source ones. Their licences may not fit.
- **Add a test** that fails without your change.
- **Never commit ROMs**, BIOS files or anything taken from them. `.gitignore`
  blocks the usual file types.

## Changing the bundled game

`game/build.sh` rebuilds it, as described in [game/README.md](game/README.md).
The automated checks compare the result with the file in the repository, so
commit both. The example movie belongs to one exact version of the game, so it
has to be recorded again as well.
