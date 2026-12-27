//! Locations of the ROMs that some tests need.
//!
//! The only ROM in this repository is our own game. Tests that need another are `#[ignore]`d
//! with the reason, so a plain `cargo test` lists them as ignored rather than
//! passing them silently. Their names say what they need:
//!
//! - `*_with_test_roms` use the freely available conformance ROMs that
//!   `tools/fetch-test-roms.sh` downloads.
//! - `*_with_smb1` use your own dump of a commercial game.

use std::path::{Path, PathBuf};

/// A file of the `nes-test-roms` collection.
///
/// # Panics
///
/// Panics with instructions when the file is missing.
#[must_use]
pub fn test_rom(relative: &str) -> PathBuf {
    let root = std::env::var_os("NES_TEST_ROMS")
        .map_or_else(|| workspace("test-roms/nes-test-roms"), PathBuf::from);
    require(root.join(relative), "run tools/fetch-test-roms.sh")
}

/// A file of the `SingleStepTests/65x02` CPU vectors.
///
/// # Panics
///
/// Panics with instructions when the file is missing.
#[must_use]
pub fn cpu_vectors(relative: &str) -> PathBuf {
    let root = std::env::var_os("NES_CPU_VECTORS")
        .map_or_else(|| workspace("test-roms/65x02"), PathBuf::from);
    require(root.join(relative), "run tools/fetch-test-roms.sh")
}

/// Your dump of Super Mario Bros. (World) for the NES.
///
/// # Panics
///
/// Panics with instructions when `NES_SMB1_ROM` does not name a file.
#[must_use]
pub fn smb1() -> PathBuf {
    from_env("NES_SMB1_ROM")
}

/// Your dump of the Famicom Disk System release of Super Mario Bros.
///
/// # Panics
///
/// Panics with instructions when `NES_SMB1_FDS` does not name a file.
#[must_use]
pub fn smb1_fds() -> PathBuf {
    from_env("NES_SMB1_FDS")
}

/// Your dump of the Famicom Disk System BIOS.
///
/// # Panics
///
/// Panics with instructions when `NES_FDS_BIOS` does not name a file.
#[must_use]
pub fn fds_bios() -> PathBuf {
    from_env("NES_FDS_BIOS")
}

/// A full-game Super Mario Bros. input recording in this project's replay
/// format.
///
/// # Panics
///
/// Panics with instructions when `NES_SMB1_REPLAY` does not name a file.
#[must_use]
pub fn smb1_replay() -> PathBuf {
    from_env("NES_SMB1_REPLAY")
}

fn from_env(name: &str) -> PathBuf {
    match std::env::var_os(name) {
        Some(path) => require(PathBuf::from(path), &format!("check {name}")),
        None => panic!("set {name} to the path of your own copy"),
    }
}

fn workspace(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

fn require(path: PathBuf, hint: &str) -> PathBuf {
    assert!(path.is_file(), "{} is missing: {hint}", path.display());
    path
}
