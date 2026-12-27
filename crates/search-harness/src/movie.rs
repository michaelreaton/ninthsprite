//! Format detection and canonical loading for emulator movie files.

use std::path::Path;

use nes_core::{InputAudit, LegalityMode, Replay, ReplayError};

use crate::{import_fm2, parse_fcm, BaselineRun, Bk2Error, FcmError, Fm2Error, Fm2Metadata};

/// Movie formats that can be identified by the loader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovieFormat {
    /// This repository's ROM-bound deterministic replay container.
    NesReplay,
    /// FCEUX 2.x text movie.
    Fm2,
    /// BizHawk ZIP movie.
    Bk2,
    /// FCEUX TAS Editor project/movie container.
    Fm3,
    /// Legacy FCE-Ultra movie.
    Fcm,
    /// Legacy Famtasia movie.
    Fmv,
    /// Legacy VirtuaNES movie.
    Vmv,
    /// lsnes movie container.
    Lsmv,
    /// Legacy BizHawk text movie.
    Bkm,
}

impl MovieFormat {
    /// Identify a format from a path extension, returning `None` for unknown extensions.
    #[must_use]
    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "replay" | "nesreplay" => Some(Self::NesReplay),
            "fm2" => Some(Self::Fm2),
            "fm3" => Some(Self::Fm3),
            "bk2" => Some(Self::Bk2),
            "fcm" => Some(Self::Fcm),
            "fmv" => Some(Self::Fmv),
            "vmv" => Some(Self::Vmv),
            "lsmv" => Some(Self::Lsmv),
            "bkm" => Some(Self::Bkm),
            _ => None,
        }
    }

    /// Report the decoder boundary currently available for this format.
    #[must_use]
    pub const fn decoder_status(self) -> DecoderStatus {
        match self {
            Self::NesReplay => DecoderStatus::CanonicalReplay,
            Self::Fm2 | Self::Fcm | Self::Bk2 => DecoderStatus::FrameInputs,
            Self::Fm3 | Self::Fmv | Self::Vmv | Self::Lsmv | Self::Bkm => {
                DecoderStatus::RegisteredOnly
            }
        }
    }
}

/// Decoder availability for a recognized source format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderStatus {
    /// The repository's replay schema can be decoded directly.
    CanonicalReplay,
    /// A source adapter produces canonical frame inputs.
    FrameInputs,
    /// The extension/container is recognized and safely probed, but no frame
    /// input decoder is enabled yet.
    RegisteredOnly,
}

/// Read-only metadata for a recognized movie file, including future formats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MovieProbe {
    /// Detected source format.
    pub format: MovieFormat,
    /// SHA-256 digest of the source bytes.
    pub source_sha256: [u8; 32],
    /// Source byte length.
    pub byte_len: usize,
    /// Current decoder boundary.
    pub decoder_status: DecoderStatus,
}

/// Startup state that the own-core loader actually applies before replaying
/// source inputs.
///
/// The distinction is intentional: a legacy movie can carry a serialized
/// state hash without this loader applying the foreign state bytes. Such a
/// hash belongs in [`InitialStateProvenance::embedded_sha256`], not here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppliedInitialState {
    /// The own core was initialized with its deterministic clean-reset path.
    CleanReset,
    /// A serialized state identified by this digest was applied.
    AppliedStateSha256([u8; 32]),
}

/// Applied startup provenance plus source-container metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InitialStateProvenance {
    /// State actually used to initialize the own core.
    pub applied: AppliedInitialState,
    /// State hash carried by the source container but not necessarily applied.
    pub embedded_sha256: Option<[u8; 32]>,
}

/// A source movie normalized to the canonical replay stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedMovie {
    /// Source format selected by the loader.
    pub format: MovieFormat,
    /// SHA-256 digest of the original source file.
    pub source_sha256: [u8; 32],
    /// ROM-bound deterministic frame inputs.
    pub replay: Replay,
    /// Non-blocking audit of physically contradictory input samples. Replay
    /// execution preserves those raw bits; search/promotion may reject them
    /// through its explicit strict policy.
    pub input_audit: InputAudit,
    /// Source-container RAM initialization metadata retained for audit. The
    /// own core does not apply this metadata until its source semantics are
    /// implemented explicitly.
    pub source_ram_init: Option<SourceRamInitMetadata>,
    /// Explicit distinction between applied startup state and source metadata.
    pub initial_state_provenance: InitialStateProvenance,
}

/// RAM initialization metadata carried by a source emulator movie.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceRamInitMetadata {
    /// Source emulator option, when present.
    pub option: Option<i64>,
    /// Source emulator seed, when present.
    pub seed: Option<i64>,
}

/// Errors returned by the cross-format loader.
#[derive(Debug)]
pub enum MovieLoadError {
    /// The source file could not be read.
    Io(std::io::Error),
    /// The extension is not registered in the loader.
    UnknownFormat,
    /// The format is recognized but its decoder is not yet enabled.
    UnsupportedFormat(MovieFormat),
    /// Internal replay decoding failed.
    Replay(ReplayError),
    /// FM2 decoding failed.
    Fm2(Fm2Error),
    /// FCM decoding failed.
    Fcm(FcmError),
    /// BK2 decoding failed.
    Bk2(Bk2Error),
}

impl std::fmt::Display for MovieLoadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "movie read failed: {error}"),
            Self::UnknownFormat => formatter.write_str("movie format is not recognized"),
            Self::UnsupportedFormat(format) => write!(
                formatter,
                "movie format {format:?} is recognized but not decoded yet"
            ),
            Self::Replay(error) => write!(formatter, "replay decode failed: {error}"),
            Self::Fm2(error) => write!(formatter, "FM2 load failed: {error}"),
            Self::Fcm(error) => write!(formatter, "FCM load failed: {error}"),
            Self::Bk2(error) => write!(formatter, "BK2 load failed: {error}"),
        }
    }
}

impl std::error::Error for MovieLoadError {}

/// Probe a movie path without requiring a frame-input decoder.
pub fn probe_movie_file(path: &Path) -> Result<MovieProbe, MovieLoadError> {
    let bytes = std::fs::read(path).map_err(MovieLoadError::Io)?;
    let format = MovieFormat::from_path(path).ok_or(MovieLoadError::UnknownFormat)?;
    Ok(MovieProbe {
        format,
        source_sha256: nes_cartridge::sha256::sha256(&bytes),
        byte_len: bytes.len(),
        decoder_status: format.decoder_status(),
    })
}

/// Load a movie file and normalize its frame inputs for the supplied ROM.
pub fn load_movie_file(
    path: &Path,
    rom_bytes: &[u8],
    legality_mode: LegalityMode,
) -> Result<LoadedMovie, MovieLoadError> {
    load_movie_file_with_policy(path, rom_bytes, legality_mode, true)
}

/// Load a source movie for faithful replay.  The raw controller masks are
/// never normalized or rejected here; callers receive an [`InputAudit`] and
/// can display the anomaly while the own core reproduces the source exactly.
pub fn load_movie_file_for_replay(
    path: &Path,
    rom_bytes: &[u8],
) -> Result<LoadedMovie, MovieLoadError> {
    load_movie_file_with_policy(path, rom_bytes, LegalityMode::Permissive, false)
}

fn load_movie_file_with_policy(
    path: &Path,
    rom_bytes: &[u8],
    legality_mode: LegalityMode,
    reject_illegal: bool,
) -> Result<LoadedMovie, MovieLoadError> {
    let bytes = std::fs::read(path).map_err(MovieLoadError::Io)?;
    let format = MovieFormat::from_path(path).ok_or(MovieLoadError::UnknownFormat)?;
    let source_sha256 = nes_cartridge::sha256::sha256(&bytes);
    let (replay, embedded_sha256, source_ram_init) = match format {
        MovieFormat::NesReplay => {
            let replay = Replay::decode(&bytes).map_err(MovieLoadError::Replay)?;
            replay
                .validate_for_replay(&nes_cartridge::sha256::sha256(rom_bytes))
                .map_err(MovieLoadError::Replay)?;
            if reject_illegal {
                crate::validate_inputs(&replay.inputs, legality_mode)
                    .map_err(MovieLoadError::Replay)?;
            }
            (replay, None, None)
        }
        MovieFormat::Fm2 => {
            let imported =
                import_fm2(&bytes, rom_bytes, legality_mode).map_err(MovieLoadError::Fm2)?;
            (
                imported.replay,
                None,
                source_ram_init_from_fm2(&imported.movie.metadata),
            )
        }
        MovieFormat::Fcm => {
            let movie = parse_fcm(&bytes).map_err(MovieLoadError::Fcm)?;
            let embedded_sha256 = movie.metadata.embedded_savestate_sha256;
            let replay = movie
                .to_replay(rom_bytes, legality_mode)
                .map_err(MovieLoadError::Fcm)?;
            (replay, embedded_sha256, None)
        }
        MovieFormat::Bk2 => {
            let replay = crate::bk2::parse_bk2(&bytes)
                .map_err(MovieLoadError::Bk2)?
                .to_replay(rom_bytes, legality_mode)
                .map_err(MovieLoadError::Bk2)?;
            (replay, None, None)
        }
        unsupported => return Err(MovieLoadError::UnsupportedFormat(unsupported)),
    };
    let embedded_sha256 =
        embedded_sha256.or_else(|| nonzero_hash(&replay.header.initial_state_sha256));
    let input_audit = replay.audit_inputs();
    Ok(LoadedMovie {
        format,
        source_sha256,
        replay,
        input_audit,
        source_ram_init,
        initial_state_provenance: InitialStateProvenance {
            applied: AppliedInitialState::CleanReset,
            embedded_sha256,
        },
    })
}

/// Convert an imported FCEUX baseline to the cross-format loaded representation.
#[must_use]
pub fn loaded_from_fm2(baseline: BaselineRun) -> LoadedMovie {
    let embedded_sha256 = nonzero_hash(&baseline.replay.header.initial_state_sha256);
    let source_ram_init = source_ram_init_from_fm2(&baseline.movie.metadata);
    let input_audit = baseline.replay.audit_inputs();
    LoadedMovie {
        format: MovieFormat::Fm2,
        source_sha256: baseline.source_sha256,
        replay: baseline.replay,
        input_audit,
        source_ram_init,
        initial_state_provenance: InitialStateProvenance {
            applied: AppliedInitialState::CleanReset,
            embedded_sha256,
        },
    }
}

fn source_ram_init_from_fm2(metadata: &Fm2Metadata) -> Option<SourceRamInitMetadata> {
    if metadata.ram_init_option.is_none() && metadata.ram_init_seed.is_none() {
        return None;
    }
    Some(SourceRamInitMetadata {
        option: metadata.ram_init_option,
        seed: metadata.ram_init_seed,
    })
}

fn nonzero_hash(hash: &[u8; 32]) -> Option<[u8; 32]> {
    hash.iter().any(|byte| *byte != 0).then_some(*hash)
}
