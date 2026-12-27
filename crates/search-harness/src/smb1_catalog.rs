//! Static SMB1 NROM level/data inventory with optional runtime coverage.

use std::collections::BTreeSet;
use std::fmt;

use nes_cartridge::Cartridge;
use serde::Serialize;

use crate::smb1::{Smb1CourseIdentity, Smb1RunTermination};

/// Stable schema identifier for the ROM-wide SMB1 inventory.
pub const SMB1_ROM_CATALOG_SCHEMA: &str = "nes-smb1-rom-level-catalog";
/// Current schema revision for [`Smb1RomCatalog`].
pub const SMB1_ROM_CATALOG_SCHEMA_VERSION: u32 = 1;
/// SHA-256 of the NROM release this catalog was written for.
pub const SMB1_TARGET_ROM_SHA256: &str =
    "0b3d9e1f01ed1668205bab34d6c82b0e281456e137352e4f36a9b2cfa3b66dea";

const SMB1_WORLD_COUNT: usize = 8;
const SMB1_AREA_DATASET_COUNT: usize = 34;
const SMB1_AREA_POINTER_COUNT: usize = 36;
/// CPU address of `WorldAddrOffsets` in the NROM release.
const SMB1_WORLD_TABLE_ADDRESS: u16 = 0x9CB4;

/// Coverage status for a statically known ROM candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1RomCoverage {
    /// No baseline replay was supplied, so runtime coverage was not sampled.
    NotSampled,
    /// At least one supplied own-core baseline loaded this identity.
    RuntimeSeen,
    /// Baseline replay(s) were supplied, but none loaded this identity.
    RomKnownUnvisited,
}

/// Runtime course identity observed while measuring one optional baseline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Smb1RomBaselineObservation {
    /// Human-readable source label, normally the movie filename.
    pub label: String,
    /// SHA-256 digest of the source movie.
    pub source_sha256: String,
    /// Whether the own-core run reached verified final victory.
    pub full_run_clear: bool,
    /// Terminal outcome of the own-core run.
    pub termination: Smb1RunTermination,
    /// Number of frame boundaries executed by the own core.
    pub executed_frames: usize,
    /// Unique course identities loaded by the own core.
    pub courses: Vec<Smb1CourseIdentity>,
}

/// A source course reference for a shared static data set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1RomCourseReference {
    /// Zero-based world number.
    pub world: u8,
    /// Area number selected by the SMB1 loader.
    pub area: u8,
}

/// One main world-table course slot resolved to its data pointers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RomCourseCandidate {
    /// Zero-based world number from the ROM world-offset table.
    pub world: u8,
    /// Zero-based area number within that world’s pointer-table slice.
    pub area: u8,
    /// Raw `AreaAddrOffsets` selector byte.
    pub area_pointer: u8,
    /// Decoded SMB1 area type: 0 water, 1 ground, 2 underground, 3 castle.
    pub area_type: u8,
    /// Human-readable area-type label derived from the ROM table layout.
    pub area_type_name: &'static str,
    /// Index selected in `AreaDataAddrLow/High`.
    pub area_data_index: u8,
    /// Index selected in `EnemyDataAddrLow/High`.
    pub enemy_data_index: u8,
    /// CPU address of the area-object stream header.
    pub area_data_address: u16,
    /// CPU address of the enemy-object stream.
    pub enemy_data_address: u16,
    /// Runtime coverage relative to the supplied controls.
    pub coverage: Smb1RomCoverage,
    /// Baseline labels that loaded this exact `(world, area, area_type)` tuple.
    pub observed_by: Vec<String>,
    /// Static reasons this course is worth a bounded no-pixel probe.
    pub potential: Vec<&'static str>,
    /// Boundary on the interpretation of this row.
    pub evidence_boundary: &'static str,
}

/// One unique area/enemy data pair present in the cartridge pointer tables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RomDatasetCandidate {
    /// Index shared by the area-data and enemy-data pointer tables after their
    /// type-specific offset has been applied.
    pub dataset_index: u8,
    /// Static area type represented by this pointer-table partition.
    pub area_type: u8,
    /// Human-readable area-type label.
    pub area_type_name: &'static str,
    /// CPU address of the area-object stream header.
    pub area_data_address: u16,
    /// CPU address of the enemy-object stream.
    pub enemy_data_address: u16,
    /// Main-world slots that reference this dataset.
    pub referenced_by: Vec<Smb1RomCourseReference>,
    /// Runtime coverage relative to the supplied controls.
    pub coverage: Smb1RomCoverage,
    /// Static reasons this data set is worth a bounded no-pixel probe.
    pub potential: Vec<&'static str>,
    /// Boundary on the interpretation of this row.
    pub evidence_boundary: &'static str,
}

/// A runtime course loaded by a baseline but absent from the main world table.
/// This preserves warp, bonus, and other alternate-area identities instead of
/// silently dropping them from the all-level inventory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RomRuntimeOnlyCourse {
    /// Full internal course identity.
    pub course: Smb1CourseIdentity,
    /// Baselines that loaded the course.
    pub observed_by: Vec<String>,
    /// Why this row is retained for follow-up.
    pub potential: Vec<&'static str>,
    /// Boundary on the interpretation of this row.
    pub evidence_boundary: &'static str,
}

/// Exact CPU locations used to resolve the SMB1 level/data tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1RomCatalogTables {
    /// `WorldAddrOffsets` CPU address.
    pub world_addr_offsets: u16,
    /// `AreaAddrOffsets` CPU address.
    pub area_addr_offsets: u16,
    /// `EnemyAddrHOffsets` CPU address.
    pub enemy_addr_h_offsets: u16,
    /// `EnemyDataAddrLow` CPU address.
    pub enemy_data_addr_low: u16,
    /// `EnemyDataAddrHigh` CPU address.
    pub enemy_data_addr_high: u16,
    /// `AreaDataHOffsets` CPU address.
    pub area_data_h_offsets: u16,
    /// `AreaDataAddrLow` CPU address.
    pub area_data_addr_low: u16,
    /// `AreaDataAddrHigh` CPU address.
    pub area_data_addr_high: u16,
    /// How the table family was located.
    pub locator: &'static str,
}

/// ROM-wide SMB1 level/data inventory consumed by the debugger and AI tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RomCatalog {
    /// Stable schema identifier.
    pub schema: &'static str,
    /// Schema revision.
    pub schema_version: u32,
    /// Target ROM SHA-256.
    pub rom_sha256: String,
    /// Mapper declared by the loaded ROM.
    pub mapper: u16,
    /// Variant identified by the table family.
    pub variant_id: &'static str,
    /// True when the file matches that release.
    pub target_rom_match: bool,
    /// Whether this report includes baseline replay execution.
    pub coverage_scope: &'static str,
    /// Exact static-table provenance.
    pub tables: Smb1RomCatalogTables,
    /// Optional baseline execution summaries.
    pub baselines: Vec<Smb1RomBaselineSummary>,
    /// All main world-table slots, including unusual/alternate entries.
    pub courses: Vec<Smb1RomCourseCandidate>,
    /// All unique type-partitioned area/enemy data sets.
    pub datasets: Vec<Smb1RomDatasetCandidate>,
    /// Runtime identities that did not resolve to a main world-table slot.
    pub runtime_only_courses: Vec<Smb1RomRuntimeOnlyCourse>,
}

/// Compact provenance retained for one optional baseline run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RomBaselineSummary {
    /// Human-readable source label.
    pub label: String,
    /// SHA-256 digest of the source movie.
    pub source_sha256: String,
    /// Whether the own-core run reached verified final victory.
    pub full_run_clear: bool,
    /// Terminal outcome.
    pub termination: Smb1RunTermination,
    /// Number of executed frame boundaries.
    pub executed_frames: usize,
    /// Number of distinct loaded course identities.
    pub distinct_courses: usize,
}

/// Build the static SMB1 catalog and merge optional own-core baseline coverage.
pub fn catalog_smb1_rom(
    cartridge: &Cartridge,
    rom_sha256: String,
    baselines: &[Smb1RomBaselineObservation],
) -> Result<Smb1RomCatalog, Smb1RomCatalogError> {
    let tables = locate_tables(cartridge)?;
    let data = read_catalog_table_bytes(cartridge, tables)?;
    let (mut courses, references) = build_courses(&data)?;

    merge_course_coverage(&mut courses, baselines);
    let datasets = build_datasets(
        &courses,
        &references,
        &data.area_low,
        &data.area_high,
        &data.enemy_low,
        &data.enemy_high,
        baselines,
    );
    let runtime_only_courses = runtime_only_courses(&courses, baselines);
    let baseline_summaries = baselines
        .iter()
        .map(|baseline| Smb1RomBaselineSummary {
            label: baseline.label.clone(),
            source_sha256: baseline.source_sha256.clone(),
            full_run_clear: baseline.full_run_clear,
            termination: baseline.termination,
            executed_frames: baseline.executed_frames,
            distinct_courses: baseline.courses.len(),
        })
        .collect::<Vec<_>>();

    Ok(Smb1RomCatalog {
        schema: SMB1_ROM_CATALOG_SCHEMA,
        schema_version: SMB1_ROM_CATALOG_SCHEMA_VERSION,
        target_rom_match: rom_sha256 == SMB1_TARGET_ROM_SHA256,
        rom_sha256,
        mapper: cartridge.header.mapper,
        variant_id: "smb1-nes-world-nrom",
        coverage_scope: if baselines.is_empty() {
            "static-rom-only; runtime coverage not sampled"
        } else {
            "static-rom-plus-own-core-baseline-replays"
        },
        tables,
        baselines: baseline_summaries,
        courses,
        datasets,
        runtime_only_courses,
    })
}

struct Smb1RomCatalogTableBytes {
    area_offsets: Vec<u8>,
    world_offsets: Vec<u8>,
    enemy_high_offsets: Vec<u8>,
    area_high_offsets: Vec<u8>,
    enemy_low: Vec<u8>,
    enemy_high: Vec<u8>,
    area_low: Vec<u8>,
    area_high: Vec<u8>,
}

fn read_catalog_table_bytes(
    cartridge: &Cartridge,
    tables: Smb1RomCatalogTables,
) -> Result<Smb1RomCatalogTableBytes, Smb1RomCatalogError> {
    let prg = cartridge.prg_rom.as_slice();
    Ok(Smb1RomCatalogTableBytes {
        area_offsets: read_bytes(prg, tables.area_addr_offsets, SMB1_AREA_POINTER_COUNT)?,
        world_offsets: read_bytes(prg, tables.world_addr_offsets, SMB1_WORLD_COUNT)?,
        enemy_high_offsets: read_bytes(prg, tables.enemy_addr_h_offsets, 4)?,
        area_high_offsets: read_bytes(prg, tables.area_data_h_offsets, 4)?,
        enemy_low: read_bytes(prg, tables.enemy_data_addr_low, SMB1_AREA_DATASET_COUNT)?,
        enemy_high: read_bytes(prg, tables.enemy_data_addr_high, SMB1_AREA_DATASET_COUNT)?,
        area_low: read_bytes(prg, tables.area_data_addr_low, SMB1_AREA_DATASET_COUNT)?,
        area_high: read_bytes(prg, tables.area_data_addr_high, SMB1_AREA_DATASET_COUNT)?,
    })
}

fn build_courses(
    data: &Smb1RomCatalogTableBytes,
) -> Result<
    (
        Vec<Smb1RomCourseCandidate>,
        Vec<Vec<Smb1RomCourseReference>>,
    ),
    Smb1RomCatalogError,
> {
    let mut courses = Vec::with_capacity(SMB1_AREA_POINTER_COUNT);
    let mut references = vec![Vec::new(); SMB1_AREA_DATASET_COUNT];
    for world in 0..SMB1_WORLD_COUNT {
        let start = usize::from(data.world_offsets[world]);
        let end = data
            .world_offsets
            .get(world + 1)
            .copied()
            .map_or(SMB1_AREA_POINTER_COUNT, usize::from);
        if start >= end || end > SMB1_AREA_POINTER_COUNT {
            return Err(Smb1RomCatalogError(format!(
                "invalid SMB1 world offset range for world {world}: {start}..{end}"
            )));
        }
        for (global_index, area_pointer) in
            data.area_offsets[start..end].iter().copied().enumerate()
        {
            let global_index = start + global_index;
            let area = u8::try_from(global_index - start).map_err(|_| {
                Smb1RomCatalogError("SMB1 area number does not fit in u8".to_string())
            })?;
            let area_type = (area_pointer & 0x60) >> 5;
            let area_data_index = data.area_high_offsets[usize::from(area_type)]
                .checked_add(area_pointer & 0x1f)
                .ok_or_else(|| Smb1RomCatalogError("area data index overflow".to_string()))?;
            let enemy_data_index = data.enemy_high_offsets[usize::from(area_type)]
                .checked_add(area_pointer & 0x1f)
                .ok_or_else(|| Smb1RomCatalogError("enemy data index overflow".to_string()))?;
            if usize::from(area_data_index) >= SMB1_AREA_DATASET_COUNT
                || usize::from(enemy_data_index) >= SMB1_AREA_DATASET_COUNT
            {
                return Err(Smb1RomCatalogError(format!(
                    "SMB1 course {world}:{area} points outside the data tables"
                )));
            }
            let reference = Smb1RomCourseReference {
                world: u8::try_from(world).unwrap_or(u8::MAX),
                area,
            };
            references[usize::from(area_data_index)].push(reference);
            if area_data_index != enemy_data_index {
                references[usize::from(enemy_data_index)].push(reference);
            }
            courses.push(Smb1RomCourseCandidate {
                world: u8::try_from(world).unwrap_or(u8::MAX),
                area,
                area_pointer,
                area_type,
                area_type_name: area_type_name(area_type),
                area_data_index,
                enemy_data_index,
                area_data_address: pointer_at(&data.area_low, &data.area_high, area_data_index),
                enemy_data_address: pointer_at(&data.enemy_low, &data.enemy_high, enemy_data_index),
                coverage: Smb1RomCoverage::NotSampled,
                observed_by: Vec::new(),
                potential: potential_tags(area_type),
                evidence_boundary:
                    "static pointer-table identity; no gameplay reachability or speedup is implied",
            });
        }
    }
    Ok((courses, references))
}

fn build_datasets(
    courses: &[Smb1RomCourseCandidate],
    references: &[Vec<Smb1RomCourseReference>],
    area_low: &[u8],
    area_high: &[u8],
    enemy_low: &[u8],
    enemy_high: &[u8],
    baselines: &[Smb1RomBaselineObservation],
) -> Vec<Smb1RomDatasetCandidate> {
    (0..SMB1_AREA_DATASET_COUNT)
        .map(|dataset_index| {
            let area_type = dataset_type(dataset_index);
            let referenced_by = references[dataset_index].clone();
            let observed_by = courses
                .iter()
                .filter(|course| {
                    usize::from(course.area_data_index) == dataset_index
                        || usize::from(course.enemy_data_index) == dataset_index
                })
                .flat_map(|course| course.observed_by.iter().cloned())
                .collect::<BTreeSet<_>>();
            let coverage = coverage_for(observed_by.is_empty(), baselines);
            Smb1RomDatasetCandidate {
                dataset_index: u8::try_from(dataset_index).unwrap_or(u8::MAX),
                area_type,
                area_type_name: area_type_name(area_type),
                area_data_address: pointer_at(
                    area_low,
                    area_high,
                    u8::try_from(dataset_index).unwrap_or(u8::MAX),
                ),
                enemy_data_address: pointer_at(
                    enemy_low,
                    enemy_high,
                    u8::try_from(dataset_index).unwrap_or(u8::MAX),
                ),
                referenced_by,
                coverage,
                potential: potential_tags(area_type),
                evidence_boundary: "static data-table identity; bytes still require own-core producer/consumer tracing",
            }
        })
        .collect()
}

fn merge_course_coverage(
    courses: &mut [Smb1RomCourseCandidate],
    baselines: &[Smb1RomBaselineObservation],
) {
    for course in courses {
        for baseline in baselines {
            if baseline.courses.iter().any(|observed| {
                observed.world == course.world
                    && observed.area == course.area
                    && observed.area_type == course.area_type
            }) {
                course.observed_by.push(baseline.label.clone());
            }
        }
        course.observed_by.sort();
        course.observed_by.dedup();
        course.coverage = if baselines.is_empty() {
            Smb1RomCoverage::NotSampled
        } else if course.observed_by.is_empty() {
            Smb1RomCoverage::RomKnownUnvisited
        } else {
            Smb1RomCoverage::RuntimeSeen
        };
    }
}

fn runtime_only_courses(
    courses: &[Smb1RomCourseCandidate],
    baselines: &[Smb1RomBaselineObservation],
) -> Vec<Smb1RomRuntimeOnlyCourse> {
    let mut result = Vec::new();
    for baseline in baselines {
        for course in &baseline.courses {
            let in_main_table = courses.iter().any(|candidate| {
                candidate.world == course.world
                    && candidate.area == course.area
                    && candidate.area_type == course.area_type
            });
            if in_main_table {
                continue;
            }
            if let Some(existing) = result
                .iter_mut()
                .find(|entry: &&mut Smb1RomRuntimeOnlyCourse| entry.course == *course)
            {
                existing.observed_by.push(baseline.label.clone());
            } else {
                result.push(Smb1RomRuntimeOnlyCourse {
                    course: *course,
                    observed_by: vec![baseline.label.clone()],
                    potential: potential_tags(course.area_type),
                    evidence_boundary: "runtime identity observed outside the main world pointer table; data-source resolution remains open",
                });
            }
        }
    }
    for entry in &mut result {
        entry.observed_by.sort();
        entry.observed_by.dedup();
    }
    result.sort_by_key(|entry| {
        (
            entry.course.world,
            entry.course.level,
            entry.course.area,
            entry.course.area_type,
        )
    });
    result
}

fn coverage_for(no_observation: bool, baselines: &[Smb1RomBaselineObservation]) -> Smb1RomCoverage {
    if baselines.is_empty() {
        Smb1RomCoverage::NotSampled
    } else if no_observation {
        Smb1RomCoverage::RomKnownUnvisited
    } else {
        Smb1RomCoverage::RuntimeSeen
    }
}

fn dataset_type(dataset_index: usize) -> u8 {
    if dataset_index < 3 {
        0
    } else if dataset_index < 25 {
        1
    } else if dataset_index < 28 {
        2
    } else {
        3
    }
}

fn area_type_name(area_type: u8) -> &'static str {
    match area_type {
        0 => "water",
        1 => "ground",
        2 => "underground",
        3 => "castle",
        _ => "unknown",
    }
}

fn potential_tags(area_type: u8) -> Vec<&'static str> {
    let mut tags = vec![
        "object_slot_order",
        "collision_timing",
        "parser_timing",
        "downstream_control_flow",
    ];
    tags.push(match area_type {
        0 => "underwater_physics_and_fish",
        1 => "ground_movement_and_scroll",
        2 => "underground_parser_and_warp",
        3 => "castle_transition_and_flagpole",
        _ => "unclassified_area_type",
    });
    tags
}

fn pointer_at(low: &[u8], high: &[u8], index: u8) -> u16 {
    let index = usize::from(index);
    u16::from_le_bytes([low[index], high[index]])
}

/// Resolve the SMB1 NROM level/data pointer-table family in one cartridge.
///
/// This is the single source of truth for where the SMB1 world, area and
/// enemy pointer tables live; every ROM-derived SMB1 consumer resolves them
/// through this function instead of hard-coding CPU addresses.
pub fn smb1_rom_tables(cartridge: &Cartridge) -> Result<Smb1RomCatalogTables, Smb1RomCatalogError> {
    locate_tables(cartridge)
}

/// Resolve the same pointer-table family inside any CPU-mapped memory window.
///
/// `base` is the CPU address of `bytes[0]`. The cartridge path is this with
/// `base` fixed at `$8000`; the FDS build of the same game keeps its level
/// data in writable program RAM at `$6000`, so the table family is identical
/// but every address in it is 8 KiB lower. Nothing else about the layout
/// changes, which is why this takes a base rather than a second copy of the
/// resolver.
///
/// # Errors
///
/// Returns an error when the window does not contain exactly one copy of the
/// `AreaAddrOffsets` signature with its expected neighbouring partitions.
pub fn smb1_tables_in_window(
    bytes: &[u8],
    base: u16,
) -> Result<Smb1RomCatalogTables, Smb1RomCatalogError> {
    locate_tables_in_window(bytes, base)
}

/// Read `length` bytes at one CPU address inside a window based at `base`.
///
/// # Errors
///
/// Returns an error when the requested range falls outside the window.
pub fn smb1_window_bytes(
    bytes: &[u8],
    base: u16,
    address: u16,
    length: usize,
) -> Result<Vec<u8>, Smb1RomCatalogError> {
    read_window(bytes, base, address, length)
}

/// Read `length` bytes of PRG at one CPU address, failing closed off the end.
pub fn smb1_rom_bytes(
    cartridge: &Cartridge,
    address: u16,
    length: usize,
) -> Result<Vec<u8>, Smb1RomCatalogError> {
    read_bytes(&cartridge.prg_rom, address, length)
}

/// Number of world slots in the SMB1 world-offset table.
pub const SMB1_WORLD_TABLE_LEN: usize = SMB1_WORLD_COUNT;
/// Number of area-pointer slots shared by all worlds.
pub const SMB1_AREA_POINTER_TABLE_LEN: usize = SMB1_AREA_POINTER_COUNT;
/// Number of type-partitioned area/enemy data sets.
pub const SMB1_AREA_DATASET_TABLE_LEN: usize = SMB1_AREA_DATASET_COUNT;

fn locate_tables(cartridge: &Cartridge) -> Result<Smb1RomCatalogTables, Smb1RomCatalogError> {
    validate_nrom(cartridge)?;
    locate_tables_in_window(&cartridge.prg_rom, 0x8000)
}

fn validate_nrom(cartridge: &Cartridge) -> Result<(), Smb1RomCatalogError> {
    if cartridge.header.mapper != 0 {
        return Err(Smb1RomCatalogError(format!(
            "SMB1 NROM catalog requires mapper 0, found mapper {}",
            cartridge.header.mapper
        )));
    }
    if cartridge.prg_rom.len() < 0x8000 {
        return Err(Smb1RomCatalogError(format!(
            "SMB1 NROM catalog requires 32 KiB PRG, found {} bytes",
            cartridge.prg_rom.len()
        )));
    }
    Ok(())
}

fn locate_tables_in_window(
    prg: &[u8],
    base: u16,
) -> Result<Smb1RomCatalogTables, Smb1RomCatalogError> {
    let offset = locate_world_table(prg, base)?;
    let world_addr_offsets = cpu_address(offset, base)?;
    let area_addr_offsets = world_addr_offsets
        .checked_add(8)
        .ok_or_else(|| Smb1RomCatalogError("SMB1 table address overflow".to_string()))?;
    let enemy_addr_h_offsets = area_addr_offsets
        .checked_add(36)
        .ok_or_else(|| Smb1RomCatalogError("SMB1 table address overflow".to_string()))?;
    let enemy_data_addr_low = enemy_addr_h_offsets + 4;
    let enemy_data_addr_high = enemy_data_addr_low + 34;
    let area_data_h_offsets = enemy_data_addr_high + 34;
    let area_data_addr_low = area_data_h_offsets + 4;
    let area_data_addr_high = area_data_addr_low + 34;
    for address in [
        enemy_data_addr_low,
        enemy_data_addr_high,
        area_data_addr_low,
        area_data_addr_high,
    ] {
        let _ = read_window(prg, base, address, SMB1_AREA_DATASET_COUNT)?;
    }
    Ok(Smb1RomCatalogTables {
        world_addr_offsets,
        area_addr_offsets,
        enemy_addr_h_offsets,
        enemy_data_addr_low,
        enemy_data_addr_high,
        area_data_h_offsets,
        area_data_addr_low,
        area_data_addr_high,
        locator: "unique offset tables with the structure of SMB1's world and area tables",
    })
}

/// Find the block of tables that starts with `WorldAddrOffsets`.
///
/// The tables are recognized by the constraints they satisfy rather than by
/// their contents, which stay in the user's ROM.
fn locate_world_table(prg: &[u8], base: u16) -> Result<usize, Smb1RomCatalogError> {
    const BLOCK: usize =
        SMB1_WORLD_COUNT + SMB1_AREA_POINTER_COUNT + 4 + 2 * SMB1_AREA_DATASET_COUNT;

    let matches = prg
        .windows(BLOCK + 4)
        .enumerate()
        .filter(|(_, block)| {
            let (worlds, rest) = block.split_at(SMB1_WORLD_COUNT);
            let (pointers, rest) = rest.split_at(SMB1_AREA_POINTER_COUNT);
            is_world_table(worlds)
                && partitions_datasets(&rest[..4], pointers)
                && partitions_datasets(&block[BLOCK..], pointers)
        })
        .map(|(offset, _)| offset)
        .collect::<Vec<_>>();
    let expected = usize::from(SMB1_WORLD_TABLE_ADDRESS.wrapping_sub(base));
    match matches.as_slice() {
        [offset] => Ok(*offset),
        [] => Err(Smb1RomCatalogError(
            "SMB1 area tables were not found in PRG".to_string(),
        )),
        many if many.contains(&expected) => Ok(expected),
        many => Err(Smb1RomCatalogError(format!(
            "SMB1 area tables are ambiguous ({} matches)",
            many.len()
        ))),
    }
}

/// The first area of each world: rising from zero, several areas per world.
fn is_world_table(worlds: &[u8]) -> bool {
    worlds[0] == 0
        && worlds
            .windows(2)
            .all(|pair| pair[1] > pair[0] && pair[1] - pair[0] >= 3)
        && worlds
            .iter()
            .all(|first| usize::from(*first) < SMB1_AREA_POINTER_COUNT)
}

/// Return whether `starts` splits the data sets into one run per area type,
/// with every area pointer selecting a set inside the table.
fn partitions_datasets(starts: &[u8], pointers: &[u8]) -> bool {
    starts.contains(&0)
        && (0..4).all(|a| (0..a).all(|b| starts[a] != starts[b]))
        && pointers.iter().all(|pointer| {
            let start = starts[usize::from(pointer >> 5 & 3)];
            usize::from(start) + usize::from(pointer & 0x1F) < SMB1_AREA_DATASET_COUNT
        })
}

fn cpu_address(prg_offset: usize, base: u16) -> Result<u16, Smb1RomCatalogError> {
    let offset = u16::try_from(prg_offset)
        .map_err(|_| Smb1RomCatalogError("PRG offset does not fit in CPU address".to_string()))?;
    base.checked_add(offset)
        .ok_or_else(|| Smb1RomCatalogError("CPU address overflow".to_string()))
}

fn read_bytes(prg: &[u8], address: u16, length: usize) -> Result<Vec<u8>, Smb1RomCatalogError> {
    read_window(prg, 0x8000, address, length)
}

fn read_window(
    prg: &[u8],
    base: u16,
    address: u16,
    length: usize,
) -> Result<Vec<u8>, Smb1RomCatalogError> {
    let offset = usize::from(address.saturating_sub(base));
    let end = offset
        .checked_add(length)
        .ok_or_else(|| Smb1RomCatalogError("PRG table length overflow".to_string()))?;
    if address < base || end > prg.len() {
        return Err(Smb1RomCatalogError(format!(
            "CPU table ${address:04X}..${:04X} is outside PRG",
            address.wrapping_add(u16::try_from(length).unwrap_or(u16::MAX))
        )));
    }
    Ok(prg[offset..end].to_vec())
}

/// Error returned when the ROM does not match the supported SMB1 NROM table family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Smb1RomCatalogError(pub String);

impl fmt::Display for Smb1RomCatalogError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for Smb1RomCatalogError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_cartridge() -> Cartridge {
        let mut bytes = vec![0; 16 + 0x8000 + 0x2000];
        bytes[..4].copy_from_slice(b"NES\x1a");
        bytes[4] = 2;
        bytes[5] = 1;
        let prg = &mut bytes[16..16 + 0x8000];
        let table_offset = 0x1cbc;
        // Made-up tables with the real layout: four areas per world, all of
        // them ground areas, and nine data sets for each of the other types.
        for world in 0..SMB1_WORLD_COUNT {
            prg[table_offset - 8 + world] = u8::try_from(world * 4).unwrap_or_default();
        }
        for area in 0..SMB1_AREA_POINTER_COUNT {
            prg[table_offset + area] = 0x20 | u8::try_from(area % 7).unwrap_or_default();
        }
        let partitions = [7, 0, 16, 25];
        prg[table_offset + 36..table_offset + 40].copy_from_slice(&partitions);
        for index in 0..SMB1_AREA_DATASET_COUNT {
            prg[table_offset + 40 + index] = u8::try_from(index).unwrap_or_default();
            prg[table_offset + 74 + index] = 0x80;
            prg[table_offset + 112 + index] = u8::try_from(index).unwrap_or_default();
            prg[table_offset + 146 + index] = 0x80;
        }
        prg[table_offset + 108..table_offset + 112].copy_from_slice(&partitions);
        Cartridge::from_bytes(&bytes).expect("synthetic cartridge should parse")
    }

    #[test]
    fn catalog_lists_all_world_slots_without_runtime_sampling() {
        let catalog = catalog_smb1_rom(&synthetic_cartridge(), "other-rom".to_string(), &[])
            .expect("synthetic SMB1 table family should parse");
        assert_eq!(catalog.courses.len(), SMB1_AREA_POINTER_COUNT);
        assert_eq!(catalog.datasets.len(), SMB1_AREA_DATASET_COUNT);
        assert!(catalog
            .courses
            .iter()
            .all(|course| course.coverage == Smb1RomCoverage::NotSampled));
        assert_eq!(catalog.tables.area_addr_offsets, 0x9cbc);
    }

    #[test]
    fn catalog_marks_runtime_seen_and_unvisited_rows() {
        let baseline = Smb1RomBaselineObservation {
            label: "fast-control.fm2".to_string(),
            source_sha256: "source".to_string(),
            full_run_clear: true,
            termination: Smb1RunTermination::FinalVictory,
            executed_frames: 100,
            courses: vec![Smb1CourseIdentity {
                world: 0,
                level: 0,
                area: 0,
                area_type: 1,
            }],
        };
        let catalog = catalog_smb1_rom(
            &synthetic_cartridge(),
            SMB1_TARGET_ROM_SHA256.to_string(),
            &[baseline],
        )
        .expect("synthetic SMB1 table family should parse");
        assert_eq!(catalog.courses[0].coverage, Smb1RomCoverage::RuntimeSeen);
        assert_eq!(
            catalog.courses[1].coverage,
            Smb1RomCoverage::RomKnownUnvisited
        );
        assert_eq!(catalog.courses[0].observed_by, vec!["fast-control.fm2"]);
        assert_eq!(
            catalog.coverage_scope,
            "static-rom-plus-own-core-baseline-replays"
        );
    }
}
