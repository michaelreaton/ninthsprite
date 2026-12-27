//! NES Emulator CLI entry point for ROM inspection and conformance runs.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use nes_core::{ExecutionEngine, NesMachine, NromAceSeed, Operation};
use nes_debugger::{
    trace_execution_surface, BreakpointKind, ControlFlowTransferEvent, ControlFlowTransferReport,
    CpuAddressRegion, Debugger, ExecutionSurfaceEvent, ExecutionSurfaceReport, MapperTraceState,
    StackTableDispatchEvent, StackTableDispatchFetchEvent, StackTableDispatchFollowupEvent,
    StackTableDispatchHistogramEntry, StackTableDispatchLevelHistogramEntry,
    StackTableDispatchReport, StackTableDispatchSiteHistogramEntry, StepUnit, StopReason,
};
use nes_disasm::{
    analyze, disassemble, disassemble_bytes, disassemble_machine, is_static_prg_address,
    scan_indirect_jumps, scan_stack_table_dispatches, SymbolTable,
};
use nes_runner::ace_probe::{
    build_ace_candidate_manifest, build_fds_ace_audit_report, build_mapper40_ace_chain_report,
    build_mapper40_ace_probe_report, build_nrom_ace_probe_report,
    build_smb1_nrom_dispatch_probe_report, fds_to_nrom_translation_matrix,
};
use nes_runner::benchmark::{benchmark_rom, BenchmarkConfig};
use nes_runner::blargg::{run_blargg, BlarggOutcome};
use nes_runner::inspect_rom_file;
use nes_runner::test_suite::{run_manifest, SuiteCaseResult, SuiteOptions};
use nes_runner::vectors::run_vectors;
use serde::Serialize;

#[derive(Debug, Serialize)]
struct AceIndirectJumpReport {
    address: u16,
    pointer: u16,
    physical_prg_offset: Option<usize>,
    reachable_from_reset_analysis: bool,
    reachable_from_vector_analysis: bool,
}

#[derive(Debug, Serialize)]
struct AceStackTableReport {
    helper_address: u16,
    helper_length: u8,
    helper_exit_offset: u8,
    table_pointer_address: u16,
    target_pointer_address: u16,
    call_address: u16,
    table_address: u16,
    physical_prg_offset: Option<usize>,
    targets: Vec<u16>,
    raw_targets: Vec<u16>,
    first_non_static_target: Option<u16>,
    first_non_static_target_index: Option<usize>,
    reachable_from_reset_analysis: bool,
    reachable_from_vector_analysis: bool,
}

#[derive(Debug, Serialize)]
struct AceExecutionEventReport {
    instruction_index: u64,
    cpu_cycles: u64,
    source_pc: u16,
    target_pc: u16,
    source_region: &'static str,
    target_region: &'static str,
    opcode: u8,
    mapper: MapperTraceReport,
}

#[derive(Debug, Serialize)]
struct MapperTraceReport {
    mapper_id: u16,
    prg_bank: Option<u8>,
    irq_enabled: bool,
    irq_pending: bool,
    irq_counter: u16,
}

#[derive(Debug, Serialize)]
struct AceBusAccessReport {
    instruction_index: u64,
    cpu_cycles: u64,
    frame: u64,
    scanline: u16,
    dot: u16,
    address: u16,
    value: u8,
    kind: &'static str,
}

#[derive(Debug, Serialize)]
struct AceSmb1DispatchContextReport {
    operation_mode: u8,
    operation_mode_task: u8,
    level_number: u8,
    world_number: u8,
    area_number: u8,
    area_type: u8,
    engine_subroutine: u8,
    player_state: u8,
    frame_rule: u8,
}

#[derive(Debug, Serialize)]
struct AceSelectorOriginReport {
    source_kind: &'static str,
    source_pc: Option<u16>,
    source_opcode: Option<u8>,
    source_address: Option<u16>,
    source_value: Option<u8>,
    mask: Option<u8>,
    controller_lineage: &'static str,
    source_instruction_index: Option<u64>,
    source_input_frame: Option<usize>,
    source_ppu_frame: Option<u64>,
    source_scanline: Option<u16>,
    source_dot: Option<u16>,
}

#[derive(Debug, Serialize)]
struct AceStackTableDispatchEventReport {
    input_frame: Option<usize>,
    instruction_index: u64,
    cpu_cycles: u64,
    frame: u64,
    scanline: u16,
    dot: u16,
    smb1_context: AceSmb1DispatchContextReport,
    call_address: u16,
    helper_address: u16,
    table_address: u16,
    selector_a: u8,
    table_index: u8,
    target_pc: u16,
    target_region: &'static str,
    target_kind: &'static str,
    static_target: Option<u16>,
    raw_target: Option<u16>,
    selector_origin: AceSelectorOriginReport,
}

#[derive(Debug, Serialize)]
struct AceStackTableDispatchFetchEventReport {
    input_frame: Option<usize>,
    instruction_index: u64,
    cpu_cycles: u64,
    frame: u64,
    scanline: u16,
    dot: u16,
    source_pc: u16,
    target_pc: u16,
    source_region: &'static str,
    target_region: &'static str,
    opcode: u8,
    fetched_dispatch_target: bool,
}

#[derive(Debug, Serialize)]
struct AceStackTableDispatchFollowupEventReport {
    dispatch: AceStackTableDispatchEventReport,
    next_fetch: AceStackTableDispatchFetchEventReport,
}

#[derive(Debug, Serialize)]
struct AceStackTableDispatchSiteHistogramEntryReport {
    call_address: u16,
    helper_address: u16,
    table_address: u16,
    total_dispatches: u64,
    max_selector_a: u8,
    max_table_index: u8,
    first_event: AceStackTableDispatchEventReport,
    max_index_event: AceStackTableDispatchEventReport,
    first_non_static_target: Option<AceStackTableDispatchEventReport>,
    first_non_static_followup: Option<AceStackTableDispatchFollowupEventReport>,
}

#[derive(Debug, Serialize)]
struct AceStackTableDispatchHistogramEntryReport {
    count: u64,
    first_event: AceStackTableDispatchEventReport,
    last_input_frame: Option<usize>,
    last_instruction_index: u64,
    last_frame: u64,
}

#[derive(Debug, Serialize)]
struct AceStackTableDispatchLevelHistogramEntryReport {
    world_number: u8,
    level_number: u8,
    area_number: u8,
    area_type: u8,
    total_dispatches: u64,
    static_prg_dispatches: u64,
    prg_outside_static_dispatches: u64,
    non_prg_dispatches: u64,
    writable_dispatches: u64,
    open_bus_dispatches: u64,
    first_event: AceStackTableDispatchEventReport,
    first_non_static_target: Option<AceStackTableDispatchEventReport>,
    last_input_frame: Option<usize>,
    last_instruction_index: u64,
    last_frame: u64,
}

#[derive(Debug, Serialize)]
struct AceStackTableDispatchRuntimeReport {
    total_dispatches: u64,
    static_prg_dispatches: u64,
    prg_outside_static_dispatches: u64,
    non_prg_dispatches: u64,
    writable_dispatches: u64,
    open_bus_dispatches: u64,
    first_non_prg: Option<AceStackTableDispatchEventReport>,
    first_writable: Option<AceStackTableDispatchEventReport>,
    first_open_bus: Option<AceStackTableDispatchEventReport>,
    samples: Vec<AceStackTableDispatchEventReport>,
    identity_histogram: Vec<AceStackTableDispatchHistogramEntryReport>,
    identity_histogram_omitted_events: u64,
    level_identity_histogram: Vec<AceStackTableDispatchLevelHistogramEntryReport>,
    level_identity_histogram_omitted_events: u64,
    post_dispatch_followups: Vec<AceStackTableDispatchFollowupEventReport>,
    post_dispatch_followups_omitted_events: u64,
    post_dispatch_followups_unobserved: u64,
    site_histogram: Vec<AceStackTableDispatchSiteHistogramEntryReport>,
    site_histogram_omitted_events: u64,
    exceptional_identity_histogram: Vec<AceStackTableDispatchHistogramEntryReport>,
    exceptional_identity_histogram_omitted_events: u64,
}

#[derive(Debug, Serialize)]
struct AceControlFlowTransferEventReport {
    input_frame: Option<usize>,
    instruction_index: u64,
    cpu_cycles: u64,
    frame: u64,
    scanline: u16,
    dot: u16,
    source_pc: u16,
    target_pc: u16,
    boundary_pc: u16,
    source_region: &'static str,
    target_region: &'static str,
    kind: &'static str,
    indirect_pointer: Option<u16>,
    mapper: MapperTraceReport,
}

#[derive(Debug, Serialize)]
struct AceControlFlowTransferRuntimeReport {
    total_transfers: u64,
    indirect_jump_transfers: u64,
    rts_transfers: u64,
    rti_transfers: u64,
    non_prg_transfers: u64,
    writable_transfers: u64,
    open_bus_transfers: u64,
    first_non_prg: Option<AceControlFlowTransferEventReport>,
    first_writable: Option<AceControlFlowTransferEventReport>,
    first_open_bus: Option<AceControlFlowTransferEventReport>,
    samples: Vec<AceControlFlowTransferEventReport>,
}

#[derive(Debug, Serialize)]
struct AceRuntimeReport {
    instruction_limit: u64,
    instructions_executed: u64,
    termination: &'static str,
    status: &'static str,
    ace_discovery_status: &'static str,
    speedrun_route_status: &'static str,
    region_instruction_counts: BTreeMap<&'static str, u64>,
    first_pc_escape: Option<AceExecutionEventReport>,
    first_writable_execution: Option<AceExecutionEventReport>,
    first_open_bus_execution: Option<AceExecutionEventReport>,
    first_non_prg_execution: Option<AceExecutionEventReport>,
    first_write: Option<AceBusAccessReport>,
    bus_accesses: Vec<AceBusAccessReport>,
    samples: Vec<AceExecutionEventReport>,
    stack_table_dispatches: AceStackTableDispatchRuntimeReport,
    control_flow_transfers: AceControlFlowTransferRuntimeReport,
}

#[derive(Debug, Serialize)]
struct AceAuditReport {
    schema: &'static str,
    schema_version: u32,
    rom_sha256: String,
    mapper: u16,
    submapper: u8,
    prg_rom_bytes: usize,
    prg_ram_bytes: usize,
    prg_nvram_bytes: usize,
    reset_vector: Option<u16>,
    writable_prg_code_surface: bool,
    indirect_jump_sites: Vec<AceIndirectJumpReport>,
    reachable_indirect_jump_sites: usize,
    reachable_indirect_jump_sites_from_vectors: usize,
    stack_table_dispatches: Vec<AceStackTableReport>,
    reachable_stack_table_dispatches: usize,
    reachable_stack_table_dispatches_from_vectors: usize,
    runtime: Option<AceRuntimeReport>,
    applicability: &'static str,
    dynamic_pc_control: &'static str,
    ace_discovery_status: &'static str,
    speedrun_route_status: &'static str,
    notes: Vec<&'static str>,
}

const ACE_AUDIT_DEFAULT_INSTRUCTION_LIMIT: u64 = 100_000;
const ACE_AUDIT_MAX_INSTRUCTION_LIMIT: u64 = 2_000_000;
const DEBUG_MEMORY_DUMP_MAX: usize = 4096;
const DEBUG_STACK_DUMP_MAX: usize = 256;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::FAILURE;
    }

    match args[1].as_str() {
        "help" | "--help" | "-h" => {
            print_usage();
            ExitCode::SUCCESS
        }
        "inspect" => run_inspect(&args),
        "disassemble" => run_disassemble(&args),
        "fds-disassemble" => run_fds_disassemble(&args),
        "analyze" => run_analyze(&args),
        "ace-audit" => run_ace_audit(&args),
        "ace-probe-nrom" => run_nrom_ace_probe(&args),
        "ace-probe-nrom-dispatch" => run_smb1_nrom_dispatch_probe(&args),
        "ace-probe-mapper40" => run_mapper40_ace_probe(&args),
        "ace-probe-mapper40-chain" => run_mapper40_ace_chain_probe(&args),
        "fds-audit" => run_fds_ace_audit(&args),
        "ace-translation-matrix" => run_ace_translation_matrix(),
        "ace-candidates" => run_ace_candidates(&args),
        "debug" => run_debug(&args),
        "run-test" => run_test(&args),
        "run-suite" => run_suite(&args),
        "run-rom" => run_rom(&args),
        "benchmark" => run_benchmark(&args),
        "run-vectors" => run_vectors_command(&args),
        "version" => {
            println!("nes-runner v{}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        unknown => {
            eprintln!("Unknown command: '{unknown}'");
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    eprintln!("Usage: nes-runner <command> [args...]");
    eprintln!("Commands:");
    eprintln!("  inspect <rom-path>      Display parsed iNES header facts and SHA-256");
    eprintln!("  disassemble <rom> [addr] [count]      Decode 6502 instructions");
    eprintln!("  fds-disassemble <fds> [--side N] [--file-id N] [--entry ADDR] [--count N]");
    eprintln!("                          Decode one FDS file payload at its declared CPU address");
    eprintln!("  analyze <rom> [addr]    Build CFG and pseudo-source");
    eprintln!("  ace-audit <rom> [--instruction-limit N] [--json <report.json>]");
    eprintln!("                          Audit ACE prerequisites and runtime PC surfaces");
    eprintln!("  ace-probe-nrom <rom> --entry ADDR --payload-address ADDR --payload-hex HEX");
    eprintln!("                          Run an explicitly pre-seeded NROM diagnostic probe");
    eprintln!("                          Optional: --open-bus BYTE --stack-return-pc ADDR");
    eprintln!("  ace-probe-nrom-dispatch <rom> [--entry ADDR] [--player-state BYTE]");
    eprintln!("                          Probe SMB1's canonical NROM stack-table dispatch");
    eprintln!("                          Optional: --instruction-limit N --json <report.json>");
    eprintln!("  ace-probe-mapper40 <rom> [--entry ADDR] [--player-state BYTE]");
    eprintln!("                          Probe a recognized Mapper 40 state-table dispatch");
    eprintln!("                          Optional: --instruction-limit N --json <report.json>");
    eprintln!("  ace-probe-mapper40-chain <rom>");
    eprintln!("                          Probe the separated enemy-overrun/dispatch ACE chain");
    eprintln!("                          Optional: --instruction-limit N --json <report.json>");
    eprintln!("  fds-audit <fds> [--side N] [--file-id N] [--entry ADDR] [--bios PATH]");
    eprintln!("                          Parse and bounded-trace one FDS CPU file");
    eprintln!("  ace-translation-matrix  Print the explicit FDS-to-NROM comparison matrix");
    eprintln!("  ace-candidates <rom> [--json <report.json>]");
    eprintln!("                          Emit bounded static ACE hotspots for this target ROM");
    eprintln!("                          (diagnostic manifest; no replay or promotion)");
    eprintln!("  debug <rom>             Start the headless debugger REPL");
    eprintln!("  run-test <rom> [cycles] [--engine interpreter|jit]");
    eprintln!(
        "  run-suite <test_roms.xml> [--engine interpreter|jit] [--only TEXT] [--video] [--require-video] [--require-manifest-video] [--video-report DIR] [--video-dump DIR]"
    );
    eprintln!("                          Execute the manifest's own ROM protocols");
    eprintln!(
        "  run-rom <rom> [frames] [--engine interpreter|jit]  Run a ROM and print diagnostics"
    );
    eprintln!(
        "  benchmark <rom> [frames] [repetitions] [warmup] [--engine interpreter|jit] [--headless-video]"
    );
    eprintln!("  run-vectors <json> [n]  Check a bounded SingleStepTests file");
    eprintln!("  version                 Display crate and schema versions");
}

fn run_inspect(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'inspect' requires a path to a .nes file");
        return ExitCode::FAILURE;
    }
    let rom_path = &args[2];
    match inspect_rom_file(rom_path) {
        Ok(report) => {
            println!("ROM Inspection: {rom_path}");
            println!("  File Size:    {} bytes", report.total_file_size);
            println!("  SHA-256:      {}", report.sha256);
            println!(
                "  PRG ROM:      {} bytes ({} KiB)",
                report.prg_rom_size,
                report.prg_rom_size / 1024
            );
            println!(
                "  CHR ROM:      {} bytes ({} KiB)",
                report.chr_rom_size,
                report.chr_rom_size / 1024
            );
            println!(
                "  Mapper:       {} ({})",
                report.mapper,
                mapper_label(report.mapper)
            );
            println!("  Mirroring:    {:?}", report.mirroring);
            println!("  Battery RAM:  {}", report.has_battery);
            println!("  Trainer:      {}", report.has_trainer);
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("Error inspecting {rom_path}: {err}");
            ExitCode::FAILURE
        }
    }
}

fn mapper_label(mapper: u16) -> &'static str {
    match mapper {
        0 => "NROM",
        1 => "MMC1",
        2 => "UxROM",
        3 => "CNROM",
        4 => "MMC3",
        7 => "AxROM",
        40 => "Mapper 40 / SMB2J conversion",
        _ => "unsupported",
    }
}

fn run_benchmark(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'benchmark' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let execution_engine = match parse_execution_engine(args) {
        Ok(engine) => engine,
        Err(error) => return report_cli_error(&error),
    };
    let positional = positional_arguments(args, 3);
    let config = BenchmarkConfig {
        execution_engine,
        headless_video: args.iter().any(|argument| argument == "--headless-video"),
        frames: positional
            .first()
            .and_then(|value| value.parse().ok())
            .unwrap_or(300),
        repetitions: positional
            .get(1)
            .and_then(|value| value.parse().ok())
            .unwrap_or(5),
        warmup_repetitions: positional
            .get(2)
            .and_then(|value| value.parse().ok())
            .unwrap_or(1),
        ..BenchmarkConfig::default()
    };
    match benchmark_rom(&args[2], config) {
        Ok(report) => {
            let samples_ms = report
                .samples
                .iter()
                .map(|sample| format!("{:.3}", sample.as_secs_f64() * 1_000.0))
                .collect::<Vec<_>>()
                .join(",");
            let (warmup_hit_whole, warmup_hit_fraction) =
                percent_parts(report.warmup_jit.hit_ratio_basis_points());
            let (measured_hit_whole, measured_hit_fraction) =
                percent_parts(report.measured_jit.hit_ratio_basis_points());
            println!(
                "rom={} engine={} video={} frames={} repetitions={} warmup={} samples_ms={} median_ms={:.3} fps={:.2} instructions={} cpu_cycles={} warmup_jit_compiled={} warmup_jit_blocks_compiled={} warmup_jit_blocks_executed={} warmup_jit_block_instructions={} warmup_jit_ppu_batched_runs={} warmup_jit_ppu_batched_dots={} warmup_jit_ppu_sprite_eval_pairs={} warmup_jit_ppu_batched_tiles={} warmup_jit_ppu_scalar_runs={} warmup_jit_ppu_scalar_dots={} warmup_jit_executions={} warmup_jit_fallbacks={} warmup_jit_hit_percent={warmup_hit_whole}.{warmup_hit_fraction:02} warmup_jit_compile_ms={:.3} measured_jit_compiled={} measured_jit_blocks_compiled={} measured_jit_blocks_executed={} measured_jit_block_instructions={} measured_jit_ppu_batched_runs={} measured_jit_ppu_batched_dots={} measured_jit_ppu_sprite_eval_pairs={} measured_jit_ppu_batched_tiles={} measured_jit_ppu_scalar_runs={} measured_jit_ppu_scalar_dots={} measured_jit_executions={} measured_jit_fallbacks={} measured_jit_hit_percent={measured_hit_whole}.{measured_hit_fraction:02} measured_jit_compile_ms={:.3} jit_backend_failures={}",
                report.rom_path,
                report.config.execution_engine,
                if report.config.headless_video { "headless" } else { "rendered" },
                report.config.frames,
                report.config.repetitions,
                report.config.warmup_repetitions,
                samples_ms,
                report.median.as_secs_f64() * 1_000.0,
                report.frames_per_second,
                report.instructions,
                report.cpu_cycles,
                report.warmup_jit.compiled_functions,
                report.warmup_jit.compiled_blocks,
                report.warmup_jit.executed_blocks,
                report.warmup_jit.block_instructions,
                report.warmup_jit.batched_visible_ppu_runs,
                report.warmup_jit.batched_visible_ppu_dots,
                report.warmup_jit.batched_sprite_evaluation_pairs,
                report.warmup_jit.batched_visible_ppu_tiles,
                report.warmup_jit.scalar_ppu_fallback_runs,
                report.warmup_jit.scalar_ppu_fallback_dots,
                report.warmup_jit.executions,
                report.warmup_jit.fallbacks,
                std::time::Duration::from_nanos(report.warmup_jit.compilation_nanos).as_secs_f64()
                    * 1_000.0,
                report.measured_jit.compiled_functions,
                report.measured_jit.compiled_blocks,
                report.measured_jit.executed_blocks,
                report.measured_jit.block_instructions,
                report.measured_jit.batched_visible_ppu_runs,
                report.measured_jit.batched_visible_ppu_dots,
                report.measured_jit.batched_sprite_evaluation_pairs,
                report.measured_jit.batched_visible_ppu_tiles,
                report.measured_jit.scalar_ppu_fallback_runs,
                report.measured_jit.scalar_ppu_fallback_dots,
                report.measured_jit.executions,
                report.measured_jit.fallbacks,
                std::time::Duration::from_nanos(report.measured_jit.compilation_nanos)
                    .as_secs_f64()
                    * 1_000.0,
                report
                    .warmup_jit
                    .backend_failures
                    .saturating_add(report.measured_jit.backend_failures),
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("Benchmark failed: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run_vectors_command(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'run-vectors' requires a JSON vector file");
        return ExitCode::FAILURE;
    }
    let limit = args
        .get(3)
        .map_or(100, |value| value.parse::<usize>().unwrap_or(100));
    match run_vectors(&args[2], limit) {
        Ok(report) => {
            println!(
                "checked={} passed={} cycle_count_matches={} first_failure={}",
                report.checked,
                report.passed,
                report.cycle_count_matches,
                report.first_failure.as_deref().unwrap_or("none")
            );
            if report.first_failure.is_none() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(error) => {
            eprintln!("Error running vectors: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run_test(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'run-test' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let execution_engine = match parse_execution_engine(args) {
        Ok(engine) => engine,
        Err(error) => return report_cli_error(&error),
    };
    let max_cycles = positional_arguments(args, 3)
        .first()
        .map_or(10_000_000, |value| value.parse().unwrap_or(10_000_000));
    let mut machine = match NesMachine::from_file(&args[2]) {
        Ok(machine) => machine,
        Err(error) => {
            eprintln!("Error loading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = machine.set_execution_engine(execution_engine) {
        return report_cli_error(&error.to_string());
    }
    let outcome = run_blargg(&mut machine, max_cycles);
    match &outcome {
        BlarggOutcome::Completed { status, text, .. } => {
            println!(
                "status={status:02X} passed={} text={text}",
                outcome.passed()
            );
        }
        BlarggOutcome::LegacyCompleted { result, cpu_cycles } => {
            println!(
                "legacy_result={result:02X} passed={} cpu_cycles={cpu_cycles}",
                outcome.passed()
            );
        }
        BlarggOutcome::SerialCompleted {
            status,
            text,
            cpu_cycles,
        } => {
            println!(
                "serial_status={status:02X} passed={} cpu_cycles={cpu_cycles} text={text}",
                outcome.passed()
            );
        }
        BlarggOutcome::ScreenCompleted {
            status,
            text,
            cpu_cycles,
        } => {
            println!(
                "screen_status={status:02X} passed={} cpu_cycles={cpu_cycles} text={text}",
                outcome.passed()
            );
        }
        BlarggOutcome::SignatureMissing { cpu_cycles, .. } => {
            println!("signature-missing cpu_cycles={cpu_cycles}");
        }
        BlarggOutcome::TimedOut {
            status,
            text,
            cpu_cycles,
        } => {
            println!("timed-out status={status:02X} cpu_cycles={cpu_cycles} text={text}");
        }
    }
    if outcome.passed() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_suite(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'run-suite' requires a test_roms.xml path");
        return ExitCode::FAILURE;
    }
    let execution_engine = match parse_execution_engine(args) {
        Ok(engine) => engine,
        Err(error) => return report_cli_error(&error),
    };
    let options = SuiteOptions {
        execution_engine,
        only: optional_option(args, "--only"),
        video: args.iter().any(|arg| {
            arg == "--video"
                || arg == "--require-video"
                || arg == "--require-manifest-video"
                || arg == "--video-dump"
        }),
        require_video: args.iter().any(|arg| arg == "--require-video"),
        require_manifest_video: args.iter().any(|arg| arg == "--require-manifest-video"),
        video_report: optional_option(args, "--video-report").map(std::path::PathBuf::from),
        video_dump: optional_option(args, "--video-dump").map(std::path::PathBuf::from),
    };
    let report = match run_manifest(&args[2], &options) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("Error running manifest: {error}");
            return ExitCode::FAILURE;
        }
    };
    for case in &report.cases {
        let result = match case.result {
            SuiteCaseResult::Passed => "PASS",
            SuiteCaseResult::Failed => "FAIL",
            SuiteCaseResult::PictureOnly { matches: true } => "SAME",
            SuiteCaseResult::PictureOnly { matches: false } => "DIFF",
        };
        let video = match (&case.actual_video_sha1, &case.expected_video_sha1) {
            (Some(actual), Some(expected)) => format!(" video={actual} expected={expected}"),
            (Some(actual), None) => format!(" video={actual} expected=none"),
            _ => String::new(),
        };
        println!(
            "{result} {} input_events={} illegal_inputs={} {}{}",
            case.name, case.input_events, case.illegal_input_events, case.protocol, video
        );
    }
    println!(
        "suite_cases={} passed={} failed={} picture_same={} picture_diff={} engine={}",
        report.cases.len(),
        report.passed_count(),
        report.failed_count(),
        report.picture_count(true),
        report.picture_count(false),
        execution_engine,
    );
    if report.failed_count() == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_rom(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'run-rom' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let execution_engine = match parse_execution_engine(args) {
        Ok(engine) => engine,
        Err(error) => return report_cli_error(&error),
    };
    let frames = positional_arguments(args, 3)
        .first()
        .map_or(1, |value| value.parse::<u64>().unwrap_or(1));
    let mut machine = match NesMachine::from_file(&args[2]) {
        Ok(machine) => machine,
        Err(error) => {
            eprintln!("Error loading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = machine.set_execution_engine(execution_engine) {
        return report_cli_error(&error.to_string());
    }
    machine.reset();
    for _ in 0..frames {
        let target_frame = machine.state.ppu.frame.saturating_add(1);
        let instruction_limit = 2_000_000_u64;
        let start_instructions = machine.state.cpu.instructions;
        while machine.state.ppu.frame < target_frame
            && machine.state.cpu.instructions - start_instructions < instruction_limit
            && !machine.state.cpu.halted
        {
            machine.step_instruction();
        }
        if machine.state.ppu.frame < target_frame {
            eprintln!("ROM did not complete frame within instruction limit");
            return ExitCode::FAILURE;
        }
    }
    let frame_hash = nes_cartridge::Cartridge::compute_sha256(machine.frame_buffer().as_pixels());
    println!(
        "frames={} cpu_cycles={} pc={:04X} frame_hash={frame_hash} engine={}",
        machine.state.ppu.frame, machine.state.cpu.cycles, machine.state.cpu.pc, execution_engine,
    );
    ExitCode::SUCCESS
}

fn run_disassemble(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'disassemble' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let address = args.get(3).map_or(Ok(0x8000), |value| parse_address(value));
    let count = args
        .get(4)
        .map_or(20, |value| value.parse::<usize>().unwrap_or(20));
    let address = match address {
        Ok(address) => address,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let cartridge = match nes_cartridge::Cartridge::from_file(&args[2]) {
        Ok(cartridge) => cartridge,
        Err(error) => {
            eprintln!("Error loading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let instructions = disassemble(&cartridge, address, count, &SymbolTable::default());
    for instruction in instructions {
        println!(
            "{:04X}  {:02X} {:02X} {:02X}  {}",
            instruction.address,
            instruction.raw_bytes[0],
            instruction.raw_bytes[1],
            instruction.raw_bytes[2],
            instruction.text
        );
    }
    ExitCode::SUCCESS
}

fn run_fds_disassemble(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'fds-disassemble' requires an FDS path");
        return ExitCode::FAILURE;
    }
    let bytes = match fs::read(&args[2]) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("Error reading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let image = match nes_cartridge::FdsImage::from_bytes(&bytes) {
        Ok(image) => image,
        Err(error) => {
            eprintln!("Error parsing {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let side = match fds_side_option(args) {
        Ok(side) => side,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let file_id = match fds_file_id_option(args) {
        Ok(file_id) => file_id,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let Some(file) = image.file(side, file_id) else {
        eprintln!("Error: FDS side {side} has no file with ID {file_id}");
        return ExitCode::FAILURE;
    };
    let entry = match optional_option(args, "--entry")
        .map(|value| parse_address(&value))
        .transpose()
    {
        Ok(Some(entry)) => entry,
        Ok(None) => file.header.address,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let count = match fds_disassembly_count(args) {
        Ok(count) => count,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let name = fds_file_name(file.header.name);
    println!(
        "FDS file: side={} id={} name={} type={} address={:04X} size={} sha256={}",
        side,
        file_id,
        name,
        file.header.file_type,
        file.header.address,
        file.header.size,
        image.raw_sha256
    );
    println!("entry={entry:04X} instruction_limit={count} mapping=contiguous_file_payload");
    for instruction in disassemble_bytes(
        file.data,
        file.header.address,
        entry,
        count,
        &SymbolTable::default(),
    ) {
        println!(
            "{:04X}  {:02X} {:02X} {:02X}  {}",
            instruction.address,
            instruction.raw_bytes[0],
            instruction.raw_bytes[1],
            instruction.raw_bytes[2],
            instruction.text
        );
    }
    ExitCode::SUCCESS
}

fn fds_disassembly_count(args: &[String]) -> Result<usize, String> {
    let Some(value) = optional_option(args, "--count") else {
        return Ok(32);
    };
    let count = value
        .parse::<usize>()
        .map_err(|_| "--count must be a non-negative integer".to_string())?;
    if count > 4096 {
        return Err("--count must be at most 4096".to_string());
    }
    Ok(count)
}

fn fds_file_name(name: [u8; 8]) -> String {
    name.iter()
        .map(|byte| {
            if byte.is_ascii_graphic() || *byte == b' ' {
                char::from(*byte)
            } else {
                '.'
            }
        })
        .collect()
}

fn run_analyze(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'analyze' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let address = match args.get(3).map_or(Ok(0x8000), |value| parse_address(value)) {
        Ok(address) => address,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let cartridge = match nes_cartridge::Cartridge::from_file(&args[2]) {
        Ok(cartridge) => cartridge,
        Err(error) => {
            eprintln!("Error loading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let report = analyze(&cartridge, &[address], &SymbolTable::default());
    println!("blocks: {}", report.graph.blocks.len());
    println!("edges: {}", report.graph.edges.len());
    println!("{}", report.pseudo_source);
    ExitCode::SUCCESS
}

fn run_ace_audit(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'ace-audit' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let instruction_limit = match ace_instruction_limit(args) {
        Ok(limit) => limit,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let bytes = match fs::read(&args[2]) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("Error reading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let cartridge = match nes_cartridge::Cartridge::from_bytes(&bytes) {
        Ok(cartridge) => cartridge,
        Err(error) => {
            eprintln!("Error loading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let report = build_ace_audit_report(&bytes, &cartridge, instruction_limit);
    print_ace_audit_report(&report);
    if let Some(path) = args
        .windows(2)
        .find(|window| window[0] == "--json")
        .map(|window| window[1].as_str())
    {
        if let Err(error) = write_ace_audit_json(path, &report) {
            eprintln!("ACE audit JSON write failed: {error}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

fn run_nrom_ace_probe(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'ace-probe-nrom' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let entry_pc = match required_address_option(args, "--entry") {
        Ok(value) => value,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let payload_address = match required_address_option(args, "--payload-address") {
        Ok(value) => value,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let payload_hex =
        match required_option(args, "--payload-hex").and_then(|value| parse_hex_bytes(&value)) {
            Ok(value) => value,
            Err(error) => {
                eprintln!("Error: {error}");
                return ExitCode::FAILURE;
            }
        };
    let instruction_limit = match ace_instruction_limit(args) {
        Ok(limit) => limit,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let cpu_open_bus = match optional_option(args, "--open-bus")
        .map(|value| {
            parse_address(&value).and_then(|value| {
                u8::try_from(value).map_err(|_| "--open-bus must fit in one byte".to_string())
            })
        })
        .transpose()
    {
        Ok(value) => value.unwrap_or_default(),
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut seed = NromAceSeed::preseeded(entry_pc, payload_address, payload_hex);
    seed.cpu_open_bus = cpu_open_bus;
    if let Some(return_pc) = match optional_option(args, "--stack-return-pc")
        .map(|value| parse_address(&value))
        .transpose()
    {
        Ok(value) => value,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    } {
        seed.cpu.sp = 0xFB;
        let [low, high] = return_pc.to_le_bytes();
        seed.add_ram_segment(0x01FC, vec![0x00, low, high]);
    }
    let bytes = match fs::read(&args[2]) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("Error reading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let report = match build_nrom_ace_probe_report(&bytes, &seed, instruction_limit) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("NROM ACE probe failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = print_or_write_json(args, &report) {
        eprintln!("NROM ACE probe JSON failed: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run_smb1_nrom_dispatch_probe(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'ace-probe-nrom-dispatch' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let dispatch_entry = match optional_option(args, "--entry")
        .map(|value| parse_address(&value))
        .transpose()
    {
        Ok(value) => value.unwrap_or(0xAEDF),
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let player_state = match optional_option(args, "--player-state")
        .map(|value| {
            parse_address(&value).and_then(|value| {
                u8::try_from(value).map_err(|_| "--player-state must fit in one byte".to_string())
            })
        })
        .transpose()
    {
        Ok(value) => value.unwrap_or(0x04),
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let instruction_limit = match ace_instruction_limit(args) {
        Ok(limit) => limit,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let bytes = match fs::read(&args[2]) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("Error reading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let report = match build_smb1_nrom_dispatch_probe_report(
        &bytes,
        dispatch_entry,
        player_state,
        instruction_limit,
    ) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("SMB1 NROM dispatch probe failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = print_or_write_json(args, &report) {
        eprintln!("SMB1 NROM dispatch probe JSON failed: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run_mapper40_ace_probe(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'ace-probe-mapper40' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let dispatch_entry = match optional_option(args, "--entry")
        .map(|value| parse_address(&value))
        .transpose()
    {
        Ok(value) => value.unwrap_or(0x7EB5),
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let player_state = match optional_option(args, "--player-state")
        .map(|value| {
            parse_address(&value).and_then(|value| {
                u8::try_from(value).map_err(|_| "--player-state must fit in one byte".to_string())
            })
        })
        .transpose()
    {
        Ok(value) => value.unwrap_or(0x84),
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let instruction_limit = match ace_instruction_limit(args) {
        Ok(limit) => limit,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let bytes = match fs::read(&args[2]) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("Error reading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let report = match build_mapper40_ace_probe_report(
        &bytes,
        dispatch_entry,
        player_state,
        instruction_limit,
    ) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("Mapper 40 ACE probe failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = print_or_write_json(args, &report) {
        eprintln!("Mapper 40 ACE probe JSON failed: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run_mapper40_ace_chain_probe(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'ace-probe-mapper40-chain' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let instruction_limit = match ace_instruction_limit(args) {
        Ok(limit) => limit,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let bytes = match fs::read(&args[2]) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("Error reading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let report = match build_mapper40_ace_chain_report(&bytes, instruction_limit) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("Mapper 40 ACE chain probe failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = print_or_write_json(args, &report) {
        eprintln!("Mapper 40 ACE chain probe JSON failed: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run_fds_ace_audit(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'fds-audit' requires an FDS path");
        return ExitCode::FAILURE;
    }
    let bytes = match fs::read(&args[2]) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("Error reading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let image = match nes_cartridge::FdsImage::from_bytes(&bytes) {
        Ok(image) => image,
        Err(error) => {
            eprintln!("Error parsing {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let side = match fds_side_option(args) {
        Ok(side) => side,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let file_id = match fds_file_id_option(args) {
        Ok(file_id) => file_id,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let bios = match load_fds_bios(args) {
        Ok(bios) => bios,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let entry_pc = match optional_option(args, "--entry")
        .map(|value| parse_address(&value))
        .transpose()
    {
        Ok(value) => value,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let instruction_limit = match ace_instruction_limit(args) {
        Ok(limit) => limit,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let report = match build_fds_ace_audit_report(
        &image,
        side,
        file_id,
        bios.0,
        bios.1,
        entry_pc,
        instruction_limit,
    ) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("FDS ACE audit failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = print_or_write_json(args, &report) {
        eprintln!("FDS ACE audit JSON failed: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn fds_side_option(args: &[String]) -> Result<usize, String> {
    optional_option(args, "--side").map_or(Ok(0), |value| {
        value
            .parse::<usize>()
            .map_err(|_| "--side must be a non-negative integer".to_string())
    })
}

fn fds_file_id_option(args: &[String]) -> Result<u8, String> {
    optional_option(args, "--file-id").map_or(Ok(0), |value| {
        parse_address(&value).and_then(|value| {
            u8::try_from(value).map_err(|_| "--file-id must fit in one byte".to_string())
        })
    })
}

fn load_fds_bios(args: &[String]) -> Result<([u8; 0x2000], String), String> {
    let Some(path) = optional_option(args, "--bios") else {
        return Ok(([0; 0x2000], "zero_fixture_bios".to_string()));
    };
    let bytes = fs::read(&path).map_err(|error| format!("reading FDS BIOS {path}: {error}"))?;
    if bytes.len() != 0x2000 {
        return Err(format!(
            "FDS BIOS must be exactly 8192 bytes, got {}",
            bytes.len()
        ));
    }
    let bios = bytes
        .try_into()
        .map_err(|_| "FDS BIOS conversion failed after length validation".to_string())?;
    Ok((bios, format!("file:{path}")))
}

fn run_ace_translation_matrix() -> ExitCode {
    match serde_json::to_string_pretty(&fds_to_nrom_translation_matrix()) {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("Translation matrix JSON failed: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run_ace_candidates(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'ace-candidates' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let bytes = match fs::read(&args[2]) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("Error reading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let report = match build_ace_candidate_manifest(&bytes) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("ACE candidate manifest failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = print_or_write_json(args, &report) {
        eprintln!("ACE candidate manifest JSON failed: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn required_address_option(args: &[String], option: &str) -> Result<u16, String> {
    required_option(args, option).and_then(|value| parse_address(&value))
}

fn parse_execution_engine(args: &[String]) -> Result<ExecutionEngine, String> {
    let mut requested = None;
    let mut index = 0;
    while index < args.len() {
        let argument = &args[index];
        let value = if argument == "--engine" {
            index += 1;
            Some(
                args.get(index)
                    .ok_or_else(|| "--engine requires interpreter or jit".to_string())?
                    .as_str(),
            )
        } else {
            argument.strip_prefix("--engine=")
        };
        if let Some(value) = value {
            if requested.is_some() {
                return Err("--engine may only be specified once".to_string());
            }
            requested = Some(match value {
                "interpreter" => ExecutionEngine::Interpreter,
                "jit" => ExecutionEngine::Jit,
                _ => return Err("--engine must be interpreter or jit".to_string()),
            });
        }
        index += 1;
    }

    let engine = requested.unwrap_or_default();
    engine
        .ensure_available()
        .map_err(|error| error.to_string())?;
    Ok(engine)
}

fn positional_arguments(args: &[String], start: usize) -> Vec<&str> {
    let mut values = Vec::new();
    let mut index = start;
    while index < args.len() {
        if args[index] == "--engine" {
            index = index.saturating_add(2);
        } else if args[index].starts_with("--engine=") || args[index] == "--headless-video" {
            index = index.saturating_add(1);
        } else {
            values.push(args[index].as_str());
            index = index.saturating_add(1);
        }
    }
    values
}

const fn percent_parts(basis_points: u16) -> (u16, u16) {
    (basis_points / 100, basis_points % 100)
}

fn report_cli_error(error: &str) -> ExitCode {
    eprintln!("Error: {error}");
    ExitCode::FAILURE
}

fn required_option(args: &[String], option: &str) -> Result<String, String> {
    optional_option(args, option).ok_or_else(|| format!("{option} requires a value"))
}

fn optional_option(args: &[String], option: &str) -> Option<String> {
    args.windows(2)
        .find(|window| window[0] == option)
        .map(|window| window[1].clone())
}

fn parse_hex_bytes(value: &str) -> Result<Vec<u8>, String> {
    let normalized = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .unwrap_or(value)
        .replace(['_', ':', ',', ' '], "");
    if normalized.is_empty() {
        return Err("--payload-hex must not be empty".to_string());
    }
    if normalized.len() % 2 != 0 {
        return Err("--payload-hex must contain an even number of hex digits".to_string());
    }
    (0..normalized.len())
        .step_by(2)
        .map(|index| {
            u8::from_str_radix(&normalized[index..index + 2], 16)
                .map_err(|_| format!("invalid hex byte at offset {index}"))
        })
        .collect()
}

fn print_or_write_json<T: Serialize>(args: &[String], report: &T) -> Result<(), String> {
    let json = serde_json::to_vec_pretty(report).map_err(|error| error.to_string())?;
    if let Some(path) = optional_option(args, "--json") {
        fs::write(path, &json).map_err(|error| error.to_string())?;
        println!("json_written=true");
    } else {
        println!("{}", String::from_utf8_lossy(&json));
    }
    Ok(())
}

fn ace_instruction_limit(args: &[String]) -> Result<u64, String> {
    let Some(index) = args
        .iter()
        .position(|argument| argument == "--instruction-limit")
    else {
        return Ok(ACE_AUDIT_DEFAULT_INSTRUCTION_LIMIT);
    };
    let Some(value) = args.get(index.saturating_add(1)) else {
        return Err("--instruction-limit requires a positive integer".to_string());
    };
    let limit = value
        .parse::<u64>()
        .map_err(|_| "--instruction-limit must be a positive integer".to_string())?;
    if limit == 0 || limit > ACE_AUDIT_MAX_INSTRUCTION_LIMIT {
        return Err(format!(
            "--instruction-limit must be between 1 and {ACE_AUDIT_MAX_INSTRUCTION_LIMIT}"
        ));
    }
    Ok(limit)
}

fn build_ace_audit_report(
    bytes: &[u8],
    cartridge: &nes_cartridge::Cartridge,
    instruction_limit: u64,
) -> AceAuditReport {
    let reset_vector = prg_vector(cartridge, 0xFFFC);
    let reset_entry_points = reset_vector
        .filter(|address| is_static_prg_address(cartridge, *address))
        .into_iter()
        .collect::<Vec<_>>();
    let reset_analysis = analyze(cartridge, &reset_entry_points, &SymbolTable::default());
    let vector_entry_points = [
        prg_vector(cartridge, 0xFFFA),
        reset_vector,
        prg_vector(cartridge, 0xFFFE),
    ]
    .into_iter()
    .flatten()
    .filter(|address| is_static_prg_address(cartridge, *address))
    .collect::<Vec<_>>();
    let vector_analysis = analyze(cartridge, &vector_entry_points, &SymbolTable::default());
    let reachable_sites = reachable_indirect_sites(&reset_analysis);
    let reachable_vector_sites = reachable_indirect_sites(&vector_analysis);
    let (
        stack_table_dispatches,
        reachable_stack_table_dispatches,
        reachable_stack_table_dispatches_from_vectors,
    ) = stack_table_reports(cartridge, &reset_analysis, &vector_analysis);
    let indirect_jump_sites =
        indirect_jump_reports(cartridge, &reachable_sites, &reachable_vector_sites);
    let runtime = runtime_audit(cartridge, instruction_limit);
    let dynamic_pc_control = runtime
        .as_ref()
        .map_or("runtime_unavailable_unsupported_mapper", |runtime| {
            runtime.status
        });
    let ace_discovery_status = runtime
        .as_ref()
        .map_or("unsupported_mapper", |runtime| runtime.ace_discovery_status);
    let applicability = if cartridge.header.mapper == 0 {
        "not_applicable_clean_reset_nrom"
    } else if cartridge.header.mapper == 1 {
        "research_only_mmc1_mapper_aware_clean_reset_and_sram"
    } else if cartridge.header.prg_ram_size > 0 || cartridge.header.prg_nvram_size > 0 {
        "research_only_requires_writable_ram_or_special_startup"
    } else {
        "unknown_dynamic_path"
    };
    AceAuditReport {
        schema: "nes-ace-audit",
        schema_version: 13,
        rom_sha256: nes_cartridge::sha256::sha256_hex(bytes),
        mapper: cartridge.header.mapper,
        submapper: cartridge.header.submapper,
        prg_rom_bytes: cartridge.prg_rom.len(),
        prg_ram_bytes: cartridge.header.prg_ram_size,
        prg_nvram_bytes: cartridge.header.prg_nvram_size,
        reset_vector,
        writable_prg_code_surface: false,
        reachable_indirect_jump_sites: reachable_sites.len(),
        reachable_indirect_jump_sites_from_vectors: reachable_vector_sites.len(),
        indirect_jump_sites,
        stack_table_dispatches,
        reachable_stack_table_dispatches,
        reachable_stack_table_dispatches_from_vectors,
        runtime,
        applicability,
        dynamic_pc_control,
        ace_discovery_status,
        speedrun_route_status: "not_evaluated_by_ace_audit",
        notes: vec![
            "Indirect-JMP sites are opcode-shaped static evidence and may be data bytes.",
            "Stack-table targets are matched by a narrow helper pattern; raw_targets retains the first non-static pointer as heuristic diagnostic evidence.",
            "A PC escape, writable code fetch, and control of executed bytes are separate ACE claims.",
            "Clean-reset mapper-0 NROM exposes immutable PRG ROM; FDS, stale-RAM, and cartridge-swap paths are research-only here.",
            "The Mapper 40 player-state probe is an explicit dispatch diagnostic and never promotes a record route.",
            "MMC1 static sites retain physical PRG offsets so banked callers and pointer tables remain distinct across future probes.",
        ],
    }
}

fn reachable_instruction_addresses(analysis: &nes_disasm::AnalysisReport) -> BTreeSet<u16> {
    analysis
        .graph
        .blocks
        .values()
        .flat_map(|block| {
            block
                .instructions
                .iter()
                .map(|instruction| instruction.address)
        })
        .collect()
}

fn reachable_indirect_sites(analysis: &nes_disasm::AnalysisReport) -> BTreeSet<u16> {
    analysis
        .graph
        .blocks
        .values()
        .flat_map(|block| block.instructions.iter())
        .filter(|instruction| {
            instruction.info.operation == Operation::Jmp && instruction.target.is_none()
        })
        .map(|instruction| instruction.address)
        .collect()
}

fn stack_table_reports(
    cartridge: &nes_cartridge::Cartridge,
    reset_analysis: &nes_disasm::AnalysisReport,
    vector_analysis: &nes_disasm::AnalysisReport,
) -> (Vec<AceStackTableReport>, usize, usize) {
    let reset_addresses = reachable_instruction_addresses(reset_analysis);
    let vector_addresses = reachable_instruction_addresses(vector_analysis);
    let reports = scan_stack_table_dispatches(cartridge)
        .into_iter()
        .map(|site| {
            let target_count = site.targets.len();
            let first_non_static_target_index =
                (site.raw_targets.len() > target_count).then_some(target_count);
            let first_non_static_target = first_non_static_target_index
                .and_then(|index| site.raw_targets.get(index).copied());
            AceStackTableReport {
                helper_address: site.helper_address,
                helper_length: site.helper_length,
                helper_exit_offset: site.helper_exit_offset,
                table_pointer_address: site.table_pointer_address,
                target_pointer_address: site.target_pointer_address,
                call_address: site.call_address,
                table_address: site.table_address,
                physical_prg_offset: site.physical_prg_offset,
                targets: site.targets,
                raw_targets: site.raw_targets,
                first_non_static_target,
                first_non_static_target_index,
                reachable_from_reset_analysis: reset_addresses.contains(&site.call_address),
                reachable_from_vector_analysis: vector_addresses.contains(&site.call_address),
            }
        })
        .collect::<Vec<_>>();
    let reset_count = reports
        .iter()
        .filter(|site| site.reachable_from_reset_analysis)
        .count();
    let vector_count = reports
        .iter()
        .filter(|site| site.reachable_from_vector_analysis)
        .count();
    (reports, reset_count, vector_count)
}

fn indirect_jump_reports(
    cartridge: &nes_cartridge::Cartridge,
    reset_sites: &BTreeSet<u16>,
    vector_sites: &BTreeSet<u16>,
) -> Vec<AceIndirectJumpReport> {
    scan_indirect_jumps(cartridge)
        .into_iter()
        .map(|site| AceIndirectJumpReport {
            address: site.address,
            pointer: site.pointer,
            physical_prg_offset: site.physical_prg_offset,
            reachable_from_reset_analysis: reset_sites.contains(&site.address),
            reachable_from_vector_analysis: vector_sites.contains(&site.address),
        })
        .collect()
}

fn runtime_audit(
    cartridge: &nes_cartridge::Cartridge,
    instruction_limit: u64,
) -> Option<AceRuntimeReport> {
    let mut machine = NesMachine::new(cartridge.clone()).ok()?;
    machine.reset_pristine();
    let report = trace_execution_surface(&mut machine, instruction_limit);
    Some(runtime_report(&report))
}

fn runtime_report(report: &ExecutionSurfaceReport) -> AceRuntimeReport {
    let mut region_instruction_counts = BTreeMap::new();
    for region in [
        CpuAddressRegion::InternalRam,
        CpuAddressRegion::PpuRegisters,
        CpuAddressRegion::ApuIo,
        CpuAddressRegion::Unmapped,
        CpuAddressRegion::PrgRam,
        CpuAddressRegion::CartridgePrg,
    ] {
        region_instruction_counts.insert(
            region.label(),
            report.region_instruction_counts[region.index()],
        );
    }
    AceRuntimeReport {
        instruction_limit: report.instruction_limit,
        instructions_executed: report.instructions_executed,
        termination: report.termination.label(),
        status: runtime_status(report),
        ace_discovery_status: runtime_discovery_status(report),
        speedrun_route_status: "not_evaluated_by_ace_audit",
        region_instruction_counts,
        first_pc_escape: report.first_pc_escape.map(execution_event_report),
        first_writable_execution: report.first_writable_execution.map(execution_event_report),
        first_open_bus_execution: report.first_open_bus_execution.map(execution_event_report),
        first_non_prg_execution: report.first_non_prg_execution.map(execution_event_report),
        first_write: report.first_write.map(execution_bus_access_report),
        bus_accesses: report
            .bus_accesses
            .iter()
            .copied()
            .map(execution_bus_access_report)
            .collect(),
        samples: report
            .samples
            .iter()
            .copied()
            .map(execution_event_report)
            .collect(),
        stack_table_dispatches: stack_table_dispatch_report(&report.stack_table_dispatches),
        control_flow_transfers: control_flow_transfer_report(&report.control_flow_transfers),
    }
}

fn stack_table_dispatch_report(
    report: &StackTableDispatchReport,
) -> AceStackTableDispatchRuntimeReport {
    AceStackTableDispatchRuntimeReport {
        total_dispatches: report.total_dispatches,
        static_prg_dispatches: report.static_prg_dispatches,
        prg_outside_static_dispatches: report.prg_outside_static_dispatches,
        non_prg_dispatches: report.non_prg_dispatches,
        writable_dispatches: report.writable_dispatches,
        open_bus_dispatches: report.open_bus_dispatches,
        first_non_prg: report.first_non_prg.map(stack_table_dispatch_event_report),
        first_writable: report.first_writable.map(stack_table_dispatch_event_report),
        first_open_bus: report.first_open_bus.map(stack_table_dispatch_event_report),
        samples: report
            .samples
            .iter()
            .copied()
            .map(stack_table_dispatch_event_report)
            .collect(),
        identity_histogram: report
            .identity_histogram
            .iter()
            .copied()
            .map(stack_table_dispatch_histogram_entry_report)
            .collect(),
        identity_histogram_omitted_events: report.identity_histogram_omitted_events,
        level_identity_histogram: report
            .level_identity_histogram
            .iter()
            .map(stack_table_dispatch_level_histogram_entry_report)
            .collect(),
        level_identity_histogram_omitted_events: report.level_identity_histogram_omitted_events,
        post_dispatch_followups: report
            .post_dispatch_followups
            .iter()
            .map(stack_table_dispatch_followup_event_report)
            .collect(),
        post_dispatch_followups_omitted_events: report.post_dispatch_followups_omitted_events,
        post_dispatch_followups_unobserved: report.post_dispatch_followups_unobserved,
        site_histogram: report
            .site_histogram
            .iter()
            .map(stack_table_dispatch_site_histogram_entry_report)
            .collect(),
        site_histogram_omitted_events: report.site_histogram_omitted_events,
        exceptional_identity_histogram: report
            .exceptional_identity_histogram
            .iter()
            .copied()
            .map(stack_table_dispatch_histogram_entry_report)
            .collect(),
        exceptional_identity_histogram_omitted_events: report
            .exceptional_identity_histogram_omitted_events,
    }
}

fn stack_table_dispatch_histogram_entry_report(
    entry: StackTableDispatchHistogramEntry,
) -> AceStackTableDispatchHistogramEntryReport {
    AceStackTableDispatchHistogramEntryReport {
        count: entry.count,
        first_event: stack_table_dispatch_event_report(entry.first_event),
        last_input_frame: entry.last_input_frame,
        last_instruction_index: entry.last_instruction_index,
        last_frame: entry.last_frame,
    }
}

fn stack_table_dispatch_level_histogram_entry_report(
    entry: &StackTableDispatchLevelHistogramEntry,
) -> AceStackTableDispatchLevelHistogramEntryReport {
    AceStackTableDispatchLevelHistogramEntryReport {
        world_number: entry.world_number,
        level_number: entry.level_number,
        area_number: entry.area_number,
        area_type: entry.area_type,
        total_dispatches: entry.total_dispatches,
        static_prg_dispatches: entry.static_prg_dispatches,
        prg_outside_static_dispatches: entry.prg_outside_static_dispatches,
        non_prg_dispatches: entry.non_prg_dispatches,
        writable_dispatches: entry.writable_dispatches,
        open_bus_dispatches: entry.open_bus_dispatches,
        first_event: stack_table_dispatch_event_report(entry.first_event),
        first_non_static_target: entry
            .first_non_static_target
            .map(stack_table_dispatch_event_report),
        last_input_frame: entry.last_input_frame,
        last_instruction_index: entry.last_instruction_index,
        last_frame: entry.last_frame,
    }
}

fn stack_table_dispatch_followup_event_report(
    event: &StackTableDispatchFollowupEvent,
) -> AceStackTableDispatchFollowupEventReport {
    AceStackTableDispatchFollowupEventReport {
        dispatch: stack_table_dispatch_event_report(event.dispatch),
        next_fetch: stack_table_dispatch_fetch_event_report(event.next_fetch),
    }
}

fn stack_table_dispatch_fetch_event_report(
    event: StackTableDispatchFetchEvent,
) -> AceStackTableDispatchFetchEventReport {
    AceStackTableDispatchFetchEventReport {
        input_frame: event.input_frame,
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        frame: event.frame,
        scanline: event.scanline,
        dot: event.dot,
        source_pc: event.source_pc,
        target_pc: event.target_pc,
        source_region: event.source_region.label(),
        target_region: event.target_region.label(),
        opcode: event.opcode,
        fetched_dispatch_target: event.fetched_dispatch_target,
    }
}

fn stack_table_dispatch_site_histogram_entry_report(
    entry: &StackTableDispatchSiteHistogramEntry,
) -> AceStackTableDispatchSiteHistogramEntryReport {
    AceStackTableDispatchSiteHistogramEntryReport {
        call_address: entry.call_address,
        helper_address: entry.helper_address,
        table_address: entry.table_address,
        total_dispatches: entry.total_dispatches,
        max_selector_a: entry.max_selector_a,
        max_table_index: entry.max_table_index,
        first_event: stack_table_dispatch_event_report(entry.first_event),
        max_index_event: stack_table_dispatch_event_report(entry.max_index_event),
        first_non_static_target: entry
            .first_non_static_target
            .map(stack_table_dispatch_event_report),
        first_non_static_followup: entry
            .first_non_static_followup
            .as_ref()
            .map(stack_table_dispatch_followup_event_report),
    }
}

fn stack_table_dispatch_event_report(
    event: StackTableDispatchEvent,
) -> AceStackTableDispatchEventReport {
    AceStackTableDispatchEventReport {
        input_frame: event.input_frame,
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        frame: event.frame,
        scanline: event.scanline,
        dot: event.dot,
        smb1_context: AceSmb1DispatchContextReport {
            operation_mode: event.smb1_context.operation_mode,
            operation_mode_task: event.smb1_context.operation_mode_task,
            level_number: event.smb1_context.level_number,
            world_number: event.smb1_context.world_number,
            area_number: event.smb1_context.area_number,
            area_type: event.smb1_context.area_type,
            engine_subroutine: event.smb1_context.engine_subroutine,
            player_state: event.smb1_context.player_state,
            frame_rule: event.smb1_context.frame_rule,
        },
        call_address: event.call_address,
        helper_address: event.helper_address,
        table_address: event.table_address,
        selector_a: event.selector_a,
        table_index: event.table_index,
        target_pc: event.target_pc,
        target_region: event.target_region.label(),
        target_kind: event.target_kind.label(),
        static_target: event.static_target,
        raw_target: event.raw_target,
        selector_origin: AceSelectorOriginReport {
            source_kind: event.selector_origin.source_kind.label(),
            source_pc: event.selector_origin.source_pc,
            source_opcode: event.selector_origin.source_opcode,
            source_address: event.selector_origin.source_address,
            source_value: event.selector_origin.source_value,
            mask: event.selector_origin.mask,
            controller_lineage: event.selector_origin.controller_lineage.label(),
            source_instruction_index: event.selector_origin.source_instruction_index,
            source_input_frame: event.selector_origin.source_input_frame,
            source_ppu_frame: event.selector_origin.source_ppu_frame,
            source_scanline: event.selector_origin.source_scanline,
            source_dot: event.selector_origin.source_dot,
        },
    }
}

fn execution_event_report(event: ExecutionSurfaceEvent) -> AceExecutionEventReport {
    AceExecutionEventReport {
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        source_pc: event.source_pc,
        target_pc: event.target_pc,
        source_region: event.source_region.label(),
        target_region: event.target_region.label(),
        opcode: event.opcode,
        mapper: mapper_trace_report(event.mapper),
    }
}

fn control_flow_transfer_report(
    report: &ControlFlowTransferReport,
) -> AceControlFlowTransferRuntimeReport {
    AceControlFlowTransferRuntimeReport {
        total_transfers: report.total_transfers,
        indirect_jump_transfers: report.indirect_jump_transfers,
        rts_transfers: report.rts_transfers,
        rti_transfers: report.rti_transfers,
        non_prg_transfers: report.non_prg_transfers,
        writable_transfers: report.writable_transfers,
        open_bus_transfers: report.open_bus_transfers,
        first_non_prg: report.first_non_prg.map(control_flow_transfer_event_report),
        first_writable: report
            .first_writable
            .map(control_flow_transfer_event_report),
        first_open_bus: report
            .first_open_bus
            .map(control_flow_transfer_event_report),
        samples: report
            .samples
            .iter()
            .copied()
            .map(control_flow_transfer_event_report)
            .collect(),
    }
}

fn control_flow_transfer_event_report(
    event: ControlFlowTransferEvent,
) -> AceControlFlowTransferEventReport {
    AceControlFlowTransferEventReport {
        input_frame: event.input_frame,
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        frame: event.frame,
        scanline: event.scanline,
        dot: event.dot,
        source_pc: event.source_pc,
        target_pc: event.target_pc,
        boundary_pc: event.boundary_pc,
        source_region: event.source_region.label(),
        target_region: event.target_region.label(),
        kind: event.kind.label(),
        indirect_pointer: event.indirect_pointer,
        mapper: mapper_trace_report(event.mapper),
    }
}

fn mapper_trace_report(state: nes_debugger::MapperTraceState) -> MapperTraceReport {
    MapperTraceReport {
        mapper_id: state.mapper_id,
        prg_bank: state.prg_bank,
        irq_enabled: state.irq_enabled,
        irq_pending: state.irq_pending,
        irq_counter: state.irq_counter,
    }
}

fn execution_bus_access_report(
    access: nes_debugger::ExecutionSurfaceBusEvent,
) -> AceBusAccessReport {
    AceBusAccessReport {
        instruction_index: access.instruction_index,
        cpu_cycles: access.cpu_cycles,
        frame: access.frame,
        scanline: access.scanline,
        dot: access.dot,
        address: access.address,
        value: access.value,
        kind: match access.kind {
            nes_core::BusAccessKind::Read => "read",
            nes_core::BusAccessKind::Write => "write",
        },
    }
}

fn runtime_status(report: &ExecutionSurfaceReport) -> &'static str {
    if let Some(event) = report.first_writable_execution {
        return match event.source_region {
            CpuAddressRegion::InternalRam => "executed_internal_ram",
            CpuAddressRegion::PrgRam => "executed_prg_ram",
            _ => "executed_writable_region",
        };
    }
    if let Some(event) = report.first_pc_escape {
        return match event.target_region {
            CpuAddressRegion::PpuRegisters => "escaped_to_ppu_registers",
            CpuAddressRegion::ApuIo => "escaped_to_apu_io",
            CpuAddressRegion::Unmapped => "escaped_to_unmapped_open_bus",
            CpuAddressRegion::PrgRam => "escaped_to_prg_ram",
            CpuAddressRegion::InternalRam => "escaped_to_internal_ram",
            CpuAddressRegion::CartridgePrg => "clean_prg_only_observed",
        };
    }
    if let Some(event) = report.first_non_prg_execution {
        return match event.source_region {
            CpuAddressRegion::PpuRegisters => "executed_ppu_registers",
            CpuAddressRegion::ApuIo => "executed_apu_io",
            CpuAddressRegion::Unmapped => "executed_unmapped_open_bus",
            CpuAddressRegion::InternalRam => "executed_internal_ram",
            CpuAddressRegion::PrgRam => "executed_prg_ram",
            CpuAddressRegion::CartridgePrg => "clean_prg_only_observed",
        };
    }
    match report.termination.label() {
        "halted" => "halted_without_non_prg_pc",
        _ => "limit_reached_without_non_prg_pc",
    }
}

fn runtime_discovery_status(report: &ExecutionSurfaceReport) -> &'static str {
    if report.first_writable_execution.is_some() {
        "writable_code_execution_observed"
    } else if report.first_pc_escape.is_some() {
        "pc_escape_only"
    } else {
        "not_found_in_bounded_trace"
    }
}

fn print_ace_audit_report(report: &AceAuditReport) {
    println!(
        "schema={} schema_version={} rom_sha256={} mapper={} prg_rom_bytes={} prg_ram_bytes={} prg_nvram_bytes={} reset_vector={} writable_prg_code_surface={} indirect_jump_sites={} reachable_indirect_jump_sites={} reachable_indirect_jump_sites_from_vectors={} stack_table_dispatches={} reachable_stack_table_dispatches={} reachable_stack_table_dispatches_from_vectors={} applicability={} dynamic_pc_control={} ace_discovery_status={} speedrun_route_status={}",
        report.schema,
        report.schema_version,
        report.rom_sha256,
        report.mapper,
        report.prg_rom_bytes,
        report.prg_ram_bytes,
        report.prg_nvram_bytes,
        report
            .reset_vector
            .map_or_else(|| "unavailable".to_string(), |value| format!("{value:04X}")),
        report.writable_prg_code_surface,
        report.indirect_jump_sites.len(),
        report.reachable_indirect_jump_sites,
        report.reachable_indirect_jump_sites_from_vectors,
        report.stack_table_dispatches.len(),
        report.reachable_stack_table_dispatches,
        report.reachable_stack_table_dispatches_from_vectors,
        report.applicability,
        report.dynamic_pc_control,
        report.ace_discovery_status,
        report.speedrun_route_status,
    );
    for site in &report.indirect_jump_sites {
        println!(
            "indirect_jmp={:04X} pointer={:04X} physical_prg_offset={} reachable_from_reset_analysis={} reachable_from_vector_analysis={}",
            site.address,
            site.pointer,
            site.physical_prg_offset
                .map_or_else(|| "none".to_string(), |offset| format!("{offset:05X}")),
            site.reachable_from_reset_analysis,
            site.reachable_from_vector_analysis,
        );
    }
    for site in &report.stack_table_dispatches {
        println!(
            "stack_table helper={:04X} helper_length={} helper_exit_offset={} table_pointer={:04X} target_pointer={:04X} call={:04X} table={:04X} physical_prg_offset={} targets={} raw_targets={} first_non_static_target={} first_non_static_target_index={} reachable_from_reset_analysis={} reachable_from_vector_analysis={}",
            site.helper_address,
            site.helper_length,
            site.helper_exit_offset,
            site.table_pointer_address,
            site.target_pointer_address,
            site.call_address,
            site.table_address,
            site.physical_prg_offset
                .map_or_else(|| "none".to_string(), |offset| format!("{offset:05X}")),
            site.targets
                .iter()
                .map(|target| format!("{target:04X}"))
                .collect::<Vec<_>>()
                .join(","),
            site.raw_targets
                .iter()
                .map(|target| format!("{target:04X}"))
                .collect::<Vec<_>>()
                .join(","),
            site.first_non_static_target
                .map_or_else(|| "none".to_string(), |value| format!("{value:04X}")),
            site.first_non_static_target
                .and(site.first_non_static_target_index)
                .map_or_else(|| "none".to_string(), |value| value.to_string()),
            site.reachable_from_reset_analysis,
            site.reachable_from_vector_analysis,
        );
    }
    if let Some(runtime) = &report.runtime {
        print_ace_runtime_report(runtime);
    }
}

fn print_ace_runtime_report(runtime: &AceRuntimeReport) {
    println!(
        "runtime instruction_limit={} instructions_executed={} termination={} status={} ace_discovery_status={} speedrun_route_status={} stack_table_dispatches={} static_prg_dispatches={} prg_outside_static_dispatches={} non_prg_dispatches={} writable_dispatches={} open_bus_dispatches={} identity_histogram_entries={} identity_histogram_omitted_events={} level_identity_histogram_entries={} level_identity_histogram_omitted_events={} post_dispatch_followups={} post_dispatch_followups_omitted={} post_dispatch_followups_unobserved={} site_histogram_entries={} site_histogram_omitted_events={} exceptional_identity_histogram_entries={} exceptional_identity_histogram_omitted_events={} control_flow_transfers={} indirect_jump_transfers={} rts_transfers={} rti_transfers={} control_flow_non_prg_transfers={} control_flow_writable_transfers={} control_flow_open_bus_transfers={}",
        runtime.instruction_limit,
        runtime.instructions_executed,
        runtime.termination,
        runtime.status,
        runtime.ace_discovery_status,
        runtime.speedrun_route_status,
        runtime.stack_table_dispatches.total_dispatches,
        runtime.stack_table_dispatches.static_prg_dispatches,
        runtime.stack_table_dispatches.prg_outside_static_dispatches,
        runtime.stack_table_dispatches.non_prg_dispatches,
        runtime.stack_table_dispatches.writable_dispatches,
        runtime.stack_table_dispatches.open_bus_dispatches,
        runtime.stack_table_dispatches.identity_histogram.len(),
        runtime
            .stack_table_dispatches
            .identity_histogram_omitted_events,
        runtime.stack_table_dispatches.level_identity_histogram.len(),
        runtime
            .stack_table_dispatches
            .level_identity_histogram_omitted_events,
        runtime.stack_table_dispatches.post_dispatch_followups.len(),
        runtime
            .stack_table_dispatches
            .post_dispatch_followups_omitted_events,
        runtime
            .stack_table_dispatches
            .post_dispatch_followups_unobserved,
        runtime.stack_table_dispatches.site_histogram.len(),
        runtime.stack_table_dispatches.site_histogram_omitted_events,
        runtime.stack_table_dispatches.exceptional_identity_histogram.len(),
        runtime
            .stack_table_dispatches
            .exceptional_identity_histogram_omitted_events,
        runtime.control_flow_transfers.total_transfers,
        runtime.control_flow_transfers.indirect_jump_transfers,
        runtime.control_flow_transfers.rts_transfers,
        runtime.control_flow_transfers.rti_transfers,
        runtime.control_flow_transfers.non_prg_transfers,
        runtime.control_flow_transfers.writable_transfers,
        runtime.control_flow_transfers.open_bus_transfers,
    );
    for (region, count) in &runtime.region_instruction_counts {
        println!("runtime_region={region} instructions={count}");
    }
    for (label, event) in [
        ("first_pc_escape", runtime.first_pc_escape.as_ref()),
        (
            "first_writable_execution",
            runtime.first_writable_execution.as_ref(),
        ),
        (
            "first_open_bus_execution",
            runtime.first_open_bus_execution.as_ref(),
        ),
    ] {
        if let Some(event) = event {
            println!(
                "runtime_event={label} instruction_index={} cycles={} source_pc={:04X} target_pc={:04X} source_region={} target_region={} opcode={:02X}",
                event.instruction_index,
                event.cpu_cycles,
                event.source_pc,
                event.target_pc,
                event.source_region,
                event.target_region,
                event.opcode,
            );
        }
    }
}

fn write_ace_audit_json(path: &str, report: &AceAuditReport) -> Result<(), String> {
    serde_json::to_vec_pretty(report)
        .map_err(|error| error.to_string())
        .and_then(|json| fs::write(path, json).map_err(|error| error.to_string()))
}

fn prg_vector(cartridge: &nes_cartridge::Cartridge, address: u16) -> Option<u16> {
    let low = nes_disasm::mapped_prg_byte(cartridge, address)?;
    let high = nes_disasm::mapped_prg_byte(cartridge, address.wrapping_add(1))?;
    Some(u16::from_le_bytes([low, high]))
}

fn run_debug(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Error: 'debug' requires a ROM path");
        return ExitCode::FAILURE;
    }
    let machine = match NesMachine::from_file(&args[2]) {
        Ok(machine) => machine,
        Err(error) => {
            eprintln!("Error loading {}: {error}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let mut debugger = Debugger::new(machine);
    debugger.machine.reset();
    println!("NES debugger ready. Type 'help' for commands; 'quit' exits.");
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else {
            return ExitCode::FAILURE;
        };
        match handle_debug_command(&mut debugger, &line, &mut stdout) {
            Ok(true) => return ExitCode::SUCCESS,
            Ok(false) => {}
            Err(error) => eprintln!("debugger error: {error}"),
        }
        print!("nes> ");
        let _ = stdout.flush();
    }
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_lines)]
fn handle_debug_command(
    debugger: &mut Debugger,
    line: &str,
    output: &mut impl Write,
) -> Result<bool, String> {
    let mut parts = line.split_whitespace();
    let Some(command) = parts.next() else {
        return Ok(false);
    };
    match command {
        "quit" | "q" | "exit" => Ok(true),
        "help" => {
            writeln!(
                output,
                "run [count], step [count], cycle, dot, scanline, frame, bp <addr> [x|r|w] [if <condition>], bl, del <id>, reg, mapper [bank], ppu, ctrl, dma, stack [len], mem <addr> [len], dis [addr] [count], trace [count], access, framehash, save, restore, reset, set pc <addr>, quit"
            )
            .map_err(|error| error.to_string())?;
            Ok(false)
        }
        "run" | "r" => {
            let count = parts
                .next()
                .map_or(100_000, |value| value.parse().unwrap_or(100_000));
            let stop = debugger.run(count);
            print_stop(output, &stop)?;
            Ok(false)
        }
        "step" | "s" => {
            let count = parts.next().map_or(1, |value| value.parse().unwrap_or(1));
            let mut stop = None;
            for _ in 0..count {
                stop = Some(debugger.step(StepUnit::Instruction));
                if !matches!(
                    stop.as_ref().map(|value| value.reason),
                    Some(StopReason::Completed)
                ) {
                    break;
                }
            }
            if let Some(stop) = stop {
                print_stop(output, &stop)?;
            }
            Ok(false)
        }
        "cycle" => {
            let stop = debugger.step(StepUnit::CpuCycle);
            print_stop(output, &stop)?;
            Ok(false)
        }
        "dot" => {
            let stop = debugger.step(StepUnit::PpuDot);
            print_stop(output, &stop)?;
            Ok(false)
        }
        "scanline" => {
            let stop = debugger.step(StepUnit::Scanline);
            print_stop(output, &stop)?;
            Ok(false)
        }
        "frame" => {
            let stop = debugger.step(StepUnit::Frame);
            print_stop(output, &stop)?;
            Ok(false)
        }
        "bp" => {
            let address = parse_address(parts.next().ok_or("bp requires an address")?)?;
            let mut condition_tokens: Vec<&str> = parts.collect();
            let kind = match condition_tokens.first().copied() {
                None | Some("if") => BreakpointKind::Execute,
                Some(_) => match condition_tokens.remove(0) {
                    "x" | "exec" => BreakpointKind::Execute,
                    "r" | "read" => BreakpointKind::Read,
                    "w" | "write" => BreakpointKind::Write,
                    value => return Err(format!("unknown breakpoint kind {value}")),
                },
            };
            let condition = if condition_tokens.is_empty() {
                None
            } else if condition_tokens.first() == Some(&"if") {
                if condition_tokens.len() == 1 {
                    return Err("bp condition requires an expression".to_string());
                }
                Some(condition_tokens[1..].join(" "))
            } else {
                return Err("breakpoint condition must follow 'if'".to_string());
            };
            let id = debugger
                .add_breakpoint(address, kind, condition.as_deref())
                .map_err(|error| error.to_string())?;
            if let Some(condition) = condition {
                writeln!(
                    output,
                    "breakpoint {id} set at {address:04X} if {condition}"
                )
                .map_err(|error| error.to_string())?;
            } else {
                writeln!(output, "breakpoint {id} set at {address:04X}")
                    .map_err(|error| error.to_string())?;
            }
            Ok(false)
        }
        "bl" => {
            for breakpoint in debugger.breakpoints() {
                writeln!(
                    output,
                    "{}: {:04X} {:?} enabled={} hits={}",
                    breakpoint.id,
                    breakpoint.address,
                    breakpoint.kind,
                    breakpoint.enabled,
                    breakpoint.hit_count
                )
                .map_err(|error| error.to_string())?;
            }
            Ok(false)
        }
        "del" => {
            let id = parts
                .next()
                .ok_or("del requires a breakpoint id")?
                .parse()
                .map_err(|_| "invalid breakpoint id".to_string())?;
            writeln!(output, "removed={}", debugger.remove_breakpoint(id))
                .map_err(|error| error.to_string())?;
            Ok(false)
        }
        "reg" => {
            let cpu = debugger.machine.state.cpu;
            writeln!(
                output,
                "PC={:04X} A={:02X} X={:02X} Y={:02X} P={:02X} SP={:02X} CYC={} PPU={}:{} FRAME={}",
                cpu.pc,
                cpu.a,
                cpu.x,
                cpu.y,
                cpu.status,
                cpu.sp,
                cpu.cycles,
                debugger.machine.state.ppu.scanline,
                debugger.machine.state.ppu.dot,
                debugger.machine.state.ppu.frame
            )
            .map_err(|error| error.to_string())?;
            Ok(false)
        }
        "mapper" => {
            if let Some(bank) = parts.next() {
                if debugger.machine.cartridge.header.mapper != 40 {
                    return Err("mapper bank selection is only supported for Mapper 40".to_string());
                }
                let bank = parse_address(bank)?;
                if bank > 7 {
                    return Err("Mapper 40 bank must be between 0 and 7".to_string());
                }
                debugger
                    .machine
                    .write_cpu(0xE000, u8::try_from(bank).unwrap_or_default());
            }
            let mapper = MapperTraceState::from_machine(&debugger.machine);
            let prg_bank = mapper
                .prg_bank
                .map_or_else(|| "-".to_string(), |bank| format!("{bank:02X}"));
            writeln!(
                output,
                "mapper={} prg_bank={} irq_enabled={} irq_pending={} irq_counter={}",
                mapper.mapper_id,
                prg_bank,
                mapper.irq_enabled,
                mapper.irq_pending,
                mapper.irq_counter
            )
            .map_err(|error| error.to_string())?;
            Ok(false)
        }
        "ppu" => {
            let ppu = debugger.machine.state.ppu;
            writeln!(
                output,
                "PPUCTRL={:02X} PPUMASK={:02X} PPUSTATUS={:02X} OAMADDR={:02X} V={:04X} T={:04X} fine_x={} latch={} PPU={}:{} FRAME={} framebuffer_frame={}",
                ppu.ctrl,
                ppu.mask,
                ppu.status,
                ppu.oam_addr,
                ppu.v,
                ppu.t,
                ppu.fine_x,
                ppu.write_latch,
                ppu.scanline,
                ppu.dot,
                ppu.frame,
                debugger.machine.frame_buffer().frame
            )
            .map_err(|error| error.to_string())?;
            Ok(false)
        }
        "ctrl" => {
            let controller = debugger.machine.state.controller;
            writeln!(
                output,
                "port1={:02X} shift1={:02X} port2={:02X} shift2={:02X} strobe={}",
                controller.port1_buttons,
                controller.port1_shift,
                controller.port2_buttons,
                controller.port2_shift,
                controller.strobe
            )
            .map_err(|error| error.to_string())?;
            Ok(false)
        }
        "dma" => {
            let state = debugger.machine.state;
            writeln!(
                output,
                "page={:02X} index={} pending={} oam_addr={:02X}",
                state.oam_dma_page, state.oam_dma_index, state.oam_dma_pending, state.ppu.oam_addr
            )
            .map_err(|error| error.to_string())?;
            Ok(false)
        }
        "stack" => {
            let len = parts
                .next()
                .map_or(16, |value| value.parse().unwrap_or(16))
                .min(DEBUG_STACK_DUMP_MAX);
            let start = 0x0100_u16 + u16::from(debugger.machine.state.cpu.sp.wrapping_add(1));
            for offset in 0..len {
                let address = start.wrapping_add(u16::try_from(offset).unwrap_or_default());
                writeln!(
                    output,
                    "{:04X}: {:02X}",
                    address,
                    debugger.machine.read_cpu(address)
                )
                .map_err(|error| error.to_string())?;
            }
            Ok(false)
        }
        "mem" => {
            let address = parse_address(parts.next().ok_or("mem requires an address")?)?;
            let len = parts
                .next()
                .map_or(16, |value| value.parse().unwrap_or(16))
                .min(DEBUG_MEMORY_DUMP_MAX);
            for offset in 0..len {
                let address_offset = u16::try_from(offset).unwrap_or_default();
                if offset % 16 == 0 {
                    write!(output, "{:04X}: ", address.wrapping_add(address_offset))
                        .map_err(|error| error.to_string())?;
                }
                write!(
                    output,
                    "{:02X} ",
                    debugger
                        .machine
                        .read_cpu(address.wrapping_add(address_offset))
                )
                .map_err(|error| error.to_string())?;
                if offset % 16 == 15 || offset + 1 == len {
                    writeln!(output).map_err(|error| error.to_string())?;
                }
            }
            Ok(false)
        }
        "dis" => {
            let address = parts
                .next()
                .map_or(Ok(debugger.machine.state.cpu.pc), parse_address)?;
            let count = parts.next().map_or(12, |value| value.parse().unwrap_or(12));
            for instruction in
                disassemble_machine(&debugger.machine, address, count, &debugger.symbols)
            {
                writeln!(output, "{:04X}  {}", instruction.address, instruction.text)
                    .map_err(|error| error.to_string())?;
            }
            Ok(false)
        }
        "trace" => {
            let count = parts.next().map_or(10, |value| value.parse().unwrap_or(10));
            for event in debugger.trace().rev().take(count).rev() {
                writeln!(
                    output,
                    "{:04X} {:02X} {} cycles={} A={:02X} X={:02X} Y={:02X} P={:02X}",
                    event.step.pc_before,
                    event.step.opcode,
                    event.step.info.mnemonic,
                    event.step.cycles,
                    event.state.a,
                    event.state.x,
                    event.state.y,
                    event.state.status
                )
                .map_err(|error| error.to_string())?;
            }
            Ok(false)
        }
        "access" => {
            for access in &debugger.machine.last_accesses {
                writeln!(
                    output,
                    "{:?} {:04X} {:02X}",
                    access.kind, access.address, access.value
                )
                .map_err(|error| error.to_string())?;
            }
            Ok(false)
        }
        "framehash" => {
            let hash = nes_cartridge::Cartridge::compute_sha256(
                debugger.machine.frame_buffer().as_pixels(),
            );
            writeln!(
                output,
                "frame={} sha256={hash}",
                debugger.machine.frame_buffer().frame
            )
            .map_err(|error| error.to_string())?;
            Ok(false)
        }
        "save" => {
            debugger.save_snapshot();
            writeln!(output, "snapshot saved").map_err(|error| error.to_string())?;
            Ok(false)
        }
        "restore" => {
            writeln!(output, "restored={}", debugger.restore_saved_snapshot())
                .map_err(|error| error.to_string())?;
            Ok(false)
        }
        "reset" => {
            debugger.machine.reset();
            writeln!(output, "reset").map_err(|error| error.to_string())?;
            Ok(false)
        }
        "set" => {
            if parts.next() != Some("pc") {
                return Err("only 'set pc <address>' is supported".to_string());
            }
            debugger.machine.state.cpu.pc =
                parse_address(parts.next().ok_or("set pc requires an address")?)?;
            Ok(false)
        }
        unknown => Err(format!("unknown command {unknown}")),
    }
}

fn print_stop(output: &mut impl Write, stop: &nes_debugger::DebugStop) -> Result<(), String> {
    let cpu = stop.state.cpu;
    writeln!(
        output,
        "stop={:?} PC={:04X} A={:02X} X={:02X} Y={:02X} P={:02X} SP={:02X} accesses={}",
        stop.reason,
        cpu.pc,
        cpu.a,
        cpu.x,
        cpu.y,
        cpu.status,
        cpu.sp,
        stop.accesses.len()
    )
    .map_err(|error| error.to_string())
}

fn parse_address(value: &str) -> Result<u16, String> {
    let value = value.trim();
    let (digits, radix) = if let Some(value) = value.strip_prefix("0x") {
        (value, 16)
    } else if let Some(value) = value.strip_prefix("0X") {
        (value, 16)
    } else if let Some(value) = value.strip_prefix('$') {
        (value, 16)
    } else {
        (value, 16)
    };
    u16::from_str_radix(digits, radix).map_err(|error| format!("invalid address {value}: {error}"))
}

#[cfg(test)]
mod tests {
    use nes_cartridge::Cartridge;

    use super::{
        ace_instruction_limit, build_ace_audit_report, fds_disassembly_count, handle_debug_command,
        parse_execution_engine, parse_hex_bytes, positional_arguments,
        ACE_AUDIT_DEFAULT_INSTRUCTION_LIMIT,
    };
    use nes_core::ExecutionEngine;
    use nes_core::NesMachine;
    use nes_debugger::Debugger;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn debugger_breakpoints_take_a_condition_with_or_without_a_kind() {
        let game = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../game/eight-is-a-crowd.nes");
        let mut debugger = Debugger::new(NesMachine::from_file(game).expect("bundled game"));
        for (line, reply) in [
            ("bp C000", "breakpoint 1 set at C000\n"),
            ("bp C000 if X < 8", "breakpoint 2 set at C000 if X < 8\n"),
            ("bp 0008 w", "breakpoint 3 set at 0008\n"),
            (
                "bp 0008 w if A == 1",
                "breakpoint 4 set at 0008 if A == 1\n",
            ),
        ] {
            let mut output = Vec::new();
            handle_debug_command(&mut debugger, line, &mut output).expect(line);
            assert_eq!(String::from_utf8(output).unwrap(), reply);
        }
        for line in ["bp", "bp 0008 q", "bp 0008 w X < 8", "bp 0008 if"] {
            assert!(handle_debug_command(&mut debugger, line, &mut Vec::new()).is_err());
        }
    }

    #[test]
    fn execution_engine_option_is_typed_fail_closed_and_position_independent() {
        assert_eq!(
            parse_execution_engine(&args(&["nes-runner", "benchmark", "game.nes"])),
            Ok(ExecutionEngine::Interpreter)
        );
        assert_eq!(
            parse_execution_engine(&args(&[
                "nes-runner",
                "benchmark",
                "game.nes",
                "--engine",
                "interpreter",
            ])),
            Ok(ExecutionEngine::Interpreter)
        );
        assert_eq!(
            parse_execution_engine(&args(&[
                "nes-runner",
                "benchmark",
                "game.nes",
                "--engine=interpreter",
            ])),
            Ok(ExecutionEngine::Interpreter)
        );
        assert!(parse_execution_engine(&args(&[
            "nes-runner",
            "benchmark",
            "game.nes",
            "--engine",
        ]))
        .is_err());
        assert!(parse_execution_engine(&args(&[
            "nes-runner",
            "benchmark",
            "game.nes",
            "--engine=unknown",
        ]))
        .is_err());
        assert!(parse_execution_engine(&args(&[
            "nes-runner",
            "benchmark",
            "game.nes",
            "--engine=interpreter",
            "--engine",
            "interpreter",
        ]))
        .is_err());

        let positional = args(&[
            "nes-runner",
            "benchmark",
            "game.nes",
            "1000",
            "--engine",
            "interpreter",
            "7",
            "--engine=interpreter",
            "1",
            "--headless-video",
        ]);
        assert_eq!(positional_arguments(&positional, 3), vec!["1000", "7", "1"]);
    }

    #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[test]
    fn execution_engine_option_accepts_available_jit() {
        assert_eq!(
            parse_execution_engine(&args(&[
                "nes-runner",
                "benchmark",
                "game.nes",
                "--engine=jit",
            ])),
            Ok(ExecutionEngine::Jit)
        );
    }

    #[cfg(not(feature = "jit"))]
    #[test]
    fn execution_engine_option_rejects_disabled_jit() {
        assert!(parse_execution_engine(&args(&[
            "nes-runner",
            "benchmark",
            "game.nes",
            "--engine=jit",
        ]))
        .is_err());
    }

    #[test]
    fn ace_audit_instruction_limit_is_bounded_and_explicit() {
        assert_eq!(
            ace_instruction_limit(&["nes-runner".to_string(), "ace-audit".to_string()]).unwrap(),
            ACE_AUDIT_DEFAULT_INSTRUCTION_LIMIT
        );
        assert_eq!(
            ace_instruction_limit(&[
                "nes-runner".to_string(),
                "ace-audit".to_string(),
                "rom.nes".to_string(),
                "--instruction-limit".to_string(),
                "17".to_string(),
            ])
            .unwrap(),
            17
        );
        assert!(ace_instruction_limit(&[
            "nes-runner".to_string(),
            "ace-audit".to_string(),
            "rom.nes".to_string(),
            "--instruction-limit".to_string(),
            "0".to_string(),
        ])
        .is_err());
    }

    #[test]
    fn ace_probe_hex_parser_accepts_common_separators_and_rejects_bad_shapes() {
        assert_eq!(
            parse_hex_bytes("0xA9_42:85,0A").unwrap(),
            vec![0xA9, 0x42, 0x85, 0x0A]
        );
        assert!(parse_hex_bytes("").is_err());
        assert!(parse_hex_bytes("ABC").is_err());
        assert!(parse_hex_bytes("GG").is_err());
    }

    #[test]
    fn mapper40_ace_audit_keeps_a_low_prg_reset_entry() {
        let mut bytes = vec![0_u8; 16 + 4 * 16 * 1024 + 8 * 1024];
        bytes[0..4].copy_from_slice(b"NES\x1A");
        bytes[4] = 4;
        bytes[5] = 1;
        bytes[6] = 0x80;
        bytes[7] = 0x20;
        let prg_start = 16;
        for bank in 0..8 {
            let start = prg_start + bank * 0x2000;
            bytes[start..start + 0x2000].fill(u8::try_from(bank).unwrap_or_default());
        }
        let bank6 = prg_start + 6 * 0x2000;
        bytes[bank6..bank6 + 3].copy_from_slice(&[0x6C, 0x06, 0x60]);
        bytes[bank6 + 6..bank6 + 8].copy_from_slice(&[0x00, 0x60]);
        let vector = prg_start + 7 * 0x2000 + 0x1FFC;
        bytes[vector..vector + 2].copy_from_slice(&[0x00, 0x60]);
        let cartridge = Cartridge::from_bytes(&bytes).unwrap();

        let report = build_ace_audit_report(&bytes, &cartridge, 2);
        let site = report
            .indirect_jump_sites
            .iter()
            .find(|site| site.address == 0x6000)
            .expect("low Mapper 40 PRG site");
        assert!(site.reachable_from_reset_analysis);
    }

    #[test]
    fn fds_disassembly_count_is_bounded() {
        let args = vec![
            "nes-runner".to_string(),
            "fds-disassemble".to_string(),
            "game.fds".to_string(),
            "--count".to_string(),
            "4097".to_string(),
        ];
        assert!(fds_disassembly_count(&args).is_err());
    }
}
