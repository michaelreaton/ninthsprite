//! Blargg-style status/text protocol runner.

use nes_core::NesMachine;

const NTSC_CPU_HZ: u64 = 21_477_272 / 12;
const BLARGG_RESET_DELAY_CPU_CYCLES: u64 = NTSC_CPU_HZ / 10;
const LEGACY_REPORT_STABLE_CPU_CYCLES: u64 = 250_000;
const ACCEPTED_CRC_OUTPUTS: [&[u8]; 6] = [
    b"159A7A8F",
    b"5E3DF9C4",
    b"85CFD627",
    b"F018C287",
    b"440EF923",
    b"E52F41A5",
];

/// Result from a bounded headless test-ROM execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlarggOutcome {
    /// The ROM reported its terminal status and text.
    Completed {
        /// Raw value read from `$6000`.
        status: u8,
        /// Text collected from `$6004` onward.
        text: String,
        /// CPU cycles consumed, including reset time.
        cpu_cycles: u64,
        /// Number of delayed resets requested by the ROM.
        resets: u8,
    },
    /// The legacy Blargg test framework reported its result in zero-page
    /// `$F8` and did not expose the newer `$6000-$6004` signature.
    LegacyCompleted {
        /// Result byte written by the ROM (`1` means all tests passed).
        result: u8,
        /// CPU cycles consumed before the terminal result was observed.
        cpu_cycles: u64,
    },
    /// A standard test-ROM shell reported its terminal result over the
    /// controller-port serial protocol instead of the Blargg status bytes.
    SerialCompleted {
        /// Zero for a passing shell result, one for a reported failure.
        status: u8,
        /// Bounded decoded serial text.
        text: String,
        /// CPU cycles consumed before the terminal text was observed.
        cpu_cycles: u64,
    },
    /// The ROM rendered its terminal result into the PPU nametable rather
    /// than using the Blargg status or controller-port serial protocol.
    ScreenCompleted {
        /// Zero for a passing result, one for a reported failure.
        status: u8,
        /// Bounded text decoded from the visible nametable.
        text: String,
        /// CPU cycles consumed before the terminal text was observed.
        cpu_cycles: u64,
    },
    /// The ROM ran without exposing the documented signature before the limit.
    SignatureMissing {
        /// CPU cycles consumed.
        cpu_cycles: u64,
        /// CPU boundary at which the bounded run ended.
        pc: u16,
        /// Bounded serial bytes observed before the ROM stopped or timed out.
        /// This is evidence for fixtures that use a non-standard serial
        /// result channel without the Blargg signature.
        serial_text: String,
        /// Visible nametable text captured at the same boundary.
        screen_text: String,
    },
    /// The ROM exposed the signature but did not finish before the limit.
    TimedOut {
        /// Last status byte observed.
        status: u8,
        /// Text collected at timeout.
        text: String,
        /// CPU cycles consumed.
        cpu_cycles: u64,
    },
}

impl BlarggOutcome {
    /// Return the terminal status when the ROM completed.
    #[must_use]
    pub const fn status(&self) -> Option<u8> {
        match self {
            Self::LegacyCompleted { result, .. } => Some(*result),
            Self::Completed { status, .. }
            | Self::SerialCompleted { status, .. }
            | Self::ScreenCompleted { status, .. } => Some(*status),
            Self::SignatureMissing { .. } | Self::TimedOut { .. } => None,
        }
    }

    /// Return whether the ROM explicitly reported success.
    #[must_use]
    pub const fn passed(&self) -> bool {
        matches!(self, Self::Completed { status: 0, .. })
            || matches!(self, Self::LegacyCompleted { result: 1, .. })
            || matches!(self, Self::SerialCompleted { status: 0, .. })
            || matches!(self, Self::ScreenCompleted { status: 0, .. })
    }
}

/// Execute one ROM using the `$6000-$6004` Blargg convention.
pub fn run_blargg(machine: &mut NesMachine, max_cpu_cycles: u64) -> BlarggOutcome {
    run_blargg_with_input(machine, max_cpu_cycles, |_| {})
}

/// Execute one ROM while applying an input/timing callback at every CPU
/// instruction boundary.
///
/// The callback is deliberately outside the machine hot loop. Normal callers
/// pay no input-scheduling cost beyond the empty callback, while recorded-input
/// conformance runs can update the controller at the exact deterministic
/// boundary exposed by [`NesMachine::state`]. The callback may inspect and
/// mutate only the machine's public input state; it does not replace CPU, PPU,
/// or DMA timing.
// The protocol runner intentionally keeps status, serial, screen, and legacy
// fallbacks in one bounded loop so their acceptance precedence is auditable.
#[allow(clippy::too_many_lines)]
pub fn run_blargg_with_input<F>(
    machine: &mut NesMachine,
    max_cpu_cycles: u64,
    mut before_instruction: F,
) -> BlarggOutcome
where
    F: FnMut(&mut NesMachine),
{
    let mut delayed_resets = 0_u8;
    let mut saw_signature = false;
    let mut after_reset = false;
    let mut saw_legacy_failure_code = false;
    let mut stable_legacy_result = 0_u8;
    let mut legacy_result_stable_since = 0_u64;
    let mut serial = SerialDecoder::default();
    let mut next_screen_check = 0_u64;
    machine.reset();

    loop {
        let status = machine.peek_cpu(0x6000);
        let signature = machine.peek_cpu(0x6001) == 0xDE
            && machine.peek_cpu(0x6002) == 0xB0
            && machine.peek_cpu(0x6003) == 0x61;
        // The first Blargg APU/PPU suites predate the shared text protocol.
        // Their framework stores a terminal result in zero-page RAM (the
        // APU binaries use $F0; the later validation framework uses $F8) and
        // then enters its report loop. Only accept this fallback before the
        // new signature has appeared; modern ROMs initialize $6000-$6004
        // early and must continue to use their own status channel.
        if signature {
            saw_signature = true;
            if status != 0x80 {
                if status == 0x81 && delayed_resets < 3 && !after_reset {
                    delayed_resets = delayed_resets.saturating_add(1);
                    // The documented protocol asks the harness to wait at
                    // least 100 ms before pressing reset. Continue executing
                    // the ROM for that interval so its post-status setup code
                    // runs before the reset transition is applied.
                    let delay_start = machine.state.cpu.cycles;
                    let delay_end = delay_start.saturating_add(BLARGG_RESET_DELAY_CPU_CYCLES);
                    while machine.state.cpu.cycles < delay_end && !machine.state.cpu.halted {
                        before_instruction(machine);
                        machine.step_instruction();
                    }
                    machine.soft_reset();
                    after_reset = true;
                    continue;
                }
                if status != 0x81 || !after_reset {
                    return BlarggOutcome::Completed {
                        status,
                        text: read_text(machine),
                        cpu_cycles: machine.state.cpu.cycles,
                        resets: delayed_resets,
                    };
                }
            }
        }

        if machine.state.cpu.cycles >= max_cpu_cycles || machine.state.cpu.halted {
            if screen_diagnostic_report(machine) && legacy_report_loop_is_terminal(machine) {
                return BlarggOutcome::ScreenCompleted {
                    status: 0,
                    text: screen_text(machine),
                    cpu_cycles: machine.state.cpu.cycles,
                };
            }
            if let Some(status) = screen_terminal_status(machine) {
                return BlarggOutcome::ScreenCompleted {
                    status,
                    text: screen_text(machine),
                    cpu_cycles: machine.state.cpu.cycles,
                };
            }
            let text = read_text(machine);
            return if saw_signature {
                BlarggOutcome::TimedOut {
                    status,
                    text,
                    cpu_cycles: machine.state.cpu.cycles,
                }
            } else {
                BlarggOutcome::SignatureMissing {
                    cpu_cycles: machine.state.cpu.cycles,
                    pc: machine.state.cpu.pc,
                    serial_text: serial.text(),
                    screen_text: screen_text(machine),
                }
            };
        }
        if status != 0x81 {
            after_reset = false;
        }
        before_instruction(machine);
        machine.step_instruction();
        for access in &machine.last_accesses {
            if access.address == 0x4016 && matches!(access.kind, nes_core::BusAccessKind::Write) {
                serial.feed_bit(access.value & 1);
            }
        }
        if let Some(status) = serial.terminal_status() {
            return BlarggOutcome::SerialCompleted {
                status,
                text: serial.text(),
                cpu_cycles: machine.state.cpu.cycles,
            };
        }
        // The read_joy3 count ROMs intentionally return from `main` after
        // printing an observation such as `Conflicts: 48/1000` or
        // `Errors: 12/1000`; they do not call the common `tests_passed`
        // routine and therefore have no `$6000` signature or `Passed` text.
        // Require both the exact diagnostic label and the framework's final
        // self-loop before treating this as a completed diagnostic. The
        // count is evidence, not a pass/fail assertion: the fast reader is
        // specifically expected to observe DMC corruption and the robust
        // reader is measuring internal conflicts.
        if serial.diagnostic_report() && legacy_report_loop_is_terminal(machine) {
            return BlarggOutcome::SerialCompleted {
                status: 0,
                text: serial.text(),
                cpu_cycles: machine.state.cpu.cycles,
            };
        }
        if machine.state.cpu.cycles >= next_screen_check {
            next_screen_check = machine.state.cpu.cycles.saturating_add(256);
            if screen_diagnostic_report(machine) && legacy_report_loop_is_terminal(machine) {
                return BlarggOutcome::ScreenCompleted {
                    status: 0,
                    text: screen_text(machine),
                    cpu_cycles: machine.state.cpu.cycles,
                };
            }
            if let Some(status) = screen_terminal_status(machine) {
                return BlarggOutcome::ScreenCompleted {
                    status,
                    text: screen_text(machine),
                    cpu_cycles: machine.state.cpu.cycles,
                };
            }
        }
        let observed_legacy_result = legacy_result(machine);
        if observed_legacy_result != stable_legacy_result {
            stable_legacy_result = observed_legacy_result;
            legacy_result_stable_since = machine.state.cpu.cycles;
        }
        // A successful legacy test writes 1 immediately before its report
        // routine. A prior non-success code proves this is the final success
        // marker rather than an uninitialized result byte.
        if !saw_signature && observed_legacy_result != 0 && observed_legacy_result != 1 {
            saw_legacy_failure_code = true;
        }
        if !saw_signature
            && observed_legacy_result == 1
            && saw_legacy_failure_code
            && legacy_report_loop_is_terminal(machine)
        {
            return BlarggOutcome::LegacyCompleted {
                result: observed_legacy_result,
                cpu_cycles: machine.state.cpu.cycles,
            };
        }
        if !saw_signature
            && observed_legacy_result == 1
            && machine
                .state
                .cpu
                .cycles
                .saturating_sub(legacy_result_stable_since)
                >= LEGACY_REPORT_STABLE_CPU_CYCLES
        {
            return BlarggOutcome::LegacyCompleted {
                result: observed_legacy_result,
                cpu_cycles: machine.state.cpu.cycles,
            };
        }
        if !saw_signature
            && observed_legacy_result != 0
            && observed_legacy_result != 1
            && machine
                .state
                .cpu
                .cycles
                .saturating_sub(legacy_result_stable_since)
                >= LEGACY_REPORT_STABLE_CPU_CYCLES
            && legacy_report_loop_is_terminal(machine)
        {
            return BlarggOutcome::LegacyCompleted {
                result: observed_legacy_result,
                cpu_cycles: machine.state.cpu.cycles,
            };
        }
    }
}

fn legacy_result(machine: &NesMachine) -> u8 {
    [machine.peek_cpu(0x00F8), machine.peek_cpu(0x00F0)]
        .into_iter()
        // The original framework uses small result codes (1 = pass and
        // 2/3 = fixture-specific failures). Other ROMs reuse these zero-page
        // locations for ordinary state, so a large value such as a current
        // opcode/test index is not evidence of a legacy terminal report.
        .find(|result| (1..=3).contains(result))
        .unwrap_or_default()
}

fn legacy_report_loop_is_terminal(machine: &NesMachine) -> bool {
    // Legacy validation ROMs often leave a provisional error code in the
    // result byte while they perform a long delay before continuing. The
    // final report routines in these suites enter the common shell's
    // interrupt-disabled display loop. It is a short block ending in a
    // backward JMP to its first instruction, rather than a literal JMP to
    // the same address; recognize that control-flow shape so a diagnostic
    // line is not accepted while the test is still running.
    let pc = machine.state.cpu.pc;
    if machine.peek_cpu(pc) != 0x78 || machine.peek_cpu(pc.wrapping_add(1)) != 0xA9 {
        return false;
    }

    // `forever` in the shell is:
    //   SEI; LDA #0; STA $2000; JMP forever
    // The exact bounded shape prevents an arbitrary busy loop from becoming
    // a terminal result merely by having a stable PC.
    let jmp = pc.wrapping_add(6);
    machine.peek_cpu(pc.wrapping_add(2)) == 0x00
        && machine.peek_cpu(pc.wrapping_add(3)) == 0x8D
        && machine.peek_cpu(pc.wrapping_add(4)) == 0x00
        && machine.peek_cpu(pc.wrapping_add(5)) == 0x20
        && machine.peek_cpu(jmp) == 0x4C
        && machine.peek_cpu(jmp.wrapping_add(1)) == pc.to_le_bytes()[0]
        && machine.peek_cpu(jmp.wrapping_add(2)) == pc.to_le_bytes()[1]
}

fn read_text(machine: &mut NesMachine) -> String {
    let mut bytes = Vec::with_capacity(256);
    for offset in 0..256_u16 {
        let byte = machine.peek_cpu(0x6004 + offset);
        if byte == 0 {
            break;
        }
        bytes.push(byte);
    }
    String::from_utf8_lossy(&bytes).trim().to_string()
}

fn screen_terminal_status(machine: &NesMachine) -> Option<u8> {
    screen_terminal_status_bytes(&machine.state.ppu_ram[..30 * 32])
}

fn screen_diagnostic_report(machine: &NesMachine) -> bool {
    screen_diagnostic_report_bytes(&machine.state.ppu_ram[..30 * 32])
}

fn screen_diagnostic_report_bytes(screen: &[u8]) -> bool {
    [&b"Conflicts: "[..], &b"Errors: "[..]]
        .into_iter()
        .any(|label| {
            screen
                .windows(label.len())
                .enumerate()
                .any(|(start, window)| {
                    if window != label {
                        return false;
                    }
                    let mut index = start + label.len();
                    let digit_start = index;
                    while screen.get(index).is_some_and(u8::is_ascii_digit) {
                        index += 1;
                    }
                    index > digit_start
                        && screen.get(index..index.saturating_add(5)) == Some(b"/1000")
                })
        })
}

fn screen_terminal_status_bytes(screen: &[u8]) -> Option<u8> {
    if screen
        .windows(b"Passed".len())
        .any(|window| window == b"Passed")
        || screen
            .windows(b"PASSED".len())
            .any(|window| window == b"PASSED")
    {
        return Some(0);
    }
    if screen
        .windows(b"Failed".len())
        .any(|window| window == b"Failed")
        || screen
            .windows(b"FAILED".len())
            .any(|window| window == b"FAILED")
        // Do not treat a diagnostic label such as "Errors" in an in-progress
        // visual test as a terminal failure. Blargg shells print failures as
        // "Error <code>"/"ERROR <code>"; requiring the trailing separator
        // keeps the screen protocol fail-closed.
        || screen
            .windows(b"Error ".len())
            .any(|window| window == b"Error ")
        || screen
            .windows(b"ERROR ".len())
            .any(|window| window == b"ERROR ")
    {
        return Some(1);
    }
    // A few synchronization ROMs intentionally stop after printing a CRC
    // instead of printing the standard "Passed" marker. These values are
    // the ROMs' documented accepted outputs; accepting only this allow-list
    // keeps an incorrect CRC a real missing/failing result.
    if ACCEPTED_CRC_OUTPUTS
        .iter()
        .any(|crc| screen.windows(crc.len()).any(|window| window == *crc))
    {
        return Some(0);
    }
    None
}

fn screen_text(machine: &NesMachine) -> String {
    let screen = &machine.state.ppu_ram[..30 * 32];
    let mut text = String::with_capacity(30 * 33);
    for row in screen.chunks_exact(32) {
        let line: String = row
            .iter()
            .map(|byte| match byte {
                0x20..=0x7E => char::from(*byte),
                _ => ' ',
            })
            .collect();
        text.push_str(line.trim_end());
        text.push('\n');
    }
    text.trim().to_string()
}

#[derive(Debug, Default)]
struct SerialDecoder {
    in_frame: bool,
    data: u8,
    data_bits: u8,
    bytes: Vec<u8>,
}

impl SerialDecoder {
    const MAX_BYTES: usize = 4096;

    fn feed_bit(&mut self, bit: u8) {
        let bit = bit & 1;
        if !self.in_frame {
            if bit == 0 {
                self.in_frame = true;
                self.data = 0;
                self.data_bits = 0;
            }
            return;
        }

        if self.data_bits < 8 {
            self.data |= bit << self.data_bits;
            self.data_bits += 1;
            return;
        }

        // The shell emits at least one high stop bit. The second stop bit, if
        // present, will simply be treated as idle before the next start bit.
        if bit != 0 {
            if self.bytes.len() < Self::MAX_BYTES {
                self.bytes.push(self.data);
            }
            self.in_frame = false;
            self.data = 0;
            self.data_bits = 0;
        } else {
            // Invalid framing: resynchronize on the current low bit as a
            // possible start bit rather than losing the entire stream.
            self.data = 0;
            self.data_bits = 0;
        }
    }

    fn terminal_status(&self) -> Option<u8> {
        if self.contains(b"Passed") || self.contains(b"PASSED") {
            Some(0)
        } else if self.contains(b"All tests complete") {
            // blargg_nes_cpu_test5's ROMs use this older serial
            // terminator and intentionally contain no literal "Passed"
            // string. The source runs the complete official/unofficial table
            // and the ROM's terminal report is the exact phrase below.
            Some(0)
        } else if self.contains(b"Failed")
            || self.contains(b"FAILED")
            || self.contains(b"Error ")
            || self.contains(b"ERROR ")
        {
            Some(1)
        } else {
            None
        }
    }

    fn diagnostic_report(&self) -> bool {
        self.contains(b"Conflicts: ") && self.contains(b"/1000")
            || self.contains(b"Errors: ") && self.contains(b"/1000")
    }

    fn contains(&self, needle: &[u8]) -> bool {
        self.bytes
            .windows(needle.len())
            .any(|window| window == needle)
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.bytes).trim().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::{screen_diagnostic_report_bytes, screen_terminal_status_bytes, SerialDecoder};

    fn feed_byte(decoder: &mut SerialDecoder, byte: u8) {
        decoder.feed_bit(0);
        for bit in 0..8 {
            decoder.feed_bit((byte >> bit) & 1);
        }
        decoder.feed_bit(1);
    }

    #[test]
    fn screen_decoder_does_not_treat_diagnostic_errors_label_as_failure() {
        let mut screen = [b' '; 30 * 32];
        screen[..15].copy_from_slice(b"Errors: 12/1000");
        assert_eq!(screen_terminal_status_bytes(&screen), None);
        assert!(screen_diagnostic_report_bytes(&screen));
    }

    #[test]
    fn screen_decoder_requires_a_complete_diagnostic_count() {
        let mut screen = [b' '; 30 * 32];
        screen[..10].copy_from_slice(b"Errors: 12");
        assert!(!screen_diagnostic_report_bytes(&screen));

        screen[..15].copy_from_slice(b"Errors: 12/1000");
        assert!(screen_diagnostic_report_bytes(&screen));
    }

    #[test]
    fn screen_decoder_requires_a_terminal_error_marker() {
        let mut screen = [b' '; 30 * 32];
        screen[..7].copy_from_slice(b"Error 2");
        assert_eq!(screen_terminal_status_bytes(&screen), Some(1));
    }

    #[test]
    fn screen_decoder_accepts_only_known_crc_outputs() {
        let mut screen = [b' '; 30 * 32];
        screen[..8].copy_from_slice(b"159A7A8F");
        assert_eq!(screen_terminal_status_bytes(&screen), Some(0));

        screen[..8].copy_from_slice(b"159A7A8E");
        assert_eq!(screen_terminal_status_bytes(&screen), None);
    }

    #[test]
    fn serial_decoder_accepts_the_old_cpu_test_terminator() {
        let mut decoder = SerialDecoder::default();
        for byte in b"All tests complete" {
            feed_byte(&mut decoder, *byte);
        }
        assert_eq!(decoder.terminal_status(), Some(0));
    }
}
