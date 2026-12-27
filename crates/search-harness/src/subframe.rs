//! SubNESHawk-compatible per-poll input replay.
//!
//! BizHawk's SubNESHawk core records one input line per *segment*: a segment
//! ends at the next controller latch or at the next frame boundary, whichever
//! comes first, and its line holds the buttons that segment's latch reads.
//! The same contract is reproduced here on top of the ordinary core without
//! changing it: the runner steps one instruction at a time, recognises the
//! game's `STA $4016` strobe writes, and advances the input line after each
//! falling-edge strobe has been applied and at each vblank start.
//!
//! Two details were settled by replaying a published movie until it reached
//! the same result as the core it was made on, so change them only with that
//! evidence in hand:
//!
//! * The segment boundary is **vblank start** (scanline 241), which is where
//!   NESHawk ends a frame. Using our PPU rollover instead lands the boundary
//!   inside the game's controller loop and shifts every later line by one.
//! * The line is advanced only after the falling-edge strobe has been
//!   *applied* by the delayed `$4016` write pipeline, not when the write
//!   instruction retires. Advancing earlier lets the next line's buttons be
//!   latched by the strobe that was meant to latch the current line's.

use nes_core::{CpuStep, FrameInput, NesMachine};

/// One frame's worth of per-poll replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentFrame {
    /// Controller latches the game performed during the frame.
    pub polls: u32,
    /// Instructions executed with the program counter below `$0100`.
    pub zero_page_steps: u64,
    /// Whether the CPU halted on an illegal opcode during the frame.
    pub halted: bool,
    /// Whether the frame ended because the instruction budget ran out.
    pub budget_exhausted: bool,
}

/// Drives a machine from a list of per-poll input lines.
#[derive(Debug, Clone)]
pub struct SegmentRunner {
    lines: Vec<FrameInput>,
    line: usize,
    awaiting_fall: bool,
    vblank_seen: bool,
    total_polls: u64,
}

impl SegmentRunner {
    /// Build a runner over `lines`; lines past the end read as no buttons.
    #[must_use]
    pub fn new(lines: Vec<FrameInput>) -> Self {
        Self {
            lines,
            line: 0,
            awaiting_fall: false,
            vblank_seen: false,
            total_polls: 0,
        }
    }

    /// Index of the segment currently being fed to the controller ports.
    #[must_use]
    pub const fn line(&self) -> usize {
        self.line
    }

    /// Number of input lines held.
    #[must_use]
    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    /// Controller latches performed since the runner was created.
    #[must_use]
    pub const fn total_polls(&self) -> u64 {
        self.total_polls
    }

    /// Append segments to be consumed after the ones already held.
    pub fn push_lines(&mut self, lines: impl IntoIterator<Item = FrameInput>) {
        self.lines.extend(lines);
    }

    /// The input a given segment supplies.
    #[must_use]
    pub fn input_at(&self, index: usize) -> FrameInput {
        self.lines
            .get(index)
            .copied()
            .unwrap_or(FrameInput { port1: 0, port2: 0 })
    }

    fn apply(&self, machine: &mut NesMachine) {
        let input = self.input_at(self.line);
        machine.set_controller_buttons(input.port1, input.port2);
    }

    /// Run until the next vblank start, calling `observe` after every
    /// instruction with the machine between instructions.
    pub fn run_until_vblank<F>(
        &mut self,
        machine: &mut NesMachine,
        instruction_budget: u64,
        mut observe: F,
    ) -> SegmentFrame
    where
        F: FnMut(&NesMachine, &CpuStep),
    {
        self.run_until_vblank_mut(machine, instruction_budget, |machine, step| {
            observe(machine, step);
        })
    }

    /// As [`Self::run_until_vblank`], but the observer may write to the
    /// machine between instructions.
    ///
    /// This exists for probes that ask a counterfactual — "what would this
    /// same run do from a different register state?" — by editing the machine
    /// at a chosen instruction boundary. Replay itself never uses it, so a
    /// run that does not write stays bit-identical to `run_until_vblank`.
    pub fn run_until_vblank_mut<F>(
        &mut self,
        machine: &mut NesMachine,
        instruction_budget: u64,
        mut observe: F,
    ) -> SegmentFrame
    where
        F: FnMut(&mut NesMachine, &CpuStep),
    {
        // The current line is re-applied on every entry, not only the first:
        // a line pushed after the boundary that made it current was never
        // applied, and without this the frame's first latch would read the
        // buttons of a line that did not exist yet.
        self.apply(machine);
        let mut outcome = SegmentFrame {
            polls: 0,
            zero_page_steps: 0,
            halted: false,
            budget_exhausted: false,
        };
        let mut frame = machine.state.ppu.frame;
        let mut steps = 0u64;
        loop {
            if machine.state.cpu.halted {
                outcome.halted = true;
                return outcome;
            }
            if steps >= instruction_budget {
                outcome.budget_exhausted = true;
                return outcome;
            }
            let pc = machine.state.cpu.pc;
            let strobe_write = machine.peek_cpu(pc) == 0x8D
                && machine.peek_cpu(pc.wrapping_add(1)) == 0x16
                && machine.peek_cpu(pc.wrapping_add(2)) == 0x40;
            if strobe_write {
                if machine.state.cpu.a & 1 == 1 {
                    // Rising edge: this latch reads the current line's buttons.
                    outcome.polls += 1;
                    self.total_polls += 1;
                } else {
                    self.awaiting_fall = true;
                }
            }
            let step = machine.step_instruction();
            steps += 1;
            if step.pc_before < 0x0100 {
                outcome.zero_page_steps += 1;
            }
            observe(machine, &step);
            if self.awaiting_fall
                && !machine.state.controller.strobe
                && machine.state.controller.pending_strobe_delay == 0
            {
                // The falling edge has been applied: the latch is complete and
                // the next segment begins.
                self.awaiting_fall = false;
                self.line += 1;
                self.apply(machine);
            }
            if machine.state.ppu.frame != frame {
                frame = machine.state.ppu.frame;
                self.vblank_seen = false;
            }
            if !self.vblank_seen && machine.state.ppu.scanline >= 241 {
                self.vblank_seen = true;
                self.line += 1;
                self.apply(machine);
                return outcome;
            }
        }
    }
}

/// Convert a byte in Super Mario Bros. 3's stored bit order
/// (A=$80 B=$40 Select=$20 Start=$10 Up=$08 Down=$04 Left=$02 Right=$01) to
/// the core's controller mask. Writeups and the game's own RAM spell inputs
/// this way, so plans are written in it.
#[must_use]
pub fn smb3_order_to_port(byte: u8) -> u8 {
    use nes_core::ControllerButton;
    let mut port = 0;
    for (bit, button) in [
        (0x80, ControllerButton::A),
        (0x40, ControllerButton::B),
        (0x20, ControllerButton::SELECT),
        (0x10, ControllerButton::START),
        (0x08, ControllerButton::UP),
        (0x04, ControllerButton::DOWN),
        (0x02, ControllerButton::LEFT),
        (0x01, ControllerButton::RIGHT),
    ] {
        if byte & bit != 0 {
            port |= button;
        }
    }
    port
}

/// Parse a plain segment file: one `P1 P2` hex pair per line in SMB3 bit
/// order, `#` comments and blank lines ignored.
///
/// # Errors
/// Returns the offending line when it is not two hex bytes.
pub fn parse_segment_file(text: &str) -> Result<Vec<FrameInput>, String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let mut parts = line.split_whitespace();
            let parse = |part: Option<&str>| {
                part.and_then(|value| u8::from_str_radix(value, 16).ok())
                    .ok_or_else(|| format!("bad segment line {line:?}"))
            };
            let port1 = parse(parts.next())?;
            let port2 = parse(parts.next())?;
            Ok(FrameInput {
                port1: smb3_order_to_port(port1),
                port2: smb3_order_to_port(port2),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{parse_segment_file, smb3_order_to_port, SegmentRunner};
    use nes_core::{ControllerButton, FrameInput, NesMachine, RamInitMode};

    fn smb1_machine() -> NesMachine {
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 ROM");
        machine.set_video_output_enabled(false);
        machine.reset_pristine_with_ram_init(RamInitMode::Zero);
        machine
    }

    /// A line pushed one frame at a time must drive the machine exactly as
    /// the same lines supplied up front; the search relies on this.
    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn lines_pushed_late_replay_like_lines_pushed_early_with_smb1() {
        let start = FrameInput {
            port1: ControllerButton::START,
            port2: 0,
        };
        let idle = FrameInput { port1: 0, port2: 0 };
        // SMB1 latches once per frame, so one press per frame is one line
        // per latch plus one per boundary.
        let script: Vec<FrameInput> = (0..40)
            .map(|index| if index % 3 == 0 { start } else { idle })
            .collect();

        let mut early = smb1_machine();
        let mut early_runner = SegmentRunner::new(script.clone());
        for _ in 0..60 {
            early_runner.run_until_vblank(&mut early, 1_000_000, |_, _| {});
        }

        let mut late = smb1_machine();
        let mut late_runner = SegmentRunner::new(Vec::new());
        let mut cursor = 0;
        for _ in 0..60 {
            // Push just enough lines for one boundary plus one latch.
            let next = (cursor + 2).min(script.len());
            late_runner.push_lines(script[cursor..next].iter().copied());
            cursor = next;
            late_runner.run_until_vblank(&mut late, 1_000_000, |_, _| {});
        }
        assert_eq!(early_runner.line(), late_runner.line());
        assert_eq!(early.state, late.state);
    }

    /// The mutable-observer variant exists so probes can edit the machine at
    /// an instruction boundary. A run whose observer writes nothing must stay
    /// bit-identical to the plain replay, or every measurement taken through
    /// it is measuring the probe instead of the game.
    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn a_mutable_observer_that_writes_nothing_replays_identically_with_smb1() {
        let start = FrameInput {
            port1: ControllerButton::START,
            port2: 0,
        };
        let idle = FrameInput { port1: 0, port2: 0 };
        let script: Vec<FrameInput> = (0..40)
            .map(|index| if index % 3 == 0 { start } else { idle })
            .collect();

        let mut plain = smb1_machine();
        let mut plain_runner = SegmentRunner::new(script.clone());
        let mut plain_steps = 0u64;
        for _ in 0..60 {
            plain_runner.run_until_vblank(&mut plain, 1_000_000, |_, _| plain_steps += 1);
        }

        let mut probed = smb1_machine();
        let mut probed_runner = SegmentRunner::new(script);
        let mut probed_steps = 0u64;
        for _ in 0..60 {
            probed_runner.run_until_vblank_mut(&mut probed, 1_000_000, |_, _| probed_steps += 1);
        }

        assert_eq!(plain_steps, probed_steps, "same instructions executed");
        assert_eq!(plain_runner.line(), probed_runner.line());
        assert_eq!(plain.state, probed.state, "same machine state");
    }

    /// A probe that *does* write must have that write reach the machine and
    /// steer the rest of the run, otherwise a counterfactual measured through
    /// it would silently be the baseline.
    ///
    /// The write asserted here is one the game cannot undo on its own: an
    /// earlier attempt perturbed the stack pointer instead, which SMB1's own
    /// startup immediately reset, so the run reconverged and the test passed
    /// for the wrong reason.
    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn a_mutable_observer_that_writes_steers_the_run_with_smb1() {
        let script: Vec<FrameInput> = vec![FrameInput { port1: 0, port2: 0 }; 8];

        let mut baseline = smb1_machine();
        let mut baseline_runner = SegmentRunner::new(script.clone());
        let plain = baseline_runner.run_until_vblank(&mut baseline, 1_000_000, |_, _| {});
        assert!(!plain.halted, "the baseline frame runs to vblank");

        let mut patched = smb1_machine();
        let mut patched_runner = SegmentRunner::new(script);
        let mut steps = 0u32;
        let outcome = patched_runner.run_until_vblank_mut(&mut patched, 1_000_000, |machine, _| {
            steps += 1;
            if steps == 100 {
                machine.state.cpu.halted = true;
            }
        });
        assert!(
            outcome.halted,
            "the observer's write took effect and ended the frame early"
        );
        assert_eq!(steps, 100, "the run stopped at the instruction that wrote");
    }

    #[test]
    fn smb3_bit_order_maps_to_core_buttons() {
        assert_eq!(smb3_order_to_port(0x80), ControllerButton::A);
        assert_eq!(smb3_order_to_port(0x20), ControllerButton::SELECT);
        assert_eq!(
            smb3_order_to_port(0x09),
            ControllerButton::UP | ControllerButton::RIGHT
        );
    }

    #[test]
    fn segment_file_parses_pairs_and_skips_comments() {
        let lines = parse_segment_file("# plan\n00 80\n\nA2 20\n").expect("parses");
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].port2, ControllerButton::A);
        assert_eq!(
            lines[1].port1,
            ControllerButton::A | ControllerButton::SELECT | ControllerButton::LEFT
        );
        assert!(parse_segment_file("zz 00").is_err());
    }
}
