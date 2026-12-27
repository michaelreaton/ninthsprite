//! Desktop frontend for the deterministic emulator core.
//!
//! The UI deliberately owns only presentation and input policy. Execution,
//! snapshots, debugger stepping, disassembly, and replay loading all use the
//! same contracts as the command-line tools.

use std::collections::VecDeque;
use std::env;
use std::error::Error;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use nes_cartridge::sha256::sha256;
use nes_core::{
    ControllerButton, FrameBuffer, FrameInput, InputAudit, LegalityMode, NesMachine, Replay,
    ReplayHeader,
};
use nes_debugger::{Debugger, StepUnit};
use nes_disasm::{analyze, disassemble, AnalysisReport, SymbolTable};
use pixels::{Pixels, SurfaceTexture};
use search_harness::{Smb1TimerEvents, Smb1TimerTracker};
use winit::dpi::LogicalSize;
use winit::event::{ElementState, Event, KeyboardInput, VirtualKeyCode, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::window::WindowBuilder;

const WINDOW_WIDTH: u32 = 1_024;
const WINDOW_HEIGHT: u32 = 720;
const SCREEN_SCALE: usize = 2;
const SCREEN_X: usize = 16;
const SCREEN_Y: usize = 24;
const PANEL_X: usize = 560;
const PANEL_Y: usize = 24;
const PANEL_WIDTH: usize = 448;
const PANEL_HEIGHT: usize = 672;
/// Horizontal and vertical distance between characters.
const CHAR_WIDTH: usize = 12;
const LINE_HEIGHT: usize = 18;
/// Characters that fit on one line of the side panel.
const PANEL_COLUMNS: usize = (PANEL_WIDTH - 32) / CHAR_WIDTH;
/// Characters that fit under the picture.
const FOOTER_COLUMNS: usize = 512 / CHAR_WIDTH;
const FOOTER_Y: usize = SCREEN_Y + 240 * SCREEN_SCALE + 22;

const TEXT: [u8; 4] = [211, 222, 235, 255];
const DIM: [u8; 4] = [133, 148, 168, 255];
const HEADING: [u8; 4] = [127, 196, 255, 255];
const ACCENT: [u8; 4] = [255, 196, 87, 255];

const KEYS: [&str; 7] = [
    "ARROWS  D-PAD       A / S  A / B BUTTON",
    "D / F   SELECT / START",
    "SPACE   PAUSE       N      NEXT FRAME",
    "I       NEXT INSTRUCTION",
    "Z       REWIND      R / P  RESET / POWER",
    "F5      SAVE STATE  F9     LOAD STATE",
    "F2      SAVE THE INPUT RECORDING",
];
const REWIND_CAPACITY: usize = 600;
const FRAME_INTERVAL: Duration = Duration::from_micros(16_667);

#[derive(Debug, Clone)]
struct Checkpoint {
    snapshot: nes_debugger::DebugSnapshot,
    input: FrameInput,
    timer: Smb1TimerTracker,
}

/// A save state, with the input that led to it so that a recording made after
/// loading it still starts from power-on.
#[derive(Debug, Clone)]
struct SaveState {
    snapshot: nes_debugger::DebugSnapshot,
    timer: Smb1TimerTracker,
    replay_index: usize,
    recorded_inputs: Vec<FrameInput>,
    recording_from_power_on: bool,
}

struct PracticeApp {
    debugger: Debugger,
    timer: Smb1TimerTracker,
    symbols: SymbolTable,
    analysis: AnalysisReport,
    rewind: VecDeque<Checkpoint>,
    saved_state: Option<SaveState>,
    replay: Option<Replay>,
    recording_header: ReplayHeader,
    /// A recording holds buttons only, so it cannot contain a reset.
    recording_from_power_on: bool,
    input_audit: InputAudit,
    input_mode: LegalityMode,
    replay_index: usize,
    recorded_inputs: Vec<FrameInput>,
    port1: u8,
    port2: u8,
    paused: bool,
    message: String,
    replay_output: PathBuf,
}

impl PracticeApp {
    fn new(
        rom_path: &Path,
        rom_sha256: [u8; 32],
        replay: Option<Replay>,
        input_audit: InputAudit,
        input_mode: LegalityMode,
    ) -> Result<Self, Box<dyn Error>> {
        let mut machine = NesMachine::from_file(rom_path)?;
        machine.reset_pristine();
        let startup_frames = replay
            .as_ref()
            .map_or(0, |value| usize::from(value.header.startup_frame_count));
        if replay
            .as_ref()
            .is_some_and(|value| startup_frames > value.inputs.len())
        {
            return Err("replay startup prelude exceeds input frame count".into());
        }
        machine.clock_ppu_frames(u16::try_from(startup_frames)?);
        let reset_pc = machine.state.cpu.pc;
        let symbols = SymbolTable::default();
        let analysis = analyze(&machine.cartridge, &[reset_pc], &symbols);
        let replay_output = rom_path.with_extension("recorded.nesreplay");
        let timer = Smb1TimerTracker::new(&machine);
        let message = if input_audit.is_clean() {
            "Ready".to_string()
        } else {
            format!(
                "Replay audit: {} physically impossible input samples",
                input_audit.violation_count()
            )
        };
        let recorded_inputs = replay
            .as_ref()
            .map_or_else(Vec::new, |value| value.inputs[..startup_frames].to_vec());
        let recording_header = replay.as_ref().map_or_else(
            || {
                let mut header = ReplayHeader {
                    version: nes_core::REPLAY_VERSION,
                    rom_sha256,
                    author: "Ninth Sprite".to_string(),
                    ..ReplayHeader::default()
                };
                header.bind_cartridge(&machine.cartridge);
                header
            },
            |value| value.header.clone(),
        );
        Ok(Self {
            debugger: Debugger::new(machine),
            timer,
            symbols,
            analysis,
            rewind: VecDeque::with_capacity(REWIND_CAPACITY),
            saved_state: None,
            replay,
            recording_header,
            recording_from_power_on: true,
            input_audit,
            input_mode,
            replay_index: startup_frames,
            recorded_inputs,
            port1: 0,
            port2: 0,
            paused: false,
            message,
            replay_output,
        })
    }

    fn current_input(&self) -> FrameInput {
        self.replay
            .as_ref()
            .and_then(|replay| replay.inputs.get(self.replay_index).copied())
            .unwrap_or_else(|| FrameInput::new(self.port1, self.port2))
    }

    fn advance_frame(&mut self) {
        let input = self.current_input();
        if self.rewind.len() == REWIND_CAPACITY {
            self.rewind.pop_front();
        }
        self.rewind.push_back(Checkpoint {
            snapshot: self.debugger.snapshot_full(),
            input,
            timer: self.timer,
        });
        let mut timer_events = Smb1TimerEvents {
            start: None,
            stop: None,
        };
        let (debugger, timer) = (&mut self.debugger, &mut self.timer);
        match debugger
            .machine
            .run_frame_with_observer(input, 2_000_000, |machine, step| {
                let events = timer.observe_step(machine, step);
                if events.start.is_some() {
                    timer_events.start = events.start;
                }
                if events.stop.is_some() {
                    timer_events.stop = events.stop;
                }
            }) {
            Ok(instructions) => {
                self.recorded_inputs.push(input);
                self.replay_index = self.replay_index.saturating_add(1);
                self.message = format!("{instructions} instructions this frame");
                if let Some(event) = timer_events.start {
                    self.emit_timer_event(event);
                }
                if let Some(event) = timer_events.stop {
                    self.emit_timer_event(event);
                }
                if let Some(replay) = &self.replay {
                    if self.replay_index >= replay.inputs.len() {
                        self.paused = true;
                        self.message.push_str(", movie finished");
                    }
                }
            }
            Err(error) => {
                self.paused = true;
                self.message = format!("Frame stopped: {error}");
            }
        }
    }

    fn step_instruction(&mut self) {
        let stop = self.debugger.step(StepUnit::Instruction);
        self.message = format!(
            "Stepped one instruction ({:?}), PC {:04X}",
            stop.reason, stop.state.cpu.pc
        );
    }

    fn rewind_one_frame(&mut self) {
        let Some(checkpoint) = self.rewind.pop_back() else {
            self.message = "Rewind buffer is empty".to_string();
            return;
        };
        self.debugger.restore_full(checkpoint.snapshot);
        self.timer = checkpoint.timer;
        self.replay_index = self.replay_index.saturating_sub(1);
        self.recorded_inputs.pop();
        self.message = format!(
            "Rewound to frame {}, input {:02X}/{:02X}",
            self.debugger.machine.state.ppu.frame, checkpoint.input.port1, checkpoint.input.port2
        );
    }

    /// Press the console's reset button, which leaves memory as it is.
    fn press_reset(&mut self) {
        self.debugger.machine.soft_reset();
        self.rewind.clear();
        self.recording_from_power_on = false;
        self.message = "Reset button pressed".to_string();
    }

    /// Switch the console off and on.
    fn power_cycle(&mut self) {
        self.debugger.machine.reset_pristine();
        self.recording_from_power_on = true;
        self.rewind.clear();
        let startup_frames = self
            .replay
            .as_ref()
            .map_or(0, |value| usize::from(value.header.startup_frame_count));
        self.debugger
            .machine
            .clock_ppu_frames(u16::try_from(startup_frames).unwrap_or(u16::MAX));
        self.timer = Smb1TimerTracker::new(&self.debugger.machine);
        self.replay_index = startup_frames;
        self.recorded_inputs = self
            .replay
            .as_ref()
            .map_or_else(Vec::new, |value| value.inputs[..startup_frames].to_vec());
        self.paused = true;
        self.message = "Power switched off and on, paused".to_string();
    }

    fn emit_timer_event(&mut self, event: search_harness::Smb1TimerEvent) {
        if let Ok(line) = event.to_json_line() {
            print!("{line}");
            let _ = io::stdout().flush();
        }
        self.message = format!(
            "Timer {} at frame {}, finish {:?}",
            event.event, event.frame, event.finish_variant
        );
    }

    fn save_recording(&mut self) {
        if !self.recording_from_power_on {
            self.message = "Cannot record past a reset: press P".to_string();
            return;
        }
        let mut header = self.recording_header.clone();
        header.legality_mode = self.input_mode;
        let recording = Replay::new(header, self.recorded_inputs.clone());
        match std::fs::write(&self.replay_output, recording.encode()) {
            Ok(()) => {
                self.message = format!(
                    "Saved {} frames to {}",
                    recording.inputs.len(),
                    self.replay_output.display()
                );
            }
            Err(error) => self.message = format!("Replay save failed: {error}"),
        }
    }

    fn handle_key(&mut self, key: VirtualKeyCode, state: ElementState) {
        if state != ElementState::Pressed {
            return;
        }
        match key {
            VirtualKeyCode::Space => self.paused = !self.paused,
            VirtualKeyCode::N => {
                self.paused = true;
                self.advance_frame();
            }
            VirtualKeyCode::I => {
                self.paused = true;
                self.step_instruction();
            }
            VirtualKeyCode::Z => self.rewind_one_frame(),
            VirtualKeyCode::R => self.press_reset(),
            VirtualKeyCode::P => self.power_cycle(),
            VirtualKeyCode::F5 => {
                self.saved_state = Some(SaveState {
                    snapshot: self.debugger.snapshot_full(),
                    timer: self.timer,
                    replay_index: self.replay_index,
                    recorded_inputs: self.recorded_inputs.clone(),
                    recording_from_power_on: self.recording_from_power_on,
                });
                self.message = "State saved".to_string();
            }
            VirtualKeyCode::F9 => {
                if let Some(saved) = self.saved_state.clone() {
                    self.debugger.restore_full(saved.snapshot);
                    self.timer = saved.timer;
                    self.replay_index = saved.replay_index;
                    self.recorded_inputs = saved.recorded_inputs;
                    self.recording_from_power_on = saved.recording_from_power_on;
                    self.rewind.clear();
                    self.paused = true;
                    self.message = "State loaded, paused".to_string();
                } else {
                    self.message = "No saved state yet".to_string();
                }
            }
            VirtualKeyCode::F2 => self.save_recording(),
            VirtualKeyCode::Left => self.press_button(ControllerButton::LEFT),
            VirtualKeyCode::Right => self.press_button(ControllerButton::RIGHT),
            VirtualKeyCode::Up => self.press_button(ControllerButton::UP),
            VirtualKeyCode::Down => self.press_button(ControllerButton::DOWN),
            VirtualKeyCode::A => self.press_button(ControllerButton::A),
            VirtualKeyCode::S => self.press_button(ControllerButton::B),
            VirtualKeyCode::D => self.press_button(ControllerButton::SELECT),
            VirtualKeyCode::F => self.press_button(ControllerButton::START),
            _ => {}
        }
    }

    fn press_button(&mut self, button: u8) {
        let candidate = self.port1 | button;
        if self.input_mode.is_valid(candidate) {
            self.port1 = candidate;
        } else {
            self.message = format!(
                "Blocked impossible controller mask {candidate:02X}; use --allow-impossible-inputs for diagnostics"
            );
        }
    }

    fn handle_key_release(&mut self, key: VirtualKeyCode) {
        match key {
            VirtualKeyCode::Left => self.port1 &= !ControllerButton::LEFT,
            VirtualKeyCode::Right => self.port1 &= !ControllerButton::RIGHT,
            VirtualKeyCode::Up => self.port1 &= !ControllerButton::UP,
            VirtualKeyCode::Down => self.port1 &= !ControllerButton::DOWN,
            VirtualKeyCode::A => self.port1 &= !ControllerButton::A,
            VirtualKeyCode::S => self.port1 &= !ControllerButton::B,
            VirtualKeyCode::D => self.port1 &= !ControllerButton::SELECT,
            VirtualKeyCode::F => self.port1 &= !ControllerButton::START,
            _ => {}
        }
    }
}

fn usage() -> String {
    format!(
        "Usage: ninthsprite <game.nes> [movie.nesreplay|fm2|fcm|bk2] [options]\n\n\
         Options:\n  \
         --allow-impossible-inputs   accept left+right and up+down together\n  \
         --screenshot <file.png>     save a picture of the window and exit\n  \
         --frames <count>            frames to run before the screenshot (default 60)\n\n\
         Keys:\n  {}",
        KEYS.join("\n  ")
    )
}

/// The value that follows a `--name` option.
fn option_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let index = args.iter().position(|arg| arg == name)?;
    args.get(index + 1).map(String::as_str)
}

/// Run without opening a window and write what the window would show.
fn write_screenshot(
    app: &mut PracticeApp,
    path: &str,
    frames: usize,
) -> Result<(), Box<dyn Error>> {
    for _ in 0..frames {
        app.advance_frame();
    }
    let mut frame = vec![0; (WINDOW_WIDTH * WINDOW_HEIGHT * 4) as usize];
    draw_ui(&mut frame, app);
    let rgb: Vec<u8> = frame
        .chunks_exact(4)
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    let png = search_harness::png::encode_rgb(WINDOW_WIDTH, WINDOW_HEIGHT, &rgb)
        .ok_or("the picture could not be encoded")?;
    std::fs::write(path, png)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", usage());
        return Ok(());
    }
    let rom_path = PathBuf::from(&args[1]);
    let rom_bytes = std::fs::read(&rom_path)?;
    let input_mode = if args
        .iter()
        .any(|arg| arg == "--allow-impossible-inputs" || arg == "--allow-illegal-input")
    {
        LegalityMode::Permissive
    } else {
        LegalityMode::default()
    };
    let movie_path = args
        .iter()
        .enumerate()
        .skip(2)
        .find(|(index, argument)| {
            !argument.starts_with('-')
                && !matches!(args[index - 1].as_str(), "--screenshot" | "--frames")
        })
        .map(|(_, argument)| argument);
    let loaded_movie = if let Some(movie_path) = movie_path {
        Some(search_harness::load_movie_file_for_replay(
            Path::new(movie_path),
            &rom_bytes,
        )?)
    } else {
        None
    };
    let input_audit = loaded_movie
        .as_ref()
        .map_or_else(InputAudit::default, |movie| movie.input_audit.clone());
    let replay = loaded_movie.map(|movie| movie.replay);
    let mut app = PracticeApp::new(
        &rom_path,
        sha256(&rom_bytes),
        replay,
        input_audit,
        input_mode,
    )?;
    if let Some(path) = option_value(&args, "--screenshot") {
        let frames = option_value(&args, "--frames").map_or(Ok(60), str::parse)?;
        return write_screenshot(&mut app, path, frames);
    }
    run_window(app)
}

fn run_window(mut app: PracticeApp) -> Result<(), Box<dyn Error>> {
    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("Ninth Sprite")
        .with_inner_size(LogicalSize::new(WINDOW_WIDTH, WINDOW_HEIGHT))
        .with_min_inner_size(LogicalSize::new(800_u32, 600_u32))
        .build(&event_loop)?;
    let surface = SurfaceTexture::new(WINDOW_WIDTH, WINDOW_HEIGHT, &window);
    let mut pixels = Pixels::new(WINDOW_WIDTH, WINDOW_HEIGHT, surface)?;
    let mut next_frame = Instant::now();

    event_loop.run(move |event, _, control_flow| {
        *control_flow = if app.paused {
            ControlFlow::Wait
        } else {
            ControlFlow::WaitUntil(next_frame)
        };
        match event {
            Event::WindowEvent { event, .. } => match event {
                WindowEvent::CloseRequested => *control_flow = ControlFlow::Exit,
                WindowEvent::Resized(size) => {
                    if let Err(error) = pixels.resize_surface(size.width, size.height) {
                        app.message = format!("Surface resize failed: {error}");
                    }
                }
                WindowEvent::KeyboardInput {
                    input:
                        KeyboardInput {
                            virtual_keycode: Some(key),
                            state,
                            ..
                        },
                    ..
                } => {
                    if state == ElementState::Released {
                        app.handle_key_release(key);
                    } else {
                        app.handle_key(key, state);
                    }
                    window.request_redraw();
                }
                _ => {}
            },
            Event::MainEventsCleared => {
                let now = Instant::now();
                if !app.paused && now >= next_frame {
                    app.advance_frame();
                    // Counting from the previous frame keeps the average speed
                    // right; after a longer gap there is nothing to catch up.
                    next_frame += FRAME_INTERVAL;
                    if now > next_frame + 3 * FRAME_INTERVAL {
                        next_frame = now + FRAME_INTERVAL;
                    }
                }
                window.request_redraw();
            }
            Event::RedrawRequested(_) => {
                draw_ui(pixels.frame_mut(), &app);
                if pixels.render().is_err() {
                    *control_flow = ControlFlow::Exit;
                }
            }
            _ => {}
        }
    });
}

fn draw_ui(frame: &mut [u8], app: &PracticeApp) {
    for pixel in frame.chunks_exact_mut(4) {
        pixel.copy_from_slice(&[13, 17, 23, 255]);
    }
    draw_rect(
        frame,
        PANEL_X,
        PANEL_Y,
        PANEL_WIDTH,
        PANEL_HEIGHT,
        [24, 31, 42, 255],
    );
    draw_framebuffer(frame, app.debugger.machine.frame_buffer());

    let input = app.current_input();
    let current_input_illegal = !LegalityMode::PHYSICAL_CONTROLLER.is_valid(input.port1)
        || !LegalityMode::PHYSICAL_CONTROLLER.is_valid(input.port2);
    let mut y = PANEL_Y + 16;
    if !app.input_audit.is_clean() || current_input_illegal {
        let count = app.input_audit.violation_count() + usize::from(current_input_illegal);
        draw_rect(
            frame,
            PANEL_X + 8,
            y - 8,
            PANEL_WIDTH - 16,
            30,
            [137, 30, 35, 255],
        );
        draw_text(
            frame,
            PANEL_X + 16,
            y,
            &format!("IMPOSSIBLE INPUT: {count} FRAMES"),
            [255, 244, 244, 255],
        );
        y += 36;
    }
    for (line, color) in panel_lines(app, input) {
        draw_text(frame, PANEL_X + 16, y, &line, color);
        y += LINE_HEIGHT;
    }

    let message: String = app.message.chars().take(FOOTER_COLUMNS).collect();
    draw_text(frame, SCREEN_X, FOOTER_Y, &message, ACCENT);
    for (index, keys) in KEYS.iter().enumerate() {
        draw_text(
            frame,
            SCREEN_X,
            FOOTER_Y + 30 + index * (LINE_HEIGHT + 2),
            keys,
            DIM,
        );
    }
}

/// Names of the buttons held in a controller mask.
fn button_names(mask: u8) -> String {
    const NAMES: [(u8, &str); 8] = [
        (ControllerButton::UP, "UP"),
        (ControllerButton::DOWN, "DOWN"),
        (ControllerButton::LEFT, "LEFT"),
        (ControllerButton::RIGHT, "RIGHT"),
        (ControllerButton::A, "A"),
        (ControllerButton::B, "B"),
        (ControllerButton::SELECT, "SELECT"),
        (ControllerButton::START, "START"),
    ];
    let held: Vec<&str> = NAMES
        .iter()
        .filter(|(button, _)| mask & button != 0)
        .map(|(_, name)| *name)
        .collect();
    if held.is_empty() {
        "-".to_string()
    } else {
        held.join(" ")
    }
}

/// Processor flags as `NV-BDIZC`, with a dot for each clear flag.
fn flag_names(status: u8) -> String {
    "NV-BDIZC"
        .chars()
        .enumerate()
        .map(|(index, name)| {
            if status & (0x80 >> index) != 0 {
                name
            } else {
                '.'
            }
        })
        .collect()
}

/// Text of the side panel, no wider than [`PANEL_COLUMNS`].
fn panel_lines(app: &PracticeApp, input: FrameInput) -> Vec<(String, [u8; 4])> {
    let machine = &app.debugger.machine;
    let cpu = &machine.state.cpu;
    let ppu = &machine.state.ppu;
    let blank = || (String::new(), TEXT);
    let mut lines = vec![
        (
            format!(
                "NINTH SPRITE{:>width$}",
                if app.paused { "PAUSED" } else { "RUNNING" },
                width = PANEL_COLUMNS - 12
            ),
            ACCENT,
        ),
        blank(),
        (format!("FRAME      {}", ppu.frame), TEXT),
        (
            format!("SCANLINE   {}  DOT {}", ppu.scanline, ppu.dot),
            TEXT,
        ),
        (
            format!("MAPPER     {}", machine.state.mapper.mapper_type().id()),
            TEXT,
        ),
        (
            app.replay.as_ref().map_or_else(
                || "MOVIE      NONE".to_string(),
                |replay| format!("MOVIE      {} / {}", app.replay_index, replay.inputs.len()),
            ),
            TEXT,
        ),
        (
            format!("REWIND     {} / {REWIND_CAPACITY}", app.rewind.len()),
            TEXT,
        ),
        blank(),
        ("CPU".to_string(), HEADING),
        (format!("PC ${:04X}   SP ${:02X}", cpu.pc, cpu.sp), TEXT),
        (
            format!("A ${:02X}   X ${:02X}   Y ${:02X}", cpu.a, cpu.x, cpu.y),
            TEXT,
        ),
        (format!("FLAGS {}", flag_names(cpu.status)), TEXT),
        (format!("CYCLES {}", cpu.cycles), TEXT),
        blank(),
        ("CONTROLLERS".to_string(), HEADING),
        (format!("1  {}", button_names(input.port1)), TEXT),
        (format!("2  {}", button_names(input.port2)), TEXT),
        blank(),
        ("NEXT INSTRUCTIONS".to_string(), HEADING),
    ];
    lines.extend(
        disassemble(&machine.cartridge, cpu.pc, 6, &app.symbols)
            .into_iter()
            .enumerate()
            .map(|(index, instruction)| {
                (
                    format!(
                        "{} {:04X}  {}",
                        if index == 0 { '>' } else { ' ' },
                        instruction.address,
                        instruction.text.replace("0x", "$")
                    ),
                    if index == 0 { ACCENT } else { TEXT },
                )
            }),
    );
    lines.push(blank());
    lines.push(("CODE REACHED FROM RESET".to_string(), HEADING));
    lines.extend(
        app.analysis
            .pseudo_source
            .lines()
            .take(7)
            .map(|line| (line.trim_end().replace("0x", "$"), DIM)),
    );
    for (line, _) in &mut lines {
        if line.chars().count() > PANEL_COLUMNS {
            *line = line.chars().take(PANEL_COLUMNS).collect();
        }
    }
    lines
}

fn draw_framebuffer(frame: &mut [u8], framebuffer: &FrameBuffer) {
    for y in 0..240_usize {
        let emphasis = framebuffer.line_emphasis[y];
        for x in 0..256_usize {
            let rgb = FrameBuffer::rgb_with_emphasis(framebuffer.pixels[y * 256 + x], emphasis);
            let left = SCREEN_X + x * SCREEN_SCALE;
            let top = SCREEN_Y + y * SCREEN_SCALE;
            for dy in 0..SCREEN_SCALE {
                for dx in 0..SCREEN_SCALE {
                    put_pixel(frame, left + dx, top + dy, [rgb[0], rgb[1], rgb[2], 255]);
                }
            }
        }
    }
}

fn draw_rect(
    frame: &mut [u8],
    left: usize,
    top: usize,
    width: usize,
    height: usize,
    color: [u8; 4],
) {
    for y in top..top.saturating_add(height) {
        for x in left..left.saturating_add(width) {
            put_pixel(frame, x, y, color);
        }
    }
}

fn put_pixel(frame: &mut [u8], x: usize, y: usize, color: [u8; 4]) {
    if x >= WINDOW_WIDTH as usize || y >= WINDOW_HEIGHT as usize {
        return;
    }
    let offset = (y * WINDOW_WIDTH as usize + x) * 4;
    if let Some(destination) = frame.get_mut(offset..offset + 4) {
        destination.copy_from_slice(&color);
    }
}

fn draw_text(frame: &mut [u8], x: usize, y: usize, text: &str, color: [u8; 4]) {
    let mut cursor = x;
    for character in text.chars() {
        draw_glyph(frame, cursor, y, character.to_ascii_uppercase(), color);
        cursor = cursor.saturating_add(CHAR_WIDTH);
    }
}

fn draw_glyph(frame: &mut [u8], x: usize, y: usize, character: char, color: [u8; 4]) {
    let rows = glyph(character);
    for (row, bits) in rows.iter().copied().enumerate() {
        for column in 0..5_usize {
            if bits & (1 << (4 - column)) != 0 {
                put_pixel(frame, x + column * 2, y + row * 2, color);
                put_pixel(frame, x + column * 2 + 1, y + row * 2, color);
                put_pixel(frame, x + column * 2, y + row * 2 + 1, color);
                put_pixel(frame, x + column * 2 + 1, y + row * 2 + 1, color);
            }
        }
    }
}

fn glyph(character: char) -> [u8; 7] {
    match character {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 14],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [31, 4, 4, 4, 4, 4, 31],
        'J' => [1, 1, 1, 1, 17, 17, 14],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 25, 21, 19, 17, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 21, 10],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [30, 1, 1, 14, 1, 1, 30],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 16, 30, 1, 1, 30],
        '6' => [14, 16, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 1, 14],
        ':' => [0, 4, 4, 0, 4, 4, 0],
        '.' => [0, 0, 0, 0, 0, 6, 6],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        '/' => [1, 2, 2, 4, 8, 8, 16],
        '_' => [0, 0, 0, 0, 0, 0, 31],
        '+' => [0, 4, 4, 31, 4, 4, 0],
        '=' => [0, 31, 0, 31, 0, 0, 0],
        '#' => [10, 31, 10, 10, 31, 10, 0],
        '[' => [14, 8, 8, 8, 8, 8, 14],
        ']' => [14, 2, 2, 2, 2, 2, 14],
        '>' => [8, 4, 2, 1, 2, 4, 8],
        '<' => [2, 4, 8, 16, 8, 4, 2],
        '(' => [2, 4, 8, 8, 8, 4, 2],
        ')' => [8, 4, 2, 2, 2, 4, 8],
        '{' => [6, 8, 8, 16, 8, 8, 6],
        '}' => [12, 2, 2, 1, 2, 2, 12],
        '$' => [4, 15, 20, 14, 5, 30, 4],
        '%' => [24, 25, 2, 4, 8, 19, 3],
        '&' => [12, 18, 20, 8, 21, 18, 13],
        '*' => [0, 4, 21, 14, 21, 4, 0],
        ',' => [0, 0, 0, 0, 6, 4, 8],
        ';' => [0, 6, 6, 0, 6, 4, 8],
        '!' => [4, 4, 4, 4, 4, 0, 4],
        '?' => [14, 17, 1, 2, 4, 0, 4],
        '|' => [4, 4, 4, 4, 4, 4, 4],
        '^' => [4, 10, 17, 0, 0, 0, 0],
        '~' => [0, 0, 8, 21, 2, 0, 0],
        '"' => [10, 10, 10, 0, 0, 0, 0],
        '\'' => [4, 4, 8, 0, 0, 0, 0],
        ' ' => [0; 7],
        _ => [31, 17, 17, 17, 17, 17, 31],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cartridge that counts pressed buttons in RAM, forever.
    fn app(replay: Option<Replay>) -> PracticeApp {
        let mut rom = vec![0xEA; 16 + 16 * 1024 + 8 * 1024];
        rom[..16].copy_from_slice(b"NES\x1A\x01\x01\0\0\0\0\0\0\0\0\0\0");
        let program = [
            0xA9, 0x01, 0x8D, 0x16, 0x40, 0xA9, 0x00, 0x8D, 0x16, 0x40, // strobe
            0xAD, 0x16, 0x40, 0x29, 0x01, 0x18, 0x65, 0x10, 0x85, 0x10, // add button A
            0x4C, 0x00, 0x80,
        ];
        rom[16..16 + program.len()].copy_from_slice(&program);
        rom[16 + 0x3FFC..16 + 0x3FFE].copy_from_slice(&[0x00, 0x80]);
        let path = std::env::temp_dir().join(format!(
            "ninthsprite-{}-{:?}.nes",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &rom).expect("temporary ROM is written");
        let app = PracticeApp::new(
            &path,
            sha256(&rom),
            replay,
            InputAudit::default(),
            LegalityMode::default(),
        );
        std::fs::remove_file(&path).expect("temporary ROM is removed");
        app.expect("test ROM loads")
    }

    fn recording(app: &PracticeApp) -> Replay {
        Replay::new(app.recording_header.clone(), app.recorded_inputs.clone())
    }

    fn play(app: &mut PracticeApp, buttons: &[u8]) {
        for &button in buttons {
            app.port1 = button;
            app.advance_frame();
        }
    }

    #[test]
    fn a_recording_without_a_movie_replays_to_the_same_state() {
        let mut played = app(None);
        play(
            &mut played,
            &[
                0,
                ControllerButton::A,
                0,
                ControllerButton::A,
                ControllerButton::B,
            ],
        );

        let mut replayed = app(Some(recording(&played)));
        for _ in 0..5 {
            replayed.advance_frame();
        }
        assert_ne!(played.debugger.machine.state.ram[0x10], 0);
        assert_eq!(
            played.debugger.snapshot(),
            replayed.debugger.snapshot(),
            "the recording must reproduce the session"
        );
    }

    #[test]
    fn loading_a_state_also_restores_the_recording() {
        let mut app = app(None);
        play(&mut app, &[0, ControllerButton::A]);
        app.handle_key(VirtualKeyCode::F5, ElementState::Pressed);
        play(
            &mut app,
            &[
                ControllerButton::B,
                ControllerButton::B,
                ControllerButton::B,
            ],
        );
        app.handle_key(VirtualKeyCode::F9, ElementState::Pressed);
        assert_eq!(app.recorded_inputs.len(), 2);
        assert_eq!(app.replay_index, 2);
    }

    #[test]
    fn rewinding_also_shortens_the_recording() {
        let mut app = app(None);
        play(&mut app, &[0, ControllerButton::A, 0]);
        app.handle_key(VirtualKeyCode::Z, ElementState::Pressed);
        assert_eq!(app.recorded_inputs.len(), 2);
    }

    #[test]
    fn all_text_fits_and_can_be_drawn() {
        let unknown = glyph('\u{1}');
        let app = app(None);
        let everything = FrameInput::new(0xFF, 0xFF);
        let panel = panel_lines(&app, everything);
        assert!(PANEL_Y + 16 + 36 + panel.len() * LINE_HEIGHT <= PANEL_Y + PANEL_HEIGHT);
        for (line, limit) in panel
            .iter()
            .map(|(line, _)| (line.as_str(), PANEL_COLUMNS))
            .chain(KEYS.map(|line| (line, FOOTER_COLUMNS)))
        {
            assert!(line.chars().count() <= limit, "too wide: {line}");
            for character in line.chars() {
                let shape = glyph(character.to_ascii_uppercase());
                assert_ne!(shape, unknown, "{character:?} cannot be drawn");
            }
        }
    }
}
