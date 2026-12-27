//! Small, deterministic FDS execution substrate for research fixtures.
//!
//! This is intentionally separate from [`crate::machine::NesMachine`]. FDS
//! game code lives in writable PRG-RAM and the BIOS occupies the upper CPU
//! address range, so treating an FDS image as a mapper-0 cartridge would make
//! ACE evidence structurally false.

use nes_cartridge::{FdsFileHeader, FdsFileRef, FdsImage};

use crate::controller::ControllerState;
use crate::cpu::{Cpu, CpuBus, CpuStep};
use crate::machine::BusAccessKind;
use crate::state::{CpuState, PpuState};
use crate::timing::{
    TimingState, PPU_DOTS_PER_CPU_CYCLE, PPU_DOTS_PER_SCANLINE, SCANLINES_PER_NTSC_FRAME,
};

/// First CPU address of the FDS writable program-RAM window.
pub const FDS_PRG_RAM_START: u16 = 0x6000;
/// Exclusive end of the FDS writable program-RAM window.
pub const FDS_PRG_RAM_END: u16 = 0xE000;
/// First CPU address of the FDS BIOS window.
pub const FDS_BIOS_START: u16 = 0xE000;
/// Exclusive end of the FDS BIOS window, represented in a wider type because
/// the address-space end is one past `u16::MAX`.
pub const FDS_BIOS_END: u32 = 0x1_0000;
/// First CPU address of the FDS register window represented by this substrate.
pub const FDS_REGISTER_START: u16 = 0x4020;
/// Exclusive end of the represented FDS register window.
pub const FDS_REGISTER_END: u16 = 0x4100;
const FDS_REGISTER_LAST: u16 = FDS_REGISTER_END - 1;
const FDS_PRG_RAM_LAST: u16 = FDS_PRG_RAM_END - 1;

/// CPU address-space region for FDS execution evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FdsAddressRegion {
    /// Internal 2 KiB RAM and its mirrors.
    InternalRam,
    /// PPU register mirrors.
    PpuRegisters,
    /// APU/controller range retained for controller-loader fixtures.
    ApuIo,
    /// FDS disk/mapper register window.
    FdsRegisters,
    /// Unmapped/open-bus CPU space.
    Unmapped,
    /// Writable 32 KiB FDS program RAM.
    PrgRam,
    /// FDS BIOS ROM.
    Bios,
}

impl FdsAddressRegion {
    /// Classify one CPU address under the FDS memory map.
    #[must_use]
    pub const fn from_address(address: u16) -> Self {
        match address {
            0x0000..=0x1FFF => Self::InternalRam,
            0x2000..=0x3FFF => Self::PpuRegisters,
            0x4000..=0x4017 => Self::ApuIo,
            FDS_REGISTER_START..=FDS_REGISTER_LAST => Self::FdsRegisters,
            FDS_PRG_RAM_START..=FDS_PRG_RAM_LAST => Self::PrgRam,
            FDS_BIOS_START..=u16::MAX => Self::Bios,
            _ => Self::Unmapped,
        }
    }

    /// Stable machine-readable region label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::InternalRam => "internal_ram",
            Self::PpuRegisters => "ppu_registers",
            Self::ApuIo => "apu_io",
            Self::FdsRegisters => "fds_registers",
            Self::Unmapped => "unmapped_open_bus",
            Self::PrgRam => "fds_prg_ram",
            Self::Bios => "fds_bios",
        }
    }

    /// Return the fixed counter slot for this region.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::InternalRam => 0,
            Self::PpuRegisters => 1,
            Self::ApuIo => 2,
            Self::FdsRegisters => 3,
            Self::Unmapped => 4,
            Self::PrgRam => 5,
            Self::Bios => 6,
        }
    }

    /// Return whether instruction bytes in the region are writable code.
    #[must_use]
    pub const fn is_writable_code_surface(self) -> bool {
        matches!(self, Self::InternalRam | Self::PrgRam)
    }
}

/// One FDS CPU entry state supplied by a BIOS/game fixture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FdsEntryState {
    /// Initial program counter.
    pub pc: u16,
    /// Initial stack pointer.
    pub sp: u8,
    /// Initial accumulator.
    pub a: u8,
    /// Initial X register.
    pub x: u8,
    /// Initial Y register.
    pub y: u8,
    /// Initial processor status.
    pub status: u8,
    /// Initial PPU frame.
    pub frame: u64,
    /// Initial PPU scanline.
    pub scanline: u16,
    /// Initial PPU dot.
    pub dot: u16,
    /// Initial OAM address.
    pub oam_addr: u8,
}

impl FdsEntryState {
    /// Construct an entry with normal post-reset CPU registers.
    #[must_use]
    pub const fn at(pc: u16) -> Self {
        Self {
            pc,
            sp: 0xFD,
            a: 0,
            x: 0,
            y: 0,
            status: 0x24,
            frame: 0,
            scanline: 0,
            dot: 0,
            oam_addr: 0,
        }
    }
}

/// Errors returned by FDS research-machine setup and file loading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FdsMachineError {
    /// Requested side or file ID is absent.
    MissingFile {
        /// Zero-based disk side.
        side: usize,
        /// Requested FDS file ID.
        file_id: u8,
    },
    /// The file type is not supported by this memory substrate.
    UnsupportedFileType(u8),
    /// A file destination or length falls outside its target memory region.
    FileOutsideMemory {
        /// Destination address from the FDS file header.
        address: u16,
        /// Payload length.
        size: usize,
        /// File type from the FDS file header.
        file_type: u8,
    },
}

impl std::fmt::Display for FdsMachineError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingFile { side, file_id } => {
                write!(formatter, "FDS side {side} has no file with ID {file_id}")
            }
            Self::UnsupportedFileType(file_type) => {
                write!(formatter, "unsupported FDS file type {file_type}")
            }
            Self::FileOutsideMemory {
                address,
                size,
                file_type,
            } => write!(
                formatter,
                "FDS file type {file_type} at ${address:04X} with {size} bytes is outside the research memory map"
            ),
        }
    }
}

impl std::error::Error for FdsMachineError {}

/// One FDS CPU-bus transfer with exact PPU timing context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FdsBusAccess {
    /// CPU address on the bus.
    pub address: u16,
    /// Transferred byte.
    pub value: u8,
    /// Read or write direction.
    pub kind: BusAccessKind,
    /// PPU frame at the transfer boundary.
    pub frame: u64,
    /// PPU scanline at the transfer boundary.
    pub scanline: u16,
    /// PPU dot at the transfer boundary.
    pub dot: u16,
}

/// Evidence for a CPU read from the PPU OAM-data register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FdsPpuReadEvidence {
    /// CPU address used by the read, including its mirror (for example `$2064`).
    pub address: u16,
    /// PPU frame at the read.
    pub frame: u64,
    /// PPU scanline at the read.
    pub scanline: u16,
    /// PPU dot at the read.
    pub dot: u16,
    /// CPU cycle counter at the read.
    pub cpu_cycles: u64,
    /// OAM address selected by `$2003`.
    pub oam_address: u8,
    /// Raw OAM byte before register-specific masking.
    pub raw_value: u8,
    /// Byte returned by the PPU register.
    pub returned_value: u8,
    /// PPU open-bus byte immediately after the read.
    pub ppu_open_bus: u8,
}

/// Diagnostic boundary for one FDS CPU instruction.
///
/// [`FdsMachine::last_accesses`] also retains any immediately serviced NMI or
/// disk-IRQ transfers. This result identifies the issuing instruction's exact
/// CPU state and prefix of that combined access list without changing normal
/// machine execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdsInstructionResult {
    /// Normal instruction-engine result.
    pub step: CpuStep,
    /// CPU state immediately after the instruction and before interrupt service.
    pub cpu_after_instruction: CpuState,
    /// Number of leading entries in `last_accesses` issued by the instruction.
    pub instruction_access_count: usize,
}

/// CPU cycles between bytes delivered by the drive.
///
/// The disk turns at a fixed rate and the BIOS's read loop is written around
/// it: roughly 96.4 microseconds per byte, which is 149 CPU cycles at NTSC.
pub const FDS_CYCLES_PER_BYTE: u32 = 149;

/// The drive's read head over one side of a disk.
///
/// Inactive unless the motor is running, which is what keeps this free for
/// machines that never touch a disk: `tick` returns on a single boolean test.
/// Each flag is a distinct line the hardware exposes separately — a byte
/// waiting, a timer elapsed, the head off the end, a disk present, the motor
/// turning — and the BIOS reads them independently, so folding them into one
/// state enum would model the drive less accurately, not more.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FdsDrive {
    /// Disk bytes as the head sees them, gaps and block marks included.
    stream: Vec<u8>,
    /// Raw image offset for each expanded stream byte, when applicable.
    stream_sources: Vec<Option<usize>>,
    /// Head position in `stream`.
    head: usize,
    /// CPU cycles accumulated toward the next byte.
    cycles: u32,
    /// Latched byte for `$4031`.
    data: u8,
    /// Raw image offset that supplied the latched byte, when it was copied
    /// from the image rather than generated as a CRC or trailing blank.
    data_source: Option<usize>,
    /// Offset in the expanded drive stream for the latched byte.
    data_stream_offset: Option<usize>,
    /// Provenance for the most recent `$4031` read. Diagnostic only.
    last_read_source: Option<(usize, Option<usize>)>,
    /// `$4025` control bits.
    control: u8,
    /// Timer reload from `$4020`/`$4021`.
    timer_reload: u16,
    /// Timer counter, reloaded when it reaches zero.
    timer: u16,
    /// `$4022` timer control.
    timer_control: u8,
    /// A byte has been transferred and not yet read.
    byte_ready: bool,
    /// The timer has elapsed and its IRQ is not yet acknowledged.
    timer_elapsed: bool,
    /// The head has run off the end of the disk.
    end_of_disk: bool,
    /// A disk is present.
    inserted: bool,
    /// `$4023` master I/O enable. With it clear the drive and timer are off.
    io_enabled: bool,
    /// The motor is on and the transfer is not held in reset.
    running: bool,
    /// Times the drive has raised an IRQ, for bring-up diagnostics.
    pub irqs_raised: u64,
    /// Times the motor has been started, for bring-up diagnostics.
    pub motor_starts: u64,
    /// Timer interrupts raised, for bring-up diagnostics.
    pub timer_irqs: u64,
    /// Bytes handed to the latch, for bring-up diagnostics.
    pub bytes_delivered: u64,
    /// Times the latch was read, for bring-up diagnostics.
    pub bytes_read: u64,
}

impl FdsDrive {
    /// Whether anything in this drive needs cycles.
    ///
    /// One test, so an idle drive costs a branch per instruction and a machine
    /// with no disk costs the same.
    #[must_use]
    pub const fn is_busy(&self) -> bool {
        self.io_enabled && (self.running || self.timer_control & 0x02 != 0)
    }

    /// Present a disk side to the head, built from the image's own bytes.
    ///
    /// Blocks are laid end to end, each followed by the two CRC bytes a real
    /// disk carries. No gap or start mark is inserted: the head is released
    /// at a block boundary and reads straight through, so a gap would be
    /// handed to the BIOS as data. An earlier version did exactly that and
    /// skipped the gap only for the first block, which shifted every later
    /// block by nine bytes — the BIOS loaded 32,640 bytes that matched the
    /// disk in 142 of them.
    pub fn insert(&mut self, image: &[u8]) {
        self.insert_with_raw_base(image, 0);
    }

    /// Present a disk side and retain offsets into its containing raw image.
    ///
    /// `raw_base` is the byte offset of `image[0]` in the original container.
    /// Headered FDS images use this to keep diagnostic read provenance aligned
    /// with mutation offsets and the input hash; ordinary side buffers pass 0.
    pub fn insert_with_raw_base(&mut self, image: &[u8], raw_base: usize) {
        let mut stream = Vec::with_capacity(image.len() + 256);
        let mut stream_sources = Vec::with_capacity(image.len() + 256);
        let mut at = 0usize;
        let mut declared_size = 0usize;
        while at < image.len() {
            let size = match image[at] {
                0x01 => 56,
                0x02 => 2,
                0x03 => {
                    // The file header carries the size of the data block that
                    // follows it, at bytes 13 and 14.
                    if at + 14 < image.len() {
                        declared_size =
                            usize::from(image[at + 13]) | (usize::from(image[at + 14]) << 8);
                    }
                    16
                }
                0x04 => 1 + declared_size,
                _ => break,
            };
            let end = (at + size).min(image.len());
            stream.extend_from_slice(&image[at..end]);
            stream_sources.extend((at..end).map(|offset| Some(raw_base + offset)));
            stream.extend_from_slice(&[0x00, 0x00]);
            stream_sources.extend([None, None]);
            at = end;
        }
        // A real disk carries blank disk after the last block, all the way to
        // the physical end of the track. Ending the stream at the final CRC
        // byte instead raised end-of-head at the very instant the BIOS finished
        // loading, and its post-load status poll read that as a disk error and
        // restarted. The image's own trailing region is that blank disk, so the
        // stream runs to the full image length.
        stream.resize(stream.len().max(image.len()), 0x00);
        stream_sources.resize(stream.len(), None);
        self.stream = stream;
        self.stream_sources = stream_sources;
        self.head = 0;
        self.cycles = 0;
        self.inserted = true;
        self.end_of_disk = false;
        self.data_source = None;
        self.data_stream_offset = None;
        self.last_read_source = None;
    }

    /// Advance the drive by CPU cycles, returning whether an IRQ is asserted.
    ///
    /// Called once per instruction with that instruction's cycle count, not per
    /// cycle: byte delivery is a compare against an accumulator, so a long
    /// instruction costs the same as a short one.
    pub fn tick(&mut self, cycles: u32) -> bool {
        if !self.is_busy() {
            return false;
        }
        let mut irq = false;
        if self.timer_control & 0x02 != 0 {
            let elapsed = u32::from(self.timer).saturating_sub(cycles);
            if u32::from(self.timer) <= cycles {
                self.timer_elapsed = true;
                irq = true;
                self.timer_irqs += 1;
                self.timer = if self.timer_control & 0x01 == 0 {
                    self.timer_control &= !0x02;
                    0
                } else {
                    self.timer_reload
                };
            } else {
                self.timer = u16::try_from(elapsed).unwrap_or(0);
            }
        }
        if self.running {
            self.cycles = self.cycles.saturating_add(cycles);
            while self.cycles >= FDS_CYCLES_PER_BYTE {
                self.cycles -= FDS_CYCLES_PER_BYTE;
                // Past the last block the head keeps turning over blank disk
                // rather than stopping: it reads nothing and raises the
                // end-of-head flag. Going silent instead left the BIOS waiting
                // forever at its read loop, because that loop waits for an
                // interrupt and never polls status.
                let byte = self.stream.get(self.head).copied().unwrap_or_else(|| {
                    self.end_of_disk = true;
                    0x00
                });
                self.data_stream_offset = Some(self.head);
                self.data_source = self.stream_sources.get(self.head).copied().flatten();
                self.data = byte;
                self.head += 1;
                self.byte_ready = true;
                self.bytes_delivered += 1;
                if self.control & 0x80 != 0 {
                    irq = true;
                    self.irqs_raised += 1;
                }
            }
        }
        irq
    }

    /// Apply a register write, for tests that drive the head directly.
    pub fn write_register_for_test(&mut self, address: u16, value: u8) {
        self.write_register(address, value);
    }

    /// Whether a byte is waiting, for tests that drive the head directly.
    #[must_use]
    pub const fn byte_ready_for_test(&self) -> bool {
        self.byte_ready
    }

    /// Take the waiting byte, for tests that drive the head directly.
    pub fn read_data_for_test(&mut self) -> u8 {
        self.read_data()
    }

    /// Return provenance for the most recent `$4031` read.
    ///
    /// The first tuple item is the expanded stream offset. The second is the
    /// raw image offset, or `None` for an inserted CRC/trailing blank. This is
    /// diagnostic only and does not affect drive behaviour.
    #[must_use]
    pub const fn last_read_source_for_diagnostics(&self) -> Option<(usize, Option<usize>)> {
        self.last_read_source
    }

    /// `$4030` disk status. Reading it acknowledges both IRQ sources.
    fn read_status(&mut self) -> u8 {
        // Bit 7 was reported set unconditionally on the assumption it meant
        // "ready"; the BIOS bails before its first read, so the assumption is
        // worth testing rather than keeping.
        let mut status = 0x00;
        if self.timer_elapsed {
            status |= 0x01;
        }
        if self.byte_ready {
            status |= 0x02;
        }
        if self.end_of_disk {
            status |= 0x40;
        }
        self.timer_elapsed = false;
        status
    }

    /// `$4031` read data. Reading acknowledges the byte-transfer flag.
    fn read_data(&mut self) -> u8 {
        self.byte_ready = false;
        self.bytes_read += 1;
        self.last_read_source = self
            .data_stream_offset
            .map(|offset| (offset, self.data_source));
        self.data
    }

    /// `$4032` drive status: inserted, ready and not write-protected.
    const fn read_drive(&self) -> u8 {
        if self.inserted {
            0x00
        } else {
            0x07
        }
    }

    /// Apply a write to one of the drive's registers.
    fn write_register(&mut self, address: u16, value: u8) {
        match address {
            0x4020 => self.timer_reload = (self.timer_reload & 0xFF00) | u16::from(value),
            0x4021 => self.timer_reload = (self.timer_reload & 0x00FF) | (u16::from(value) << 8),
            0x4023 => {
                // Master I/O enable. The BIOS clears it around its own
                // sequences, and honouring that is what stops the timer from
                // preempting a disk transfer it never enabled.
                self.io_enabled = value & 0x01 != 0;
                if !self.io_enabled {
                    self.timer_control = 0;
                    self.timer_elapsed = false;
                }
            }
            0x4022 => {
                self.timer_control = value;
                if value & 0x02 == 0 {
                    self.timer_elapsed = false;
                } else {
                    self.timer = self.timer_reload;
                }
            }
            0x4025 => {
                self.control = value;
                // Bit 1 holds the transfer in reset and rewinds the head; the
                // motor bit alone does not move it.
                if value & 0x02 != 0 {
                    self.head = 0;
                    self.cycles = 0;
                    self.byte_ready = false;
                    self.end_of_disk = false;
                }
                let was_running = self.running;
                // Bit 6 is the read/write start gate, and ignoring it was a
                // real bug: the head streamed from the moment the motor span
                // up, so by the time the BIOS enabled its interrupt the disk
                // had run ten thousand bytes past the block it wanted, and it
                // was handed a mid-stream byte where it expected a block type.
                self.running =
                    value & 0x01 != 0 && value & 0x02 == 0 && value & 0x40 != 0 && self.inserted;
                if self.running && !was_running {
                    self.motor_starts += 1;
                    // The byte clock starts from zero, so the first byte
                    // arrives a full byte time after the transfer begins.
                    // Priming it instead delivered that byte in the few cycles
                    // before the BIOS sets its interrupt-enable bit, and the
                    // block type was consumed unseen — the BIOS then compared
                    // the *second* byte and rejected the block.
                    self.cycles = 0;
                }
            }
            _ => {}
        }
    }
}

/// A bounded own-core FDS execution substrate.
#[derive(Debug, Clone, PartialEq, Eq)]

pub struct FdsMachine {
    /// CPU registers and counters.
    pub cpu: CpuState,
    /// Internal CPU RAM mirrored through `$1FFF`.
    pub ram: [u8; 0x0800],
    /// Writable FDS PRG-RAM mapped at `$6000-$DFFF`.
    pub prg_ram: Box<[u8]>,
    /// FDS BIOS bytes mapped at `$E000-$FFFF`.
    pub bios: [u8; 0x2000],
    /// FDS CHR-RAM backing storage.
    pub chr_ram: [u8; 0x2000],
    /// Small PPU nametable backing storage for file-type-2 fixtures.
    pub ppu_ram: [u8; 0x1000],
    /// PPU register/OAM state needed for timing evidence.
    pub ppu: PpuState,
    /// CPU/PPU timing counters.
    pub timing: TimingState,
    /// Standard controller shift state.
    pub controller: ControllerState,
    /// Last CPU data-bus value used by unmapped/open-bus reads.
    pub cpu_open_bus: u8,
    /// Small FDS register window.
    pub fds_registers: [u8; 0xE0],
    /// The disk drive. Idle unless a disk is inserted and the motor is on.
    pub drive: FdsDrive,
    /// A vblank NMI has been raised and not yet serviced.
    pub nmi_pending: bool,
    /// Disk IRQs raised, for bring-up diagnostics.
    pub irq_raised: u64,
    /// Disk IRQs the CPU actually serviced, for bring-up diagnostics.
    pub irq_serviced: u64,
    /// Transfers generated by the last direct operation or instruction and its
    /// immediately serviced interrupt, if any.
    pub last_accesses: Vec<FdsBusAccess>,
    /// OAM reads generated by the last direct operation or instruction.
    pub last_ppu_reads: Vec<FdsPpuReadEvidence>,
}

impl FdsMachine {
    /// Construct an empty FDS research machine with a supplied BIOS image.
    #[must_use]
    pub fn new(bios: [u8; 0x2000]) -> Self {
        Self {
            cpu: CpuState::power_on(),
            ram: [0; 0x0800],
            prg_ram: vec![0; 0x8000].into_boxed_slice(),
            bios,
            chr_ram: [0; 0x2000],
            ppu_ram: [0; 0x1000],
            ppu: PpuState::power_on(),
            timing: TimingState::power_on(),
            controller: ControllerState::power_on(),
            cpu_open_bus: 0,
            fds_registers: [0; 0xE0],
            drive: FdsDrive::default(),
            nmi_pending: false,
            irq_raised: 0,
            irq_serviced: 0,
            last_accesses: Vec::with_capacity(64),
            last_ppu_reads: Vec::with_capacity(4),
        }
    }

    /// Construct a machine and load one FDS file by side and file ID.
    pub fn from_image(
        image: &FdsImage,
        side: usize,
        file_id: u8,
        bios: [u8; 0x2000],
    ) -> Result<Self, FdsMachineError> {
        let file = image
            .file(side, file_id)
            .ok_or(FdsMachineError::MissingFile { side, file_id })?;
        let mut machine = Self::new(bios);
        machine.load_file(file)?;
        Ok(machine)
    }

    /// Load one typed FDS file into its declared CPU/PPU destination.
    pub fn load_file(&mut self, file: FdsFileRef<'_>) -> Result<(), FdsMachineError> {
        load_file_into_memory(
            &mut self.prg_ram,
            &mut self.chr_ram,
            &mut self.ppu_ram,
            file.header,
            file.data,
        )
    }

    /// Load a PRG-RAM program at a CPU address in `$6000-$DFFF`.
    pub fn load_program(&mut self, address: u16, bytes: &[u8]) -> Result<(), FdsMachineError> {
        let header = FdsFileHeader {
            file_number: 0,
            file_id: 0,
            name: [0; 8],
            address,
            size: u16::try_from(bytes.len()).unwrap_or(u16::MAX),
            file_type: 0,
        };
        if bytes.len() > usize::from(u16::MAX) {
            return Err(FdsMachineError::FileOutsideMemory {
                address,
                size: bytes.len(),
                file_type: 0,
            });
        }
        load_file_into_memory(
            &mut self.prg_ram,
            &mut self.chr_ram,
            &mut self.ppu_ram,
            &header,
            bytes,
        )
    }

    /// Seed writable CPU RAM for a synthetic ACE fixture.
    pub fn seed_cpu_ram(&mut self, address: u16, bytes: &[u8]) -> Result<(), FdsMachineError> {
        if usize::from(address) < 0x2000 && bytes.len() <= 0x2000 - usize::from(address) {
            for (offset, byte) in bytes.iter().copied().enumerate() {
                self.ram[(usize::from(address) + offset) & 0x07FF] = byte;
            }
            return Ok(());
        }
        if (FDS_PRG_RAM_START..FDS_PRG_RAM_END).contains(&address)
            && usize::from(address - FDS_PRG_RAM_START) + bytes.len() <= self.prg_ram.len()
        {
            let start = usize::from(address - FDS_PRG_RAM_START);
            self.prg_ram[start..start + bytes.len()].copy_from_slice(bytes);
            return Ok(());
        }
        Err(FdsMachineError::FileOutsideMemory {
            address,
            size: bytes.len(),
            file_type: 0,
        })
    }

    /// Set the controller masks presented to the next serial reads.
    pub fn set_controller_buttons(&mut self, port1: u8, port2: u8) {
        self.controller.set_port1_buttons(port1);
        self.controller.set_port2_buttons(port2);
    }

    /// Reset the CPU through the supplied FDS BIOS vector while retaining RAM.
    pub fn reset(&mut self) {
        self.cpu = CpuState::power_on();
        self.ppu = PpuState::power_on();
        self.timing = TimingState::power_on();
        self.controller = ControllerState::power_on();
        self.cpu_open_bus = 0;
        self.last_accesses.clear();
        self.last_ppu_reads.clear();
        let mut cpu = self.cpu;
        {
            let mut bus = FdsBus {
                machine: self,
                bus_cycles: 0,
            };
            Cpu::reset(&mut cpu, &mut bus);
        }
        self.cpu = cpu;
    }

    /// Install an explicitly supplied BIOS/game entry state without changing RAM.
    pub fn set_entry_state(&mut self, entry: FdsEntryState) {
        self.cpu = CpuState {
            pc: entry.pc,
            sp: entry.sp,
            a: entry.a,
            x: entry.x,
            y: entry.y,
            status: entry.status | 0x20,
            cycles: 0,
            instructions: 0,
            current_opcode: 0,
            halted: false,
        };
        self.ppu.frame = entry.frame;
        self.ppu.scanline = entry.scanline.min(SCANLINES_PER_NTSC_FRAME - 1);
        self.ppu.dot = entry.dot.min(PPU_DOTS_PER_SCANLINE - 1);
        self.ppu.oam_addr = entry.oam_addr;
        self.timing.frame_count = entry.frame;
        self.timing.scanline = self.ppu.scanline;
        self.timing.dot = self.ppu.dot;
        self.timing.ppu_dots = entry
            .frame
            .saturating_mul(u64::from(SCANLINES_PER_NTSC_FRAME))
            .saturating_mul(u64::from(PPU_DOTS_PER_SCANLINE))
            .saturating_add(
                u64::from(self.ppu.scanline).saturating_mul(u64::from(PPU_DOTS_PER_SCANLINE)),
            )
            .saturating_add(u64::from(self.ppu.dot));
        self.last_accesses.clear();
        self.last_ppu_reads.clear();
    }

    /// Execute one CPU instruction and retain bounded transfer/OAM evidence.
    pub fn step_instruction(&mut self) -> CpuStep {
        self.step_instruction_with_diagnostics().step
    }

    /// Execute one CPU instruction and expose its pre-interrupt evidence boundary.
    pub fn step_instruction_with_diagnostics(&mut self) -> FdsInstructionResult {
        self.last_accesses.clear();
        self.last_ppu_reads.clear();
        let mut cpu = self.cpu;
        let step = {
            let mut bus = FdsBus {
                machine: self,
                bus_cycles: 0,
            };
            Cpu::step(&mut cpu, &mut bus)
        };
        self.cpu = cpu;
        let cpu_after_instruction = self.cpu;
        let instruction_access_count = self.last_accesses.len();
        if self.nmi_pending {
            self.nmi_pending = false;
            let mut cpu = self.cpu;
            let mut bus = FdsBus {
                machine: self,
                bus_cycles: 0,
            };
            Cpu::nmi(&mut cpu, &mut bus);
            self.cpu = cpu;
        }
        // The drive is advanced once per instruction with that instruction's
        // cycles rather than per cycle, and returns immediately unless it is
        // actually turning. A machine with no disk pays one boolean test.
        if self.drive.is_busy() && self.drive.tick(u32::from(step.cycles)) {
            self.irq_raised = self.irq_raised.saturating_add(1);
            let mut cpu = self.cpu;
            let mut bus = FdsBus {
                machine: self,
                bus_cycles: 0,
            };
            let serviced = Cpu::irq(&mut cpu, &mut bus);
            self.cpu = cpu;
            if serviced {
                self.irq_serviced = self.irq_serviced.saturating_add(1);
            }
        }
        FdsInstructionResult {
            step,
            cpu_after_instruction,
            instruction_access_count,
        }
    }

    /// Insert a disk image so the drive can read it.
    pub fn insert_disk(&mut self, image_bytes: &[u8]) {
        self.drive.insert(image_bytes);
    }

    /// Read CPU memory without register side effects or timing advancement.
    #[must_use]
    pub fn peek_cpu(&self, address: u16) -> u8 {
        match FdsAddressRegion::from_address(address) {
            FdsAddressRegion::InternalRam => self.ram[usize::from(address & 0x07FF)],
            FdsAddressRegion::PrgRam => self.prg_ram[usize::from(address - FDS_PRG_RAM_START)],
            FdsAddressRegion::Bios => self.bios[usize::from(address - FDS_BIOS_START)],
            FdsAddressRegion::FdsRegisters => {
                self.fds_registers[usize::from(address - FDS_REGISTER_START)]
            }
            _ => self.cpu_open_bus,
        }
    }
}

fn load_file_into_memory(
    prg_ram: &mut [u8],
    chr_ram: &mut [u8; 0x2000],
    ppu_ram: &mut [u8; 0x1000],
    header: &FdsFileHeader,
    bytes: &[u8],
) -> Result<(), FdsMachineError> {
    let size = bytes.len();
    match header.file_type {
        0 => {
            if !(FDS_PRG_RAM_START..FDS_PRG_RAM_END).contains(&header.address)
                || usize::from(header.address - FDS_PRG_RAM_START) + size > prg_ram.len()
            {
                return Err(FdsMachineError::FileOutsideMemory {
                    address: header.address,
                    size,
                    file_type: header.file_type,
                });
            }
            let start = usize::from(header.address - FDS_PRG_RAM_START);
            prg_ram[start..start + size].copy_from_slice(bytes);
        }
        1 => {
            if usize::from(header.address) + size > chr_ram.len() {
                return Err(FdsMachineError::FileOutsideMemory {
                    address: header.address,
                    size,
                    file_type: header.file_type,
                });
            }
            let start = usize::from(header.address);
            chr_ram[start..start + size].copy_from_slice(bytes);
        }
        2 => {
            let address = header.address & 0x0FFF;
            if usize::from(address) + size > ppu_ram.len() {
                return Err(FdsMachineError::FileOutsideMemory {
                    address: header.address,
                    size,
                    file_type: header.file_type,
                });
            }
            let start = usize::from(address);
            ppu_ram[start..start + size].copy_from_slice(bytes);
        }
        file_type => return Err(FdsMachineError::UnsupportedFileType(file_type)),
    }
    Ok(())
}

struct FdsBus<'a> {
    machine: &'a mut FdsMachine,
    bus_cycles: u16,
}

impl CpuBus for FdsBus<'_> {
    fn read(&mut self, address: u16) -> u8 {
        let value = match FdsAddressRegion::from_address(address) {
            FdsAddressRegion::InternalRam => self.machine.ram[usize::from(address & 0x07FF)],
            FdsAddressRegion::PpuRegisters => self.read_ppu_register(address, address & 0x0007),
            FdsAddressRegion::ApuIo => match address {
                0x4016 => {
                    (self.machine.cpu_open_bus & !0x01) | self.machine.controller.read_port1()
                }
                0x4017 => {
                    (self.machine.cpu_open_bus & !0x01) | self.machine.controller.read_port2()
                }
                _ => self.machine.cpu_open_bus,
            },
            FdsAddressRegion::FdsRegisters => match address {
                0x4030 => self.machine.drive.read_status(),
                0x4031 => self.machine.drive.read_data(),
                0x4032 => self.machine.drive.read_drive(),
                // Bit 7 is the battery-good line. Reporting zero here tells
                // the BIOS the battery is flat, which is a refusal to boot.
                0x4033 => 0x80,
                _ => self.machine.fds_registers[usize::from(address - FDS_REGISTER_START)],
            },
            FdsAddressRegion::Unmapped => self.machine.cpu_open_bus,
            FdsAddressRegion::PrgRam => {
                self.machine.prg_ram[usize::from(address - FDS_PRG_RAM_START)]
            }
            FdsAddressRegion::Bios => self.machine.bios[usize::from(address - FDS_BIOS_START)],
        };
        self.machine.cpu_open_bus = value;
        self.record(address, value, BusAccessKind::Read);
        value
    }

    fn write(&mut self, address: u16, value: u8) {
        self.machine.cpu_open_bus = value;
        self.record(address, value, BusAccessKind::Write);
        match FdsAddressRegion::from_address(address) {
            FdsAddressRegion::InternalRam => {
                self.machine.ram[usize::from(address & 0x07FF)] = value;
            }
            FdsAddressRegion::PpuRegisters => self.write_ppu_register(address & 0x0007, value),
            // OAM DMA. Without it the sprite table stays empty, so sprite 0 is
            // a blank tile, the hit can never happen, and the game waits for it
            // forever at $6156. The source page is the game's own RAM, so the
            // copy goes through the bus the CPU would have used.
            FdsAddressRegion::ApuIo if address == 0x4014 => {
                let page = u16::from(value) << 8;
                let mut oam_address = self.machine.ppu.oam_addr;
                for offset in 0..256_u16 {
                    let byte = self.read(page + offset);
                    self.machine.ppu.oam[usize::from(oam_address)] = byte;
                    oam_address = oam_address.wrapping_add(1);
                }
                // The transfer stalls the CPU for 513 cycles, 514 on an odd one.
                let stall = 513 + (self.machine.timing.cpu_cycles % 2);
                self.machine.timing.cpu_cycles =
                    self.machine.timing.cpu_cycles.saturating_add(stall);
            }
            FdsAddressRegion::ApuIo if address == 0x4016 => {
                self.machine
                    .controller
                    .queue_strobe(value, self.machine.timing.cpu_cycles);
            }
            FdsAddressRegion::FdsRegisters => {
                self.machine.fds_registers[usize::from(address - FDS_REGISTER_START)] = value;
                self.machine.drive.write_register(address, value);
            }
            FdsAddressRegion::PrgRam => {
                self.machine.prg_ram[usize::from(address - FDS_PRG_RAM_START)] = value;
            }
            FdsAddressRegion::ApuIo | FdsAddressRegion::Unmapped | FdsAddressRegion::Bios => {}
        }
    }

    fn tick(&mut self, cycles: u16) {
        for _ in 0..cycles {
            self.machine.timing.cpu_cycles = self.machine.timing.cpu_cycles.saturating_add(1);
            self.machine.controller.clock_cpu_cycle();
            for _ in 0..PPU_DOTS_PER_CPU_CYCLE {
                self.tick_ppu_dot();
            }
        }
    }

    fn read_cycle(&mut self, address: u16) -> u8 {
        self.bus_cycles = self.bus_cycles.saturating_add(1);
        self.tick(1);
        self.read(address)
    }

    fn write_cycle(&mut self, address: u16, value: u8) {
        self.bus_cycles = self.bus_cycles.saturating_add(1);
        self.tick(1);
        self.write(address, value);
    }

    fn bus_cycle_count(&self) -> u16 {
        self.bus_cycles
    }
}

impl FdsBus<'_> {
    fn record(&mut self, address: u16, value: u8, kind: BusAccessKind) {
        self.machine.last_accesses.push(FdsBusAccess {
            address,
            value,
            kind,
            frame: self.machine.ppu.frame,
            scanline: self.machine.ppu.scanline,
            dot: self.machine.ppu.dot,
        });
    }

    fn read_ppu_register(&mut self, address: u16, register: u16) -> u8 {
        let value = match register {
            2 => {
                let value = (self.machine.ppu.status & 0xE0) | (self.machine.ppu.open_bus & 0x1F);
                self.machine.ppu.status &= !0x80;
                self.machine.ppu.write_latch = false;
                value
            }
            4 => {
                let oam_address = self.machine.ppu.oam_addr;
                let raw_value = self.machine.ppu.oam[usize::from(oam_address)];
                let returned_value = if oam_address & 0x03 == 2 {
                    raw_value & !0x1C
                } else {
                    raw_value
                };
                self.machine.last_ppu_reads.push(FdsPpuReadEvidence {
                    address,
                    frame: self.machine.ppu.frame,
                    scanline: self.machine.ppu.scanline,
                    dot: self.machine.ppu.dot,
                    cpu_cycles: self.machine.timing.cpu_cycles,
                    oam_address,
                    raw_value,
                    returned_value,
                    ppu_open_bus: returned_value,
                });
                returned_value
            }
            7 => {
                // A $2007 read returns the previously buffered byte, refills
                // the buffer from the current address, and only then advances
                // that address; palette reads skip the delay. Doing none of
                // this left every read in the BIOS nametable check re-reading
                // one address, so it saw the same blank $24 tile each time,
                // failed on the first real tile, and wiped the disk it had
                // just loaded correctly. The cartridge bus already does this.
                let address = self.machine.ppu.v & 0x3FFF;
                let value = if address >= 0x3F00 {
                    let palette = self.read_ppu_memory(address);
                    self.machine.ppu.data_read_buffer =
                        self.read_ppu_memory(address.wrapping_sub(0x1000));
                    palette
                } else {
                    let buffered = self.machine.ppu.data_read_buffer;
                    self.machine.ppu.data_read_buffer = self.read_ppu_memory(address);
                    buffered
                };
                self.machine.ppu.v =
                    self.machine
                        .ppu
                        .v
                        .wrapping_add(if self.machine.ppu.ctrl & 0x04 != 0 {
                            32
                        } else {
                            1
                        });
                value
            }
            _ => self.machine.ppu.open_bus,
        };
        self.machine.ppu.open_bus = value;
        value
    }

    fn write_ppu_register(&mut self, register: u16, value: u8) {
        match register {
            0 => {
                self.machine.ppu.ctrl = value;
                self.machine.ppu.t =
                    (self.machine.ppu.t & 0xF3FF) | (u16::from(value & 0x03) << 10);
            }
            1 => self.machine.ppu.mask = value,
            3 => self.machine.ppu.oam_addr = value,
            4 => {
                self.machine.ppu.oam[usize::from(self.machine.ppu.oam_addr)] = value;
                self.machine.ppu.oam_addr = self.machine.ppu.oam_addr.wrapping_add(1);
            }
            5 => {
                if self.machine.ppu.write_latch {
                    self.machine.ppu.write_latch = false;
                } else {
                    self.machine.ppu.fine_x = value & 0x07;
                    self.machine.ppu.write_latch = true;
                }
            }
            6 => {
                if self.machine.ppu.write_latch {
                    self.machine.ppu.v = (self.machine.ppu.v & 0xFF00) | u16::from(value);
                    self.machine.ppu.write_latch = false;
                } else {
                    self.machine.ppu.v = u16::from(value & 0x3F) << 8;
                    self.machine.ppu.write_latch = true;
                }
            }
            7 => {
                let address = self.machine.ppu.v & 0x3FFF;
                self.write_ppu_memory(address, value);
                self.machine.ppu.v =
                    self.machine
                        .ppu
                        .v
                        .wrapping_add(if self.machine.ppu.ctrl & 0x04 != 0 {
                            32
                        } else {
                            1
                        });
            }
            _ => {}
        }
        self.machine.ppu.open_bus = value;
    }

    /// Is sprite 0 overlapping an opaque background pixel at this dot?
    ///
    /// The game spins at `$6156` on `LDA $2002 / AND #$40 / BEQ` waiting for
    /// this flag, so without it the disk boots and then never draws a frame.
    /// This computes the real overlap from the sprite's own pattern data and
    /// the background it lands on rather than asserting the flag on a
    /// schedule, because a fabricated hit would move the status-bar split and
    /// quietly mislead everything measured afterwards.
    fn sprite_zero_overlaps(&self, screen_x: u16, scanline: u16) -> bool {
        let ppu = &self.machine.ppu;
        // A hit needs both planes enabled, and neither plane may be clipped at
        // this pixel. The last column never reports a hit on hardware.
        if screen_x >= 255 || (screen_x < 8 && ppu.mask & 0x06 != 0x06) {
            return false;
        }
        let sprite_y = u16::from(ppu.oam[0]);
        let height: u16 = if ppu.ctrl & 0x20 != 0 { 16 } else { 8 };
        if scanline <= sprite_y || scanline > sprite_y + height {
            return false;
        }
        let sprite_x = u16::from(ppu.oam[3]);
        if screen_x < sprite_x || screen_x >= sprite_x + 8 {
            return false;
        }
        let tile = ppu.oam[1];
        let attr = ppu.oam[2];
        let mut row = scanline - sprite_y - 1;
        if attr & 0x80 != 0 {
            row = height - 1 - row;
        }
        let (table, index, row_in_tile) = if height == 16 {
            (
                u16::from(tile & 0x01) * 0x1000,
                (tile & 0xFE) | u8::from(row >= 8),
                row % 8,
            )
        } else {
            (
                if ppu.ctrl & 0x08 != 0 { 0x1000 } else { 0x0000 },
                tile,
                row,
            )
        };
        let pattern = table + u16::from(index) * 16 + row_in_tile;
        let mut column = screen_x - sprite_x;
        if attr & 0x40 != 0 {
            column = 7 - column;
        }
        let bit = 7 - column;
        let sprite_low = self.read_ppu_memory(pattern) >> bit;
        let sprite_high = self.read_ppu_memory(pattern + 8) >> bit;
        if (sprite_low | sprite_high) & 0x01 == 0 {
            return false;
        }
        // The background pixel under it, at the scroll the game last latched.
        let scroll_x = ((ppu.t & 0x001F) * 8) + u16::from(ppu.fine_x);
        let scroll_y = (((ppu.t >> 5) & 0x001F) * 8) + ((ppu.t >> 12) & 0x0007);
        let world_x = screen_x + scroll_x;
        let world_y = scanline + scroll_y;
        let mut table_x = (ppu.t >> 10) & 0x01;
        let mut table_y = (ppu.t >> 11) & 0x01;
        let mut tile_x = world_x / 8;
        let mut tile_y = world_y / 8;
        if tile_x >= 32 {
            tile_x -= 32;
            table_x ^= 1;
        }
        if tile_y >= 30 {
            tile_y -= 30;
            table_y ^= 1;
        }
        let nametable = 0x2000 + (table_y * 0x0800) + (table_x * 0x0400);
        let name = self.read_ppu_memory(nametable + tile_y * 32 + tile_x);
        let background = if ppu.ctrl & 0x10 != 0 { 0x1000 } else { 0x0000 };
        let pattern = background + u16::from(name) * 16 + (world_y % 8);
        let bit = 7 - (world_x % 8);
        let low = self.read_ppu_memory(pattern) >> bit;
        let high = self.read_ppu_memory(pattern + 8) >> bit;
        (low | high) & 0x01 != 0
    }

    /// Where a nametable address lands in the FDS's 2 KiB of video RAM.
    ///
    /// The adapter has two nametables, not four, and `$4025` bit 3 selects how
    /// they mirror. Treating the range as 4 KiB of linear memory instead gave
    /// the game four independent nametables: it wrote the status bar to $2000,
    /// displayed $2400, and saw blank tiles there, so nothing opaque ever sat
    /// under sprite 0 and the hit it waits on could not happen.
    fn nametable_offset(address: u16) -> usize {
        // $2000 and $2400 share; $2800 and $2C00 share.
        //
        // This was previously selected by `$4025` bit 3, and that is measurably
        // wrong for this disk: the BIOS runs with bit 3 set and the game runs
        // with it clear, yet *both* require this same arrangement. Driving the
        // choice from the bit gave the game four independent nametables, so it
        // drew the status bar into $2000, displayed $2400, found blank tiles
        // there, and deadlocked — no opaque background under sprite 0 means no
        // sprite 0 hit, and the routine waiting on that hit is the one that
        // would have restored NMI. Fixing this took the run from 747 frames to
        // continuous execution.
        //
        // Which register bit really selects this is NOT established. Bit 3 is
        // ruled out by the evidence above; nothing here identifies the
        // replacement, and a horizontally-scrolling game would normally want
        // the other arrangement, so this may yet be masking a different fault
        // in how the game's status-bar writes are addressed. It is recorded as
        // an empirical result, not as a hardware model.
        usize::from((address & 0x03FF) | (((address >> 11) & 0x01) << 10))
    }

    fn read_ppu_memory(&self, address: u16) -> u8 {
        let address = address & 0x3FFF;
        match address {
            0x0000..=0x1FFF => self.machine.chr_ram[usize::from(address)],
            0x2000..=0x3EFF => self.machine.ppu_ram[Self::nametable_offset(address)],
            _ => 0,
        }
    }

    fn write_ppu_memory(&mut self, address: u16, value: u8) {
        let address = address & 0x3FFF;
        match address {
            0x0000..=0x1FFF => self.machine.chr_ram[usize::from(address)] = value,
            0x2000..=0x3EFF => {
                let offset = Self::nametable_offset(address);
                self.machine.ppu_ram[offset] = value;
            }
            _ => {}
        }
    }

    fn tick_ppu_dot(&mut self) {
        self.machine.timing.ppu_dots = self.machine.timing.ppu_dots.saturating_add(1);
        self.machine.ppu.dot = self.machine.ppu.dot.saturating_add(1);
        // Vblank is raised at the start of scanline 241 and cleared at the
        // pre-render line. Without it the FDS BIOS spins forever at $EE36 on
        // `LDA $2002 / BPL`, which is the first thing it does after reset.
        if self.machine.ppu.dot == 1 {
            match self.machine.ppu.scanline {
                241 => {
                    self.machine.ppu.status |= 0x80;
                    // The BIOS enables NMI and then spins on `BNE *` at
                    // $E1C5; the flag alone leaves it there forever.
                    if self.machine.ppu.ctrl & 0x80 != 0 {
                        self.machine.nmi_pending = true;
                    }
                }
                // Hardware clears vblank, sprite 0 hit and overflow together
                // at the pre-render line.
                261 => self.machine.ppu.status &= !0xE0,
                _ => {}
            }
        }
        // Sprite 0 hit, evaluated only where it can occur: a visible pixel,
        // both planes on, and the flag not already set this frame.
        if self.machine.ppu.status & 0x40 == 0
            && self.machine.ppu.mask & 0x18 == 0x18
            && self.machine.ppu.scanline < 240
            && (1..=256).contains(&self.machine.ppu.dot)
        {
            let screen_x = self.machine.ppu.dot - 1;
            let scanline = self.machine.ppu.scanline;
            if self.sprite_zero_overlaps(screen_x, scanline) {
                self.machine.ppu.status |= 0x40;
            }
        }
        if self.machine.ppu.dot >= PPU_DOTS_PER_SCANLINE {
            self.machine.ppu.dot = 0;
            self.machine.ppu.scanline = self.machine.ppu.scanline.saturating_add(1);
            if self.machine.ppu.scanline >= SCANLINES_PER_NTSC_FRAME {
                self.machine.ppu.scanline = 0;
                self.machine.ppu.frame = self.machine.ppu.frame.saturating_add(1);
                self.machine.timing.frame_count = self.machine.ppu.frame;
                self.machine.timing.is_odd_frame = !self.machine.timing.is_odd_frame;
            }
        }
        self.machine.timing.scanline = self.machine.ppu.scanline;
        self.machine.timing.dot = self.machine.ppu.dot;
    }
}
