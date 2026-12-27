//! Bus-visible 6502 sequencing checks for the timing-sensitive addressing modes.

use nes_core::{Cpu, CpuBus, CpuState};

#[derive(Debug)]
struct TraceBus {
    memory: Box<[u8]>,
    accesses: Vec<(char, u16, u8)>,
    bus_cycles: u16,
    idle_cycles: u16,
}

impl Default for TraceBus {
    fn default() -> Self {
        Self {
            memory: vec![0; 0x1_0000].into_boxed_slice(),
            accesses: Vec::new(),
            bus_cycles: 0,
            idle_cycles: 0,
        }
    }
}

impl CpuBus for TraceBus {
    fn read(&mut self, address: u16) -> u8 {
        self.memory[usize::from(address)]
    }

    fn write(&mut self, address: u16, value: u8) {
        self.memory[usize::from(address)] = value;
    }

    fn tick(&mut self, cycles: u16) {
        self.idle_cycles = self.idle_cycles.saturating_add(cycles);
    }

    fn read_cycle(&mut self, address: u16) -> u8 {
        self.bus_cycles = self.bus_cycles.saturating_add(1);
        let value = self.read(address);
        self.accesses.push(('R', address, value));
        value
    }

    fn write_cycle(&mut self, address: u16, value: u8) {
        self.bus_cycles = self.bus_cycles.saturating_add(1);
        self.write(address, value);
        self.accesses.push(('W', address, value));
    }

    fn bus_cycle_count(&self) -> u16 {
        self.bus_cycles
    }
}

fn run(bus: &mut TraceBus, pc: u16) -> (CpuState, nes_core::CpuStep) {
    let mut state = CpuState::power_on();
    state.pc = pc;
    let step = Cpu::step(&mut state, bus);
    (state, step)
}

#[test]
fn absolute_x_read_uses_wrong_page_dummy_only_on_crossing() {
    let mut bus = TraceBus::default();
    bus.memory[0x8000..0x8003].copy_from_slice(&[0xBD, 0xFF, 0x12]);
    bus.memory[0x1300] = 0x42;
    let mut state = CpuState::power_on();
    state.pc = 0x8000;
    state.x = 1;

    let step = Cpu::step(&mut state, &mut bus);

    assert_eq!(step.cycles, 5);
    assert_eq!(state.a, 0x42);
    assert_eq!(bus.idle_cycles, 0);
    assert_eq!(
        bus.accesses
            .iter()
            .map(|(_, address, _)| *address)
            .collect::<Vec<_>>(),
        [0x8000, 0x8001, 0x8002, 0x1200, 0x1300]
    );
}

#[test]
fn absolute_x_store_has_dummy_read_without_page_crossing() {
    let mut bus = TraceBus::default();
    bus.memory[0x8000..0x8003].copy_from_slice(&[0x9D, 0x00, 0x12]);
    let mut state = CpuState::power_on();
    state.pc = 0x8000;
    state.x = 1;
    state.a = 0x37;

    let step = Cpu::step(&mut state, &mut bus);

    assert_eq!(step.cycles, 5);
    assert_eq!(bus.memory[0x1201], 0x37);
    assert_eq!(
        bus.accesses
            .iter()
            .map(|(kind, address, _)| (*kind, *address))
            .collect::<Vec<_>>(),
        [
            ('R', 0x8000),
            ('R', 0x8001),
            ('R', 0x8002),
            ('R', 0x1201),
            ('W', 0x1201)
        ]
    );
}

#[test]
fn absolute_x_rmw_reads_dummy_then_old_value_then_writes_twice() {
    let mut bus = TraceBus::default();
    bus.memory[0x8000..0x8003].copy_from_slice(&[0xFE, 0xFF, 0x12]);
    bus.memory[0x1300] = 0x7F;
    let mut state = CpuState::power_on();
    state.pc = 0x8000;
    state.x = 1;

    let step = Cpu::step(&mut state, &mut bus);

    assert_eq!(step.cycles, 7);
    assert_eq!(bus.memory[0x1300], 0x80);
    assert_eq!(
        bus.accesses
            .iter()
            .map(|(kind, address, value)| (*kind, *address, *value))
            .collect::<Vec<_>>(),
        [
            ('R', 0x8000, 0xFE),
            ('R', 0x8001, 0xFF),
            ('R', 0x8002, 0x12),
            ('R', 0x1200, 0),
            ('R', 0x1300, 0x7F),
            ('W', 0x1300, 0x7F),
            ('W', 0x1300, 0x80),
        ]
    );
}

#[test]
fn taken_branch_has_two_dummy_reads_when_page_crossing() {
    let mut bus = TraceBus::default();
    bus.memory[0x80FE..0x8100].copy_from_slice(&[0xD0, 0x80]);
    let mut state = CpuState::power_on();
    state.pc = 0x80FE;

    let step = Cpu::step(&mut state, &mut bus);

    assert_eq!(step.cycles, 4);
    assert_eq!(state.pc, 0x8080);
    assert_eq!(
        bus.accesses
            .iter()
            .map(|(_, address, _)| *address)
            .collect::<Vec<_>>(),
        [0x80FE, 0x80FF, 0x8100, 0x8180]
    );
}

#[test]
fn jsr_and_rts_include_stack_and_return_address_reads() {
    let mut jsr_bus = TraceBus::default();
    jsr_bus.memory[0x8000..0x8003].copy_from_slice(&[0x20, 0x00, 0x90]);
    let (jsr_state, jsr_step) = run(&mut jsr_bus, 0x8000);
    assert_eq!(jsr_step.cycles, 6);
    assert_eq!(jsr_state.pc, 0x9000);
    assert_eq!(
        jsr_bus
            .accesses
            .iter()
            .map(|(kind, address, _)| (*kind, *address))
            .collect::<Vec<_>>(),
        [
            ('R', 0x8000),
            ('R', 0x8001),
            ('R', 0x01FD),
            ('W', 0x01FD),
            ('W', 0x01FC),
            ('R', 0x8002),
        ]
    );

    let mut rts_bus = TraceBus::default();
    rts_bus.memory[0x8000] = 0x60;
    rts_bus.memory[0x01FC] = 0x34;
    rts_bus.memory[0x01FD] = 0x12;
    let mut rts_state = CpuState::power_on();
    rts_state.pc = 0x8000;
    rts_state.sp = 0xFB;
    let rts_step = Cpu::step(&mut rts_state, &mut rts_bus);
    assert_eq!(rts_step.cycles, 6);
    assert_eq!(rts_state.pc, 0x1235);
    assert_eq!(
        rts_bus
            .accesses
            .iter()
            .map(|(kind, address, _)| (*kind, *address))
            .collect::<Vec<_>>(),
        [
            ('R', 0x8000),
            ('R', 0x8001),
            ('R', 0x01FB),
            ('R', 0x01FC),
            ('R', 0x01FD),
            ('R', 0x1234),
        ]
    );
}
