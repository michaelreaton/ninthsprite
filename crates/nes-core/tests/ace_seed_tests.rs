//! Integration checks for the explicit NROM ACE research boundary.

use nes_cartridge::Cartridge;
use nes_core::{NesMachine, NromAceSeed, NromAceSeedError};

fn synthetic_nrom() -> NesMachine {
    let mut bytes = vec![0_u8; 16 + 0x4000 + 0x2000];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 1;
    bytes[5] = 1;
    let prg_start = 16;
    bytes[prg_start + 0x3FFC] = 0x00;
    bytes[prg_start + 0x3FFD] = 0x80;
    let cartridge = Cartridge::from_bytes(&bytes).expect("synthetic NROM parses");
    NesMachine::new(cartridge).expect("mapper 0 is supported")
}

#[test]
fn seeded_internal_ram_executes_without_mutating_cartridge_prg() {
    let mut machine = synthetic_nrom();
    let original_prg = machine.cartridge.prg_rom.clone();
    let seed = NromAceSeed::preseeded(0x0181, 0x0181, vec![0xA9, 0x42, 0x85, 0x10, 0xEA]);

    machine
        .apply_nrom_ace_seed(&seed)
        .expect("diagnostic seed fits internal RAM");
    machine.step_instruction();
    machine.step_instruction();

    assert_eq!(machine.state.ram[0x10], 0x42);
    assert_eq!(machine.cartridge.prg_rom, original_prg);
    assert_eq!(
        seed.provenance.label(),
        "preseeded_cartridge_swap_diagnostic"
    );
}

#[test]
fn seed_validation_is_fail_closed() {
    let mut machine = synthetic_nrom();

    let empty = NromAceSeed::preseeded(0x0181, 0x0181, Vec::new());
    assert_eq!(
        machine.apply_nrom_ace_seed(&empty),
        Err(NromAceSeedError::EmptyPayload)
    );

    let outside = NromAceSeed::preseeded(0x1FFF, 0x1FFF, vec![0xEA, 0xEA]);
    assert!(matches!(
        machine.apply_nrom_ace_seed(&outside),
        Err(NromAceSeedError::PayloadOutsideInternalRam { .. })
    ));

    machine.state.ram[0x181] = 0xAA;
    let mut mixed = NromAceSeed::preseeded(0x0181, 0x0181, vec![0xEA]);
    mixed.add_ram_segment(0x1FFF, vec![0xEA, 0xEA]);
    assert!(machine.apply_nrom_ace_seed(&mixed).is_err());
    assert_eq!(machine.state.ram[0x181], 0xAA);
}

#[test]
fn seeded_open_bus_rti_reaches_the_declared_ram_payload() {
    let mut machine = synthetic_nrom();
    let mut seed = NromAceSeed::preseeded(0x53AE, 0x1181, vec![0xA9, 0x37, 0x85, 0x10, 0xEA]);
    seed.cpu.sp = 0xFB;
    seed.cpu_open_bus = 0x40; // RTI, supplied as the undriven fetch byte.
    seed.add_ram_segment(0x01FC, vec![0x00, 0x81, 0x11]);

    machine
        .apply_nrom_ace_seed(&seed)
        .expect("open-bus RTI fixture fits internal RAM");
    machine.step_instruction();

    assert_eq!(machine.state.cpu.pc, 0x1181);
    machine.step_instruction();
    machine.step_instruction();
    assert_eq!(machine.state.ram[0x10], 0x37);
}
