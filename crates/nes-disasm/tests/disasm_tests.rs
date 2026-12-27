//! Integration checks for the static 6502 disassembler and CFG analyzer.

use nes_cartridge::Cartridge;
use nes_cartridge::MapperState;
use nes_core::NesMachine;
use nes_disasm::{
    analyze, build_cfg, decode_at, decode_at_machine, disassemble, disassemble_bytes,
    disassemble_machine, mapped_prg_byte, mapped_prg_byte_with_mapper, scan_indirect_jumps,
    scan_stack_table_dispatches, Confidence, EdgeKind, StackDispatcher, StackDispatcherPointers,
    SymbolTable,
};

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn disassembles_nestest_reset_entry_with_test_roms() {
    let cartridge = Cartridge::from_file(rom_paths::test_rom("other/nestest.nes")).unwrap();
    let symbols = SymbolTable::default();
    let instruction = decode_at(&cartridge, 0xC000, &symbols).expect("C000 instruction");

    assert_eq!(instruction.opcode, 0x4C);
    assert_eq!(instruction.length, 3);
    assert_eq!(instruction.target, Some(0xC5F5));
    assert_eq!(instruction.text, "JMP 0xC5F5");
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn builds_cfg_and_pseudo_source_with_test_roms() {
    let cartridge = Cartridge::from_file(rom_paths::test_rom("other/nestest.nes")).unwrap();
    let mut symbols = SymbolTable::default();
    symbols.insert(0xC000, "reset");
    let graph = build_cfg(&cartridge, &[0xC000], &symbols);

    assert_eq!(
        graph.blocks.get(&0xC000).unwrap().confidence,
        Confidence::High
    );
    assert!(graph.edges.contains(&(0xC000, 0xC5F5, EdgeKind::Jump)));

    let report = analyze(&cartridge, &[0xC000], &symbols);
    assert!(report.pseudo_source.contains("reset:"));
    assert!(report.pseudo_source.contains("goto"));
    assert!(!report.bytes.is_empty());
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn sequential_disassembly_respects_instruction_limit_with_test_roms() {
    let cartridge = Cartridge::from_file(rom_paths::test_rom("other/nestest.nes")).unwrap();
    let instructions = disassemble(&cartridge, 0xC000, 4, &SymbolTable::default());
    assert_eq!(instructions.len(), 4);
    assert_eq!(instructions[0].text, "JMP 0xC5F5");
    assert_eq!(instructions[1].address, 0xC003);
}

#[test]
fn parses_common_symbol_lines() {
    let fceux = SymbolTable::parse_fceux_nl("P:C000:reset\nP:C5F5:main\n");
    assert_eq!(fceux.get(0xC000).unwrap().label, "reset");

    let mesen = SymbolTable::parse_mesen_dbg("label = C000 = reset\n");
    assert_eq!(mesen.get(0xC000).unwrap().label, "reset");
}

#[test]
fn scans_possible_indirect_jump_sites_without_claiming_reachability() {
    let mut bytes = vec![0; 16 + 16 * 1024 + 8 * 1024];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 1;
    bytes[5] = 1;
    let prg_offset = 16 + 0x20;
    bytes[prg_offset] = 0x6C;
    bytes[prg_offset + 1] = 0x81;
    bytes[prg_offset + 2] = 0x00;
    let cartridge = Cartridge::from_bytes(&bytes).unwrap();

    let sites = scan_indirect_jumps(&cartridge);

    assert!(sites
        .iter()
        .any(|site| { site.address == 0x8020 && site.pointer == 0x0081 }));
}

#[test]
#[ignore = "needs NES_SMB1_ROM"]
fn models_smb1_stack_table_dispatch_without_decoding_table_fallthrough_with_smb1() {
    let cartridge = Cartridge::from_file(rom_paths::smb1()).unwrap();
    let sites = scan_stack_table_dispatches(&cartridge);
    let site = sites
        .iter()
        .find(|site| site.call_address == 0x8215)
        .expect("SMB1 operation-mode JumpEngine caller");

    assert_eq!(site.helper_address, 0x8E04);
    assert_eq!(site.table_address, 0x8218);
    assert_eq!(&site.targets[..4], &[0x8231, 0xAEDC, 0x838B, 0x9218]);

    let graph = build_cfg(&cartridge, &[0x8215], &SymbolTable::default());
    assert!(graph
        .edges
        .contains(&(0x8215, 0x8231, EdgeKind::StackTable)));
    assert!(!graph.blocks.contains_key(&0x8218));
}

#[test]
fn mapper40_static_mapping_uses_fixed_banks_and_reset_vector() {
    let mut bytes = vec![0; 16 + 4 * 16 * 1024 + 8 * 1024];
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
    bytes[bank6..bank6 + 3].copy_from_slice(&[0x6C, 0x34, 0x12]);
    let vector = prg_start + 7 * 0x2000 + 0x1FFC;
    bytes[vector..vector + 2].copy_from_slice(&[0x24, 0xEE]);
    let cartridge = Cartridge::from_bytes(&bytes).unwrap();

    assert_eq!(mapped_prg_byte(&cartridge, 0x6000), Some(0x6C));
    assert_eq!(mapped_prg_byte(&cartridge, 0xFFFC), Some(0x24));
    assert_eq!(mapped_prg_byte(&cartridge, 0xFFFD), Some(0xEE));
    let instruction = decode_at(&cartridge, 0x6000, &SymbolTable::default())
        .expect("Mapper 40 fixed bank at $6000 is disassemblable");
    assert_eq!(instruction.text, "JMP (0x1234)");
    assert!(scan_indirect_jumps(&cartridge)
        .iter()
        .any(|site| site.address == 0x6000 && site.pointer == 0x1234));
}

#[test]
fn mapper1_static_mapping_scans_all_switchable_banks_and_fixed_reset_bank() {
    let mut bytes = vec![0; 16 + 8 * 16 * 1024];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 8;
    bytes[5] = 0;
    bytes[6] = 0x12; // battery-backed MMC1
    for bank in 0..8 {
        let start = 16 + bank * 0x4000;
        bytes[start..start + 0x4000].fill(u8::try_from(bank).unwrap_or_default());
    }
    let bank0 = 16;
    bytes[bank0..bank0 + 3].copy_from_slice(&[0xA9, 0x00, 0x60]);
    let bank7 = 16 + 7 * 0x4000;
    bytes[bank7 + 0x0C69..bank7 + 0x0C6C].copy_from_slice(&[0xA9, 0x7A, 0x60]);
    bytes[bank7 + 0x3FFC..bank7 + 0x3FFE].copy_from_slice(&[0x69, 0xCC]);
    let cartridge = Cartridge::from_bytes(&bytes).unwrap();

    assert_eq!(mapped_prg_byte(&cartridge, 0x8000), Some(0xA9));
    assert_eq!(mapped_prg_byte(&cartridge, 0xC000), Some(0x07));
    assert_eq!(mapped_prg_byte(&cartridge, 0xFFFC), Some(0x69));
    assert_eq!(mapped_prg_byte(&cartridge, 0x4000), None);
    let selected = MapperState::Mmc1 {
        shift: 0x10,
        control: 0x0C,
        chr_bank0: 0,
        chr_bank1: 0,
        prg_bank: 2,
    };
    assert_eq!(
        mapped_prg_byte_with_mapper(&cartridge, &selected, 0x8000),
        Some(0x02)
    );
    assert_eq!(
        decode_at(&cartridge, 0xCC69, &SymbolTable::default())
            .expect("fixed-bank reset code")
            .text,
        "LDA #0x7A"
    );
}

#[test]
fn mapper1_stack_table_scan_retains_physical_caller_bank() {
    let mut bytes = vec![0; 16 + 8 * 16 * 1024];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 8;
    bytes[5] = 0;
    bytes[6] = 0x11;
    let helper = StackDispatcher::TWO_POINTERS.assemble(StackDispatcherPointers::new(0x04, 0x06));
    let bank7 = 16 + 7 * 0x4000;
    bytes[bank7 + 0x0178..bank7 + 0x0178 + helper.len()].copy_from_slice(&helper);
    let bank1 = 16 + 0x4000;
    let call_offset = 0x2F5A;
    bytes[bank1 + call_offset..bank1 + call_offset + 3].copy_from_slice(&[0x20, 0x78, 0xC1]);
    bytes[bank1 + call_offset + 3..bank1 + call_offset + 9]
        .copy_from_slice(&[0x71, 0xAF, 0x8B, 0xAF, 0x20, 0x2F]);
    let cartridge = Cartridge::from_bytes(&bytes).unwrap();

    let site = scan_stack_table_dispatches(&cartridge)
        .into_iter()
        .find(|site| site.call_address == 0xAF5A)
        .expect("MMC1 switchable-bank stack dispatch");
    assert_eq!(site.helper_address, 0xC178);
    assert_eq!(site.table_address, 0xAF5D);
    assert_eq!(site.physical_prg_offset, Some(0x4000 + call_offset));
    assert_eq!(&site.targets, &[0xAF71, 0xAF8B]);
    assert_eq!(&site.raw_targets, &[0xAF71, 0xAF8B, 0x2F20]);

    let indirect = scan_indirect_jumps(&cartridge);
    assert!(indirect.iter().any(|site| {
        site.address == 0x8178 + 18 && site.physical_prg_offset == Some(7 * 0x4000 + 0x178 + 18)
    }));
}

#[test]
fn mapper1_stack_table_scan_recognizes_the_one_pointer_shape() {
    let mut bytes = vec![0; 16 + 8 * 16 * 1024];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 8;
    bytes[5] = 0;
    bytes[6] = 0x11;
    let helper = StackDispatcher::ONE_POINTER.assemble(StackDispatcherPointers::new(0x35, 0x35));
    let bank7 = 16 + 7 * 0x4000;
    bytes[bank7 + 0x0178..bank7 + 0x0178 + helper.len()].copy_from_slice(&helper);
    let bank1 = 16 + 0x4000;
    let call_offset = 0x2F5A;
    bytes[bank1 + call_offset..bank1 + call_offset + 3].copy_from_slice(&[0x20, 0x78, 0xC1]);
    bytes[bank1 + call_offset + 3..bank1 + call_offset + 9]
        .copy_from_slice(&[0x71, 0xAF, 0x8B, 0xAF, 0x9E, 0xAF]);
    let cartridge = Cartridge::from_bytes(&bytes).unwrap();

    let site = scan_stack_table_dispatches(&cartridge)
        .into_iter()
        .find(|site| site.call_address == 0xAF5A)
        .expect("one-pointer MMC1 dispatch");
    assert_eq!(site.helper_address, 0xC178);
    assert_eq!(site.helper_length, 23);
    assert_eq!(site.helper_exit_offset, 20);
    assert_eq!(site.table_pointer_address, 0x0035);
    assert_eq!(site.target_pointer_address, 0x0035);
    assert_eq!(site.physical_prg_offset, Some(0x4000 + call_offset));
    assert_eq!(&site.targets, &[0xAF71, 0xAF8B, 0xAF9E]);
    assert_eq!(&site.raw_targets, &[0xAF71, 0xAF8B, 0xAF9E, 0x0000]);
}

#[test]
fn mapper40_machine_disassembly_follows_the_selected_c000_bank() {
    let mut bytes = vec![0; 16 + 4 * 16 * 1024 + 8 * 1024];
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
    let bank0 = prg_start;
    bytes[bank0..bank0 + 3].copy_from_slice(&[0xA9, 0x00, 0x60]);
    let bank2 = prg_start + 2 * 0x2000;
    bytes[bank2..bank2 + 3].copy_from_slice(&[0xA9, 0x02, 0x60]);
    let vector = prg_start + 7 * 0x2000 + 0x1FFC;
    bytes[vector..vector + 2].copy_from_slice(&[0x00, 0x80]);

    let cartridge = Cartridge::from_bytes(&bytes).unwrap();
    let mut machine = NesMachine::new(cartridge).unwrap();
    machine.state.cpu.pc = 0xC000;

    assert_eq!(
        decode_at_machine(&machine, 0xC000, &SymbolTable::default())
            .expect("initial Mapper 40 bank")
            .text,
        "LDA #0x00"
    );

    machine.write_cpu(0xE000, 2);

    assert_eq!(
        decode_at_machine(&machine, 0xC000, &SymbolTable::default())
            .expect("selected Mapper 40 bank")
            .text,
        "LDA #0x02"
    );
    assert_eq!(
        disassemble_machine(&machine, 0xC000, 1, &SymbolTable::default())[0].text,
        "LDA #0x02"
    );
}

#[test]
fn mapper40_stack_table_scan_uses_fixed_bank_addresses() {
    let mut bytes = vec![0; 16 + 4 * 16 * 1024 + 8 * 1024];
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
    let helper = StackDispatcher::TWO_POINTERS.assemble(StackDispatcherPointers::new(0x04, 0x06));
    let bank6 = prg_start + 6 * 0x2000;
    let helper_offset = 0x0C7D;
    bytes[bank6 + helper_offset..bank6 + helper_offset + helper.len()].copy_from_slice(&helper);
    let call_offset = 0x0200;
    bytes[bank6 + call_offset..bank6 + call_offset + 3].copy_from_slice(&[0x20, 0x7D, 0x6C]);
    bytes[bank6 + call_offset + 3..bank6 + call_offset + 7]
        .copy_from_slice(&[0x00, 0x80, 0x00, 0x60]);
    let cartridge = Cartridge::from_bytes(&bytes).unwrap();

    let sites = scan_stack_table_dispatches(&cartridge);
    let site = sites
        .iter()
        .find(|site| site.call_address == 0x6200)
        .expect("Mapper 40 fixed-bank stack dispatch");
    assert_eq!(site.helper_address, 0x6C7D);
    assert_eq!(site.table_address, 0x6203);
    assert_eq!(&site.targets, &[0x8000, 0x6000]);
    assert_eq!(&site.raw_targets, &[0x8000, 0x6000, 0x0606]);
}

#[test]
fn disassembles_contiguous_loaded_code_without_a_cartridge() {
    let bytes = [0xA9, 0x08, 0x8D, 0x9D, 0x9C, 0x60];
    let instructions = disassemble_bytes(&bytes, 0x6000, 0x6000, 3, &SymbolTable::default());

    assert_eq!(instructions.len(), 3);
    assert_eq!(instructions[0].text, "LDA #0x08");
    assert_eq!(instructions[1].text, "STA 0x9C9D");
    assert_eq!(instructions[2].text, "RTS");
}

#[test]
fn contiguous_disassembly_stops_at_a_truncated_instruction() {
    let instructions = disassemble_bytes(&[0xA9], 0x6000, 0x6000, 1, &SymbolTable::default());

    assert!(instructions.is_empty());
}
