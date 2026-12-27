//! Unit tests for cartridge and iNES header decoding logic.

use nes_cartridge::{
    Cartridge, CartridgeError, INesHeader, Mapper, Mapper0, MapperState, MapperType, Mirroring,
};

#[test]
fn test_invalid_magic() {
    let mut bad_header = [0u8; 16];
    bad_header[0..4].copy_from_slice(b"BAD!");
    let result = INesHeader::from_bytes(&bad_header);
    match result {
        Err(CartridgeError::InvalidMagic(m)) => assert_eq!(m, *b"BAD!"),
        other => panic!("expected InvalidMagic, got {other:?}"),
    }
}

#[test]
fn test_truncated_header() {
    let short_data = [0x4E, 0x45, 0x53];
    let result = INesHeader::from_bytes(&short_data);
    match result {
        Err(CartridgeError::TruncatedHeader) => {}
        other => panic!("expected TruncatedHeader, got {other:?}"),
    }
}

#[test]
fn test_unexpected_file_size() {
    let mut valid_header = [0u8; 16];
    valid_header[0..4].copy_from_slice(b"NES\x1A");
    valid_header[4] = 1; // 16 KiB PRG
    valid_header[5] = 1; // 8 KiB CHR

    // Total expected size is 16 + 16384 + 8192 = 24592 bytes.
    // Provide only 100 bytes.
    let mut data = valid_header.to_vec();
    data.resize(100, 0);

    let result = Cartridge::from_bytes(&data);
    match result {
        Err(CartridgeError::UnexpectedFileSize { expected, actual }) => {
            assert_eq!(expected, 16 + 16384 + 8192);
            assert_eq!(actual, 100);
        }
        other => panic!("expected UnexpectedFileSize, got {other:?}"),
    }
}

#[test]
fn test_mirroring_and_flags() {
    // Test horizontal mirroring (bit 0 = 0)
    let mut h_header = [0u8; 16];
    h_header[0..4].copy_from_slice(b"NES\x1A");
    h_header[4] = 1;
    h_header[5] = 0;
    h_header[6] = 0x00; // Horizontal
    let header = INesHeader::from_bytes(&h_header).expect("valid horizontal");
    assert_eq!(header.mirroring, Mirroring::Horizontal);

    // Test vertical mirroring (bit 0 = 1)
    let mut v_header = h_header;
    v_header[6] = 0x01; // Vertical
    let header = INesHeader::from_bytes(&v_header).expect("valid vertical");
    assert_eq!(header.mirroring, Mirroring::Vertical);

    // Test four-screen mirroring (bit 3 = 1)
    let mut f_header = h_header;
    f_header[6] = 0x08; // FourScreen
    let header = INesHeader::from_bytes(&f_header).expect("valid four-screen");
    assert_eq!(header.mirroring, Mirroring::FourScreen);

    // Test battery and trainer flags
    let mut b_header = h_header;
    b_header[6] = 0x06; // Battery (bit 1) + Trainer (bit 2)
    let header = INesHeader::from_bytes(&b_header).expect("valid flags");
    assert!(header.has_battery);
    assert!(header.has_trainer);
    assert_eq!(header.expected_file_size(), 16 + 512 + 16384);
}

#[test]
fn test_mapper_resolution() {
    assert_eq!(MapperType::from_id(0).unwrap(), MapperType::Nrom);
    assert_eq!(MapperType::Nrom.id(), 0);
    assert_eq!(MapperType::from_id(1).unwrap(), MapperType::Mmc1);
    assert_eq!(MapperType::from_id(2).unwrap(), MapperType::Uxrom);
    assert_eq!(MapperType::from_id(3).unwrap(), MapperType::Cnrom);
    assert_eq!(MapperType::from_id(4).unwrap(), MapperType::Mmc3);
    assert_eq!(MapperType::from_id(7).unwrap(), MapperType::Axrom);
    assert_eq!(MapperType::from_id(5).unwrap(), MapperType::Mmc5);
    assert_eq!(MapperType::from_id(11).unwrap(), MapperType::ColorDreams);
    assert_eq!(MapperType::from_id(22).unwrap(), MapperType::Vrc2a);
    assert_eq!(MapperType::from_id(28).unwrap(), MapperType::Action53);
    assert_eq!(MapperType::from_id(34).unwrap(), MapperType::Mapper34);
    assert_eq!(MapperType::from_id(40).unwrap(), MapperType::Mapper40);
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn test_unif_container_loads_known_boards_with_test_roms() {
    let unif = std::fs::read(rom_paths::test_rom("scanline/scanline.unif"))
        .expect("UNIF fixture is present");
    let cartridge = Cartridge::from_bytes(&unif).expect("known NROM UNIF loads");
    assert_eq!(cartridge.header.mapper, 0);
    assert_eq!(cartridge.prg_rom.len(), 0x4000);
    assert_eq!(cartridge.chr_rom.len(), 0x2000);

    let unif = std::fs::read(rom_paths::test_rom("stomper/smwstomp.unif"))
        .expect("MMC3 UNIF fixture is present");
    let cartridge = Cartridge::from_bytes(&unif).expect("known TLROM UNIF loads");
    assert_eq!(cartridge.header.mapper, 4);
    assert!(!cartridge.prg_rom.is_empty());
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn test_extended_mapper_fixture_layouts_load_with_test_roms() {
    for (path, mapper) in [
        ("mmc5test/mmc5test.nes", 5),
        ("other/nestopia.nes", 11),
        ("m22chrbankingtest/0-127.nes", 22),
        ("other/test28.nes", 28),
        ("240pee/240pee-bnrom.nes", 34),
    ] {
        let cartridge = Cartridge::from_file(rom_paths::test_rom(path)).expect("fixture loads");
        assert_eq!(cartridge.header.mapper, mapper);
        MapperState::from_cartridge(&cartridge).expect("mapper layout is supported");
    }
}

#[test]
fn test_nes2_extended_fields() {
    let mut header = [0u8; 16];
    header[0..4].copy_from_slice(b"NES\x1A");
    header[4] = 2;
    header[5] = 0;
    header[6] = 0x21;
    header[7] = 0xA8;
    header[8] = 0xB3;
    header[10] = 0x70;
    header[11] = 0x07;
    header[12] = 1;

    let parsed = INesHeader::from_bytes(&header).expect("valid NES 2.0 header");
    assert!(parsed.is_nes_2_0);
    assert_eq!(parsed.mapper, 0x3A2);
    assert_eq!(parsed.submapper, 0x0B);
    assert_eq!(parsed.prg_rom_size, 32 * 1024);
    assert_eq!(parsed.chr_rom_size, 0);
    assert_eq!(parsed.prg_ram_size, 0);
    assert_eq!(parsed.prg_nvram_size, 8 * 1024);
    assert_eq!(parsed.chr_ram_size, 8 * 1024);
    assert_eq!(parsed.tv_system, nes_cartridge::TvSystem::Pal);
}

#[test]
fn test_nrom_mapper_mirroring_and_chr_ram() {
    let mut bytes = vec![0u8; 16 + 16 * 1024];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 1;
    bytes[5] = 0;
    bytes[16] = 0xA5;
    bytes[16 + 16 * 1024 - 1] = 0x5A;

    let cartridge = Cartridge::from_bytes(&bytes).expect("valid NROM-128");
    let mut mapper = Mapper0::from_cartridge(&cartridge).expect("Mapper 0");
    assert_eq!(mapper.read_prg(0x8000), 0xA5);
    assert_eq!(mapper.read_prg(0xC000), 0xA5);
    assert_eq!(mapper.read_prg(0xBFFF), 0x5A);
    assert_eq!(mapper.read_prg(0xFFFF), 0x5A);

    mapper.write_prg(0x6000, 0x3C);
    assert_eq!(mapper.read_prg(0x6000), 0x3C);
    mapper.write_chr(0x0012, 0x7E);
    assert_eq!(mapper.read_chr(0x0012), 0x7E);
}

fn synthetic_mapper_cartridge(mapper: u8, prg_units: u8, chr_units: u8) -> Cartridge {
    let mut bytes =
        vec![0u8; 16 + usize::from(prg_units) * 0x4000 + usize::from(chr_units) * 0x2000];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = prg_units;
    bytes[5] = chr_units;
    bytes[6] = (mapper & 0x0F) << 4;
    bytes[7] = mapper & 0xF0;
    let prg_start = 16;
    for bank in 0..(usize::from(prg_units) * 2) {
        let start = prg_start + bank * 0x2000;
        bytes[start..start + 0x2000].fill(u8::try_from(bank).unwrap_or_default());
    }
    let chr_start = prg_start + usize::from(prg_units) * 0x4000;
    for bank in 0..(usize::from(chr_units)) {
        let start = chr_start + bank * 0x2000;
        bytes[start..start + 0x2000].fill(u8::try_from(bank + 0x80).unwrap_or_default());
    }
    Cartridge::from_bytes(&bytes).expect("synthetic mapper cartridge parses")
}

#[test]
fn test_uxrom_and_cnrom_banks_are_copyable_state() {
    let cartridge = synthetic_mapper_cartridge(2, 4, 1);
    let mut mapper = MapperState::from_cartridge(&cartridge).expect("UxROM supported");
    let prg_ram = [0u8; 0x2000];
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0x8000), 0);
    mapper.write_prg(&cartridge, &mut [0u8; 0x2000], 0x8000, 2);
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0x8000), 4);
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0xC000), 6);

    let cartridge = synthetic_mapper_cartridge(3, 2, 2);
    let mut mapper = MapperState::from_cartridge(&cartridge).expect("CNROM supported");
    let chr_ram = [0u8; 0x2000];
    assert_eq!(mapper.read_chr(&cartridge, &chr_ram, 0), 0x80);
    mapper.write_prg(&cartridge, &mut [0u8; 0x2000], 0x8000, 1);
    assert_eq!(mapper.read_chr(&cartridge, &chr_ram, 0), 0x81);
}

#[test]
fn test_mapper40_fixed_banks_switchable_bank_and_irq() {
    let cartridge = synthetic_mapper_cartridge(40, 4, 1);
    let mut mapper = MapperState::from_cartridge(&cartridge).expect("Mapper 40 supported");
    let mut prg_ram = [0xAA_u8; 0x2000];

    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0x6000), 6);
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0x8000), 4);
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0xA000), 5);
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0xC000), 0);
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0xE000), 7);

    mapper.write_prg(&cartridge, &mut prg_ram, 0xE000, 2);
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0xC000), 2);

    mapper.write_prg(&cartridge, &mut prg_ram, 0x6000, 0x37);
    assert_eq!(
        prg_ram[0], 0xAA,
        "Mapper 40 must not expose PRG-RAM at $6000"
    );
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0x6000), 6);

    mapper.write_prg(&cartridge, &mut prg_ram, 0xA000, 0);
    for _ in 0..4095 {
        mapper.on_cpu_cycle();
    }
    assert!(!mapper.irq_pending());
    mapper.on_cpu_cycle();
    assert!(mapper.irq_pending());

    mapper.write_prg(&cartridge, &mut prg_ram, 0x8000, 0);
    assert!(!mapper.irq_pending());
    for _ in 0..4096 {
        mapper.on_cpu_cycle();
    }
    assert!(
        !mapper.irq_pending(),
        "acknowledge must leave the counter disabled"
    );
}

#[test]
fn test_mmc1_serial_banking_and_mmc3_irq() {
    let cartridge = synthetic_mapper_cartridge(1, 4, 2);
    let mut mapper = MapperState::from_cartridge(&cartridge).expect("MMC1 supported");
    let prg_ram = [0u8; 0x2000];
    for bit in 0..5 {
        mapper.write_prg(&cartridge, &mut [0u8; 0x2000], 0xE000, (2_u8 >> bit) & 1);
    }
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0x8000), 4);

    let cartridge = synthetic_mapper_cartridge(4, 4, 2);
    let mut mapper = MapperState::from_cartridge(&cartridge).expect("MMC3 supported");
    let mut prg_ram = [0u8; 0x2000];
    mapper.write_prg(&cartridge, &mut prg_ram, 0x8000, 6);
    mapper.write_prg(&cartridge, &mut prg_ram, 0x8001, 2);
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0x8000), 2);
    mapper.write_prg(&cartridge, &mut prg_ram, 0xC000, 1);
    mapper.write_prg(&cartridge, &mut prg_ram, 0xC001, 0);
    mapper.write_prg(&cartridge, &mut prg_ram, 0xE001, 0);
    mapper.on_ppu_address(0x0000);
    for _ in 0..3 {
        mapper.on_cpu_cycle();
    }
    mapper.on_ppu_address(0x1000);
    mapper.on_ppu_address(0x0000);
    for _ in 0..3 {
        mapper.on_cpu_cycle();
    }
    mapper.on_ppu_address(0x1000);
    assert!(mapper.irq_pending());

    // The counter reloads on its next clock. Low pulses shorter than three
    // cycles must not clock it.
    mapper.write_prg(&cartridge, &mut prg_ram, 0xE000, 0);
    mapper.write_prg(&cartridge, &mut prg_ram, 0xE001, 0);
    mapper.write_prg(&cartridge, &mut prg_ram, 0xC000, 0);
    mapper.write_prg(&cartridge, &mut prg_ram, 0xC001, 0);
    for _ in 0..8 {
        mapper.on_ppu_address(0x0000);
        mapper.on_cpu_cycle();
        mapper.on_cpu_cycle();
        mapper.on_ppu_address(0x1000);
    }
    assert!(!mapper.irq_pending(), "short A12 pulses are filtered out");
}

#[test]
fn test_axrom_selects_prg_bank_and_single_screen_page() {
    let cartridge = synthetic_mapper_cartridge(7, 4, 1);
    let mut mapper = MapperState::from_cartridge(&cartridge).expect("AxROM supported");
    let mut prg_ram = [0u8; 0x2000];
    mapper.write_prg(&cartridge, &mut prg_ram, 0x8000, 0x11);
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0x8000), 4);
    assert_eq!(mapper.mirroring(&cartridge), Mirroring::SingleScreenUpper);
}

#[test]
fn test_mmc5_exram_fill_and_prg_ram_paths() {
    let cartridge = synthetic_mapper_cartridge(5, 4, 1);
    let mut mapper = MapperState::from_cartridge(&cartridge).expect("MMC5 supported");
    let mut prg_ram = [0u8; 0x2000];
    let mut ppu_ram = [0u8; 0x1000];
    ppu_ram[0x0400] = 0xA5;

    // Route $2000 to ExRAM, $2400 to fill memory, and leave the other two
    // tables on CIRAM. This also proves that the raw four-way mapping is not
    // collapsed into the legacy Mirroring enum.
    mapper.write_prg(&cartridge, &mut prg_ram, 0x5104, 0);
    mapper.write_prg(&cartridge, &mut prg_ram, 0x5105, 0x0E);
    mapper.write_prg(&cartridge, &mut prg_ram, 0x5106, 0x3C);
    mapper.write_prg(&cartridge, &mut prg_ram, 0x5107, 0x02);
    mapper.write_prg(&cartridge, &mut prg_ram, 0x5C05, 0x7E);
    assert_eq!(
        mapper.read_prg(&cartridge, &prg_ram, 0x5C05),
        0x7E,
        "MMC5 ExRAM remains CPU-readable in mode 0"
    );
    assert_eq!(mapper.read_mmc5_nametable(0x2005, &ppu_ram), Some(0x7E));
    assert_eq!(mapper.read_mmc5_nametable(0x2405, &ppu_ram), Some(0x3C));
    assert_eq!(
        mapper.read_mmc5_nametable(0x2400 + 0x3C0, &ppu_ram),
        Some(0b1010_1010)
    );

    // Writes reach whichever memory backs the table; fill mode has none.
    assert!(mapper.write_mmc5_nametable(0x2005, &mut ppu_ram, 0x19));
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0x5C05), 0x19);
    assert!(mapper.write_mmc5_nametable(0x2405, &mut ppu_ram, 0x29));
    assert_eq!(mapper.read_mmc5_nametable(0x2405, &ppu_ram), Some(0x3C));
    assert_eq!(ppu_ram[0x0005], 0);
    assert!(mapper.write_mmc5_nametable(0x2805, &mut ppu_ram, 0x39));
    assert_eq!(ppu_ram[0x0005], 0x39);

    // In PRG mode 3, a bank register with bit 7 clear selects the single
    // available PRG-RAM backing page; the two-key sequence enables writes.
    mapper.write_prg(&cartridge, &mut prg_ram, 0x5100, 3);
    mapper.write_prg(&cartridge, &mut prg_ram, 0x5114, 0);
    mapper.write_prg(&cartridge, &mut prg_ram, 0x5102, 2);
    mapper.write_prg(&cartridge, &mut prg_ram, 0x5103, 1);
    mapper.write_prg(&cartridge, &mut prg_ram, 0x8005, 0xD4);
    assert_eq!(mapper.read_prg(&cartridge, &prg_ram, 0x8005), 0xD4);
}
