//! FDS container and disk-side parser tests.

use nes_cartridge::{FdsBlock, FdsError, FdsImage, FDS_SIDE_SIZE};

fn irq_image() -> Vec<u8> {
    std::fs::read(rom_paths::test_rom("fdsirqtests/fdsirqtests.fds")).expect("disk image")
}

fn patched_image() -> Vec<u8> {
    std::fs::read(rom_paths::test_rom("fdsirqtests/fdsirqtestsV7_patched.fds")).expect("disk image")
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn parses_headered_fds_side_and_file_blocks_with_test_roms() {
    let image = FdsImage::from_bytes(&irq_image()).expect("FDS fixture parses");
    assert_eq!(image.header.expect("header").side_count, 1);
    assert_eq!(image.sides.len(), 1);
    assert_eq!(image.raw_sha256.len(), 64);
    let side = &image.sides[0];
    assert_eq!(side.index, 0);
    assert_eq!(side.declared_file_count, 6);
    assert!(matches!(side.blocks.first(), Some(FdsBlock::DiskInfo(_))));
    assert!(matches!(
        side.blocks.get(1),
        Some(FdsBlock::FileAmount { count: 6 })
    ));

    let file = image.file(0, 0).expect("file id 0");
    assert_eq!(file.header.address, 0x6000);
    assert_eq!(file.header.size, 0x0801);
    assert_eq!(file.header.file_type, 0);
    assert_eq!(file.data.len(), usize::from(file.header.size));
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn parses_headerless_raw_side_with_test_roms() {
    let image = FdsImage::from_bytes(&irq_image()[16..]).expect("raw FDS side parses");
    assert!(image.header.is_none());
    assert_eq!(image.sides.len(), 1);
    assert_eq!(irq_image().len() - 16, FDS_SIDE_SIZE);
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn parses_patched_fds_fixture_with_independent_raw_hash_with_test_roms() {
    let image = FdsImage::from_bytes(&patched_image()).expect("patched FDS parses");
    assert_eq!(image.sides.len(), 1);
    assert_eq!(image.sides[0].declared_file_count, 6);
    assert_ne!(
        image.raw_sha256,
        FdsImage::from_bytes(&irq_image()).unwrap().raw_sha256
    );
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn rejects_bad_header_padding_with_test_roms() {
    let mut bytes = irq_image();
    bytes[5] = 1;
    assert!(matches!(
        FdsImage::from_bytes(&bytes),
        Err(FdsError::InvalidHeader(_))
    ));
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn rejects_unknown_block_code_with_test_roms() {
    let mut bytes = irq_image();
    bytes[16 + 0x38] = 0x09;
    assert!(matches!(
        FdsImage::from_bytes(&bytes),
        Err(FdsError::InvalidBlockCode {
            side: 0,
            offset: 0x38,
            code: 0x09
        })
    ));
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn rejects_truncated_or_nonintegral_raw_sides_with_test_roms() {
    assert!(matches!(
        FdsImage::from_bytes(&irq_image()[..irq_image().len() - 1]),
        Err(FdsError::UnexpectedFileSize { .. })
    ));
}
