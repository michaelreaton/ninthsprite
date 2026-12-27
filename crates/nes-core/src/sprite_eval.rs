//! Per-scanline sprite evaluation.
//!
//! While a visible line is drawn, the PPU searches primary OAM for the
//! sprites of the line below it and copies up to eight of them into secondary
//! OAM. The behavior follows the public description at
//! <https://www.nesdev.org/wiki/PPU_sprite_evaluation>: dots 65 through 256
//! form 96 two-dot steps, each of which reads one primary-OAM byte on its odd
//! dot and acts on it on its even dot.
//!
//! `OAMADDR` is the unit's address counter, so it is passed in rather than
//! duplicated here. Its upper six bits select a sprite and its lower two bits
//! select a byte within that sprite.

/// Bytes in secondary OAM: eight sprites of four bytes.
const SECONDARY_BYTES: u8 = 32;
const BYTES_PER_SPRITE: u8 = 4;

/// What the evaluation unit does with the next byte it reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SpriteStage {
    /// Testing a sprite's Y coordinate while secondary OAM has room.
    #[default]
    Search,
    /// Copying the rest of a selected sprite.
    Copy {
        /// Bytes of the sprite still to be copied.
        left: u8,
    },
    /// Looking for a ninth sprite, with the diagonal-scan hardware bug.
    Overflow,
    /// Reading past the ninth sprite after the overflow flag was raised.
    OverflowTail {
        /// Bytes still to be read.
        left: u8,
    },
    /// Primary OAM is exhausted; the unit idles until horizontal blank.
    Idle,
}

/// Sprite evaluation state for the scanline being drawn.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpriteEvaluator {
    /// Current stage of the search.
    pub stage: SpriteStage,
    /// Bytes stored in secondary OAM so far, up to 32.
    pub filled: u8,
    /// Primary-OAM byte read on the last odd dot.
    pub latch: u8,
}

/// Vertical extent test for one scanline.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LineTest {
    pub(crate) scanline: u16,
    pub(crate) height: u16,
}

impl LineTest {
    /// Return whether a sprite with this Y byte covers the line.
    pub(crate) fn contains(self, y: u8) -> bool {
        self.scanline
            .checked_sub(u16::from(y))
            .is_some_and(|row| row < self.height)
    }
}

/// Externally visible result of one or more evaluation steps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Outcome {
    /// The first step of the run selected a sprite.
    pub(crate) first_step_selected: bool,
    /// A ninth in-range byte raised the overflow flag.
    pub(crate) overflow: bool,
}

/// The memories and buses the unit works on.
pub(crate) struct Buses<'a> {
    pub(crate) primary: &'a [u8; 256],
    pub(crate) secondary: &'a mut [u8; 32],
    /// OAMADDR.
    pub(crate) address: &'a mut u8,
    /// Value a rendering-time `$2004` read observes.
    pub(crate) data: &'a mut u8,
}

impl SpriteEvaluator {
    /// State at the start of a scanline.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stage: SpriteStage::Search,
            filled: 0,
            latch: 0xFF,
        }
    }

    /// Sprites that occupy a secondary-OAM slot.
    #[must_use]
    pub const fn sprites_found(&self) -> u8 {
        self.filled.div_ceil(BYTES_PER_SPRITE)
    }

    /// Odd dot: read primary OAM.
    pub(crate) fn read(&mut self, buses: &mut Buses<'_>) {
        self.latch = buses.primary[usize::from(*buses.address)];
        *buses.data = self.latch;
    }

    /// Even dot: act on the byte read by [`Self::read`].
    pub(crate) fn act(&mut self, buses: &mut Buses<'_>, line: LineTest) -> Outcome {
        let mut outcome = Outcome::default();
        if self.filled == SECONDARY_BYTES {
            // With secondary OAM full its write strobe turns into a read, and
            // the read returns the first stored byte.
            *buses.data = buses.secondary[0];
        }
        match self.stage {
            SpriteStage::Search => {
                buses.secondary[usize::from(self.filled)] = self.latch;
                if line.contains(self.latch) {
                    outcome.first_step_selected = true;
                    self.keep_byte(buses.address, BYTES_PER_SPRITE - 1);
                } else {
                    self.next_sprite(buses.address, 0, SpriteStage::Search);
                }
            }
            SpriteStage::Copy { left } => {
                buses.secondary[usize::from(self.filled)] = self.latch;
                self.keep_byte(buses.address, left - 1);
            }
            SpriteStage::Overflow => {
                if line.contains(self.latch) {
                    outcome.overflow = true;
                    *buses.address = buses.address.wrapping_add(1);
                    self.stage = SpriteStage::OverflowTail {
                        left: BYTES_PER_SPRITE - 1,
                    };
                } else {
                    // The bug: the byte index moves along with the sprite
                    // index, so later sprites are tested by the wrong byte.
                    let byte = buses.address.wrapping_add(1) % BYTES_PER_SPRITE;
                    self.next_sprite(buses.address, byte, SpriteStage::Overflow);
                }
            }
            SpriteStage::OverflowTail { left } => {
                *buses.address = buses.address.wrapping_add(1);
                self.stage = if left > 1 {
                    SpriteStage::OverflowTail { left: left - 1 }
                } else {
                    *buses.address &= !(BYTES_PER_SPRITE - 1);
                    SpriteStage::Idle
                };
            }
            SpriteStage::Idle => {
                *buses.address = buses.address.wrapping_add(BYTES_PER_SPRITE);
            }
        }
        outcome
    }

    /// Run whole steps back to back, starting on an odd dot.
    ///
    /// The result equals `steps` calls of [`Self::read`] and [`Self::act`].
    /// Runs of rejected sprites, whole selected sprites, and idling are
    /// applied at once because nothing can observe the steps in between.
    pub(crate) fn run(&mut self, buses: &mut Buses<'_>, line: LineTest, steps: u16) -> Outcome {
        let mut outcome = Outcome::default();
        let mut done = 0;
        while done < steps {
            let left = usize::from(steps - done);
            let address = usize::from(*buses.address);
            let aligned = address % usize::from(BYTES_PER_SPRITE) == 0;
            let used = match self.stage {
                SpriteStage::Search if aligned => {
                    let candidates = left.min((256 - address) / 4);
                    if let Some(rejected) = find_in_range(buses.primary, address, candidates, line)
                    {
                        let start = address + rejected * 4;
                        // A run of rejections leaves only its last write,
                        // which the selected sprite then replaces.
                        *buses.address = start.to_le_bytes()[0];
                        outcome.first_step_selected |= done == 0 && rejected == 0;
                        if left - rejected >= 4 {
                            self.take_sprite(buses, start);
                            rejected + 4
                        } else {
                            self.read(buses);
                            self.act(buses, line);
                            rejected + 1
                        }
                    } else {
                        self.latch = buses.primary[address + (candidates - 1) * 4];
                        *buses.data = self.latch;
                        buses.secondary[usize::from(self.filled)] = self.latch;
                        let next = address + candidates * 4;
                        *buses.address = next.to_le_bytes()[0];
                        if next == buses.primary.len() {
                            self.stage = SpriteStage::Idle;
                        }
                        candidates
                    }
                }
                SpriteStage::Idle => {
                    let last_read = address + (left - 1) * 4;
                    *buses.address = last_read.to_le_bytes()[0];
                    self.read(buses);
                    self.act(buses, line);
                    left
                }
                _ => {
                    self.read(buses);
                    let step = self.act(buses, line);
                    outcome.first_step_selected |= done == 0 && step.first_step_selected;
                    outcome.overflow |= step.overflow;
                    1
                }
            };
            done += u16::try_from(used).unwrap_or(u16::MAX);
        }
        outcome
    }

    /// Copy one whole selected sprite starting at an aligned address.
    fn take_sprite(&mut self, buses: &mut Buses<'_>, start: usize) {
        let slot = usize::from(self.filled);
        buses.secondary[slot..slot + 4].copy_from_slice(&buses.primary[start..start + 4]);
        self.latch = buses.primary[start + 3];
        *buses.data = self.latch;
        *buses.address = (start + 3).to_le_bytes()[0];
        self.filled += BYTES_PER_SPRITE - 1;
        self.keep_byte(buses.address, 0);
    }

    /// Commit the byte just stored in secondary OAM and choose what follows.
    fn keep_byte(&mut self, address: &mut u8, left: u8) {
        self.filled += 1;
        let (next, wrapped) = address.overflowing_add(1);
        *address = next;
        self.stage = if wrapped {
            SpriteStage::Idle
        } else if left > 0 {
            SpriteStage::Copy { left }
        } else if self.filled < SECONDARY_BYTES {
            SpriteStage::Search
        } else {
            SpriteStage::Overflow
        };
    }

    /// Move to byte `byte` of the next sprite, or idle after the last one.
    fn next_sprite(&mut self, address: &mut u8, byte: u8, stage: SpriteStage) {
        let sprite = *address / BYTES_PER_SPRITE;
        if sprite == 63 {
            *address = 0;
            self.stage = SpriteStage::Idle;
        } else {
            *address = (sprite + 1) * BYTES_PER_SPRITE + byte;
            self.stage = stage;
        }
    }
}

impl Default for SpriteEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

/// Find the first of `count` consecutive sprites that covers the line.
fn find_in_range(
    primary: &[u8; 256],
    address: usize,
    count: usize,
    line: LineTest,
) -> Option<usize> {
    const GROUP: usize = 8;
    let sprites = &primary[address..address + count * 4];
    let mut groups = sprites.chunks_exact(GROUP * 4);
    let mut base = 0;
    for group in &mut groups {
        // Testing a whole group without early exit lets the compiler
        // vectorize the comparisons.
        let mut hits = 0_u8;
        for (lane, sprite) in group.chunks_exact(4).enumerate() {
            hits |= u8::from(line.contains(sprite[0])) << lane;
        }
        if hits != 0 {
            return Some(base + hits.trailing_zeros() as usize);
        }
        base += GROUP;
    }
    groups
        .remainder()
        .chunks_exact(4)
        .position(|sprite| line.contains(sprite[0]))
        .map(|offset| base + offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: LineTest = LineTest {
        scanline: 100,
        height: 8,
    };
    const OUTSIDE: u8 = 0xF0;
    const INSIDE: u8 = 100;
    const STEPS: u16 = 96;

    struct Run {
        unit: SpriteEvaluator,
        secondary: [u8; 32],
        address: u8,
        data: u8,
        overflow: bool,
        sprite_zero: bool,
    }

    fn evaluate(primary: &[u8; 256], start: u8, fused: bool) -> Run {
        let mut run = Run {
            unit: SpriteEvaluator::new(),
            secondary: [0xFF; 32],
            address: start,
            data: 0xFF,
            overflow: false,
            sprite_zero: false,
        };
        let mut buses = Buses {
            primary,
            secondary: &mut run.secondary,
            address: &mut run.address,
            data: &mut run.data,
        };
        if fused {
            let outcome = run.unit.run(&mut buses, LINE, STEPS);
            run.overflow = outcome.overflow;
            run.sprite_zero = outcome.first_step_selected;
        } else {
            for step in 0..STEPS {
                run.unit.read(&mut buses);
                let outcome = run.unit.act(&mut buses, LINE);
                run.overflow |= outcome.overflow;
                run.sprite_zero |= step == 0 && outcome.first_step_selected;
            }
        }
        run
    }

    fn table(in_range: &[usize]) -> [u8; 256] {
        let mut primary = [OUTSIDE; 256];
        for (index, byte) in primary.iter_mut().enumerate() {
            if index % 4 != 0 {
                *byte = OUTSIDE | u8::try_from(index % 16).unwrap_or(0);
            }
        }
        for sprite in in_range {
            primary[sprite * 4] = INSIDE;
        }
        primary
    }

    #[test]
    fn line_test_covers_exactly_the_sprite_height() {
        assert!(!LINE.contains(101));
        assert!(LINE.contains(100));
        assert!(LINE.contains(93));
        assert!(!LINE.contains(92));
    }

    #[test]
    fn selected_sprites_are_copied_in_order() {
        let primary = table(&[0, 5, 63]);
        let run = evaluate(&primary, 0, false);
        assert_eq!(run.unit.sprites_found(), 3);
        assert!(run.sprite_zero);
        assert!(!run.overflow);
        assert_eq!(run.secondary[0..4], primary[0..4]);
        assert_eq!(run.secondary[4..8], primary[20..24]);
        assert_eq!(run.secondary[8..12], primary[252..256]);
        assert_eq!(run.unit.stage, SpriteStage::Idle);
    }

    #[test]
    fn eight_sprites_do_not_overflow_and_the_adjacent_ninth_does() {
        let eight: Vec<usize> = (0..8).collect();
        assert!(!evaluate(&table(&eight), 0, false).overflow);
        let nine: Vec<usize> = (0..9).collect();
        let run = evaluate(&table(&nine), 0, false);
        assert!(run.overflow);
        assert_eq!(run.unit.sprites_found(), 8);
    }

    #[test]
    fn the_overflow_scan_drifts_diagonally() {
        // Sprite 8 misses, so sprite 9 is tested by its tile byte. A ninth
        // sprite in slot 9 is therefore missed...
        let mut sprites: Vec<usize> = (0..8).collect();
        sprites.push(9);
        assert!(!evaluate(&table(&sprites), 0, false).overflow);
        // ...and a tile number that looks like a Y coordinate is a false hit.
        let mut primary = table(&(0..8).collect::<Vec<_>>());
        primary[9 * 4 + 1] = INSIDE;
        assert!(evaluate(&primary, 0, false).overflow);
    }

    #[test]
    fn sprites_below_the_starting_address_are_not_found() {
        let run = evaluate(&table(&[0, 1, 4]), 4 * 4, false);
        assert_eq!(run.unit.sprites_found(), 1);
        assert!(run.sprite_zero, "the first sprite tested acts as sprite 0");
    }

    #[test]
    fn a_full_secondary_oam_exposes_its_first_byte() {
        let run = evaluate(&table(&(0..8).collect::<Vec<_>>()), 0, false);
        assert_eq!(run.data, INSIDE);
    }

    #[test]
    fn fused_runs_match_single_steps() {
        let mut random = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            random.to_le_bytes()[0]
        };
        for round in 0..2_000 {
            let mut primary = [0; 256];
            for byte in &mut primary {
                let value = next();
                // Bias toward the line so full and overflowing lists occur.
                *byte = if round % 3 == 0 {
                    90 + value % 20
                } else {
                    value
                };
            }
            let start = if round % 2 == 0 { 0 } else { next() };
            let single = evaluate(&primary, start, false);
            let fused = evaluate(&primary, start, true);
            assert_eq!(fused.unit, single.unit, "round {round}");
            assert_eq!(fused.secondary, single.secondary, "round {round}");
            assert_eq!(fused.address, single.address, "round {round}");
            assert_eq!(fused.data, single.data, "round {round}");
            assert_eq!(fused.overflow, single.overflow, "round {round}");
            assert_eq!(fused.sprite_zero, single.sprite_zero, "round {round}");
        }
    }
}
