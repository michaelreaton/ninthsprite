//! Plays the bundled game, Eight Is a Crowd, which leans on parts of the
//! console that ordinary games avoid: the eight-sprite limit, the overflow
//! flag, register writes in the middle of the picture, and memory that
//! survives the reset button.

use std::collections::HashMap;
use std::path::PathBuf;

use nes_cartridge::sha256::sha256;
use nes_core::{FrameInput, NesMachine, Replay};

const INSTRUCTIONS: u64 = 2_000_000;
const PLAY: u8 = 1;
const PAUSE: u8 = 2;
const OVER: u8 = 3;

struct Game {
    machine: NesMachine,
    labels: HashMap<String, usize>,
    inputs: Vec<FrameInput>,
    frame: usize,
}

impl Game {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let rom_path = root.join("game/eight-is-a-crowd.nes");
        let rom = std::fs::read(&rom_path).expect("bundled game");
        let movie = std::fs::read(root.join("docs/examples/eight-is-a-crowd.nesreplay"))
            .expect("bundled movie");
        let replay = Replay::decode(&movie).expect("valid movie");
        assert_eq!(replay.header.rom_sha256, sha256(&rom), "movie and game");
        let labels = std::fs::read_to_string(root.join("game/eight-is-a-crowd.lbl"))
            .expect("bundled labels")
            .lines()
            .filter_map(|line| {
                let mut words = line.split_whitespace().skip(1);
                let address = usize::from_str_radix(words.next()?, 16).ok()?;
                Some((words.next()?.trim_start_matches('.').to_owned(), address))
            })
            .collect();
        let mut machine = NesMachine::from_file(&rom_path).expect("bundled game loads");
        machine.reset_pristine();
        Self {
            machine,
            labels,
            inputs: replay.inputs,
            frame: 0,
        }
    }

    fn get(&self, name: &str) -> u8 {
        self.machine.state.ram[self.labels[name]]
    }

    fn set(&mut self, name: &str, value: u8) {
        let address = self.labels[name];
        self.machine.state.ram[address] = value;
    }

    fn run(&mut self, input: FrameInput) {
        self.machine
            .run_frame(input, INSTRUCTIONS)
            .expect("the game keeps running");
    }

    /// Play the movie until `done` holds.
    fn play_until(&mut self, what: &str, done: impl Fn(&Self) -> bool) {
        while !done(self) {
            let input = *self
                .inputs
                .get(self.frame)
                .unwrap_or_else(|| panic!("movie ended before: {what}"));
            self.run(input);
            self.frame += 1;
        }
    }

    fn picture(&self) -> Vec<u8> {
        self.machine.frame_buffer.as_pixels().to_vec()
    }

    /// Whether moving the player sideways changes the next picture.
    fn player_is_drawn(&self) -> bool {
        let picture_with_player_at = |x: u8| {
            let mut game = Self {
                machine: self.machine.clone(),
                labels: self.labels.clone(),
                inputs: Vec::new(),
                frame: 0,
            };
            // The game writes this frame's sprites before it is shown, so the
            // second picture is the first with the player in the new place.
            game.set("you_x", x);
            game.run(FrameInput::new(0, 0));
            game.set("you_x", x);
            game.run(FrameInput::new(0, 0));
            game.picture()
        };
        picture_with_player_at(60) != picture_with_player_at(190)
    }
}

#[test]
fn the_ninth_sprite_vanishes_when_eight_friends_share_the_wire() {
    let mut game = Game::new();
    game.play_until("the game starts", |game| game.get("state") == PLAY);
    assert_eq!(game.get("hidden"), 0);
    assert!(game.player_is_drawn());

    game.play_until("the player is hidden", |game| {
        game.get("hidden") != 0 && game.get("you_safe") == 0
    });
    assert!(!game.player_is_drawn());
}

#[test]
fn the_example_movie_finds_all_81_seeds() {
    let mut game = Game::new();
    game.play_until("the last night ends", |game| game.get("state") == OVER);
    assert_eq!(game.get("total"), 81);
    assert_eq!(game.get("lives"), 2);
}

#[test]
fn the_light_takes_a_life_when_nobody_hides_you() {
    let mut game = Game::new();
    game.play_until("the game starts", |game| game.get("state") == PLAY);
    for _ in 0..600 {
        if game.get("state") == PAUSE {
            break;
        }
        game.run(FrameInput::new(0, 0));
    }
    assert_eq!(game.get("lives"), 2);
}

#[test]
fn the_best_score_survives_the_reset_button_but_not_the_power_switch() {
    let mut game = Game::new();
    game.play_until("a game is over", |game| game.get("state") == OVER);
    let best = |game: &Game| game.machine.state.ram[0x07F4];
    assert_eq!(best(&game), 81);

    game.machine.soft_reset();
    for _ in 0..10 {
        game.run(FrameInput::new(0, 0));
    }
    assert_eq!(best(&game), 81);
    assert_ne!(game.get("show_best"), 0);

    game.machine.reset_pristine();
    for _ in 0..10 {
        game.run(FrameInput::new(0, 0));
    }
    assert_eq!(best(&game), 0);
    assert_eq!(game.get("show_best"), 0);
}

#[test]
fn the_searchlight_changes_the_tint_between_scanlines() {
    let mut game = Game::new();
    for _ in 0..120 {
        game.run(FrameInput::new(0, 0));
    }
    let emphasis = &game.machine.frame_buffer.line_emphasis;
    let tinted = emphasis[32..160]
        .iter()
        .filter(|value| **value != 0)
        .count();
    let lit = 128 - tinted;
    assert!((20..=32).contains(&lit), "{lit} lit lines");
}
