use crate::core::deck::Deck;
use crate::core::game::{DecisionPoint, Game, GameAction};
use chacha20::ChaCha12Rng;
use rand::SeedableRng;
use rand::prelude::{IndexedRandom, RngExt};
use std::collections::HashSet;

const RUNS: u64 = 50;
const MAX_STEPS: usize = 600;

#[derive(Default)]
struct Progress {
    plays: usize,
    discards: usize,
    rejections: usize,
}

#[test]
fn random_seeded_runs_keep_deck_hand_and_played_state_consistent() {
    let mut progress = Progress::default();
    for seed in 0..RUNS {
        let mut game = Game::new(seed);
        let mut rng = ChaCha12Rng::seed_from_u64(seed ^ 0x5eed);
        for _ in 0..MAX_STEPS {
            assert_deck_invariants(&game, seed);
            if !step(&mut game, &mut rng, &mut progress) {
                break;
            }
        }
        assert_deck_invariants(&game, seed);
    }
    assert!(progress.plays > 0, "runs must play hands");
    assert!(progress.discards > 0, "runs must discard cards");
}

fn step(game: &mut Game, rng: &mut ChaCha12Rng, progress: &mut Progress) -> bool {
    match game.next_step() {
        DecisionPoint::BlindSelection => {
            let kind = game.available_blind();
            game.apply_action(GameAction::SelectBlind(kind))
                .expect("the available blind can be selected");
            true
        }
        DecisionPoint::PlayingHand => play_or_discard(game, rng, progress),
        DecisionPoint::Shop => {
            game.apply_action(GameAction::LeaveShop)
                .expect("the shop can be left");
            true
        }
        DecisionPoint::PackSelection => {
            game.apply_action(GameAction::SkipPack)
                .expect("the pack can be skipped");
            true
        }
        DecisionPoint::ConsumableSelection | DecisionPoint::RunComplete => false,
    }
}

fn play_or_discard(game: &mut Game, rng: &mut ChaCha12Rng, progress: &mut Progress) -> bool {
    let occupied = game
        .hand()
        .iter()
        .enumerate()
        .filter(|(_, id)| **id != 0)
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    if occupied.is_empty() {
        return false;
    }

    for _ in 0..32 {
        let play = game.hands_remaining() > 0 && rng.random_range(0..10) < 7;
        let discard = !play && game.discards_remaining() > 0;
        if !play && !discard && game.hands_remaining() == 0 {
            return false;
        }
        let count = rng.random_range(1..=occupied.len().min(5));
        let positions = occupied
            .choose_multiple(rng, count)
            .copied()
            .collect::<Vec<_>>();
        let before = Snapshot::of(game);
        let action = if play {
            GameAction::PlayCards(positions)
        } else {
            GameAction::DiscardCards(positions)
        };
        match game.apply_action(action) {
            Ok(_) => {
                if play {
                    progress.plays += 1;
                } else {
                    progress.discards += 1;
                }
                return true;
            }
            Err(_) => {
                progress.rejections += 1;
                assert_eq!(
                    Snapshot::of(game),
                    before,
                    "a rejected action changed state"
                );
            }
        }
    }
    false
}

#[derive(Debug, PartialEq, Eq)]
struct Snapshot {
    hand: [u16; 32],
    pile: Vec<usize>,
    held: u128,
    played: u128,
}

impl Snapshot {
    fn of(game: &Game) -> Snapshot {
        let state = game.state();
        Snapshot {
            hand: state.hand,
            pile: state.deck.draw_order().iter().copied().collect(),
            held: state.deck.held_mask(),
            played: state.deck.played_this_ante_mask(),
        }
    }
}

fn slots_in(mask: u128) -> Vec<usize> {
    (0..128)
        .filter(|&slot| mask & (1u128 << slot) != 0)
        .collect()
}

fn assert_deck_invariants(game: &Game, seed: u64) {
    let state = game.state();
    let deck = &state.deck;
    let hand = &state.hand;
    let context = |message: &str| format!("seed {seed}: {message}");

    let pile = deck.draw_order().iter().copied().collect::<Vec<_>>();
    let pile_set = pile.iter().copied().collect::<HashSet<_>>();
    assert_eq!(
        pile_set.len(),
        pile.len(),
        "{}",
        context("pile repeats a copy")
    );
    for &slot in &pile {
        assert!(
            deck.is_owned(slot),
            "{}",
            context("pile holds a destroyed slot")
        );
    }

    let slots = deck.hand_slots(hand);
    let mapped = slots.iter().flatten().copied().collect::<Vec<_>>();
    let mapped_set = mapped.iter().copied().collect::<HashSet<_>>();
    assert_eq!(
        mapped_set.len(),
        mapped.len(),
        "{}",
        context("two hand positions share a copy")
    );
    assert_eq!(
        mapped.len(),
        Deck::hand_count(hand),
        "{}",
        context("a hand position has no copy")
    );
    for (index, slot) in slots.iter().enumerate() {
        match slot {
            Some(slot) => assert_eq!(
                deck.card(*slot).id(),
                hand[index],
                "{}",
                context("hand ID does not match its copy")
            ),
            None => assert_eq!(hand[index], 0, "{}", context("empty slot holds an ID")),
        }
    }

    let held = slots_in(deck.held_mask());
    assert_eq!(
        held.iter().copied().collect::<HashSet<_>>(),
        mapped_set,
        "{}",
        context("held copies do not match the hand")
    );
    for &slot in &held {
        assert!(deck.is_owned(slot), "{}", context("held slot is destroyed"));
        assert!(
            !pile_set.contains(&slot),
            "{}",
            context("held copy is in the pile")
        );
    }

    for slot in slots_in(deck.played_this_ante_mask()) {
        assert!(
            deck.is_owned(slot),
            "{}",
            context("played slot is destroyed")
        );
        assert!(
            !held.contains(&slot),
            "{}",
            context("played copy is still held")
        );
    }

    assert!(
        pile.len() + held.len() <= usize::from(deck.full_size()),
        "{}",
        context("pile and hand hold more copies than the deck owns")
    );
}
