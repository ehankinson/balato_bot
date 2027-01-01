use crate::core::deck::Deck;
use crate::core::enums::Decks;
use chacha20::ChaCha12Rng;
use rand::SeedableRng;

fn deck() -> Deck {
    Deck::new(Decks::Red, &mut ChaCha12Rng::seed_from_u64(42))
}

#[test]
fn full_deal_fills_and_sorts_the_packed_hand() {
    let mut deck = deck();
    let mut hand = [0; 32];
    let dealt = deck.deal_cards(&mut hand, 8);
    assert_eq!(dealt, 8);
    assert_eq!(Deck::hand_count(&hand), 8);
    let ranks = hand[..8].iter().map(crate::core::card::Card::get_rank);
    assert!(ranks.clone().zip(ranks.skip(1)).all(|(a, b)| a >= b));
    assert_eq!(deck.size(), 44);
}

#[test]
fn refill_keeps_retained_positions_and_only_fills_requested_empty_slots() {
    let mut deck = deck();
    let mut hand = [0; 32];
    deck.deal_cards(&mut hand, 8);
    let retained = hand[1];
    hand[0] = 0;
    hand[3] = 0;
    let remaining = deck.size();
    let positions = deck.draw_into_empty(&mut hand, 1);
    assert_eq!(positions.len(), 1);
    assert_eq!(positions[0], 0);
    assert_eq!(hand[1], retained);
    assert_eq!(hand[3], 0);
    assert_eq!(deck.size(), remaining - 1);
}

#[test]
fn exhausted_deck_leaves_remaining_packed_slots_empty() {
    let mut deck = deck();
    let mut hand = [0; 32];
    deck.exhaust_draw_pile(51);
    assert_eq!(deck.deal_cards(&mut hand, 32), 1);
    assert_eq!(Deck::hand_count(&hand), 1);
    assert_eq!(deck.size(), 0);
}
