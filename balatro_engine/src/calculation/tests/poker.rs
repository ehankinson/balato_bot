use crate::calculation::poker::{PokerHandResult, analyze_poker_hand};
use crate::core::blind::ScoringCardGroups;
use crate::core::card::Card;
use crate::core::enums::{Edition, Enhancement, PokerHand, Rank, Seal, Suit};
use crate::core::joker_types::JokerModifiers;

fn card(rank: Rank, suit: Suit) -> Card {
    Card::new(rank, suit, Enhancement::None, Edition::None, Seal::None)
}

fn card_ids(cards: &[Card]) -> Vec<u16> {
    cards.iter().map(Card::id).collect()
}

fn detect(ids: &[u16], modifiers: JokerModifiers) -> PokerHandResult {
    let mut hand = [0u16; 32];
    hand[..ids.len()].copy_from_slice(ids);
    analyze_poker_hand(((1u64 << ids.len()) - 1) as u32, &hand, modifiers)
}

#[test]
#[should_panic(expected = "select one to five cards")]
fn empty_cards_have_no_poker_hand() {
    analyze_poker_hand(0, &[0; 32], Default::default());
}

#[test]
fn naive_poker_hand_detection_covers_common_hands() {
    let pair = [card(Rank::Two, Suit::Spades), card(Rank::Two, Suit::Hearts)];
    assert_eq!(
        detect(&card_ids(&pair), Default::default()).hand,
        PokerHand::Pair
    );
    let straight_flush = [
        card(Rank::Two, Suit::Spades),
        card(Rank::Three, Suit::Spades),
        card(Rank::Four, Suit::Spades),
        card(Rank::Five, Suit::Spades),
        card(Rank::Six, Suit::Spades),
    ];
    assert_eq!(
        detect(&card_ids(&straight_flush), Default::default()).hand,
        PokerHand::StraightFlush
    );
}

#[test]
fn naive_detection_handles_ace_low_straights() {
    let cards = [
        card(Rank::Ace, Suit::Spades),
        card(Rank::Two, Suit::Hearts),
        card(Rank::Three, Suit::Clubs),
        card(Rank::Four, Suit::Diamonds),
        card(Rank::Five, Suit::Spades),
    ];
    assert_eq!(
        detect(&card_ids(&cards), Default::default()).hand,
        PokerHand::Straight
    );
}

#[test]
fn result_identifies_only_the_cards_that_score_the_hand() {
    let cards = [
        card(Rank::Two, Suit::Spades),
        card(Rank::Five, Suit::Hearts),
        card(Rank::Ace, Suit::Clubs),
        card(Rank::Nine, Suit::Diamonds),
        card(Rank::Seven, Suit::Hearts),
    ];

    let result = detect(&card_ids(&cards), Default::default());

    assert_eq!(result.hand, PokerHand::HighCard);
    assert_eq!(result.scoring_indices().collect::<Vec<_>>(), vec![2]);
}

#[test]
fn scoring_data_preserves_card_ids_and_source_order() {
    let ids = [11_u16, 22_u16];
    let mut hand = [0; 32];
    hand[..2].copy_from_slice(&ids);
    let data = ScoringCardGroups::from_hand(0, 0b11, &hand);
    assert_eq!(data.non_scoring_played_cards, 0b11);
}

#[test]
fn hand_priority_prefers_the_requested_higher_hand() {
    let flush_five = vec![card(Rank::Ace, Suit::Spades); 5];
    assert_eq!(
        detect(&card_ids(&flush_five), Default::default()).hand,
        PokerHand::FlushFive
    );

    let flush_house = [
        card(Rank::Ace, Suit::Spades),
        card(Rank::Ace, Suit::Spades),
        card(Rank::Ace, Suit::Spades),
        card(Rank::King, Suit::Spades),
        card(Rank::King, Suit::Spades),
    ];
    assert_eq!(
        detect(&card_ids(&flush_house), Default::default()).hand,
        PokerHand::FlushHouse
    );

    let five_of_a_kind = [
        card(Rank::Ace, Suit::Spades),
        card(Rank::Ace, Suit::Hearts),
        card(Rank::Ace, Suit::Diamonds),
        card(Rank::Ace, Suit::Clubs),
        card(Rank::Ace, Suit::Spades),
    ];
    assert_eq!(
        detect(&card_ids(&five_of_a_kind), Default::default()).hand,
        PokerHand::FiveOfAKind
    );
}

#[test]
fn wild_cards_count_as_every_suit_for_flushes() {
    let cards = [
        card(Rank::Two, Suit::Spades),
        card(Rank::Three, Suit::Spades),
        card(Rank::Four, Suit::Spades),
        card(Rank::Five, Suit::Spades),
        Card::new(
            Rank::Six,
            Suit::Hearts,
            Enhancement::Wild,
            Edition::None,
            Seal::None,
        ),
    ];

    assert_eq!(
        detect(&card_ids(&cards), Default::default()).hand,
        PokerHand::StraightFlush
    );
}

#[test]
fn scoring_mask_keeps_original_positions_and_duplicate_occurrences() {
    let mut hand = [0u16; 32];
    let king = card(Rank::King, Suit::Hearts).id();
    hand[0] = king; // Identical, but not selected.
    hand[12] = king;
    hand[31] = king;
    let selected = (1u32 << 12) | (1u32 << 31);
    let result = analyze_poker_hand(selected, &hand, Default::default());
    assert_eq!(result.hand, PokerHand::Pair);
    assert_eq!(result.scoring_mask, selected);
    assert_eq!(result.scoring_indices().collect::<Vec<_>>(), [12, 31]);
    assert_eq!(result.scoring_count(), 2);
    assert!(!result.is_scoring(0));
    assert!(!result.is_scoring(32));
}

#[test]
fn card_groups_partition_only_occupied_slots() {
    let mut hand = [0u16; 32];
    hand[0] = card(Rank::Ace, Suit::Spades).id();
    hand[5] = card(Rank::Two, Suit::Hearts).id();
    hand[12] = Card::new(
        Rank::King,
        Suit::Clubs,
        Enhancement::Steel,
        Edition::None,
        Seal::None,
    )
    .id();
    hand[31] = card(Rank::Queen, Suit::Diamonds).id();
    let groups = ScoringCardGroups::from_hand(1, 1 | (1u32 << 5), &hand);
    assert_eq!(groups.scoring_played_cards, 1);
    assert_eq!(groups.non_scoring_played_cards, 1u32 << 5);
    assert_eq!(groups.scoring_held_cards, 1u32 << 12);
    assert_eq!(groups.non_scoring_held_cards, 1u32 << 31);
    assert_eq!(groups.played() & groups.held(), 0);
}

#[test]
#[should_panic(expected = "selected an empty hand slot")]
fn selecting_an_empty_slot_is_rejected() {
    analyze_poker_hand(1u32 << 31, &[0; 32], Default::default());
}

#[test]
#[should_panic(expected = "select one to five cards")]
fn selecting_more_than_five_cards_is_rejected() {
    analyze_poker_hand(
        0b11_1111,
        &[card(Rank::Two, Suit::Hearts).id(); 32],
        Default::default(),
    );
}
