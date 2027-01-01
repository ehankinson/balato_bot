use super::{GameState, HAND_UPGRADES, new_poker_table};
use crate::core::enums::PokerHand;

#[test]
fn table_starts_with_the_correct_hand_data() {
    let table = new_poker_table();
    for (hand, chips, mult) in [
        (PokerHand::HighCard, 5.0, 1.0),
        (PokerHand::Pair, 10.0, 2.0),
        (PokerHand::TwoPair, 20.0, 2.0),
        (PokerHand::ThreeOfAKind, 30.0, 3.0),
        (PokerHand::Straight, 30.0, 4.0),
        (PokerHand::Flush, 35.0, 4.0),
        (PokerHand::FullHouse, 40.0, 4.0),
        (PokerHand::FourOfAKind, 60.0, 7.0),
        (PokerHand::StraightFlush, 100.0, 8.0),
        (PokerHand::FiveOfAKind, 120.0, 12.0),
        (PokerHand::FlushHouse, 140.0, 14.0),
        (PokerHand::FlushFive, 160.0, 16.0),
    ] {
        let data = table[hand as usize - 1];
        assert_eq!(data.hand_type, hand);
        assert_eq!(data.priority, hand as u8);
        assert_eq!((data.chips, data.mult), (chips, mult));
        assert_eq!((data.level, data.times_played), (1, 0));
    }
}

#[test]
fn each_game_owns_its_poker_table() {
    let mut first = GameState::new(42);
    let second = GameState::new(42);
    first.update_hand_level(PokerHand::Pair, 1);
    first.poker_table[PokerHand::Pair as usize - 1].times_played = 3;

    assert_ne!(first.poker_table, second.poker_table);
    assert_eq!(second.poker_table, new_poker_table());
}

#[test]
fn most_played_uses_counts_and_stored_priority() {
    let mut game = GameState::new(42);
    assert_eq!(game.most_played_hand(), PokerHand::HighCard);
    let pair = PokerHand::Pair as usize - 1;
    let five = PokerHand::FiveOfAKind as usize - 1;

    game.poker_table[pair].times_played = 4;
    assert_eq!(game.most_played_hand(), PokerHand::Pair);
    game.poker_table[five].times_played = 4;
    assert_eq!(game.most_played_hand(), PokerHand::FiveOfAKind);

    game.poker_table[pair].priority = 20;
    assert_eq!(game.most_played_hand(), PokerHand::Pair);
    game.poker_table[five].times_played = 5;
    assert_eq!(game.most_played_hand(), PokerHand::FiveOfAKind);
}

#[test]
fn hand_levels_change_the_table_and_stop_at_level_one() {
    let mut game = GameState::new(42);
    let index = PokerHand::Pair as usize - 1;
    game.poker_table[index].times_played = 7;
    let before = game.poker_table;

    game.update_hand_level(PokerHand::Pair, -1);
    assert_eq!(game.poker_table, before);
    game.update_hand_level(PokerHand::Pair, 1);
    assert_eq!(
        (
            game.poker_table[index].chips,
            game.poker_table[index].mult,
            game.poker_table[index].level
        ),
        (25.0, 3.0, 2),
    );
    game.update_hand_level(PokerHand::Pair, -1);
    assert_eq!(game.poker_table, before);
}

#[test]
fn upgrading_all_hands_preserves_counts_and_other_row_information() {
    let mut game = GameState::new(42);
    for data in &mut game.poker_table {
        data.times_played = data.priority as u32;
    }
    let before = game.poker_table;

    for hand in game.poker_table.map(|data| data.hand_type) {
        game.update_hand_level(hand, 1);
    }

    for original in before {
        let data = game.poker_table[original.hand_type as usize - 1];
        let (chips, mult) = HAND_UPGRADES[original.hand_type as usize - 1];
        assert_eq!(
            (data.chips, data.mult),
            (original.chips + chips, original.mult + mult)
        );
        assert_eq!(data.level, 2);
        assert_eq!(data.times_played, original.times_played);
        assert_eq!(data.priority, original.priority);
        game.update_hand_level(data.hand_type, -1);
    }
    assert_eq!(game.poker_table, before);
}

#[test]
fn multiple_levels_apply_only_the_change_allowed_by_the_level_floor() {
    let mut game = GameState::new(42);
    let index = PokerHand::Pair as usize - 1;
    let before = game.poker_table;

    game.update_hand_level(PokerHand::Pair, 3);
    let pair = game.poker_table[index];
    assert_eq!((pair.level, pair.chips, pair.mult), (4, 55.0, 5.0));
    game.update_hand_level(PokerHand::Pair, -10);
    assert_eq!(game.poker_table, before);
    game.update_hand_level(PokerHand::Pair, 0);
    assert_eq!(game.poker_table, before);
}

#[test]
fn level_limits_keep_the_level_and_scoring_values_in_sync() {
    let mut game = GameState::new(42);
    let before = game.poker_table;

    game.update_hand_level(PokerHand::Pair, i32::MAX);
    assert_eq!(
        game.poker_table[PokerHand::Pair as usize - 1].level,
        u16::MAX
    );
    let capped = game.poker_table;
    game.update_hand_level(PokerHand::Pair, 1);
    assert_eq!(game.poker_table, capped);
    game.update_hand_level(PokerHand::Pair, i32::MIN);
    assert_eq!(game.poker_table, before);
}

#[test]
fn hand_upgrade_amounts_match_each_hand_type() {
    for (hand, expected) in [
        (PokerHand::HighCard, (10.0, 1.0)),
        (PokerHand::Pair, (15.0, 1.0)),
        (PokerHand::TwoPair, (20.0, 1.0)),
        (PokerHand::ThreeOfAKind, (20.0, 2.0)),
        (PokerHand::Straight, (30.0, 3.0)),
        (PokerHand::Flush, (15.0, 2.0)),
        (PokerHand::FullHouse, (25.0, 2.0)),
        (PokerHand::FourOfAKind, (30.0, 3.0)),
        (PokerHand::StraightFlush, (40.0, 4.0)),
        (PokerHand::FiveOfAKind, (35.0, 3.0)),
        (PokerHand::FlushHouse, (40.0, 4.0)),
        (PokerHand::FlushFive, (50.0, 3.0)),
    ] {
        assert_eq!(HAND_UPGRADES[hand as usize - 1], expected);
    }
}
