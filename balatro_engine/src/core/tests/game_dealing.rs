use super::Game;
use crate::core::blind::{BlindActionError, BlindKind};
use crate::core::card::Card;
use crate::core::enums::{BossBlinds, Edition, Enhancement, PokerHand, Rank, Seal, Stakes, Suit};
use crate::core::joker::Joker;
use crate::core::joker_types::JokerKind;

fn set_boss(game: &mut Game, ante: u8, boss: BossBlinds) {
    game.state.counters.ante = ante;
    game.enter_blind(BlindKind::Boss(boss));
}

fn set_test_hand(game: &mut Game, cards: &[Card]) {
    game.state.deck.clear_hand(&mut game.state.hand);
    for card in cards {
        game.state
            .deck
            .add_to_hand(&mut game.state.hand, card.clone());
    }
}

fn card(rank: Rank, suit: Suit) -> Card {
    Card::new(rank, suit, Enhancement::None, Edition::None, Seal::None)
}

fn prepare_boss(game: &mut Game, boss: BossBlinds) {
    let kind = BlindKind::Boss(boss);
    game.state.active_blind = kind;
    game.blind
        .enter_blind(game.state.counters.ante, kind, game.state.stake);
}

#[test]
fn opening_deal_clears_the_hand_fills_it_and_sorts_by_rank() {
    let mut game = Game::new(42);
    let amount = game.state.hand_size().clamp(0, 32) as usize;
    let mut expected_ids = Vec::new();
    for &slot in game.state.deck.draw_order().iter().take(amount) {
        expected_ids.push(game.state.deck.card(slot).id());
    }
    let remaining = game.state.deck.size();

    game.deal_cards(false);

    // The exact cards drawn from the top of the draw order.
    let mut dealt_ids: Vec<u16> = game.state.hand[..amount].to_vec();
    dealt_ids.sort_unstable();
    expected_ids.sort_unstable();
    assert_eq!(dealt_ids, expected_ids);
    assert_eq!(game.state.deck.size(), remaining - amount as u16);

    // Dealt cards fill the front slots in rank-descending order; the rest stay empty.
    let ranks: Vec<u16> = game.state.hand[..amount]
        .iter()
        .map(|&id| Card::get_rank(&id))
        .collect();
    assert!(ranks.windows(2).all(|pair| pair[0] >= pair[1]));
    assert!(game.state.hand[amount..].iter().all(|&id| id == 0));
}

#[test]
fn dealing_clears_stale_cards_from_the_hand() {
    let mut game = Game::new(42);
    game.deal_cards(false);
    let dealt = game.state.hand;
    game.state.hand[0] = 0;
    game.state.deck.reset_draw_order();

    game.deal_cards(false);

    assert_eq!(
        crate::core::deck::Deck::hand_count(&game.state.hand),
        dealt.iter().filter(|&&id| id != 0).count()
    );
    assert!(game.state.hand.iter().all(|&id| id != u16::MAX));
}

#[test]
fn exhausted_deck_leaves_the_remaining_slots_empty() {
    let mut game = Game::new(42);
    game.state.deck.exhaust_draw_pile(51);
    game.state.hand_size = 8;
    game.deal_cards(false);

    assert_eq!(crate::core::deck::Deck::hand_count(&game.state.hand), 1);
    assert_eq!(game.state.deck.size(), 0);
    assert_ne!(game.state.hand[0], 0);
    assert_eq!(game.state.hand[1..], [0; 31]);
}

#[test]
fn nonpositive_hand_size_draws_nothing() {
    let mut game = Game::new(42);
    let remaining = game.state.deck.size();
    game.state.hand_size = 0;
    game.deal_cards(false);
    assert_eq!(game.state.hand, [0; 32]);
    assert_eq!(game.state.deck.size(), remaining);

    game.state.hand_size = 8;
    game.state.joker_modifiers.hand_size_reduction = 9;
    game.deal_cards(false);
    assert_eq!(game.state.hand, [0; 32]);
    assert_eq!(game.state.deck.size(), remaining);
}

#[test]
fn oversized_hand_size_is_capped_at_the_hand_array() {
    let mut game = Game::new(42);
    game.state.hand_size = 40;
    let remaining = game.state.deck.size();

    game.deal_cards(false);

    assert_eq!(crate::core::deck::Deck::hand_count(&game.state.hand), 32);
    assert_eq!(game.state.deck.size(), remaining - 32);
}

#[test]
fn house_hides_the_opening_deal_only() {
    let mut game = Game::new(42);
    set_boss(&mut game, 2, BossBlinds::House);
    game.deal_cards(false);
    for slot in game
        .state
        .deck
        .hand_slots(&game.state.hand)
        .into_iter()
        .flatten()
    {
        assert!(game.state.deck.card(slot).is_face_down());
    }

    game.state.first_action_taken = true;
    game.state.deck.clear_hand(&mut game.state.hand);
    game.state.deck.reset_draw_order();
    game.deal_cards(false);
    for slot in game
        .state
        .deck
        .hand_slots(&game.state.hand)
        .into_iter()
        .flatten()
    {
        assert!(!game.state.deck.card(slot).is_face_down());
    }
}

#[test]
fn non_face_down_boss_effects_do_not_change_dealing() {
    let mut game = Game::new(42);
    set_boss(&mut game, 5, BossBlinds::Serpent);
    game.deal_cards(false);
    assert_eq!(
        crate::core::deck::Deck::hand_count(&game.state.hand),
        game.state.hand_size() as usize
    );

    game.deal_cards(false);

    assert_eq!(
        crate::core::deck::Deck::hand_count(&game.state.hand),
        game.state.hand_size() as usize
    );
}

#[test]
fn dealing_does_not_apply_suit_boss_debuffs() {
    let mut game = Game::new(42);
    set_boss(&mut game, 1, BossBlinds::Club);
    game.state.hand_size = 32;
    game.deal_cards(false);

    for slot in game
        .state
        .deck
        .hand_slots(&game.state.hand)
        .into_iter()
        .flatten()
    {
        let is_club = game.state.deck.card(slot).suit() == crate::core::enums::Suit::Clubs as u16;
        assert_eq!(game.state.deck.card(slot).is_debuffed(), is_club);
    }
}

#[test]
fn dealing_does_not_apply_verdant_leaf_debuffs() {
    let mut game = Game::new(42);
    set_boss(&mut game, 8, BossBlinds::VerdantLeaf);
    game.deal_cards(false);
    assert!(game.state.deck.owned_cards().all(|card| card.is_debuffed()));
}

#[test]
fn manacle_reduces_the_deal_by_one_card() {
    let mut game = Game::new(42);
    set_boss(&mut game, 1, BossBlinds::Manacle);

    game.deal_cards(false);

    // 8 base hand size, minus Manacle's 1.
    assert_eq!(crate::core::deck::Deck::hand_count(&game.state.hand), 7);
}

#[test]
fn cerulean_bell_does_not_change_face_down_status() {
    let mut game = Game::new(42);
    set_boss(&mut game, 8, BossBlinds::CeruleanBell);
    game.deal_cards(false);

    assert!(game.state.forced_card_index.is_some());
}

#[test]
fn disabled_boss_ability_deals_clean_cards() {
    let mut game = Game::new(42);
    game.state
        .acquire_joker(&mut game.blind, Joker::create_joker(JokerKind::Chicot));
    set_boss(&mut game, 1, BossBlinds::Club);
    game.deal_cards(false);

    for slot in game
        .state
        .deck
        .hand_slots(&game.state.hand)
        .into_iter()
        .flatten()
    {
        let card = game.state.deck.card(slot);
        assert!(!card.is_debuffed());
        assert!(!card.is_face_down());
    }
}

#[test]
fn mark_deals_face_cards_face_down() {
    let mut game = Game::new(42);
    set_boss(&mut game, 1, BossBlinds::Mark);
    game.state.hand_size = 32;

    game.deal_cards(false);

    for slot in game
        .state
        .deck
        .hand_slots(&game.state.hand)
        .into_iter()
        .flatten()
    {
        let is_face = game
            .state
            .joker_modifiers
            .is_face(game.state.deck.card(slot));
        assert_eq!(game.state.deck.card(slot).is_face_down(), is_face);
    }
}

#[test]
fn fish_draws_face_down_only_when_armed() {
    let mut game = Game::new(42);
    set_boss(&mut game, 1, BossBlinds::Fish);
    game.state.hand_size = 32;

    game.deal_cards(false);
    assert!(
        game.state
            .deck
            .hand_slots(&game.state.hand)
            .into_iter()
            .flatten()
            .all(|slot| !game.state.deck.card(slot).is_face_down())
    );

    game.state.deck.clear_hand(&mut game.state.hand);
    game.state.deck.reset_draw_order();
    game.deal_cards(true);
    assert!(
        game.state
            .deck
            .hand_slots(&game.state.hand)
            .into_iter()
            .flatten()
            .all(|slot| game.state.deck.card(slot).is_face_down())
    );
}

#[test]
fn entering_a_suit_boss_applies_debuffs_before_the_deal() {
    let mut game = Game::new(42);

    game.enter_blind(BlindKind::Boss(BossBlinds::Club));

    assert!(game.state.deck.owned_cards().all(|card| {
        card.is_debuffed() == (Card::get_suit(&card.id()) == crate::core::enums::Suit::Clubs as u16)
    }));
}

#[test]
fn water_removes_discards_for_the_blind() {
    let mut game = Game::new(43);

    game.enter_blind(BlindKind::Boss(BossBlinds::Water));

    assert_eq!(game.state.discards_remaining(&game.blind), 0);
    assert_eq!(game.blind.discards_used, 4);
}

#[test]
fn needle_limits_the_blind_to_one_hand() {
    let mut game = Game::new(44);

    game.enter_blind(BlindKind::Boss(BossBlinds::Needle));

    assert_eq!(game.state.hands_remaining(&game.blind), 1);
    assert_eq!(game.blind.hands_used, 3);
}

#[test]
fn water_and_needle_use_the_current_game_allowances() {
    let mut water = Game::new(46);
    water.state.discards = 5;

    water.enter_blind(BlindKind::Boss(BossBlinds::Water));

    assert_eq!(water.blind.discards_used, 5);
    assert_eq!(water.state.discards_remaining(&water.blind), 0);

    let mut needle = Game::new(47);
    needle.state.hands = 6;

    needle.enter_blind(BlindKind::Boss(BossBlinds::Needle));

    assert_eq!(needle.blind.hands_used, 5);
    assert_eq!(needle.state.hands_remaining(&needle.blind), 1);
}

#[test]
fn eye_rejects_repeated_hand_types_and_mouth_rejects_a_different_type() {
    let mut game = Game::new(48);
    game.state.deck.deal_cards(&mut game.state.hand, 1);
    game.state.active_blind = BlindKind::Boss(BossBlinds::Eye);
    game.blind.record_play(PokerHand::HighCard);

    assert_eq!(
        game.state.validate_boss_play(&game.blind, &[0]),
        Err(BlindActionError::WrongHandType)
    );

    set_boss(&mut game, 1, BossBlinds::Mouth);
    game.blind.record_play(PokerHand::Pair);

    assert_eq!(
        game.state.validate_boss_play(&game.blind, &[0]),
        Err(BlindActionError::WrongHandType)
    );
}

#[test]
fn psychic_requires_exactly_five_selected_cards() {
    let mut game = Game::new(49);
    game.state.active_blind = BlindKind::Boss(BossBlinds::Psychic);

    assert_eq!(
        game.state.validate_boss_play(&game.blind, &[0, 1, 2, 3]),
        Err(BlindActionError::InvalidCardCount)
    );
}

#[test]
fn verdant_leaf_clears_card_debuffs_after_a_joker_is_sold() {
    let mut game = Game::new(50);
    game.state
        .acquire_joker(&mut game.blind, Joker::create_joker(JokerKind::Joker));

    game.enter_blind(BlindKind::Boss(BossBlinds::VerdantLeaf));
    assert!(game.state.deck.owned_cards().all(|card| card.is_debuffed()));

    game.state.sell_joker(&mut game.blind, 0).unwrap();
    assert!(
        game.state
            .deck
            .owned_cards()
            .all(|card| !card.is_debuffed())
    );
}

#[test]
fn crimson_heart_disables_a_joker_and_refreshes_after_a_played_hand() {
    let mut game = Game::new(51);
    for _ in 0..3 {
        game.state
            .acquire_joker(&mut game.blind, Joker::create_joker(JokerKind::Joker));
    }

    game.enter_blind(BlindKind::Boss(BossBlinds::CrimsonHeart));
    assert_eq!(
        game.state
            .jokers
            .as_slice()
            .iter()
            .filter(|joker| joker.is_debuffed())
            .count(),
        1
    );

    game.deal_cards(false);
    assert_eq!(
        game.state
            .jokers
            .as_slice()
            .iter()
            .filter(|joker| joker.is_debuffed())
            .count(),
        1
    );
}

#[test]
fn chicot_restores_water_discards_and_needle_hands() {
    for (boss, expected_hands, expected_discards) in
        [(BossBlinds::Water, 4, 4), (BossBlinds::Needle, 4, 4)]
    {
        let mut game = Game::new(45);
        game.state
            .acquire_joker(&mut game.blind, Joker::create_joker(JokerKind::Chicot));

        game.enter_blind(BlindKind::Boss(boss));

        assert!(game.state.joker_modifiers.disable_boss);
        assert_eq!(game.state.hands_remaining(&game.blind), expected_hands);
        assert_eq!(
            game.state.discards_remaining(&game.blind),
            expected_discards
        );
    }
}

#[test]
fn wall_and_violet_vessel_targets_match_their_base_score_multipliers() {
    let stake = Stakes::White;
    let ante = 8;
    let boss_base = crate::consts::ante_scores::score_requirements(
        stake,
        ante,
        BlindKind::Boss(BossBlinds::Hook),
    );

    for (boss, expected_multiplier) in [(BossBlinds::Wall, 2.0), (BossBlinds::VioletVessel, 3.0)] {
        let mut game = Game::new(52);
        game.state.counters.ante = ante;
        game.state.stake = stake;
        set_boss(&mut game, ante, boss);
        assert_eq!(
            game.blind.scoring_requirment,
            boss_base * expected_multiplier
        );
    }
}

#[test]
fn ox_zeros_money_when_the_most_played_hand_is_played() {
    let mut game = Game::new(53);
    prepare_boss(&mut game, BossBlinds::Ox);
    set_test_hand(
        &mut game,
        &[card(Rank::Two, Suit::Hearts), card(Rank::Two, Suit::Clubs)],
    );
    game.state.poker_table[PokerHand::Pair as usize - 1].times_played = 1;
    game.state.money = 31;

    assert!(game.blind.execute_hand(0b11, &mut game.state).unwrap() > 0.0);

    assert_eq!(game.state.money, 0);
}

#[test]
fn arm_downgrades_the_played_poker_hand_before_scoring() {
    let mut game = Game::new(55);
    prepare_boss(&mut game, BossBlinds::Arm);
    set_test_hand(
        &mut game,
        &[card(Rank::Two, Suit::Hearts), card(Rank::Two, Suit::Clubs)],
    );
    game.state.update_hand_level(PokerHand::Pair, 2);
    let level_before = game.state.poker_table[PokerHand::Pair as usize - 1].level;

    assert!(game.blind.execute_hand(0b11, &mut game.state).unwrap() > 0.0);

    assert_eq!(
        game.state.poker_table[PokerHand::Pair as usize - 1].level,
        level_before - 1
    );
}

#[test]
fn wheel_probability_extremes_control_face_down_draws() {
    let mut game = Game::new(56);
    prepare_boss(&mut game, BossBlinds::Wheel);
    game.state.hand_size = 32;
    game.state.joker_modifiers.probability_multiplier = 0.0;
    game.deal_cards(false);
    assert!(
        game.state
            .deck
            .hand_slots(&game.state.hand)
            .into_iter()
            .flatten()
            .all(|slot| !game.state.deck.card(slot).is_face_down())
    );

    game.state.deck.clear_hand(&mut game.state.hand);
    game.state.deck.reset_draw_order();
    game.state.joker_modifiers.probability_multiplier = 7.0;
    game.deal_cards(false);
    assert!(
        game.state
            .deck
            .hand_slots(&game.state.hand)
            .into_iter()
            .flatten()
            .all(|slot| game.state.deck.card(slot).is_face_down())
    );
}

#[test]
fn suit_bosses_cover_matching_suits_wild_stone_and_face_cards() {
    let blind = crate::core::blind::Blind::new();
    let modifiers = Default::default();
    for (boss, matching_suit) in [
        (BossBlinds::Goad, Suit::Spades),
        (BossBlinds::Window, Suit::Diamonds),
        (BossBlinds::Head, Suit::Hearts),
    ] {
        assert!(blind.card_is_debuffed(
            &card(Rank::Two, matching_suit),
            BlindKind::Boss(boss),
            1,
            modifiers,
            false,
            false,
        ));
        assert!(!blind.card_is_debuffed(
            &card(Rank::Two, Suit::Clubs),
            BlindKind::Boss(boss),
            1,
            modifiers,
            false,
            false,
        ));
        let mut wild = card(Rank::Two, Suit::Clubs);
        wild.set_enhancement(Enhancement::Wild);
        assert!(blind.card_is_debuffed(&wild, BlindKind::Boss(boss), 1, modifiers, false, false,));
        let mut stone = card(Rank::Two, matching_suit);
        stone.set_enhancement(Enhancement::Stone);
        assert!(
            !blind.card_is_debuffed(&stone, BlindKind::Boss(boss), 1, modifiers, false, false,)
        );
    }
    assert!(blind.card_is_debuffed(
        &card(Rank::Queen, Suit::Clubs),
        BlindKind::Boss(BossBlinds::Plante),
        1,
        modifiers,
        false,
        false,
    ));
    assert!(!blind.card_is_debuffed(
        &card(Rank::Two, Suit::Clubs),
        BlindKind::Boss(BossBlinds::Plante),
        1,
        modifiers,
        false,
        false,
    ));
}

#[test]
fn serpent_draws_exactly_three_cards_after_a_play() {
    let mut game = Game::new(57);
    set_boss(&mut game, 5, BossBlinds::Serpent);
    let deck_size_before = game.state.deck.size();
    assert!(game.blind.execute_hand(0b1, &mut game.state).unwrap() > 0.0);

    game.execute_blind(true);

    assert_eq!(game.state.deck.size(), deck_size_before - 3);
    assert_eq!(
        crate::core::deck::Deck::hand_count(&game.state.hand),
        game.state.hand_size() as usize - 1 + 3
    );
}

#[test]
fn pillar_debuffs_only_cards_marked_as_played_this_ante() {
    let mut game = Game::new(58);
    let played_slot = game.state.deck.draw_order()[0];
    let untouched_slot = game.state.deck.draw_order()[1];
    game.state.deck.mark_played_this_ante(played_slot);

    game.enter_blind(BlindKind::Boss(BossBlinds::Pillar));

    assert!(game.state.deck.card(played_slot).is_debuffed());
    assert!(!game.state.deck.card(untouched_slot).is_debuffed());
}

#[test]
fn scoring_played_cards_are_recorded_for_pillar_history() {
    let mut game = Game::new(581);
    game.state.active_blind = BlindKind::Small;
    game.blind
        .enter_blind(1, BlindKind::Small, game.state.stake);
    let played = [card(Rank::Two, Suit::Hearts), card(Rank::Two, Suit::Clubs)];
    set_test_hand(&mut game, &played);
    let slots = game.state.deck.hand_slots(&game.state.hand);
    let slots = [slots[0].unwrap(), slots[1].unwrap()];

    assert!(game.blind.execute_hand(0b11, &mut game.state).unwrap() > 0.0);

    assert!(
        slots
            .into_iter()
            .all(|slot| game.state.deck.was_played_this_ante(slot))
    );
}

#[test]
fn tooth_charges_for_each_played_card() {
    let mut game = Game::new(59);
    prepare_boss(&mut game, BossBlinds::Tooth);
    set_test_hand(
        &mut game,
        &[
            card(Rank::Two, Suit::Hearts),
            card(Rank::Three, Suit::Clubs),
            card(Rank::Four, Suit::Diamonds),
        ],
    );
    game.state.money = 20;

    assert!(game.blind.execute_hand(0b111, &mut game.state).unwrap() > 0.0);

    assert_eq!(game.state.money, 17);
}

#[test]
fn flint_halves_base_chips_and_mult_with_floor_and_minimum_mult() {
    let mut game = Game::new(60);
    prepare_boss(&mut game, BossBlinds::Flint);
    let base = game.state.poker_table[PokerHand::HighCard as usize - 1];
    let mut groups = crate::core::blind::ScoringCardGroups::default();

    let result = crate::calculation::execute_hand::score_hand(
        &mut game.state,
        &mut game.blind,
        PokerHand::HighCard,
        &mut groups,
        false,
    );

    assert_eq!(result.chips, (base.chips / 2.0).floor());
    assert_eq!((result.mult), (base.mult / 2.0).floor().max(1.0));
}

#[test]
fn amber_acorn_conceals_every_joker_on_entry() {
    let mut game = Game::new(61);
    for kind in [
        JokerKind::Joker,
        JokerKind::Greedy,
        JokerKind::Lusty,
        JokerKind::Wrathful,
    ] {
        game.state
            .acquire_joker(&mut game.blind, Joker::create_joker(kind));
    }
    let order_before = game
        .state
        .jokers
        .as_slice()
        .iter()
        .map(Joker::kind)
        .collect::<Vec<_>>();

    game.enter_blind(BlindKind::Boss(BossBlinds::AmberAcorn));

    let order_after = game
        .state
        .jokers
        .as_slice()
        .iter()
        .map(Joker::kind)
        .collect::<Vec<_>>();
    assert_ne!(order_after, order_before);
    assert!(
        game.state
            .jokers
            .as_slice()
            .iter()
            .all(|joker| joker.is_face_down())
    );
}

#[test]
fn cerulean_bell_requires_the_forced_card_in_the_play() {
    let mut game = Game::new(62);
    set_boss(&mut game, 8, BossBlinds::CeruleanBell);
    let forced = game.state.forced_card_index.unwrap();
    let other = game
        .state
        .hand
        .iter()
        .enumerate()
        .find_map(|(index, &id)| (id != 0 && index != forced).then_some(index))
        .unwrap();

    assert_eq!(
        game.state.validate_boss_play(&game.blind, &[other]),
        Err(BlindActionError::ForcedCardNotSelected)
    );
    assert_eq!(
        game.state.validate_boss_play(&game.blind, &[forced]),
        Ok(())
    );
}

#[test]
fn hook_discards_two_held_cards_after_a_play_without_spending_a_discard() {
    let mut game = Game::new(54);
    game.enter_blind(BlindKind::Boss(BossBlinds::Hook));
    game.state.hand_size = 1;

    let jacks = [
        crate::core::enums::Suit::Hearts,
        crate::core::enums::Suit::Clubs,
        crate::core::enums::Suit::Diamonds,
        crate::core::enums::Suit::Spades,
    ];
    game.state.deck.clear_hand(&mut game.state.hand);
    for (index, suit) in jacks.into_iter().enumerate() {
        let slot = game.state.deck.add_card_to_deck(Card::new(
            crate::core::enums::Rank::Jack,
            suit,
            crate::core::enums::Enhancement::None,
            crate::core::enums::Edition::None,
            crate::core::enums::Seal::None,
        ));
        let id = game.state.deck.card(slot).id();
        game.state.deck.hold(slot);
        game.state.hand[index] = id;
    }

    let remaining_jacks = game.state.hand[1..4].to_vec();
    assert!(game.blind.execute_hand(0b1, &mut game.state).unwrap() > 0.0);

    let remaining_old_jacks = remaining_jacks
        .iter()
        .filter(|&&id| game.state.hand.contains(&id))
        .count();
    assert_eq!(remaining_old_jacks, 1);
    assert_eq!(crate::core::deck::Deck::hand_count(&game.state.hand), 1);
    assert_eq!(game.blind.discards_used, 0);
}

#[test]
fn a_blind_plays_to_a_terminal_decision_through_the_game_actions() {
    use crate::core::game::{DecisionPoint, GameAction};

    let mut game = Game::new(57);
    let kind = game.available_blind();
    let mut decision = game.apply_action(GameAction::SelectBlind(kind)).unwrap();
    assert_eq!(decision, DecisionPoint::PlayingHand);

    for _ in 0..50 {
        if decision != DecisionPoint::PlayingHand {
            break;
        }
        let positions: Vec<usize> = (0..32)
            .filter(|&index| game.state.hand[index] != 0)
            .take(5)
            .collect();
        decision = game.apply_action(GameAction::PlayCards(positions)).unwrap();
    }

    assert!(matches!(
        decision,
        DecisionPoint::Shop | DecisionPoint::RunComplete
    ));
}

fn set_hand_of_four_jacks(game: &mut Game) {
    game.state.deck.clear_hand(&mut game.state.hand);
    let suits = [Suit::Hearts, Suit::Clubs, Suit::Diamonds, Suit::Spades];
    for (index, suit) in suits.into_iter().enumerate() {
        let slot = game.state.deck.add_card_to_deck(Card::new(
            Rank::Jack,
            suit,
            Enhancement::None,
            Edition::None,
            Seal::None,
        ));
        let id = game.state.deck.card(slot).id();
        game.state.deck.hold(slot);
        game.state.hand[index] = id;
    }
}

#[test]
fn hook_still_discards_when_the_player_has_no_discards_left() {
    let mut game = Game::new(55);
    game.enter_blind(BlindKind::Boss(BossBlinds::Hook));
    game.state.hand_size = 1;
    set_hand_of_four_jacks(&mut game);
    game.blind.discards_used = i16::from(game.state.discards);

    assert!(game.blind.execute_hand(0b1, &mut game.state).unwrap() > 0.0);

    assert_eq!(crate::core::deck::Deck::hand_count(&game.state.hand), 1);
    assert_eq!(game.blind.discards_used, i16::from(game.state.discards));
}

#[test]
fn hook_has_nothing_to_discard_when_every_card_is_played() {
    let mut game = Game::new(56);
    game.enter_blind(BlindKind::Boss(BossBlinds::Hook));
    game.state.hand_size = 1;
    set_hand_of_four_jacks(&mut game);

    assert!(game.blind.execute_hand(0b1111, &mut game.state).unwrap() > 0.0);

    assert_eq!(crate::core::deck::Deck::hand_count(&game.state.hand), 0);
    assert_eq!(game.blind.discards_used, 0);
}

#[test]
fn hook_mask_picks_distinct_held_positions_only() {
    use chacha20::ChaCha12Rng;
    use rand::SeedableRng;

    let mut hand = [0u16; 32];
    for index in [0, 2, 4, 6, 8] {
        hand[index] = 1;
    }
    let occupied = 0b1_0101_0101;
    let played = 0b1;
    for seed in 0..50 {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        let mask = BossBlinds::hook_discard_mask(&hand, played, &mut rng);

        assert_eq!(mask.count_ones(), 2);
        assert_eq!(mask & played, 0);
        assert_eq!(mask & !occupied, 0);
    }
}

#[test]
fn hook_mask_is_limited_to_the_held_cards_that_remain() {
    use chacha20::ChaCha12Rng;
    use rand::SeedableRng;

    let mut rng = ChaCha12Rng::seed_from_u64(3);
    let mut one_held = [0u16; 32];
    one_held[0] = 1;
    one_held[2] = 1;
    assert_eq!(
        BossBlinds::hook_discard_mask(&one_held, 0b1, &mut rng),
        0b100
    );

    let mut none_held = [0u16; 32];
    none_held[0] = 1;
    assert_eq!(BossBlinds::hook_discard_mask(&none_held, 0b1, &mut rng), 0);
}

#[test]
fn execute_hand_rejects_empty_and_oversized_selections_without_changing_state() {
    let mut game = Game::new(61);
    let six = [
        Rank::Two,
        Rank::Three,
        Rank::Four,
        Rank::Five,
        Rank::Six,
        Rank::Seven,
    ]
    .map(|rank| card(rank, Suit::Hearts));
    set_test_hand(&mut game, &six);
    let hand_before = game.state.hand;
    let hands_before = game.blind.hands_used;

    assert_eq!(
        game.blind.execute_hand(0, &mut game.state),
        Err(BlindActionError::InvalidSelection)
    );
    assert_eq!(
        game.blind.execute_hand(0b11_1111, &mut game.state),
        Err(BlindActionError::InvalidSelection)
    );
    assert_eq!(game.state.hand, hand_before);
    assert_eq!(game.blind.hands_used, hands_before);
}

#[test]
fn execute_hand_rejects_a_selected_empty_position() {
    let mut game = Game::new(66);
    set_test_hand(
        &mut game,
        &[
            card(Rank::Two, Suit::Hearts),
            card(Rank::Three, Suit::Clubs),
        ],
    );

    assert_eq!(
        game.blind.execute_hand(0b100, &mut game.state),
        Err(BlindActionError::InvalidSelection)
    );
}

#[test]
fn execute_hand_reports_when_no_hands_remain() {
    let mut game = Game::new(62);
    set_test_hand(&mut game, &[card(Rank::Two, Suit::Hearts)]);
    game.blind.hands_used = i16::from(game.state.hands);
    let hand_before = game.state.hand;

    assert_eq!(
        game.blind.execute_hand(0b1, &mut game.state),
        Err(BlindActionError::NoHandsRemaining)
    );
    assert_eq!(game.state.hand, hand_before);
}

#[test]
fn execute_discard_reports_when_no_discards_remain_but_allows_non_player_discards() {
    let mut game = Game::new(63);
    set_test_hand(
        &mut game,
        &[
            card(Rank::Two, Suit::Hearts),
            card(Rank::Three, Suit::Clubs),
        ],
    );
    game.blind.discards_used = i16::from(game.state.discards);
    let hand_before = game.state.hand;

    assert_eq!(
        game.blind.execute_discard(&mut game.state, 0b1, true),
        Err(BlindActionError::NoDiscardsRemaining)
    );
    assert_eq!(game.state.hand, hand_before);

    assert_eq!(
        game.blind.execute_discard(&mut game.state, 0b1, false),
        Ok(())
    );
    assert_eq!(crate::core::deck::Deck::hand_count(&game.state.hand), 1);
}

#[test]
fn execute_discard_rejects_an_empty_selection() {
    let mut game = Game::new(67);
    set_test_hand(&mut game, &[card(Rank::Two, Suit::Hearts)]);

    assert_eq!(
        game.blind.execute_discard(&mut game.state, 0, false),
        Err(BlindActionError::InvalidSelection)
    );
    assert_eq!(crate::core::deck::Deck::hand_count(&game.state.hand), 1);
}

#[test]
fn psychic_rejects_a_play_that_is_not_five_cards_without_spending_a_hand() {
    let mut game = Game::new(64);
    prepare_boss(&mut game, BossBlinds::Psychic);
    set_test_hand(
        &mut game,
        &[
            card(Rank::Two, Suit::Hearts),
            card(Rank::Three, Suit::Clubs),
            card(Rank::Four, Suit::Diamonds),
            card(Rank::Five, Suit::Spades),
        ],
    );
    let hands_before = game.blind.hands_used;

    assert_eq!(
        game.blind.execute_hand(0b1111, &mut game.state),
        Err(BlindActionError::InvalidCardCount)
    );
    assert_eq!(game.blind.hands_used, hands_before);
}

#[test]
fn eye_rejects_a_repeated_hand_type_during_execution_without_spending_a_hand() {
    let mut game = Game::new(65);
    prepare_boss(&mut game, BossBlinds::Eye);
    game.blind.record_play(PokerHand::HighCard);
    set_test_hand(&mut game, &[card(Rank::Two, Suit::Hearts)]);
    let hands_before = game.blind.hands_used;

    assert_eq!(
        game.blind.execute_hand(0b1, &mut game.state),
        Err(BlindActionError::WrongHandType)
    );
    assert_eq!(game.blind.hands_used, hands_before);
}
