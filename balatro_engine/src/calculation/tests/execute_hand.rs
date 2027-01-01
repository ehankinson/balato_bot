use crate::calculation::execute_hand::{ScoreResult, score_hand as score_hand_inner};
use crate::calculation::poker::analyze_poker_hand;
use crate::core::blind::{Blind, ScoringCardGroups};
use crate::core::card::Card;
use crate::core::enums::{Consumable, Edition, Enhancement, Rank, Seal, Suit};
use crate::core::game_state::GameState;
use crate::core::joker::Joker;
use crate::core::joker_types::{JokerEdition, JokerKind};

fn acquire_joker(state: &mut GameState, joker: Joker) {
    state.acquire_joker(&mut Blind::new(), joker);
}

fn score_hand(
    state: &mut GameState,
    hand_type: crate::core::enums::PokerHand,
    hand: &mut [u16; 32],
    groups: &mut ScoringCardGroups,
    boss_ability_triggered: bool,
) -> ScoreResult {
    let mut blind = Blind::new();
    let previous_hand = state.hand;
    state.hand = *hand;
    let result = score_hand_inner(state, &mut blind, hand_type, groups, boss_ability_triggered);
    *hand = state.hand;
    state.hand = previous_hand;
    result
}

fn card(rank: Rank, suit: Suit) -> Card {
    Card::new(rank, suit, Enhancement::None, Edition::None, Seal::None)
}

fn place(state: &mut GameState, hand: &mut [u16; 32], index: usize, card: Card) {
    let slot = state.deck.add_card_to_deck(card);
    state.deck.hold(slot);
    hand[index] = state.deck.card(slot).id();
}

fn score_fixture_with_blind(
    state: &mut GameState,
    blind: &mut Blind,
    played: &[Card],
    held: &[Card],
) -> ScoreResult {
    let mut hand = [0u16; 32];
    let matching = state
        .deck
        .card_slots()
        .filter(|(_, owned)| {
            played
                .iter()
                .chain(held)
                .any(|card| card.id() == owned.id())
        })
        .map(|(slot, _)| slot)
        .collect::<Vec<_>>();
    for slot in matching {
        state.deck.remove_card_from_deck(slot);
    }
    for (target, card) in hand.iter_mut().zip(played.iter().chain(held)) {
        let id = card.id();
        let slot = state.deck.add_card_to_deck(card.clone());
        state.deck.hold(slot);
        *target = id;
    }
    let selected = ((1u64 << played.len()) - 1) as u32;
    let ids = hand;
    let detected = analyze_poker_hand(selected, &ids, state.joker_modifiers);
    let mut groups = ScoringCardGroups::from_hand(detected.scoring_mask, selected, &ids);
    let previous_hand = state.hand;
    state.hand = hand;
    let result = score_hand_inner(state, blind, detected.hand, &mut groups, false);
    state.hand = previous_hand;
    state.deck.clear_hand(&mut hand);
    result
}

fn score_fixture(state: &mut GameState, played: &[Card], held: &[Card]) -> ScoreResult {
    score_fixture_with_blind(state, &mut Blind::new(), played, held)
}

fn score_scenario(played: &[Card], held: &[Card], jokers: &[Joker]) -> f64 {
    score_scenario_with_hands(played, held, jokers, 4)
}

fn score_scenario_with_hands(played: &[Card], held: &[Card], jokers: &[Joker], hands: u8) -> f64 {
    let mut state = GameState::new(1000);
    let mut blind = Blind::new();
    blind.hands_used = i16::from(state.hands.saturating_sub(hands));
    for joker in jokers {
        state.acquire_joker(&mut blind, joker.clone());
    }
    score_fixture_with_blind(&mut state, &mut blind, played, held).total()
}

#[test]
fn played_card_retriggers_repeat_card_scoring() {
    let mut state = GameState::new(1);
    acquire_joker(&mut state, Joker::create_joker(JokerKind::HangingChad));
    let result = score_fixture(&mut state, &[card(Rank::Ace, Suit::Spades)], &[]);
    assert_eq!(
        (result.chips, result.mult, result.total()),
        (38.0, 1.0, 38.0)
    );
}

#[test]
fn played_retriggers_repeat_money_and_tarot_effects_too() {
    let mut state = GameState::new(80);
    for kind in [
        JokerKind::GoldenTicket,
        JokerKind::EightBall,
        JokerKind::HangingChad,
        JokerKind::OopsAll6s,
        JokerKind::OopsAll6s,
    ] {
        acquire_joker(&mut state, Joker::create_joker(kind));
    }
    let mut gold_eight = card(Rank::Eight, Suit::Hearts);
    gold_eight.set_enhancement(Enhancement::Gold);
    let money = state.money;
    let result = score_fixture(&mut state, &[gold_eight.clone()], &[gold_eight.clone()]);
    assert_eq!(result.total(), 29.0); // Base 5 chips, plus three activations of the Eight.
    assert_eq!(state.money, money + 12);
    assert_eq!(state.consumables.len(), state.consumable_capacity());
    assert!(
        state
            .consumables
            .iter()
            .all(|owned| matches!(owned.consumable, Consumable::Tarot(_)))
    );

    // Eligible cards held in hand do not activate played-card Joker effects.
    state.consumables.clear();
    let money = state.money;
    score_fixture(
        &mut state,
        &[card(Rank::Seven, Suit::Spades)],
        &[gold_eight],
    );
    assert_eq!(state.money, money);
    assert!(state.consumables.is_empty());
}

#[test]
fn held_retriggers_repeat_money_and_mult_effects_together() {
    let mut state = GameState::new(81);
    for kind in [
        JokerKind::Mime,
        JokerKind::ShootTheMoon,
        JokerKind::ReservedParking,
        JokerKind::OopsAll6s,
    ] {
        acquire_joker(&mut state, Joker::create_joker(kind));
    }
    let money = state.money;
    let result = score_fixture(
        &mut state,
        &[card(Rank::Ace, Suit::Spades)],
        &[card(Rank::Queen, Suit::Hearts)],
    );
    assert_eq!(result.mult, 27.0);
    assert_eq!(result.total(), 432.0);
    assert_eq!(state.money, money + 2);
}

#[test]
fn mime_retriggers_all_held_scoring_jokers() {
    let mut state = GameState::new(2);
    acquire_joker(&mut state, Joker::create_joker(JokerKind::Mime));
    acquire_joker(&mut state, Joker::create_joker(JokerKind::ShootTheMoon));
    let result = score_fixture(
        &mut state,
        &[card(Rank::Ace, Suit::Spades)],
        &[card(Rank::Queen, Suit::Hearts)],
    );
    assert_eq!(
        (result.chips, result.mult, result.total()),
        (16.0, 27.0, 432.0)
    );
}

#[test]
fn steel_is_the_only_held_card_score_without_joker_intervention() {
    let mut state = GameState::new(3);
    let mut steel = card(Rank::Queen, Suit::Hearts);
    steel.set_enhancement(Enhancement::Steel);
    let result = score_fixture(&mut state, &[card(Rank::Ace, Suit::Spades)], &[steel]);
    assert_eq!(
        (result.chips, result.mult, result.total()),
        (16.0, 1.5, 24.0)
    );
}

#[test]
fn after_hand_scoring_jokers_apply_after_held_cards() {
    assert_eq!(
        score_scenario_with_hands(
            &[card(Rank::Ace, Suit::Spades)],
            &[],
            &[Joker::create_joker(JokerKind::Acrobat)],
            1
        ),
        48.0
    );
}

#[test]
fn joker_editions_are_applied_in_the_after_hand_phase() {
    let mut joker = Joker::create_joker(JokerKind::SockAndBuskin);
    joker.set_edition(JokerEdition::Polychrome);
    assert_eq!(
        score_scenario(&[card(Rank::Queen, Suit::Spades)], &[], &[joker]),
        37.0
    );
}

#[test]
fn blueprint_and_brainstorm_copy_scoring_jokers() {
    let played = [card(Rank::Four, Suit::Clubs)];
    for jokers in [
        [
            Joker::create_joker(JokerKind::Blueprint),
            Joker::create_joker(JokerKind::OnyxAgate),
        ],
        [
            Joker::create_joker(JokerKind::OnyxAgate),
            Joker::create_joker(JokerKind::Brainstorm),
        ],
    ] {
        assert_eq!(score_scenario(&played, &[], &jokers), 135.0);
    }
}

#[test]
fn copied_retrigger_jokers_leave_card_triggers_and_rng_unchanged() {
    for (kind, expected) in [(JokerKind::HangingChad, 90.0), (JokerKind::Mime, 54.0)] {
        let mut state = GameState::new(91);
        for kind in [JokerKind::Blueprint, kind] {
            acquire_joker(&mut state, Joker::create_joker(kind));
        }
        let ace = card(Rank::Ace, Suit::Spades);
        let mut steel = card(Rank::King, Suit::Hearts);
        steel.set_enhancement(Enhancement::Steel);
        let rng_position = state.rng.get_word_pos();

        for _ in 0..2 {
            let result = score_fixture(&mut state, &[ace.clone()], &[steel.clone()]);

            assert_eq!(result.total(), expected, "{kind:?}");
            for card in [&ace, &steel] {
                let owned = state
                    .deck
                    .card_slots()
                    .map(|(_, owned)| owned)
                    .find(|owned| owned.id() == card.id())
                    .unwrap();
                assert_eq!(owned.scoring_values.trigger, 1);
            }
            assert_eq!(state.rng.get_word_pos(), rng_position);
        }
    }
}

#[test]
fn copy_jokers_delegate_without_replacing_their_collection_entries() {
    let mut state = GameState::new(6);
    acquire_joker(&mut state, Joker::create_joker(JokerKind::Blueprint));
    acquire_joker(&mut state, Joker::create_joker(JokerKind::OnyxAgate));
    score_fixture(&mut state, &[card(Rank::Four, Suit::Clubs)], &[]);
    assert_eq!(
        state
            .jokers
            .as_slice()
            .iter()
            .map(Joker::kind)
            .collect::<Vec<_>>(),
        [JokerKind::Blueprint, JokerKind::OnyxAgate]
    );
}

#[test]
fn sparse_hand_positions_drive_cards_and_jokers_without_compaction() {
    let mut state = GameState::new(70);
    acquire_joker(&mut state, Joker::create_joker(JokerKind::SmileyFace));
    acquire_joker(&mut state, Joker::create_joker(JokerKind::Mime));
    let mut hand = [0u16; 32];
    let queen = card(Rank::Queen, Suit::Spades);
    let queen_id = queen.id();
    let queen_slot = state.deck.add_card_to_deck(queen);
    state.deck.hold(queen_slot);
    hand[31] = queen_id;
    let ace = card(Rank::Ace, Suit::Hearts);
    let ace_id = ace.id();
    let ace_slot = state.deck.add_card_to_deck(ace);
    state.deck.hold(ace_slot);
    hand[3] = ace_id;
    let mut steel = card(Rank::Two, Suit::Clubs);
    steel.set_enhancement(Enhancement::Steel);
    let steel_id = steel.id();
    let steel_slot = state.deck.add_card_to_deck(steel);
    state.deck.hold(steel_slot);
    hand[12] = steel_id;
    let selected = (1u32 << 3) | (1u32 << 31);
    let ids = hand;
    let detected = analyze_poker_hand(selected, &ids, state.joker_modifiers);
    let mut groups = ScoringCardGroups::from_hand(detected.scoring_mask, selected, &ids);
    let result = score_hand(&mut state, detected.hand, &mut hand, &mut groups, false);
    assert_eq!(groups.scoring_played_cards, 1u32 << 3);
    assert_eq!(groups.non_scoring_played_cards, 1u32 << 31);
    assert_eq!(groups.scoring_held_cards, 1u32 << 12);
    assert_eq!(
        (result.chips, result.mult, result.total()),
        (16.0, 2.25, 36.0)
    );
    assert_ne!(hand[31], 0);
    assert_eq!(hand[0], 0);
}

#[test]
fn first_scoring_card_jokers_use_original_positions_across_retriggers() {
    let mut state = GameState::new(85);
    for kind in [
        JokerKind::HangingChad,
        JokerKind::Photograph,
        JokerKind::Hiker,
    ] {
        acquire_joker(&mut state, Joker::create_joker(kind));
    }
    let mut hand = [0; 32];
    place(&mut state, &mut hand, 0, card(Rank::Queen, Suit::Hearts)); // Held face card.
    place(&mut state, &mut hand, 2, card(Rank::Jack, Suit::Clubs)); // Played but not scoring.
    place(&mut state, &mut hand, 9, card(Rank::King, Suit::Spades));
    place(&mut state, &mut hand, 31, card(Rank::King, Suit::Hearts));
    let scoring = (1u32 << 9) | (1u32 << 31);
    let mut groups = ScoringCardGroups::from_hand(scoring, scoring | (1u32 << 2), &hand);

    let result = score_hand(
        &mut state,
        crate::PokerHand::Pair,
        &mut hand,
        &mut groups,
        false,
    );

    // The first King scores 10, 15, then 20 chips; Photograph doubles each time.
    assert_eq!(
        (result.chips, result.mult, result.total()),
        (65.0, 16.0, 1040.0)
    );
    assert_eq!(state.deck.hand_card(&hand, 9).scoring_values.chips, 25.0);
    assert_eq!(state.deck.hand_card(&hand, 31).scoring_values.chips, 15.0);
    assert_eq!(state.deck.hand_card(&hand, 2).scoring_values.chips, 10.0);
}

#[test]
fn raised_fist_and_mime_use_the_lowest_held_card_at_its_original_position() {
    let mut state = GameState::new(86);
    for kind in [JokerKind::RaisedFist, JokerKind::Mime] {
        acquire_joker(&mut state, Joker::create_joker(kind));
    }
    let mut hand = [0; 32];
    place(&mut state, &mut hand, 0, card(Rank::King, Suit::Hearts));
    place(&mut state, &mut hand, 25, card(Rank::Two, Suit::Clubs));
    place(&mut state, &mut hand, 31, card(Rank::Ace, Suit::Spades));
    let selected = 1u32 << 31;
    let mut groups = ScoringCardGroups::from_hand(selected, selected, &hand);

    let result = score_hand(
        &mut state,
        crate::PokerHand::HighCard,
        &mut hand,
        &mut groups,
        false,
    );

    assert_eq!(
        (result.chips, result.mult, result.total()),
        (16.0, 9.0, 144.0)
    );
}

#[test]
fn midas_updates_only_scoring_faces_at_their_original_positions() {
    let mut state = GameState::new(87);
    acquire_joker(&mut state, Joker::create_joker(JokerKind::MidasMask));
    let mut hand = [0; 32];
    place(&mut state, &mut hand, 0, card(Rank::Queen, Suit::Hearts));
    place(&mut state, &mut hand, 2, card(Rank::Jack, Suit::Clubs));
    place(&mut state, &mut hand, 25, card(Rank::King, Suit::Diamonds));
    place(&mut state, &mut hand, 31, card(Rank::King, Suit::Hearts));
    state
        .deck
        .update_hand_card(&mut hand, 25, |card| card.set_debuffed(true));
    let scoring = (1u32 << 25) | (1u32 << 31);
    let mut groups = ScoringCardGroups::from_hand(scoring, scoring | (1u32 << 2), &hand);

    let result = score_hand(
        &mut state,
        crate::PokerHand::Pair,
        &mut hand,
        &mut groups,
        false,
    );

    assert_eq!(result.total(), 40.0);
    for index in [0, 2, 25] {
        assert_eq!(
            Card::get_enhancement(&hand[index]),
            Enhancement::None as u16
        );
    }
    assert_eq!(Card::get_enhancement(&hand[31]), Enhancement::Gold as u16);
    assert_eq!(
        state.deck.hand_card(&hand, 31).enhancement(),
        Enhancement::Gold as u16
    );
}

#[test]
fn before_play_jokers_see_enhancement_changes_at_the_same_hand_position() {
    let mut state = GameState::new(88);
    for kind in [JokerKind::MidasMask, JokerKind::Vampire] {
        acquire_joker(&mut state, Joker::create_joker(kind));
    }
    let mut hand = [0; 32];
    place(&mut state, &mut hand, 31, card(Rank::King, Suit::Spades));
    let selected = 1u32 << 31;
    let mut groups = ScoringCardGroups::from_hand(selected, selected, &hand);

    let result = score_hand(
        &mut state,
        crate::PokerHand::HighCard,
        &mut hand,
        &mut groups,
        false,
    );

    assert_eq!(Card::get_enhancement(&hand[31]), Enhancement::None as u16);
    assert_eq!(result.chips, 15.0);
    assert_eq!(result.mult, 1.1); // Vampire consumed the Gold added by Midas.
}

#[test]
fn half_joker_counts_played_cards_instead_of_scoring_or_occupied_slots() {
    for (extra_card, expected) in [(false, 336.0), (true, 16.0)] {
        let mut state = GameState::new(89);
        acquire_joker(&mut state, Joker::create_joker(JokerKind::Half));
        let mut hand = [0; 32];
        place(&mut state, &mut hand, 0, card(Rank::King, Suit::Hearts)); // Held, so not counted.
        place(&mut state, &mut hand, 2, card(Rank::Two, Suit::Clubs));
        place(&mut state, &mut hand, 7, card(Rank::Four, Suit::Spades));
        place(&mut state, &mut hand, 31, card(Rank::Ace, Suit::Spades));
        let mut selected = (1u32 << 2) | (1u32 << 7) | (1u32 << 31);
        if extra_card {
            place(&mut state, &mut hand, 19, card(Rank::Six, Suit::Diamonds));
            selected |= 1u32 << 19;
        }
        let mut groups = ScoringCardGroups::from_hand(1u32 << 31, selected, &hand);

        let result = score_hand(
            &mut state,
            crate::PokerHand::HighCard,
            &mut hand,
            &mut groups,
            false,
        );

        assert_eq!(result.total(), expected);
    }
}

#[test]
fn flower_pot_uses_sparse_scoring_slots_and_respects_debuffed_wild_cards() {
    for debuffed in [false, true] {
        let mut state = GameState::new(90);
        acquire_joker(&mut state, Joker::create_joker(JokerKind::FlowerPot));
        let mut hand = [0; 32];
        place(&mut state, &mut hand, 0, card(Rank::Ace, Suit::Diamonds)); // Held suit cannot qualify.
        place(&mut state, &mut hand, 3, card(Rank::Two, Suit::Clubs));
        place(&mut state, &mut hand, 9, card(Rank::Two, Suit::Spades));
        place(&mut state, &mut hand, 20, card(Rank::Two, Suit::Hearts));
        let mut wild = card(Rank::Two, Suit::Hearts);
        wild.set_enhancement(Enhancement::Wild);
        wild.set_debuffed(debuffed);
        let id = wild.id();
        let slot = state.deck.add_card_to_deck(wild);
        state.deck.hold(slot);
        hand[31] = id;
        let selected = (1u32 << 3) | (1u32 << 9) | (1u32 << 20) | (1u32 << 31);
        let mut groups = ScoringCardGroups::from_hand(selected, selected, &hand);

        let result = score_hand(
            &mut state,
            crate::PokerHand::FourOfAKind,
            &mut hand,
            &mut groups,
            false,
        );

        assert_eq!(result.chips, if debuffed { 66.0 } else { 68.0 });
        assert_eq!(result.mult, if debuffed { 7.0 } else { 21.0 });
    }
}

#[test]
fn fractional_and_large_chips_survive_scoring_as_f64() {
    let mut state = GameState::new(71);
    let mut ace = card(Rank::Ace, Suit::Spades);
    ace.add_permanent_chips(16_777_216.25);
    let result = score_fixture(&mut state, &[ace], &[]);
    assert_eq!(result.chips, 16_777_232.25);
    assert_eq!(result.total(), 16_777_232.0);
}

#[test]
fn sparse_scoring_updates_the_selected_card_id() {
    let mut state = GameState::new(72);
    acquire_joker(&mut state, Joker::create_joker(JokerKind::Hiker));
    let mut hand = [0u16; 32];
    place(&mut state, &mut hand, 2, card(Rank::Queen, Suit::Spades));
    place(&mut state, &mut hand, 31, card(Rank::Queen, Suit::Hearts));
    let selected = 1u32 << 31;
    let detected = analyze_poker_hand(selected, &hand, state.joker_modifiers);
    let mut groups = ScoringCardGroups::from_hand(detected.scoring_mask, selected, &hand);
    let result = score_hand(&mut state, detected.hand, &mut hand, &mut groups, false);
    assert_eq!(result.total(), 15.0);
    assert_eq!(state.deck.hand_card(&hand, 2).scoring_values.chips, 10.0);
    assert_eq!(state.deck.hand_card(&hand, 31).scoring_values.chips, 15.0);
    assert_eq!(groups.scoring_played_cards, selected);
}

#[test]
fn copied_hikers_update_the_live_card_on_each_retrigger() {
    let mut state = GameState::new(84);
    for kind in [
        JokerKind::Blueprint,
        JokerKind::Hiker,
        JokerKind::HangingChad,
    ] {
        acquire_joker(&mut state, Joker::create_joker(kind));
    }
    let mut hand = [0u16; 32];
    place(&mut state, &mut hand, 31, card(Rank::Eight, Suit::Spades));
    let selected = 1u32 << 31;
    let mut groups = ScoringCardGroups::from_hand(selected, selected, &hand);
    let result = score_hand(
        &mut state,
        crate::PokerHand::HighCard,
        &mut hand,
        &mut groups,
        false,
    );
    // Each activation scores first, then both Hikers add 5: 8, 18, 28 chips.
    assert_eq!(result.chips, 5.0 + 8.0 + 18.0 + 28.0);
    assert_eq!(state.deck.hand_card(&hand, 31).scoring_values.chips, 38.0);
}

#[test]
fn caller_keeps_updated_groups_when_dna_adds_a_held_card() {
    let mut state = GameState::new(82);
    acquire_joker(&mut state, Joker::create_joker(JokerKind::DNA));
    let mut hand = [0u16; 32];
    place(&mut state, &mut hand, 31, card(Rank::Ace, Suit::Spades));
    let selected = 1u32 << 31;
    let mut groups = ScoringCardGroups::from_hand(selected, selected, &hand);
    let result = score_hand(
        &mut state,
        crate::PokerHand::HighCard,
        &mut hand,
        &mut groups,
        false,
    );
    assert_eq!(result.total(), 16.0);
    assert_eq!(hand[0], hand[31]);
    assert_eq!(groups.scoring_played_cards, selected);
    assert_eq!(groups.held(), 1);
}

#[test]
fn caller_keeps_updated_groups_when_a_played_card_is_destroyed() {
    let mut state = GameState::new(83);
    acquire_joker(&mut state, Joker::create_joker(JokerKind::SixthSense));
    let mut hand = [0u16; 32];
    place(&mut state, &mut hand, 31, card(Rank::Six, Suit::Spades));
    let selected = 1u32 << 31;
    let mut groups = ScoringCardGroups::from_hand(selected, selected, &hand);
    let result = score_hand(
        &mut state,
        crate::PokerHand::HighCard,
        &mut hand,
        &mut groups,
        false,
    );
    assert_eq!(result.total(), 5.0);
    assert_eq!(hand[31], 0);
    assert_eq!(groups.played(), 0);
    assert_eq!(state.consumables.len(), 1);
}

#[test]
fn debuffed_cards_do_not_receive_joker_retriggers() {
    let mut state = GameState::new(73);
    acquire_joker(&mut state, Joker::create_joker(JokerKind::HangingChad));
    acquire_joker(&mut state, Joker::create_joker(JokerKind::SmileyFace));
    let mut queen = card(Rank::Queen, Suit::Spades);
    queen.set_debuffed(true);
    let result = score_fixture(&mut state, &[queen], &[]);
    assert_eq!((result.chips, result.mult, result.total()), (5.0, 1.0, 5.0));
}

#[test]
fn editions_stay_interleaved_with_after_hand_jokers() {
    let mut multiplier = Joker::create_joker(JokerKind::Acrobat);
    multiplier.set_edition(JokerEdition::Polychrome);
    let additive = Joker::create_joker(JokerKind::Joker);
    let played = [card(Rank::Ace, Suit::Spades)];
    let a = score_scenario_with_hands(&played, &[], &[multiplier.clone(), additive.clone()], 1);
    let b = score_scenario_with_hands(&played, &[], &[additive, multiplier], 1);
    assert_eq!(a, 136.0); // ((1 * 3) * 1.5 + 4) * 16
    assert_eq!(b, 360.0); // ((1 + 4) * 3 * 1.5) * 16
}

#[test]
fn scoring_scenarios_have_reviewable_final_scores() {
    let high_card = [card(Rank::Ace, Suit::Spades)];
    assert_eq!(score_scenario(&high_card, &[], &[]), 16.0, "base high card");

    let pair = [
        card(Rank::Seven, Suit::Spades),
        card(Rank::Seven, Suit::Hearts),
    ];
    assert_eq!(
        score_scenario(&pair, &[], &[Joker::create_joker(JokerKind::Jolly)]),
        240.0,
        "pair with Jolly Joker"
    );

    let suited_cards = [
        card(Rank::Ace, Suit::Diamonds),
        card(Rank::King, Suit::Diamonds),
        card(Rank::Queen, Suit::Diamonds),
    ];
    assert_eq!(
        score_scenario(
            &suited_cards,
            &[],
            &[
                Joker::create_joker(JokerKind::Greedy),
                Joker::create_joker(JokerKind::Lusty),
            ],
        ),
        64.0,
        "played suit Jokers"
    );

    let straight = [
        card(Rank::Two, Suit::Spades),
        card(Rank::Three, Suit::Hearts),
        card(Rank::Four, Suit::Clubs),
        card(Rank::Five, Suit::Diamonds),
        card(Rank::Six, Suit::Spades),
    ];
    assert_eq!(
        score_scenario(&straight, &[], &[Joker::create_joker(JokerKind::Crazy)],),
        800.0,
        "straight with Crazy Joker"
    );

    let held_steel = card(Rank::King, Suit::Hearts);
    let mut steel = held_steel.clone();
    steel.set_enhancement(Enhancement::Steel);
    assert_eq!(
        score_scenario(
            &high_card,
            &[steel],
            &[
                Joker::create_joker(JokerKind::Mime),
                Joker::create_joker(JokerKind::ShootTheMoon),
            ],
        ),
        36.0,
        "Steel held card with Mime and Shoot the Moon"
    );

    assert_eq!(
        score_scenario_with_hands(
            &high_card,
            &[],
            &[Joker::create_joker(JokerKind::Acrobat)],
            1
        ),
        48.0,
        "after-hand Acrobat"
    );

    let mut poly_sock = Joker::create_joker(JokerKind::SockAndBuskin);
    poly_sock.set_edition(JokerEdition::Polychrome);
    let face = [card(Rank::Queen, Suit::Spades)];
    assert_eq!(
        score_scenario(&face, &[], &[poly_sock]),
        37.0,
        "Polychrome Sock and Buskin"
    );
}
