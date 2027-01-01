use super::*;
use chacha20::ChaCha12Rng;
use rand::RngExt;
use rand::SeedableRng;

fn with_rng(
    kind: JokerKind,
    state: &mut JokerState,
    event: &mut JokerEvent<'_>,
    rng: &mut ChaCha12Rng,
) -> JokerAction {
    super::execute_joker(kind, state, event, &JokerGameInfo::default(), rng)
}

fn run_joker(kind: JokerKind, state: &mut JokerState, event: &mut JokerEvent<'_>) -> JokerAction {
    with_rng(kind, state, event, &mut ChaCha12Rng::seed_from_u64(42))
}
use crate::core::card::Card;
use crate::core::enums::{Edition, Enhancement, PokerHand, Seal, Suit};
use crate::core::joker_types::{
    AfterHandInfo, BeforePlayInfo, DeckChangedInfo, HeldCardInfo, JokerAction, JokerEvent,
    JokerGameInfo, JokerModifiers, PackOpenedInfo, PlayedCardInfo, PlayedRetriggerInfo,
};
use crate::core::pack::BoosterPackKind;

fn played_info(
    card: &mut Card,
    card_index: usize,
    modifiers: JokerModifiers,
) -> PlayedCardInfo<'_> {
    PlayedCardInfo {
        card,
        card_index,
        hand: &[0; 32],
        scoring_mask: 0,
        consumable_slots: 2,
        modifiers,
    }
}

fn card(rank: Rank, enhancement: Enhancement) -> Card {
    Card::new(rank, Suit::Hearts, enhancement, Edition::None, Seal::None)
}

fn packed_hand(cards: &[Card]) -> [u16; 32] {
    let mut hand = [0; 32];
    for (slot, card) in hand.iter_mut().zip(cards) {
        *slot = card.id();
    }
    hand
}

#[test]
fn smiley_face_returns_one_mult_action_for_a_face_card() {
    let mut card = card(Rank::Queen, Enhancement::None);
    let mut event = JokerEvent::PlayedCard(played_info(&mut card, 0, JokerModifiers::default()));
    let mut state = JokerState::None;

    assert_eq!(
        run_joker(JokerKind::SmileyFace, &mut state, &mut event),
        JokerAction::AddMult(5.0)
    );
    assert_eq!(state, JokerState::None);
}

#[test]
fn smiley_face_ignores_number_cards_and_stone_face_cards() {
    for mut card in [
        card(Rank::Two, Enhancement::None),
        card(Rank::King, Enhancement::Stone),
    ] {
        let mut event =
            JokerEvent::PlayedCard(played_info(&mut card, 0, JokerModifiers::default()));
        assert_eq!(
            run_joker(JokerKind::SmileyFace, &mut JokerState::None, &mut event),
            JokerAction::None
        );
    }
}

#[test]
fn smiley_face_uses_effective_face_status_but_still_ignores_debuffed_cards() {
    let mut card = card(Rank::Two, Enhancement::None);
    let modifiers = JokerModifiers {
        all_faces: true,
        ..JokerModifiers::default()
    };
    let mut event = JokerEvent::PlayedCard(played_info(&mut card, 0, modifiers));
    assert_eq!(
        run_joker(JokerKind::SmileyFace, &mut JokerState::None, &mut event),
        JokerAction::AddMult(5.0)
    );

    card.set_debuffed(true);
    let mut event = JokerEvent::PlayedCard(played_info(&mut card, 0, modifiers));
    assert_eq!(
        run_joker(JokerKind::SmileyFace, &mut JokerState::None, &mut event),
        JokerAction::None
    );
}

#[test]
fn dna_copies_exactly_one_played_card_on_the_first_hand() {
    let cards = [card(Rank::Ace, Enhancement::Bonus)];
    let hand = packed_hand(&cards);
    let mut event = JokerEvent::BeforePlay(BeforePlayInfo {
        hand: &hand,
        played_mask: 1,
        scoring_mask: 1,
        debuffed_mask: 0,
        hand_type: PokerHand::HighCard,
        hands_played: 0,
    });
    let mut state = JokerState::None;

    assert_eq!(
        run_joker(JokerKind::DNA, &mut state, &mut event),
        JokerAction::CopyCard { card_index: 0 }
    );
    assert_eq!(state, JokerState::None);
    // Every invocation represents an activation, including a copied ability.
    assert_eq!(
        run_joker(JokerKind::DNA, &mut state, &mut event),
        JokerAction::CopyCard { card_index: 0 }
    );
}

#[test]
fn dna_does_nothing_for_empty_multi_card_or_later_hands() {
    let cards = [
        card(Rank::Ace, Enhancement::None),
        card(Rank::King, Enhancement::None),
    ];
    for (played_cards, hands_played) in [(&cards[..0], 0), (&cards[..], 0), (&cards[..1], 1)] {
        let hand = packed_hand(played_cards);
        let mut event = JokerEvent::BeforePlay(BeforePlayInfo {
            hand: &hand,
            played_mask: (1u32 << played_cards.len()) - 1,
            scoring_mask: 0,
            debuffed_mask: 0,
            hand_type: PokerHand::HighCard,
            hands_played,
        });
        assert_eq!(
            run_joker(JokerKind::DNA, &mut JokerState::None, &mut event),
            JokerAction::None
        );
    }
}

#[test]
fn abilities_ignore_events_from_other_phases() {
    let mut card = card(Rank::Jack, Enhancement::None);
    let cards = [card.clone()];
    let hand = packed_hand(&cards);
    let mut events = [
        JokerEvent::HeldCard(HeldCardInfo {
            card: &mut card,
            hand: &hand,
            held_mask: 1,
            card_index: 0,
        }),
        JokerEvent::AfterHand(AfterHandInfo {
            hand: &hand,
            played_mask: 1,
            held_mask: 0,
            scoring_mask: 0,
            debuffed_mask: 0,
            hand_type: PokerHand::HighCard,
            hands_remaining: 2,
            discards_remaining: 3,
        }),
        JokerEvent::PackOpened(PackOpenedInfo {
            kind: BoosterPackKind::Arcana,
            consumable_slots: 2,
        }),
    ];
    for kind in [JokerKind::SmileyFace, JokerKind::DNA] {
        for event in &mut events {
            assert_eq!(
                run_joker(kind, &mut JokerState::None, event),
                JokerAction::None
            );
        }
    }

    let mut event = JokerEvent::PlayedCard(played_info(&mut card, 0, JokerModifiers::default()));
    assert_eq!(
        run_joker(JokerKind::DNA, &mut JokerState::None, &mut event),
        JokerAction::None
    );
    let mut event = JokerEvent::BeforePlay(BeforePlayInfo {
        hand: &hand,
        played_mask: 1,
        scoring_mask: 1,
        debuffed_mask: 0,
        hand_type: PokerHand::HighCard,
        hands_played: 0,
    });
    assert_eq!(
        run_joker(JokerKind::SmileyFace, &mut JokerState::None, &mut event),
        JokerAction::None
    );
}

#[test]
fn fixed_played_card_abilities_return_their_scoring_or_money_action() {
    let cases = [
        (
            JokerKind::Greedy,
            Rank::Two,
            Suit::Diamonds,
            Enhancement::None,
            JokerAction::AddMult(3.0),
        ),
        (
            JokerKind::Lusty,
            Rank::Two,
            Suit::Hearts,
            Enhancement::None,
            JokerAction::AddMult(3.0),
        ),
        (
            JokerKind::Wrathful,
            Rank::Two,
            Suit::Spades,
            Enhancement::None,
            JokerAction::AddMult(3.0),
        ),
        (
            JokerKind::Gluttonous,
            Rank::Two,
            Suit::Clubs,
            Enhancement::None,
            JokerAction::AddMult(3.0),
        ),
        (
            JokerKind::ScaryFace,
            Rank::Jack,
            Suit::Hearts,
            Enhancement::None,
            JokerAction::AddChips(30.0),
        ),
        (
            JokerKind::Fibonacci,
            Rank::Ace,
            Suit::Hearts,
            Enhancement::None,
            JokerAction::AddMult(8.0),
        ),
        (
            JokerKind::EvenSteven,
            Rank::Ten,
            Suit::Hearts,
            Enhancement::None,
            JokerAction::AddMult(4.0),
        ),
        (
            JokerKind::OddTodd,
            Rank::Ace,
            Suit::Hearts,
            Enhancement::None,
            JokerAction::AddChips(31.0),
        ),
        (
            JokerKind::Scholar,
            Rank::Ace,
            Suit::Hearts,
            Enhancement::None,
            JokerAction::AddChipsAndMult {
                chips: 20.0,
                mult: 4.0,
            },
        ),
        (
            JokerKind::WalkieTalkie,
            Rank::Four,
            Suit::Hearts,
            Enhancement::None,
            JokerAction::AddChipsAndMult {
                chips: 10.0,
                mult: 4.0,
            },
        ),
        (
            JokerKind::Triboulet,
            Rank::Queen,
            Suit::Hearts,
            Enhancement::None,
            JokerAction::MultiplyMult(2.0),
        ),
        (
            JokerKind::Arrowhead,
            Rank::Two,
            Suit::Spades,
            Enhancement::None,
            JokerAction::AddChips(50.0),
        ),
        (
            JokerKind::OnyxAgate,
            Rank::Two,
            Suit::Clubs,
            Enhancement::None,
            JokerAction::AddMult(7.0),
        ),
        (
            JokerKind::GoldenTicket,
            Rank::Two,
            Suit::Hearts,
            Enhancement::Gold,
            JokerAction::AddMoney(4),
        ),
        (
            JokerKind::RoughGem,
            Rank::Two,
            Suit::Diamonds,
            Enhancement::None,
            JokerAction::AddMoney(1),
        ),
    ];
    for (kind, rank, suit, enhancement, expected) in cases {
        let mut card = Card::new(rank, suit, enhancement, Edition::None, Seal::None);
        let mut event =
            JokerEvent::PlayedCard(played_info(&mut card, 0, JokerModifiers::default()));
        assert_eq!(
            run_joker(kind, &mut JokerState::None, &mut event),
            expected,
            "{kind:?}"
        );
        card.set_debuffed(true);
        let mut event =
            JokerEvent::PlayedCard(played_info(&mut card, 0, JokerModifiers::default()));
        assert_eq!(
            run_joker(kind, &mut JokerState::None, &mut event),
            JokerAction::None,
            "{kind:?}"
        );
    }
}

#[test]
fn rank_and_suit_checks_reject_ineligible_cards_and_accept_effective_suits() {
    let mut wrong = card(Rank::Seven, Enhancement::None);
    for kind in [
        JokerKind::Greedy,
        JokerKind::Wrathful,
        JokerKind::Gluttonous,
        JokerKind::Fibonacci,
        JokerKind::EvenSteven,
        JokerKind::Scholar,
        JokerKind::WalkieTalkie,
        JokerKind::Triboulet,
    ] {
        let mut event =
            JokerEvent::PlayedCard(played_info(&mut wrong, 0, JokerModifiers::default()));
        assert_eq!(
            run_joker(kind, &mut JokerState::None, &mut event),
            JokerAction::None,
            "{kind:?}"
        );
    }
    let mut wild = card(Rank::Two, Enhancement::Wild);
    for kind in [
        JokerKind::Greedy,
        JokerKind::Lusty,
        JokerKind::Wrathful,
        JokerKind::Gluttonous,
    ] {
        let mut event =
            JokerEvent::PlayedCard(played_info(&mut wild, 0, JokerModifiers::default()));
        assert_eq!(
            run_joker(kind, &mut JokerState::None, &mut event),
            JokerAction::AddMult(3.0)
        );
    }
    let mut stone = card(Rank::Ace, Enhancement::Stone);
    for kind in [JokerKind::Fibonacci, JokerKind::OddTodd, JokerKind::Scholar] {
        let mut event =
            JokerEvent::PlayedCard(played_info(&mut stone, 0, JokerModifiers::default()));
        assert_eq!(
            run_joker(kind, &mut JokerState::None, &mut event),
            JokerAction::None
        );
    }
}

#[test]
fn photograph_uses_the_first_face_card_in_original_hand_order() {
    let queen = card(Rank::Queen, Enhancement::None);
    let jack = card(Rank::Jack, Enhancement::None);
    let mut hand = [0; 32];
    hand[0] = queen.id(); // A non-scoring face card must not take Photograph.
    hand[9] = card(Rank::Two, Enhancement::None).id();
    hand[20] = jack.id();
    hand[31] = queen.id();
    for (index, mut current_card, expected) in [
        (20, jack, JokerAction::MultiplyMult(2.0)),
        (31, queen, JokerAction::None),
    ] {
        let mut info = played_info(&mut current_card, index, JokerModifiers::default());
        info.hand = &hand;
        info.scoring_mask = (1 << 9) | (1 << 20) | (1 << 31);
        assert_eq!(
            run_joker(
                JokerKind::Photograph,
                &mut JokerState::None,
                &mut JokerEvent::PlayedCard(info)
            ),
            expected
        );
    }
}

#[test]
fn chance_abilities_use_the_seeded_stream_only_when_eligible() {
    let mut face = card(Rank::King, Enhancement::None);
    let mut event = JokerEvent::PlayedCard(played_info(&mut face, 0, JokerModifiers::default()));
    let mut actual = ChaCha12Rng::seed_from_u64(123);
    let mut expected = ChaCha12Rng::seed_from_u64(123);
    for _ in 0..64 {
        let action = if expected.random_bool(0.5) {
            JokerAction::AddMoney(2)
        } else {
            JokerAction::None
        };
        assert_eq!(
            with_rng(
                JokerKind::BusinessCard,
                &mut JokerState::None,
                &mut event,
                &mut actual
            ),
            action
        );
    }
    assert_eq!(actual.get_word_pos(), expected.get_word_pos());
    let mut eight = card(Rank::Eight, Enhancement::None);
    let before = actual.get_word_pos();
    let mut info = played_info(
        &mut eight,
        0,
        JokerModifiers {
            probability_multiplier: 4.0,
            ..JokerModifiers::default()
        },
    );
    info.consumable_slots = 0;
    assert_eq!(
        with_rng(
            JokerKind::EightBall,
            &mut JokerState::None,
            &mut JokerEvent::PlayedCard(info),
            &mut actual
        ),
        JokerAction::None
    );
    let info = played_info(
        &mut eight,
        0,
        JokerModifiers {
            probability_multiplier: 4.0,
            ..JokerModifiers::default()
        },
    );
    assert_eq!(
        with_rng(
            JokerKind::EightBall,
            &mut JokerState::None,
            &mut JokerEvent::PlayedCard(info),
            &mut actual
        ),
        JokerAction::GenerateTarot
    );
    assert_eq!(actual.get_word_pos(), before);
}

#[test]
fn retriggers_observe_phase_card_conditions_and_remaining_duration() {
    let two = card(Rank::Two, Enhancement::None);
    let mut info = PlayedRetriggerInfo {
        card: &two,
        card_index: 2,
        scoring_mask: (1 << 2) | (1 << 5),
        hands_remaining: 1,
        modifiers: JokerModifiers::default(),
    };
    for (kind, state, expected) in [
        (JokerKind::Dusk, JokerState::None, 1),
        (JokerKind::Hack, JokerState::None, 1),
        (JokerKind::HangingChad, JokerState::None, 2),
        (JokerKind::SockAndBuskin, JokerState::None, 0),
        (
            JokerKind::Seltzer,
            JokerState::Seltzer { hands_remaining: 1 },
            1,
        ),
        (
            JokerKind::Seltzer,
            JokerState::Seltzer { hands_remaining: 0 },
            0,
        ),
    ] {
        let mut joker = Joker::create_joker(kind);
        joker.state = state.clone();
        let mut jokers = Jokers::new(1);
        jokers.add(joker);
        assert_eq!(
            jokers.execute_played_retrigger(0, &info),
            expected,
            "{kind:?}"
        );
        assert_eq!(jokers.get(0).unwrap().state, state);
        // Retrigger Jokers do not also activate during the card-effect phase.
        let mut current_card = two.clone();
        let mut event = JokerEvent::PlayedCard(played_info(&mut current_card, 2, info.modifiers));
        assert_eq!(
            run_joker(kind, &mut state.clone(), &mut event),
            JokerAction::None
        );
    }
    info.hands_remaining = 2;
    info.card_index = 0;
    for kind in [JokerKind::Dusk, JokerKind::HangingChad] {
        let mut jokers = Jokers::new(1);
        jokers.add(Joker::create_joker(kind));
        assert_eq!(jokers.execute_played_retrigger(0, &info), 0);
    }
}

#[test]
fn retrigger_checks_respect_card_and_joker_debuffs() {
    for (card_debuffed, joker_debuffed, expected) in
        [(false, false, 1), (true, false, 0), (false, true, 0)]
    {
        let mut queen = card(Rank::Queen, Enhancement::None);
        queen.set_debuffed(card_debuffed);
        let before = queen.scoring_values;
        let mut jokers = Jokers::new(2);
        for kind in [JokerKind::SockAndBuskin, JokerKind::Mime] {
            let mut joker = Joker::create_joker(kind);
            joker.set_debuffed(joker_debuffed);
            jokers.add(joker);
        }
        let info = PlayedRetriggerInfo {
            card: &queen,
            card_index: 31,
            scoring_mask: 1u32 << 31,
            hands_remaining: 4,
            modifiers: JokerModifiers::default(),
        };

        assert_eq!(jokers.execute_played_retrigger(0, &info), expected);
        assert_eq!(jokers.execute_held_retrigger(1, &queen), expected);
        assert_eq!(queen.scoring_values, before);
        // Each function activates only its own retrigger phase.
        assert_eq!(jokers.execute_played_retrigger(1, &info), 0);
        assert_eq!(jokers.execute_held_retrigger(0, &queen), 0);
    }
}

#[test]
fn wee_grows_owned_state_and_hiker_updates_the_borrowed_card() {
    let mut two = card(Rank::Two, Enhancement::None);
    let mut event = JokerEvent::PlayedCard(played_info(&mut two, 3, JokerModifiers::default()));
    let mut state = JokerState::AccumulatedChips { chips: 0.0 };
    for _ in 0..2 {
        assert_eq!(
            run_joker(JokerKind::Wee, &mut state, &mut event),
            JokerAction::None
        );
    }
    assert_eq!(state, JokerState::AccumulatedChips { chips: 16.0 });
    assert_eq!(
        run_joker(JokerKind::Hiker, &mut JokerState::None, &mut event),
        JokerAction::None
    );
    assert_eq!(two.scoring_values.chips, 7.0);
}

#[test]
fn hiker_does_not_edit_debuffed_cards_or_retrigger_checks() {
    let mut two = card(Rank::Two, Enhancement::None);
    let before = two.scoring_values;
    let mut jokers = Jokers::new(1);
    jokers.add(Joker::create_joker(JokerKind::Hiker));
    let info = PlayedRetriggerInfo {
        card: &two,
        card_index: 0,
        scoring_mask: 1,
        hands_remaining: 4,
        modifiers: JokerModifiers::default(),
    };
    assert_eq!(jokers.execute_played_retrigger(0, &info), 0);
    assert_eq!(two.scoring_values, before);

    two.set_debuffed(true);
    let mut event = JokerEvent::PlayedCard(played_info(&mut two, 0, JokerModifiers::default()));
    assert_eq!(
        run_joker(JokerKind::Hiker, &mut JokerState::None, &mut event),
        JokerAction::None
    );
    assert_eq!(two.scoring_values, before);
}

#[test]
fn erosion_caches_absolute_deck_deficit_and_hologram_counts_additions() {
    let mut erosion = Joker::create_joker(JokerKind::Erosion).state;
    let mut hologram = Joker::create_joker(JokerKind::Hologram).state;
    for (size, added, removed, expected_mult) in
        [(50, 0, 2, 8), (50, 0, 0, 8), (53, 3, 0, 0), (51, 0, 2, 4)]
    {
        let mut event = JokerEvent::DeckChanged(DeckChangedInfo {
            full_deck_size: size,
            starting_deck_size: 52,
            cards_added: added,
            cards_removed: removed,
        });
        assert_eq!(
            run_joker(JokerKind::Erosion, &mut erosion, &mut event),
            JokerAction::None
        );
        assert_eq!(
            erosion,
            JokerState::AccumulatedMult {
                mult: f64::from(expected_mult)
            }
        );
        run_joker(JokerKind::Hologram, &mut hologram, &mut event);
    }
    assert_eq!(
        hologram,
        JokerState::AccumulatedMultiplier { multiplier: 1.75 }
    );
}

#[test]
fn deck_events_initialize_erosion_and_track_removal_and_restoration_while_debuffed() {
    use crate::core::blind::Blind;
    use crate::core::game_state::GameState;
    let mut game = GameState::new(900);
    let mut blind = Blind::new();
    let starting_size = game.deck.full_size();
    let slot = game.deck.draw_order()[0];
    let removed = game.destroy_card(&mut blind, slot);
    game.acquire_joker(&mut blind, Joker::create_joker(JokerKind::Erosion));
    assert_eq!(
        game.jokers.get(0).unwrap().state,
        JokerState::AccumulatedMult { mult: 4.0 }
    );
    game.acquire_joker(&mut blind, Joker::create_joker(JokerKind::Hologram));
    assert!(game.set_joker_debuffed(0, true));
    game.deck.add_card_to_deck(removed);
    game.deck_changed(&mut blind, 1, 0);
    assert_eq!(
        game.jokers.get(0).unwrap().state,
        JokerState::AccumulatedMult { mult: 0.0 }
    );
    assert_eq!(
        game.jokers.get(1).unwrap().state,
        JokerState::AccumulatedMultiplier { multiplier: 1.25 }
    );
    assert_eq!(game.deck.full_size(), starting_size);
    game.destroy_card(&mut blind, slot);
    assert_eq!(
        game.jokers.get(0).unwrap().state,
        JokerState::AccumulatedMult { mult: 4.0 }
    );
}

#[test]
#[should_panic(expected = "holds no card")]
fn destroying_an_empty_deck_slot_panics() {
    use crate::core::blind::Blind;
    use crate::core::game_state::GameState;
    let mut game = GameState::new(900);
    let mut blind = Blind::new();
    let slot = game.deck.draw_order()[0];
    game.destroy_card(&mut blind, slot);
    game.destroy_card(&mut blind, slot);
}

#[test]
fn target_based_abilities_require_the_stored_suit_and_rank() {
    let mut king = card(Rank::King, Enhancement::None);
    let mut event = JokerEvent::PlayedCard(played_info(&mut king, 0, JokerModifiers::default()));
    for (kind, mut state, expected) in [
        (
            JokerKind::Ancient,
            JokerState::TargetSuit { suit: None },
            JokerAction::None,
        ),
        (
            JokerKind::Ancient,
            JokerState::TargetSuit {
                suit: Some(Suit::Spades),
            },
            JokerAction::None,
        ),
        (
            JokerKind::Ancient,
            JokerState::TargetSuit {
                suit: Some(Suit::Hearts),
            },
            JokerAction::MultiplyMult(1.5),
        ),
        (
            JokerKind::Idol,
            JokerState::TargetCard {
                rank: Some(Rank::Queen),
                suit: Some(Suit::Hearts),
            },
            JokerAction::None,
        ),
        (
            JokerKind::Idol,
            JokerState::TargetCard {
                rank: Some(Rank::King),
                suit: Some(Suit::Spades),
            },
            JokerAction::None,
        ),
        (
            JokerKind::Idol,
            JokerState::TargetCard {
                rank: Some(Rank::King),
                suit: Some(Suit::Hearts),
            },
            JokerAction::MultiplyMult(2.0),
        ),
    ] {
        assert_eq!(run_joker(kind, &mut state, &mut event), expected);
    }
}

#[test]
fn hiker_updates_the_borrowed_deck_card_before_other_actions_are_applied() {
    use crate::core::blind::Blind;
    use crate::core::game_state::GameState;
    let mut game = GameState::new(901);
    let mut blind = Blind::new();
    game.acquire_joker(&mut blind, Joker::create_joker(JokerKind::Hiker));
    let mut hand = [0u16; 32];
    game.deck.deal_cards(&mut hand, 1);
    let before = game.deck.hand_card(&hand, 0).scoring_values.chips;
    let facts = game.joker_game_info(&blind, 0, 1, false);
    let jokers = &mut game.jokers;
    let rng = &mut game.rng;
    let action = game.deck.update_hand_card(&mut hand, 0, |card| {
        let mut event = JokerEvent::PlayedCard(played_info(card, 0, JokerModifiers::default()));
        jokers.execute_at(0, &mut event, &facts, rng)
    });
    assert_eq!(action, JokerAction::None);
    assert_eq!(
        game.deck.hand_card(&hand, 0).scoring_values.chips,
        before + 5.0
    );
    let money = game.money;
    game.apply_joker_action(&mut blind, JokerAction::AddMoney(2), 0);
    assert_eq!(game.money, money + 2);
}
