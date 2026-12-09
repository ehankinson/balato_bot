use crate::calculation::execute_hand::execute_hand;
use crate::calculation::poker::determine_poker_hand;
use crate::core::blind::{ScoringCard, ScoringData};
use crate::core::card::Card;
use crate::core::enums::{Edition, Enhancement, PokerHand, Rank, Seal, Suit};
use crate::core::game::GameState;
use crate::core::hand::HandCard;
use crate::core::joker::Joker;
use crate::core::joker_types::{JokerEdition, JokerKind};

fn card(rank: Rank, suit: Suit) -> Card {
    Card::new(rank, suit, Enhancement::None, Edition::None, Seal::None)
}

fn hand_from_cards(state: &mut GameState, cards: &[Card]) -> Vec<HandCard> {
    let mut hand = Vec::new();
    for card in cards {
        hand.push(state.deck.register_card(card.clone()));
    }
    hand
}

#[test]
fn played_card_retriggers_repeat_card_scoring() {
    let card = Card::new(
        Rank::Ace,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    let mut state = GameState::new(1);
    state
        .jokers
        .add(Joker::create_joker(JokerKind::HangingChad));

    let scoring_data = ScoringData {
        scoring_played_cards: vec![ScoringCard {
            index: 0,
            id: card.id(),
        }],
        ..ScoringData::default()
    };
    let result = {
        let mut fixture_1 = vec![state.deck.register_card(card.clone())];
        execute_hand(
            &mut state,
            &mut fixture_1,
            &mut Vec::new(),
            &[0],
            PokerHand::HighCard,
            scoring_data,
            false,
        )
    };

    assert_eq!(result.chips, 38);
    assert_eq!(result.mult, 1.0);
    assert_eq!(result.score, 38.0);
}

#[test]
fn mime_retriggers_all_held_scoring_jokers() {
    let played = Card::new(
        Rank::Ace,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    let held = Card::new(
        Rank::Queen,
        Suit::Hearts,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    let mut state = GameState::new(2);
    state.jokers.add(Joker::create_joker(JokerKind::Mime));
    state
        .jokers
        .add(Joker::create_joker(JokerKind::ShootTheMoon));

    let scoring_data = ScoringData {
        scoring_played_cards: vec![ScoringCard {
            index: 0,
            id: played.id(),
        }],
        scoring_held_cards: vec![ScoringCard {
            index: 0,
            id: held.id(),
        }],
        ..ScoringData::default()
    };
    let result = {
        let mut fixture_1 = vec![state.deck.register_card(played.clone())];
        let mut fixture_2 = hand_from_cards(&mut state, std::slice::from_ref(&held));
        execute_hand(
            &mut state,
            &mut fixture_1,
            &mut fixture_2,
            &[0],
            PokerHand::HighCard,
            scoring_data,
            false,
        )
    };

    assert_eq!(result.chips, 16);
    assert_eq!(result.mult, 27.0);
    assert_eq!(result.score, 432.0);
}

#[test]
fn steel_is_the_only_held_card_score_without_joker_intervention() {
    let played = Card::new(
        Rank::Ace,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    let held = Card::new(
        Rank::Queen,
        Suit::Hearts,
        Enhancement::Steel,
        Edition::None,
        Seal::None,
    );
    let mut state = GameState::new(3);
    let scoring_data = ScoringData {
        scoring_played_cards: vec![ScoringCard {
            index: 0,
            id: played.id(),
        }],
        scoring_held_cards: vec![ScoringCard {
            index: 0,
            id: held.id(),
        }],
        ..ScoringData::default()
    };

    let result = {
        let mut fixture_1 = vec![state.deck.register_card(played.clone())];
        let mut fixture_2 = hand_from_cards(&mut state, std::slice::from_ref(&held));
        execute_hand(
            &mut state,
            &mut fixture_1,
            &mut fixture_2,
            &[0],
            PokerHand::HighCard,
            scoring_data,
            false,
        )
    };

    assert_eq!(result.chips, 16);
    assert_eq!(result.mult, 1.5);
    assert_eq!(result.score, 24.0);
}

#[test]
fn after_hand_scoring_jokers_apply_after_held_cards() {
    let played = Card::new(
        Rank::Ace,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    let mut state = GameState::new(4);
    state.jokers.add(Joker::create_joker(JokerKind::Acrobat));

    let scoring_data = ScoringData {
        scoring_played_cards: vec![ScoringCard {
            index: 0,
            id: played.id(),
        }],
        ..ScoringData::default()
    };
    let result = {
        let mut fixture_1 = vec![state.deck.register_card(played.clone())];
        execute_hand(
            &mut state,
            &mut fixture_1,
            &mut Vec::new(),
            &[0],
            PokerHand::HighCard,
            scoring_data,
            false,
        )
    };

    assert_eq!(result.chips, 16);
    assert_eq!(result.mult, 3.0);
    assert_eq!(result.score, 48.0);
}

#[test]
fn joker_editions_are_applied_in_the_after_hand_phase() {
    let played = Card::new(
        Rank::Queen,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    let mut state = GameState::new(5);
    let mut sock_and_buskin = Joker::create_joker(JokerKind::SockAndBuskin);
    sock_and_buskin.set_edition(JokerEdition::Polychrome);
    state.jokers.add(sock_and_buskin);

    let scoring_data = ScoringData {
        scoring_played_cards: vec![ScoringCard {
            index: 0,
            id: played.id(),
        }],
        ..ScoringData::default()
    };
    let result = {
        let mut fixture_1 = vec![state.deck.register_card(played.clone())];
        execute_hand(
            &mut state,
            &mut fixture_1,
            &mut Vec::new(),
            &[0],
            PokerHand::HighCard,
            scoring_data,
            false,
        )
    };

    assert_eq!(result.chips, 25);
    assert_eq!(result.mult, 1.5);
    assert_eq!(result.score, 37.0);
}

#[test]
fn blueprint_and_brainstorm_copy_scoring_jokers() {
    let played = card(Rank::Four, Suit::Clubs);

    let blueprint_score = score_scenario(
        &mut [played.clone()],
        &[],
        &[
            Joker::create_joker(JokerKind::Blueprint),
            Joker::create_joker(JokerKind::OnyxAgate),
        ],
    );
    assert_eq!(blueprint_score, 135.0);

    let brainstorm_score = score_scenario(
        &mut [played.clone()],
        &[],
        &[
            Joker::create_joker(JokerKind::OnyxAgate),
            Joker::create_joker(JokerKind::Brainstorm),
        ],
    );
    assert_eq!(brainstorm_score, 135.0);
}

#[test]
fn copy_jokers_delegate_without_replacing_their_collection_entries() {
    let played = card(Rank::Four, Suit::Clubs);
    let (hand_type, scoring_data) = scoring_data_for(&mut [played.clone()], &[]);
    let mut state = GameState::new(6);
    state.jokers.add(Joker::create_joker(JokerKind::Blueprint));
    state.jokers.add(Joker::create_joker(JokerKind::OnyxAgate));

    let before = state
        .jokers
        .as_slice()
        .iter()
        .map(Joker::kind)
        .collect::<Vec<_>>();
    let hand_indices = vec![0];

    {
        let mut fixture_1 = vec![state.deck.register_card(played.clone())];
        execute_hand(
            &mut state,
            &mut fixture_1,
            &mut Vec::new(),
            &hand_indices,
            hand_type,
            scoring_data,
            false,
        )
    };

    let after = state
        .jokers
        .as_slice()
        .iter()
        .map(Joker::kind)
        .collect::<Vec<_>>();
    assert_eq!(after, before);
}

fn scoring_data_for(played: &[Card], held: &[Card]) -> (PokerHand, ScoringData) {
    let played_ids = played.iter().map(Card::id).collect::<Vec<_>>();
    let detected =
        determine_poker_hand(&played_ids, Default::default()).expect("test hand should be valid");
    let scoring_played_cards = detected
        .scoring_card_indices
        .iter()
        .map(|&index| ScoringCard {
            index,
            id: played[index].id(),
        })
        .collect();
    let scoring_held_cards = held
        .iter()
        .enumerate()
        .map(|(index, card)| ScoringCard {
            index,
            id: card.id(),
        })
        .collect();

    (
        detected.hand,
        ScoringData {
            scoring_played_cards,
            scoring_held_cards,
            ..ScoringData::default()
        },
    )
}

fn score_scenario(played: &[Card], held: &[Card], jokers: &[Joker]) -> f32 {
    let (hand_type, scoring_data) = scoring_data_for(played, held);
    let mut state = GameState::new(1000);
    for joker in jokers {
        state.jokers.add(joker.clone());
    }
    let hand_indices = (0..played.len()).collect::<Vec<_>>();
    {
        let mut fixture_1 = played
            .iter()
            .cloned()
            .map(|card| state.deck.register_card(card))
            .collect::<Vec<_>>();
        let mut fixture_2 = hand_from_cards(&mut state, held);
        execute_hand(
            &mut state,
            &mut fixture_1,
            &mut fixture_2,
            &hand_indices,
            hand_type,
            scoring_data,
            false,
        )
    }
    .score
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
        score_scenario(&high_card, &[], &[Joker::create_joker(JokerKind::Acrobat)],),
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
