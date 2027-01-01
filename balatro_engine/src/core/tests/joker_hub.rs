use super::*;
use crate::core::blind::Blind;
use crate::core::card::Card;
use crate::core::enums::{ALL_RANKS, ALL_SUITS, Edition, Enhancement, PokerHand, Rank, Seal, Suit};
use crate::core::game_state::GameState;
use crate::core::joker_types::*;
use crate::core::pack::{BoosterPackKind, BoosterPackSize, ShopPack};
use chacha20::ChaCha12Rng;
use rand::SeedableRng;

fn acquire(state: &mut GameState, joker: Joker) {
    state.acquire_joker(&mut Blind::new(), joker);
}

fn emit(state: &mut GameState, event: JokerEvent<'_>) {
    state.emit_joker_event(&mut Blind::new(), event);
}

fn deck_changed(state: &mut GameState, added: u16, removed: u16) {
    state.deck_changed(&mut Blind::new(), added, removed);
}

fn execute_at(state: &mut GameState, index: usize, event: &mut JokerEvent<'_>) -> JokerAction {
    state.execute_joker_at(&Blind::new(), index, event)
}

fn card(rank: Rank, suit: Suit) -> Card {
    Card::new(rank, suit, Enhancement::None, Edition::None, Seal::None)
}

#[test]
fn supernova_reads_the_current_play_count_from_the_poker_table() {
    let mut game = GameState::new(42);
    acquire(&mut game, Joker::create_joker(JokerKind::Supernova));
    let played = [card(Rank::Two, Suit::Hearts), card(Rank::Two, Suit::Spades)];
    let hand = packed_hand(&played, &[]);
    game.poker_table[PokerHand::HighCard as usize - 1].times_played = 99;

    for count in [7, 8] {
        game.poker_table[PokerHand::Pair as usize - 1].times_played = count;
        let action = execute_at(&mut game, 0, &mut after(&hand, 2, PokerHand::Pair));
        assert_eq!(action, JokerAction::AddMult(f64::from(count)));
    }
}

fn packed_hand(played: &[Card], held: &[Card]) -> [u16; 32] {
    let mut hand = [0; 32];
    for (slot, card) in hand.iter_mut().zip(played.iter().chain(held)) {
        *slot = card.id();
    }
    hand
}
fn after(hand: &[u16; 32], played_count: usize, hand_type: PokerHand) -> JokerEvent<'_> {
    let played_mask = (1u32 << played_count) - 1;
    let held_mask = hand.iter().enumerate().fold(0, |mask, (index, &id)| {
        if id != 0 {
            mask | (1u32 << index)
        } else {
            mask
        }
    }) & !played_mask;
    JokerEvent::AfterHand(AfterHandInfo {
        hand,
        played_mask,
        held_mask,
        scoring_mask: played_mask,
        debuffed_mask: 0,
        hand_type,
        hands_remaining: 1,
        discards_remaining: 0,
    })
}
fn facts(kind: JokerKind) -> JokerGameInfo {
    JokerGameInfo {
        money: 25,
        consumable_slots: 2,
        discards_used: 0,
        discards_remaining: 3,
        remaining_deck_size: 40,
        steel_cards: 3,
        stone_cards: 2,
        enhanced_cards: 20,
        nines: 3,
        blinds_skipped: 2,
        used_planets: 3,
        poker_table: crate::new_poker_table().map(|mut data| {
            data.times_played = 2;
            data
        }),
        played_hand_types: u16::MAX,
        joker_capacity: 5,
        joker_index: 0,
        activation_boundary: 2,
        modifiers: JokerModifiers {
            probability_multiplier: 4.0,
            ..Default::default()
        },
        jokers: vec![
            JokerSummary {
                kind,
                sell_value: 3,
                eternal: false,
            },
            JokerSummary {
                kind: JokerKind::Joker,
                sell_value: 4,
                eternal: false,
            },
        ],
        ..Default::default()
    }
}

#[test]
fn every_kind_has_an_observable_ability_passive_rule_or_copy_direction() {
    let solo = [card(Rank::Six, Suit::Hearts)];
    let faces = [
        card(Rank::Jack, Suit::Hearts),
        card(Rank::Queen, Suit::Clubs),
        card(Rank::King, Suit::Spades),
    ];
    let played = [
        card(Rank::Two, Suit::Hearts),
        card(Rank::Two, Suit::Clubs),
        card(Rank::Two, Suit::Spades),
        Card::new(
            Rank::Jack,
            Suit::Hearts,
            Enhancement::Mult,
            Edition::None,
            Seal::None,
        ),
        card(Rank::Jack, Suit::Spades),
    ];
    let held = [
        card(Rank::Queen, Suit::Hearts),
        card(Rank::King, Suit::Spades),
    ];
    let straight = [
        card(Rank::Ace, Suit::Hearts),
        card(Rank::Two, Suit::Clubs),
        card(Rank::Three, Suit::Diamonds),
        card(Rank::Four, Suit::Spades),
        card(Rank::Five, Suit::Hearts),
    ];
    let flush = [
        card(Rank::Two, Suit::Hearts),
        card(Rank::Three, Suit::Hearts),
        card(Rank::Four, Suit::Hearts),
        card(Rank::Five, Suit::Hearts),
        card(Rank::Six, Suit::Hearts),
    ];
    let four = [
        card(Rank::Two, Suit::Hearts),
        card(Rank::Two, Suit::Clubs),
        card(Rank::Two, Suit::Diamonds),
        card(Rank::Two, Suit::Spades),
        card(Rank::Nine, Suit::Hearts),
    ];
    let solo_hand = packed_hand(&solo, &[]);
    let full_hand = packed_hand(&played, &held);
    let straight_hand = packed_hand(&straight, &[]);
    let flush_hand = packed_hand(&flush, &[]);
    let four_hand = packed_hand(&four, &[]);
    let held_hand = packed_hand(&[], &held);
    let face_hand = packed_hand(&faces, &[]);
    for kind in JokerKind::ALL {
        let mut joker = Joker::create_joker(kind);
        // Hand-completion progression is paused; exercise Loyalty's scoring rule directly.
        if kind == JokerKind::Loyalty {
            joker.state = JokerState::Loyalty { hands_played: 5 };
        }
        let mut rng = ChaCha12Rng::seed_from_u64(100 + kind as u64);
        let mut game = facts(kind);
        let mut observed =
            joker.get_modifiers() != JokerModifiers::default() || joker.definition().copy.is_some();
        let mut events = [
            JokerEvent::Acquired(DeckChangedInfo {
                cards_added: 0,
                cards_removed: 0,
                full_deck_size: 50,
                starting_deck_size: 52,
            }),
            JokerEvent::RoundStarted,
            JokerEvent::BlindSelected { is_boss: false },
            JokerEvent::BeforePlay(BeforePlayInfo {
                hand: &solo_hand,
                played_mask: 1,
                scoring_mask: 1,
                debuffed_mask: 0,
                hand_type: PokerHand::HighCard,
                hands_played: 0,
            }),
            JokerEvent::BeforePlay(BeforePlayInfo {
                hand: &full_hand,
                played_mask: 0b11111,
                scoring_mask: 0b11111,
                debuffed_mask: 0,
                hand_type: PokerHand::FullHouse,
                hands_played: 0,
            }),
            after(&full_hand, played.len(), PokerHand::FullHouse),
            JokerEvent::JokerScored {
                rarity: JokerRarity::Uncommon,
            },
            after(&solo_hand, solo.len(), PokerHand::HighCard),
            after(&straight_hand, straight.len(), PokerHand::Straight),
            after(&flush_hand, flush.len(), PokerHand::StraightFlush),
            after(&four_hand, four.len(), PokerHand::FourOfAKind),
            JokerEvent::Discard(DiscardInfo {
                hand: &solo_hand,
                discarded_mask: 0b1,
                debuffed_mask: 0,
                is_discard_action: true,
                hand_type: Some(PokerHand::HighCard),
            }),
            JokerEvent::Discard(DiscardInfo {
                hand: &face_hand,
                discarded_mask: 0b111,
                debuffed_mask: 0,
                is_discard_action: true,
                hand_type: Some(PokerHand::HighCard),
            }),
            JokerEvent::RoundCompleted { held_cards: &held },
            JokerEvent::BlindCompleted { is_boss: true },
            JokerEvent::DeckChanged(DeckChangedInfo {
                cards_added: 2,
                cards_removed: 0,
                full_deck_size: 52,
                starting_deck_size: 52,
            }),
            JokerEvent::PlanetCardUsed,
            JokerEvent::TarotCardUsed,
            JokerEvent::PackOpened(PackOpenedInfo {
                kind: BoosterPackKind::Arcana,
                consumable_slots: 2,
            }),
            JokerEvent::PackSkipped,
            JokerEvent::CardDestroyed { card: &faces[0] },
            JokerEvent::CardDestroyed {
                card: &Card::new(
                    Rank::Two,
                    Suit::Hearts,
                    Enhancement::Glass,
                    Edition::None,
                    Seal::None,
                ),
            },
            JokerEvent::LuckyCardSucceeded,
            JokerEvent::ShopOpened,
            JokerEvent::ShopRerolled { free: true },
            JokerEvent::AfterCardSold,
            JokerEvent::BossBlindCompleted,
            JokerEvent::JokerSold { kind },
            JokerEvent::AfterPlayerDeath {
                chips_scored: 25.0,
                required_chips: 100.0,
            },
            JokerEvent::ShopClosed,
            JokerEvent::BossAbility {
                boss: crate::core::enums::BossBlinds::Flint,
                during_hand_scoring: true,
            },
        ];
        for event in &mut events {
            let phase = match event {
                JokerEvent::BeforePlay(_) => Some(JokerScoringPhase::BeforePlay),
                JokerEvent::AfterHand(_) => Some(JokerScoringPhase::AfterHand),
                JokerEvent::JokerScored { .. } => Some(JokerScoringPhase::JokerScored),
                _ => None,
            };
            if phase.is_some_and(|phase| !joker.definition().scoring_phases.contains(&phase)) {
                continue;
            }
            let before = joker.state.clone();
            let action = execute_joker(kind, &mut joker.state, event, &game, &mut rng);
            observed |= action != JokerAction::None || joker.state != before;
            if matches!(event, JokerEvent::AfterHand(_)) {
                let money = game.money;
                game.money = 0;
                observed |= execute_joker(kind, &mut joker.state, event, &game, &mut rng)
                    != JokerAction::None;
                game.money = money;
            }
        }
        let mut retrigger_jokers = Jokers::new(1);
        retrigger_jokers.add(joker.clone());
        for rank in ALL_RANKS {
            for suit in ALL_SUITS {
                let mut c = Card::new(
                    rank,
                    suit,
                    if kind == JokerKind::GoldenTicket {
                        Enhancement::Gold
                    } else {
                        Enhancement::None
                    },
                    Edition::None,
                    Seal::None,
                );
                let mut hand = [0; 32];
                hand[0] = c.id();
                if joker
                    .definition()
                    .scoring_phases
                    .contains(&JokerScoringPhase::PlayedRetrigger)
                {
                    let info = PlayedRetriggerInfo {
                        card: &c,
                        card_index: 0,
                        scoring_mask: 1,
                        hands_remaining: 1,
                        modifiers: game.modifiers,
                    };
                    observed |= retrigger_jokers.execute_played_retrigger(0, &info) > 0;
                }
                if joker
                    .definition()
                    .scoring_phases
                    .contains(&JokerScoringPhase::PlayedCard)
                {
                    let before_card = c.scoring_values;
                    let mut event = JokerEvent::PlayedCard(PlayedCardInfo {
                        card: &mut c,
                        card_index: 0,
                        hand: &hand,
                        scoring_mask: 1,
                        consumable_slots: 2,
                        modifiers: game.modifiers,
                    });
                    let before = joker.state.clone();
                    observed |= execute_joker(kind, &mut joker.state, &mut event, &game, &mut rng)
                        != JokerAction::None
                        || joker.state != before
                        || c.scoring_values != before_card;
                }
            }
        }
        for (card_index, c) in held.iter().enumerate() {
            if joker
                .definition()
                .scoring_phases
                .contains(&JokerScoringPhase::HeldRetrigger)
            {
                observed |= retrigger_jokers.execute_held_retrigger(0, c) > 0;
            }
            if joker
                .definition()
                .scoring_phases
                .contains(&JokerScoringPhase::HeldCard)
            {
                let mut event = JokerEvent::HeldCard(HeldCardInfo {
                    card: c,
                    hand: &held_hand,
                    held_mask: 0b11,
                    card_index,
                });
                observed |= execute_joker(kind, &mut joker.state, &mut event, &game, &mut rng)
                    != JokerAction::None;
            }
        }
        assert!(
            observed,
            "{kind:?} has no reachable behavior through its declared phases"
        );
    }
}

#[test]
fn state_growth_and_cached_scoring_are_separate_events() {
    let mut game = GameState::new(1001);
    acquire(&mut game, Joker::create_joker(JokerKind::Constellation));
    emit(&mut game, JokerEvent::PlanetCardUsed);
    emit(&mut game, JokerEvent::PlanetCardUsed);
    let played = [card(Rank::Ace, Suit::Spades)];
    let action = execute_at(
        &mut game,
        0,
        &mut after(
            &packed_hand(&played, &[]),
            played.len(),
            PokerHand::HighCard,
        ),
    );
    let JokerAction::MultiplyMult(value) = action else {
        panic!("expected multiplier")
    };
    assert!((value - 1.2).abs() < 0.0001);
    let before = game.jokers.get(0).unwrap().state.clone();
    execute_at(
        &mut game,
        0,
        &mut after(
            &packed_hand(&played, &[]),
            played.len(),
            PokerHand::HighCard,
        ),
    );
    assert_eq!(game.jokers.get(0).unwrap().state, before);
}

#[test]
fn copied_growth_is_not_applied_twice() {
    let mut game = GameState::new(1002);
    acquire(&mut game, Joker::create_joker(JokerKind::Blueprint));
    acquire(&mut game, Joker::create_joker(JokerKind::Hologram));
    deck_changed(&mut game, 2, 0);
    assert_eq!(
        game.jokers.get(1).unwrap().state,
        JokerState::AccumulatedMultiplier { multiplier: 1.5 }
    );
    assert_eq!(
        game.jokers.prepare_for_scoring().groups.after_hand,
        vec![1, 1]
    );
}

#[test]
fn copied_generation_obeys_slots_and_new_jokers_do_not_activate_recursively() {
    let mut game = GameState::new(1003);
    acquire(&mut game, Joker::create_joker(JokerKind::Blueprint));
    acquire(&mut game, Joker::create_joker(JokerKind::RiffRaff));
    emit(&mut game, JokerEvent::BlindSelected { is_boss: false });
    assert_eq!(game.jokers.as_slice().len(), 5);
    assert_eq!(game.jokers.get(0).unwrap().kind(), JokerKind::Blueprint);
    assert_eq!(game.jokers.get(1).unwrap().kind(), JokerKind::RiffRaff);
}

#[test]
fn dagger_cannot_consume_a_joker_appended_during_the_same_event() {
    let mut game = GameState::new(1004);
    acquire(&mut game, Joker::create_joker(JokerKind::RiffRaff));
    acquire(&mut game, Joker::create_joker(JokerKind::CeremonialDagger));
    emit(&mut game, JokerEvent::BlindSelected { is_boss: false });
    assert_eq!(game.jokers.as_slice().len(), 4);
    assert_eq!(
        game.jokers.get(1).unwrap().state,
        JokerState::AccumulatedMult { mult: 0.0 }
    );
}

#[test]
fn dagger_removal_preserves_the_next_original_activation() {
    let mut game = GameState::new(1005);
    acquire(&mut game, Joker::create_joker(JokerKind::CeremonialDagger));
    acquire(&mut game, Joker::create_joker(JokerKind::Joker));
    acquire(&mut game, Joker::create_joker(JokerKind::RiffRaff));
    emit(&mut game, JokerEvent::BlindSelected { is_boss: false });
    assert_eq!(
        game.jokers.get(0).unwrap().state,
        JokerState::AccumulatedMult { mult: 2.0 }
    );
    assert_eq!(game.jokers.get(1).unwrap().kind(), JokerKind::RiffRaff);
    assert_eq!(game.jokers.as_slice().len(), 4);
}

#[test]
fn eternal_neighbors_are_not_consumed_and_do_not_grow_dagger() {
    let mut game = GameState::new(1006);
    acquire(&mut game, Joker::create_joker(JokerKind::CeremonialDagger));
    let mut eternal = Joker::create_joker(JokerKind::Joker);
    eternal.set_eternal();
    acquire(&mut game, eternal);
    emit(&mut game, JokerEvent::BlindSelected { is_boss: false });
    assert_eq!(game.jokers.as_slice().len(), 2);
    assert_eq!(
        game.jokers.get(0).unwrap().state,
        JokerState::AccumulatedMult { mult: 0.0 }
    );
}

#[test]
fn selling_invisible_copies_a_survivor_after_removing_the_sold_instance() {
    let mut game = GameState::new(1007);
    acquire(&mut game, Joker::create_joker(JokerKind::Invisible));
    let mut survivor = Joker::create_joker(JokerKind::SmileyFace);
    survivor.set_edition(JokerEdition::Negative);
    acquire(&mut game, survivor);
    for _ in 0..2 {
        emit(&mut game, JokerEvent::RoundCompleted { held_cards: &[] });
    }
    assert!(game.sell_joker(&mut Blind::new(), 0).is_some());
    assert_eq!(game.jokers.as_slice().len(), 2);
    assert!(
        game.jokers
            .as_slice()
            .iter()
            .all(|j| j.kind() == JokerKind::SmileyFace)
    );
    assert_eq!(game.jokers.get(1).unwrap().edition(), JokerEdition::None);
}

#[test]
fn round_payouts_are_applied_in_order_using_current_money() {
    let mut game = GameState::new(1008);
    game.money = 1;
    acquire(&mut game, Joker::create_joker(JokerKind::Golden));
    acquire(&mut game, Joker::create_joker(JokerKind::ToTheMoon));
    emit(&mut game, JokerEvent::RoundCompleted { held_cards: &[] });
    assert_eq!(game.money, 6);
}

#[test]
fn one_free_reroll_is_consumed_per_reroll_and_refreshes_next_shop() {
    let mut game = GameState::new(1009);
    for _ in 0..2 {
        acquire(&mut game, Joker::create_joker(JokerKind::ChaosTheClown));
    }
    assert_eq!(game.joker_modifiers.free_rerolls, 2);
    emit(&mut game, JokerEvent::ShopRerolled { free: true });
    assert_eq!(game.joker_modifiers.free_rerolls, 1);
    emit(&mut game, JokerEvent::ShopRerolled { free: true });
    assert_eq!(game.joker_modifiers.free_rerolls, 0);
    emit(&mut game, JokerEvent::ShopOpened);
    assert_eq!(game.joker_modifiers.free_rerolls, 2);
}

#[test]
fn pack_opening_generates_a_tarot_through_the_game_entry_point() {
    let mut game = GameState::new(1010);
    acquire(&mut game, Joker::create_joker(JokerKind::Hallucination));
    acquire(&mut game, Joker::create_joker(JokerKind::OopsAll6s));
    let pack = ShopPack::new(BoosterPackKind::Arcana, BoosterPackSize::Normal, 4);
    let before = game.consumables.len();
    pack.open(&mut game, &mut Blind::new());
    assert_eq!(game.consumables.len(), before + 1);
}

#[test]
fn mr_bones_requires_a_quarter_of_the_target_and_removes_itself_on_success() {
    let mut game = GameState::new(1011);
    acquire(&mut game, Joker::create_joker(JokerKind::MrBones));
    game.counters.life = 0;
    emit(
        &mut game,
        JokerEvent::AfterPlayerDeath {
            chips_scored: 24.0,
            required_chips: 100.0,
        },
    );
    assert_eq!(game.counters.life, 0);
    assert_eq!(game.jokers.as_slice().len(), 1);
    emit(
        &mut game,
        JokerEvent::AfterPlayerDeath {
            chips_scored: 25.0,
            required_chips: 100.0,
        },
    );
    assert_eq!(game.counters.life, 1);
    assert!(game.jokers.as_slice().is_empty());
}

fn score_cards(
    game: &mut GameState,
    played_ids: &[u16],
) -> crate::calculation::execute_hand::ScoreResult {
    let mut hand = [0u16; 32];
    hand[..played_ids.len()].copy_from_slice(played_ids);
    for &id in played_ids {
        let slot = game
            .deck
            .card_slots()
            .filter(|(_, card)| card.id() == id)
            .map(|(slot, _)| slot)
            .last()
            .unwrap();
        game.deck.hold(slot);
    }
    let selected = ((1u64 << played_ids.len()) - 1) as u32;
    let detected =
        crate::calculation::poker::analyze_poker_hand(selected, &hand, game.joker_modifiers);
    let mut groups =
        crate::core::blind::ScoringCardGroups::from_hand(detected.scoring_mask, selected, &hand);
    game.hand = hand;
    crate::calculation::execute_hand::score_hand(
        game,
        &mut Blind::new(),
        detected.hand,
        &mut groups,
        false,
    )
}

#[test]
fn hiker_updates_the_drawn_card_before_matching_undrawn_copies() {
    let mut game = GameState::new(1100);
    acquire(&mut game, Joker::create_joker(JokerKind::Hiker));
    let mut upgraded = card(Rank::Eight, Suit::Hearts);
    upgraded.add_permanent_chips(100.0);
    let other = game.deck.add_card_to_deck(upgraded);
    let selected = game.deck.add_card_to_deck(card(Rank::Eight, Suit::Hearts));
    let selected_id = game.deck.card(selected).id();
    assert_eq!(game.deck.card(other).id(), selected_id);
    let result = score_cards(&mut game, &[selected_id]);
    assert_eq!(result.chips, 13.0);
    assert_eq!(game.deck.card(selected).scoring_values.chips, 13.0);
    assert_eq!(game.deck.card(other).scoring_values.chips, 108.0);
}

#[test]
fn dna_copies_the_selected_occurrence_including_permanent_chips() {
    let mut game = GameState::new(1101);
    acquire(&mut game, Joker::create_joker(JokerKind::DNA));
    let mut source = card(Rank::Nine, Suit::Hearts);
    source.add_permanent_chips(50.0);
    let source = game.deck.add_card_to_deck(source);
    let source_id = game.deck.card(source).id();
    let before = game.deck.full_size();
    score_cards(&mut game, &[source_id]);
    assert_eq!(game.deck.full_size(), before + 1);
    assert!(
        game.deck
            .card_slots()
            .any(|(_, card)| card.scoring_values.chips == 59.0)
    );
    assert_eq!(game.deck.full_size(), before + 1);
}

#[test]
fn vampire_keeps_permanent_chips_when_its_new_packed_id_matches_another_card() {
    let mut game = GameState::new(1102);
    acquire(&mut game, Joker::create_joker(JokerKind::Vampire));
    let mut source = Card::new(
        Rank::Queen,
        Suit::Hearts,
        Enhancement::Mult,
        Edition::None,
        Seal::None,
    );
    source.add_permanent_chips(100.0);
    let source = game.deck.add_card_to_deck(source);
    let source_id = game.deck.card(source).id();
    let result = score_cards(&mut game, &[source_id]);
    assert_eq!(result.chips, 115.0);
    assert!((result.mult - 1.1).abs() < 0.0001);
    assert_eq!(game.deck.card(source).scoring_values.chips, 110.0);
    assert_eq!(
        game.deck.card(source).enhancement(),
        Enhancement::None as u16
    );
}

#[test]
fn sixth_sense_destroys_the_selected_six_and_the_hand_still_completes() {
    let mut game = GameState::new(1103);
    let mut blind = Blind::new();
    game.active_blind = crate::core::blind::BlindKind::Small;
    blind.enter_blind(
        1,
        crate::core::blind::BlindKind::Small,
        crate::core::enums::Stakes::White,
    );
    acquire(&mut game, Joker::create_joker(JokerKind::SixthSense));
    let source = game.deck.add_card_to_deck(card(Rank::Six, Suit::Hearts));
    let source_id = game.deck.card(source).id();
    game.deck.hold(source);
    game.hand[0] = source_id;
    let other = game
        .deck
        .card_slots()
        .find(|&(slot, card)| slot != source && card.id() == source_id)
        .map(|(slot, _)| slot)
        .unwrap();
    assert_ne!(source, other);
    let before = game.deck.full_size();
    let result = blind.execute_hand(0b1, &mut game).unwrap();
    assert_eq!(result, 5.0);
    assert!(!game.deck.is_owned(source));
    assert!(game.deck.is_owned(other));
    assert_eq!(game.deck.full_size(), before - 1);
    assert_eq!(game.consumables.len(), 1);
    assert_eq!(blind.hands_used, 1);
}

#[test]
fn baseball_triggers_after_each_uncommon_joker_instead_of_at_its_own_slot() {
    let mut game = GameState::new(1104);
    let mut trousers = Joker::create_joker(JokerKind::SpareTrousers);
    trousers.state = JokerState::AccumulatedMult { mult: 4.0 };
    acquire(&mut game, trousers);
    acquire(&mut game, Joker::create_joker(JokerKind::Joker));
    acquire(&mut game, Joker::create_joker(JokerKind::BaseballCard));
    let source = game.deck.add_card_to_deck(card(Rank::Ace, Suit::Spades));
    let id = game.deck.card(source).id();
    let result = score_cards(&mut game, &[id]);
    // (1 + 4) * 1.5 + 4, preserving the intervening common Joker.
    assert_eq!(result.mult, 11.5);
    assert_eq!(result.total(), 184.0);
}

#[test]
fn removing_expired_popcorn_does_not_skip_the_next_round_payout() {
    let mut game = GameState::new(1107);
    let mut popcorn = Joker::create_joker(JokerKind::Popcorn);
    popcorn.state = JokerState::AccumulatedMult { mult: 4.0 };
    acquire(&mut game, popcorn);
    acquire(&mut game, Joker::create_joker(JokerKind::Golden));
    let before = game.money;
    emit(&mut game, JokerEvent::RoundCompleted { held_cards: &[] });
    assert_eq!(game.money, before + 4);
    assert_eq!(game.jokers.as_slice().len(), 1);
}

#[test]
fn gift_card_grows_consumables_and_perkeo_preserves_their_sell_bonus() {
    use crate::core::enums::{Consumable, Tarot};
    let mut game = GameState::new(1108);
    acquire(&mut game, Joker::create_joker(JokerKind::GiftCard));
    acquire(&mut game, Joker::create_joker(JokerKind::Perkeo));
    game.add_consumable(Consumable::Tarot(Tarot::Fool)).unwrap();
    let before = game.consumables[0].sell_value();
    emit(&mut game, JokerEvent::RoundCompleted { held_cards: &[] });
    assert_eq!(game.consumables[0].sell_value(), before + 1);
    emit(&mut game, JokerEvent::ShopClosed);
    assert_eq!(game.consumables.len(), 2);
    assert!(game.consumables[1].negative);
    assert_eq!(game.consumables[1].sell_value(), before + 1);
}

#[test]
fn credit_cards_stack_and_purchases_respect_the_exact_credit_boundary() {
    let mut game = GameState::new(1109);
    game.money = -39;
    for _ in 0..2 {
        acquire(&mut game, Joker::create_joker(JokerKind::CreditCard));
    }
    assert!(crate::core::shop::require_funds(&game, 1).is_ok());
    assert_eq!(
        crate::core::shop::require_funds(&game, 2),
        Err(crate::core::shop::ShopError::InsufficientFunds)
    );
}

#[test]
fn real_shop_rerolls_charge_only_after_free_rerolls_are_exhausted() {
    let mut game = GameState::new(1110);
    let mut blind = Blind::new();
    let mut shop = crate::core::shop::ShopState::new();
    for _ in 0..2 {
        acquire(&mut game, Joker::create_joker(JokerKind::ChaosTheClown));
    }
    let before = game.money;
    shop.reroll(&mut game, &mut blind).unwrap();
    shop.reroll(&mut game, &mut blind).unwrap();
    assert_eq!(game.money, before);
    assert_eq!(game.joker_modifiers.free_rerolls, 0);
    assert_eq!(
        shop.reroll(&mut game, &mut blind),
        Err(crate::core::shop::ShopError::InsufficientFunds)
    );
    game.money = 20;
    shop.reroll(&mut game, &mut blind).unwrap();
    assert_eq!(game.money, 15);
}

#[test]
fn supernova_counts_the_current_hand_once() {
    let mut game = GameState::new(1111);
    let mut blind = Blind::new();
    blind.enter_blind(
        1,
        crate::core::blind::BlindKind::Small,
        crate::core::enums::Stakes::White,
    );
    acquire(&mut game, Joker::create_joker(JokerKind::Supernova));
    let source = game.deck.add_card_to_deck(card(Rank::Ace, Suit::Spades));
    let id = game.deck.card(source).id();
    game.deck.hold(source);
    game.hand[0] = id;
    assert!(blind.execute_hand(0b1, &mut game).unwrap() > 0.0);
    assert_eq!(blind.hands_used, 1);
}

#[test]
fn to_do_list_checks_the_hand_once_while_card_jokers_retrigger() {
    for (target, payout) in [(PokerHand::HighCard, 4), (PokerHand::Pair, 0)] {
        let mut game = GameState::new(1114);
        let mut todo = Joker::create_joker(JokerKind::ToDoList);
        todo.state = JokerState::TargetHand { hand: Some(target) };
        game.jokers.add(todo);
        acquire(&mut game, Joker::create_joker(JokerKind::HangingChad));
        acquire(&mut game, Joker::create_joker(JokerKind::SmileyFace));
        let queen = game.deck.add_card_to_deck(card(Rank::Queen, Suit::Spades));
        let queen_id = game.deck.card(queen).id();
        let money = game.money;
        let result = score_cards(&mut game, &[queen_id]);
        assert_eq!(result.total(), 560.0);
        assert_eq!(game.money, money + payout);
    }
}

#[test]
fn the_packed_hand_blind_interface_dispatches_dna_only_on_the_first_play() {
    let mut game = GameState::new(1112);
    acquire(&mut game, Joker::create_joker(JokerKind::DNA));
    game.deck.deal_cards(&mut game.hand, 8);
    let mut blind = crate::core::blind::Blind::new();
    blind.enter_blind(
        1,
        crate::core::blind::BlindKind::Small,
        crate::core::enums::Stakes::White,
    );
    assert!(blind.execute_hand(0b1, &mut game).unwrap() > 0.0);
    assert_eq!(game.hand.iter().filter(|&&id| id != 0).count(), 8);
    assert!(blind.execute_hand(0b10, &mut game).unwrap() > 0.0);
    assert_eq!(game.hand.iter().filter(|&&id| id != 0).count(), 7);
    assert_eq!(blind.hands_used, 2);
}

#[test]
fn execute_discard_triggers_mail_in_rebate_before_clearing_the_hand_slot() {
    let mut game = GameState::new(1115);
    let mut blind = Blind::new();
    game.acquire_joker(&mut blind, Joker::create_joker(JokerKind::MailInRebate));
    game.jokers.jokers[0].state = JokerState::TargetRank {
        rank: Some(Rank::Jack),
    };

    let jack = card(Rank::Jack, Suit::Hearts);
    let slot = game.deck.add_card_to_deck(jack);
    let id = game.deck.card(slot).id();
    game.deck.hold(slot);
    game.hand[7] = id;
    let money_before = game.money;

    blind.execute_discard(&mut game, 0b1000_0000, true).unwrap();

    assert_eq!(game.money, money_before + 5);
    assert_eq!(game.hand[7], 0);
    assert_eq!(blind.discards_used, 1);
}

#[test]
fn execute_hand_pillar_marks_the_copy_in_the_played_position() {
    let mut game = GameState::new(1117);
    let mut blind = Blind::new();
    let first = game.deck.add_card_to_deck(card(Rank::Two, Suit::Hearts));
    let second = game.deck.add_card_to_deck(card(Rank::Two, Suit::Hearts));
    game.deck.hold(first);
    game.deck.hold(second);
    let id = game.deck.card(first).id();
    game.hand[0] = id;
    game.hand[1] = id;
    let slots = game.deck.hand_slots(&game.hand);
    let played_slot = slots[1].unwrap();
    let other_slot = slots[0].unwrap();

    assert!(blind.execute_hand(0b10, &mut game).unwrap() > 0.0);

    assert!(game.deck.was_played_this_ante(played_slot));
    assert!(!game.deck.was_played_this_ante(other_slot));
}

fn copies_of(game: &GameState, id: u16) -> usize {
    game.deck
        .card_slots()
        .filter(|(_, card)| card.id() == id)
        .count()
}

fn hand_of_identical_twos_with_bonus_on_second_copy() -> GameState {
    let mut game = GameState::new(1118);
    let first = game.deck.add_card_to_deck(card(Rank::Two, Suit::Hearts));
    let second = game.deck.add_card_to_deck(card(Rank::Two, Suit::Hearts));
    game.deck.hold(first);
    game.deck.hold(second);
    game.deck
        .edit_card(second, |card| card.add_permanent_chips(50.0));
    game.hand[0] = game.deck.card(first).id();
    game.hand[1] = game.deck.card(second).id();
    game
}

#[test]
fn execute_hand_scores_the_copy_in_each_position_for_identical_cards() {
    let mut game = hand_of_identical_twos_with_bonus_on_second_copy();
    let mut blind = Blind::new();
    let bonused = blind.execute_hand(0b10, &mut game).unwrap();
    let mut game = hand_of_identical_twos_with_bonus_on_second_copy();
    let mut blind = Blind::new();
    let plain = blind.execute_hand(0b1, &mut game).unwrap();

    assert!(bonused > plain);
}

#[test]
fn execute_discard_generates_a_tarot_for_purple_seals_unless_debuffed() {
    let purple = Card::new(
        Rank::Six,
        Suit::Hearts,
        Enhancement::None,
        Edition::None,
        Seal::Purple,
    );
    let mut game = GameState::new(1119);
    let mut blind = Blind::new();
    let slot = game.deck.add_card_to_deck(purple.clone());
    let id = game.deck.card(slot).id();
    game.deck.hold(slot);
    game.hand[0] = id;

    blind.execute_discard(&mut game, 0b1, true).unwrap();

    assert_eq!(game.consumables.len(), 1);

    let mut debuffed = purple;
    debuffed.set_debuffed(true);
    let mut game = GameState::new(1119);
    let mut blind = Blind::new();
    let slot = game.deck.add_card_to_deck(debuffed);
    let id = game.deck.card(slot).id();
    game.deck.hold(slot);
    game.hand[0] = id;

    blind.execute_discard(&mut game, 0b1, true).unwrap();

    assert!(game.consumables.is_empty());
    assert_eq!(blind.discards_used, 1);
}

#[test]
fn non_player_discard_clears_the_selected_card_without_spending_a_discard() {
    let mut game = GameState::new(1120);
    let mut blind = Blind::new();
    game.deck
        .add_to_hand(&mut game.hand, card(Rank::Six, Suit::Hearts));
    game.deck
        .add_to_hand(&mut game.hand, card(Rank::Six, Suit::Hearts));
    let id = game.hand[1];

    blind.execute_discard(&mut game, 0b1, false).unwrap();

    assert_eq!(game.hand[0], 0);
    assert_eq!(game.hand[1], id);
    assert_eq!(blind.discards_used, 0);
}

#[test]
fn execute_discard_trading_card_destroys_the_discarded_card_at_its_hand_position() {
    let mut game = GameState::new(1116);
    let mut blind = Blind::new();
    game.acquire_joker(&mut blind, Joker::create_joker(JokerKind::TradingCard));

    game.deck
        .add_to_hand(&mut game.hand, card(Rank::Two, Suit::Clubs));
    game.deck
        .add_to_hand(&mut game.hand, card(Rank::Three, Suit::Clubs));
    game.deck
        .add_to_hand(&mut game.hand, card(Rank::Four, Suit::Clubs));
    game.deck
        .add_to_hand(&mut game.hand, card(Rank::Six, Suit::Hearts));
    game.deck.take_from_hand(&mut game.hand, 0b110);
    let kept_id = game.hand[0];
    let discarded_id = game.hand[3];
    let money_before = game.money;
    let copies_before = copies_of(&game, discarded_id);
    let kept_copies_before = copies_of(&game, kept_id);

    blind.execute_discard(&mut game, 0b1000, true).unwrap();

    assert_eq!(game.money, money_before + 3);
    assert_eq!(game.hand[3], 0);
    assert_eq!(game.hand[0], kept_id);
    assert_eq!(copies_of(&game, discarded_id), copies_before - 1);
    assert_eq!(copies_of(&game, kept_id), kept_copies_before);
}
