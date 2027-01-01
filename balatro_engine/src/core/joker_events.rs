//! Joker ability rules. All activation conditions and ability calculations live
//! here. Card rules can edit their borrowed card; GameState applies other actions.
use super::Jokers;
use crate::core::card::Card;
use crate::core::enums::{ALL_RANKS, ALL_SUITS, BossBlinds, Enhancement, PokerHand, Rank, Suit};
use crate::core::joker_types::*;
use crate::core::selection::indices;
use chacha20::ChaCha12Rng;
use rand::prelude::{IndexedRandom, IteratorRandom, RngExt};

pub(crate) fn execute_joker(
    kind: JokerKind,
    state: &mut JokerState,
    event: &mut JokerEvent<'_>,
    game: &JokerGameInfo,
    rng: &mut ChaCha12Rng,
) -> JokerAction {
    match (kind, event) {
        (_, JokerEvent::PlayedCard(info)) if info.card.is_debuffed() => JokerAction::None,
        (JokerKind::SmileyFace, JokerEvent::PlayedCard(info))
            if info.modifiers.is_face(info.card) =>
        {
            JokerAction::AddMult(5.0)
        }
        (JokerKind::Greedy, JokerEvent::PlayedCard(info))
            if info.modifiers.card_has_suit(info.card, Suit::Diamonds) =>
        {
            JokerAction::AddMult(3.0)
        }
        (JokerKind::Lusty, JokerEvent::PlayedCard(info))
            if info.modifiers.card_has_suit(info.card, Suit::Hearts) =>
        {
            JokerAction::AddMult(3.0)
        }
        (JokerKind::Wrathful, JokerEvent::PlayedCard(info))
            if info.modifiers.card_has_suit(info.card, Suit::Spades) =>
        {
            JokerAction::AddMult(3.0)
        }
        (JokerKind::Gluttonous, JokerEvent::PlayedCard(info))
            if info.modifiers.card_has_suit(info.card, Suit::Clubs) =>
        {
            JokerAction::AddMult(3.0)
        }
        (JokerKind::ScaryFace, JokerEvent::PlayedCard(info))
            if info.modifiers.is_face(info.card) =>
        {
            JokerAction::AddChips(30.0)
        }
        (JokerKind::Fibonacci, JokerEvent::PlayedCard(info))
            if ranked(info.card, &[2, 3, 5, 8, 14]) =>
        {
            JokerAction::AddMult(8.0)
        }
        (JokerKind::EvenSteven, JokerEvent::PlayedCard(info))
            if ranked(info.card, &[2, 4, 6, 8, 10]) =>
        {
            JokerAction::AddMult(4.0)
        }
        (JokerKind::OddTodd, JokerEvent::PlayedCard(info))
            if ranked(info.card, &[3, 5, 7, 9, 14]) =>
        {
            JokerAction::AddChips(31.0)
        }
        (JokerKind::Scholar, JokerEvent::PlayedCard(info)) if ranked(info.card, &[14]) => {
            JokerAction::AddChipsAndMult {
                chips: 20.0,
                mult: 4.0,
            }
        }
        (JokerKind::WalkieTalkie, JokerEvent::PlayedCard(info)) if ranked(info.card, &[4, 10]) => {
            JokerAction::AddChipsAndMult {
                chips: 10.0,
                mult: 4.0,
            }
        }
        (JokerKind::Photograph, JokerEvent::PlayedCard(info))
            if indices(info.scoring_mask)
                .find(|&index| info.modifiers.is_face_id(info.hand[index]))
                == Some(info.card_index) =>
        {
            JokerAction::MultiplyMult(2.0)
        }
        (JokerKind::Ancient, JokerEvent::PlayedCard(info)) => {
            let JokerState::TargetSuit { suit } = state else {
                panic!("Ancient Joker requires a target suit")
            };
            if suit.is_some_and(|suit| info.modifiers.card_has_suit(info.card, suit)) {
                JokerAction::MultiplyMult(1.5)
            } else {
                JokerAction::None
            }
        }
        (JokerKind::Idol, JokerEvent::PlayedCard(info)) => {
            let JokerState::TargetCard { rank, suit } = state else {
                panic!("The Idol requires a target card")
            };
            if rank.is_some_and(|rank| ranked(info.card, &[rank as u16]))
                && suit.is_some_and(|suit| info.modifiers.card_has_suit(info.card, suit))
            {
                JokerAction::MultiplyMult(2.0)
            } else {
                JokerAction::None
            }
        }
        (JokerKind::Triboulet, JokerEvent::PlayedCard(info)) if ranked(info.card, &[12, 13]) => {
            JokerAction::MultiplyMult(2.0)
        }
        (JokerKind::Bloodstone, JokerEvent::PlayedCard(info))
            if info.modifiers.card_has_suit(info.card, Suit::Hearts)
                && roll_chance(rng, 0.5, info.modifiers.probability_multiplier) =>
        {
            JokerAction::MultiplyMult(1.5)
        }
        (JokerKind::Arrowhead, JokerEvent::PlayedCard(info))
            if info.modifiers.card_has_suit(info.card, Suit::Spades) =>
        {
            JokerAction::AddChips(50.0)
        }
        (JokerKind::OnyxAgate, JokerEvent::PlayedCard(info))
            if info.modifiers.card_has_suit(info.card, Suit::Clubs) =>
        {
            JokerAction::AddMult(7.0)
        }
        (JokerKind::BusinessCard, JokerEvent::PlayedCard(info))
            if info.modifiers.is_face(info.card)
                && roll_chance(rng, 0.5, info.modifiers.probability_multiplier) =>
        {
            JokerAction::AddMoney(2)
        }
        (JokerKind::GoldenTicket, JokerEvent::PlayedCard(info))
            if info.card.enhancement() == Enhancement::Gold as u16 =>
        {
            JokerAction::AddMoney(4)
        }
        (JokerKind::RoughGem, JokerEvent::PlayedCard(info))
            if info.modifiers.card_has_suit(info.card, Suit::Diamonds) =>
        {
            JokerAction::AddMoney(1)
        }
        (JokerKind::EightBall, JokerEvent::PlayedCard(info))
            if ranked(info.card, &[8])
                && info.consumable_slots > 0
                && roll_chance(rng, 0.25, info.modifiers.probability_multiplier) =>
        {
            JokerAction::GenerateTarot
        }
        (JokerKind::Hiker, JokerEvent::PlayedCard(info)) => {
            info.card.add_permanent_chips(5.0);
            JokerAction::None
        }
        (JokerKind::Wee, JokerEvent::PlayedCard(info)) if ranked(info.card, &[2]) => {
            let JokerState::AccumulatedChips { chips } = state else {
                panic!("Wee Joker requires accumulated chips")
            };
            *chips += 8.0;
            JokerAction::None
        }
        (JokerKind::Castle, JokerEvent::AfterHand(_)) => {
            let JokerState::Castle { chips, .. } = state else {
                panic!("Castle requires accumulated chips")
            };
            JokerAction::AddChips(*chips)
        }
        (JokerKind::Yorick, JokerEvent::AfterHand(_)) => {
            let JokerState::Yorick { multiplier, .. } = state else {
                panic!("Yorick requires discard progress")
            };
            JokerAction::MultiplyMult(*multiplier)
        }
        (JokerKind::DNA, JokerEvent::BeforePlay(info))
            if info.hands_played == 0 && info.played_mask.count_ones() == 1 =>
        {
            JokerAction::CopyCard {
                card_index: info.played_mask.trailing_zeros() as usize,
            }
        }
        (JokerKind::Erosion, JokerEvent::DeckChanged(info) | JokerEvent::Acquired(info)) => {
            let JokerState::AccumulatedMult { mult } = state else {
                panic!("Erosion requires cached mult")
            };
            *mult = f64::from(info.starting_deck_size.saturating_sub(info.full_deck_size)) * 4.0;
            JokerAction::None
        }
        (JokerKind::Hologram, JokerEvent::DeckChanged(info)) => {
            let JokerState::AccumulatedMultiplier { multiplier } = state else {
                panic!("Hologram requires accumulated multiplier")
            };
            *multiplier += f64::from(info.cards_added) * 0.25;
            JokerAction::None
        }
        (JokerKind::Erosion, JokerEvent::AfterHand(_)) => {
            let JokerState::AccumulatedMult { mult } = state else {
                panic!("Erosion requires cached mult")
            };
            JokerAction::AddMult(*mult)
        }
        (JokerKind::Hologram, JokerEvent::AfterHand(_)) => {
            let JokerState::AccumulatedMultiplier { multiplier } = state else {
                panic!("Hologram requires accumulated multiplier")
            };
            JokerAction::MultiplyMult(*multiplier)
        }
        (JokerKind::Wee, JokerEvent::AfterHand(_)) => {
            let JokerState::AccumulatedChips { chips } = state else {
                panic!("Wee Joker requires accumulated chips")
            };
            JokerAction::AddChips(*chips)
        }

        (JokerKind::Joker, JokerEvent::AfterHand(_)) => JokerAction::AddMult(4.0),
        (JokerKind::Jolly, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::Pair, game.modifiers) =>
        {
            JokerAction::AddMult(8.0)
        }
        (JokerKind::Zany, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::ThreeOfAKind, game.modifiers) =>
        {
            JokerAction::AddMult(12.0)
        }
        (JokerKind::Mad, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::TwoPair, game.modifiers) =>
        {
            JokerAction::AddMult(10.0)
        }
        (JokerKind::Crazy, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::Straight, game.modifiers) =>
        {
            JokerAction::AddMult(12.0)
        }
        (JokerKind::Droll, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::Flush, game.modifiers) =>
        {
            JokerAction::AddMult(10.0)
        }
        (JokerKind::Sly, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::Pair, game.modifiers) =>
        {
            JokerAction::AddChips(50.0)
        }
        (JokerKind::Wily, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::ThreeOfAKind, game.modifiers) =>
        {
            JokerAction::AddChips(100.0)
        }
        (JokerKind::Clever, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::TwoPair, game.modifiers) =>
        {
            JokerAction::AddChips(80.0)
        }
        (JokerKind::Devious, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::Straight, game.modifiers) =>
        {
            JokerAction::AddChips(100.0)
        }
        (JokerKind::Crafty, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::Flush, game.modifiers) =>
        {
            JokerAction::AddChips(80.0)
        }
        (JokerKind::Duo, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::Pair, game.modifiers) =>
        {
            JokerAction::MultiplyMult(2.0)
        }
        (JokerKind::Trio, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::ThreeOfAKind, game.modifiers) =>
        {
            JokerAction::MultiplyMult(3.0)
        }
        (JokerKind::Family, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::FourOfAKind, game.modifiers) =>
        {
            JokerAction::MultiplyMult(4.0)
        }
        (JokerKind::Order, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::Straight, game.modifiers) =>
        {
            JokerAction::MultiplyMult(3.0)
        }
        (JokerKind::Tribe, JokerEvent::AfterHand(info))
            if contains_hand(info, PokerHand::Flush, game.modifiers) =>
        {
            JokerAction::MultiplyMult(2.0)
        }
        (JokerKind::Half, JokerEvent::AfterHand(info)) if info.played_mask.count_ones() <= 3 => {
            JokerAction::AddMult(20.0)
        }
        (JokerKind::Stencil, JokerEvent::AfterHand(_)) => JokerAction::MultiplyMult(
            (game.joker_capacity.saturating_sub(game.jokers.len())
                + game
                    .jokers
                    .iter()
                    .filter(|j| j.kind == JokerKind::Stencil)
                    .count()) as f64,
        ),
        (JokerKind::Banner, JokerEvent::AfterHand(info)) => {
            JokerAction::AddChips(f64::from(info.discards_remaining) * 30.0)
        }
        (JokerKind::MysticSummit, JokerEvent::AfterHand(info)) if info.discards_remaining == 0 => {
            JokerAction::AddMult(15.0)
        }
        (JokerKind::Loyalty, JokerEvent::AfterHand(_)) => {
            let JokerState::Loyalty { hands_played } = state else {
                panic!("Loyalty state")
            };
            if *hands_played == 5 {
                JokerAction::MultiplyMult(4.0)
            } else {
                JokerAction::None
            }
        }
        (JokerKind::Misprint, JokerEvent::AfterHand(_)) => {
            JokerAction::AddMult(f64::from(rng.random_range(0..=23)))
        }
        (JokerKind::Steel, JokerEvent::AfterHand(_)) => {
            JokerAction::MultiplyMult(1.0 + game.steel_cards as f64 * 0.2)
        }
        (JokerKind::Stone, JokerEvent::AfterHand(_)) => {
            JokerAction::AddChips(game.stone_cards as f64 * 25.0)
        }
        (JokerKind::Abstract, JokerEvent::AfterHand(_)) => {
            JokerAction::AddMult(game.jokers.len() as f64 * 3.0)
        }
        (JokerKind::Blue, JokerEvent::AfterHand(_)) => {
            JokerAction::AddChips(f64::from(game.remaining_deck_size) * 2.0)
        }
        (JokerKind::Bull, JokerEvent::AfterHand(_)) => {
            JokerAction::AddChips(f64::from(game.money.max(0)) * 2.0)
        }
        (JokerKind::Bootstraps, JokerEvent::AfterHand(_)) => {
            JokerAction::AddMult(f64::from(game.money.max(0) / 5) * 2.0)
        }
        (JokerKind::Supernova, JokerEvent::AfterHand(info)) => JokerAction::AddMult(f64::from(
            game.poker_table[info.hand_type as usize - 1].times_played,
        )),
        (JokerKind::Stuntman, JokerEvent::AfterHand(_)) => JokerAction::AddChips(250.0),
        (JokerKind::Throwback, JokerEvent::AfterHand(_)) => {
            JokerAction::MultiplyMult(1.0 + game.blinds_skipped as f64 * 0.25)
        }
        (JokerKind::Acrobat, JokerEvent::AfterHand(info)) if info.hands_remaining == 1 => {
            JokerAction::MultiplyMult(3.0)
        }
        (JokerKind::DriversLicense, JokerEvent::AfterHand(_)) if game.enhanced_cards >= 16 => {
            JokerAction::MultiplyMult(3.0)
        }
        (JokerKind::Swashbuckler, JokerEvent::AfterHand(_)) => JokerAction::AddMult(
            game.jokers
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != game.joker_index)
                .map(|(_, j)| f64::from(j.sell_value))
                .sum(),
        ),
        (
            JokerKind::BaseballCard,
            JokerEvent::JokerScored {
                rarity: JokerRarity::Uncommon,
            },
        ) => JokerAction::MultiplyMult(1.5),
        (JokerKind::Blackboard, JokerEvent::AfterHand(info))
            if indices(info.held_mask).all(|index| {
                let id = info.hand[index];
                let debuffed = info.debuffed_mask & (1u32 << index) != 0;
                game.modifiers
                    .card_has_flush_suit(id, debuffed, Suit::Clubs)
                    || game
                        .modifiers
                        .card_has_flush_suit(id, debuffed, Suit::Spades)
            }) =>
        {
            JokerAction::MultiplyMult(3.0)
        }
        (JokerKind::FlowerPot, JokerEvent::AfterHand(info))
            if covers_suits(info, 0, 0, game.modifiers) =>
        {
            JokerAction::MultiplyMult(3.0)
        }
        (JokerKind::SeeingDouble, JokerEvent::AfterHand(info))
            if indices(info.scoring_mask).any(|i| {
                game.modifiers.card_has_flush_suit(
                    info.hand[i],
                    info.debuffed_mask & (1u32 << i) != 0,
                    Suit::Clubs,
                ) && indices(info.scoring_mask).any(|j| {
                    j != i
                        && ALL_SUITS.iter().copied().any(|suit| {
                            !game.modifiers.suits_match(suit as u16, Suit::Clubs as u16)
                                && game.modifiers.card_has_flush_suit(
                                    info.hand[j],
                                    info.debuffed_mask & (1u32 << j) != 0,
                                    suit,
                                )
                        })
                })
            }) =>
        {
            JokerAction::MultiplyMult(2.0)
        }
        (JokerKind::CardSharp, JokerEvent::AfterHand(info))
            if game.played_hand_types & (1 << (info.hand_type as u8 - 1)) != 0 =>
        {
            JokerAction::MultiplyMult(3.0)
        }
        (JokerKind::GrosMichel, JokerEvent::AfterHand(_)) => JokerAction::AddMult(15.0),
        (JokerKind::Cavendish, JokerEvent::AfterHand(_)) => JokerAction::MultiplyMult(3.0),
        (JokerKind::GrosMichel, JokerEvent::RoundCompleted { .. })
            if roll_chance(rng, 1.0 / 6.0, game.modifiers.probability_multiplier) =>
        {
            JokerAction::RemoveSelf
        }
        (JokerKind::Cavendish, JokerEvent::RoundCompleted { .. })
            if roll_chance(rng, 1.0 / 1000.0, game.modifiers.probability_multiplier) =>
        {
            JokerAction::RemoveSelf
        }

        (JokerKind::RaisedFist, JokerEvent::HeldCard(info)) if !info.card.is_debuffed() => {
            let lowest = indices(info.held_mask)
                .min_by_key(|&index| Rank::base_chips(Card::get_rank(&info.hand[index])));
            if lowest == Some(info.card_index) {
                JokerAction::AddMult(f64::from(Rank::base_chips(info.card.rank())) * 2.0)
            } else {
                JokerAction::None
            }
        }
        (JokerKind::Baron, JokerEvent::HeldCard(info))
            if !info.card.is_debuffed() && ranked(info.card, &[13]) =>
        {
            JokerAction::MultiplyMult(1.5)
        }
        (JokerKind::ShootTheMoon, JokerEvent::HeldCard(info))
            if !info.card.is_debuffed() && ranked(info.card, &[12]) =>
        {
            JokerAction::AddMult(13.0)
        }
        (JokerKind::ReservedParking, JokerEvent::HeldCard(info))
            if !info.card.is_debuffed()
                && game.modifiers.is_face(info.card)
                && roll_chance(rng, 0.5, game.modifiers.probability_multiplier) =>
        {
            JokerAction::AddMoney(1)
        }

        (
            JokerKind::CeremonialDagger
            | JokerKind::RideTheBus
            | JokerKind::Green
            | JokerKind::RedCard
            | JokerKind::FortuneTeller
            | JokerKind::FlashCard
            | JokerKind::SpareTrousers
            | JokerKind::Popcorn,
            JokerEvent::AfterHand(_),
        ) => JokerAction::AddMult(*mult(state)),
        (
            JokerKind::Runner | JokerKind::SquareJoker | JokerKind::IceCream,
            JokerEvent::AfterHand(_),
        ) => JokerAction::AddChips(*chips(state)),
        (
            JokerKind::Constellation
            | JokerKind::Madness
            | JokerKind::Vampire
            | JokerKind::LuckyCat
            | JokerKind::Campfire
            | JokerKind::Glass
            | JokerKind::HitTheRoad
            | JokerKind::Canio
            | JokerKind::Ramen,
            JokerEvent::AfterHand(_),
        ) => JokerAction::MultiplyMult(*multiplier(state)),
        (JokerKind::Obelisk, JokerEvent::AfterHand(info)) => {
            JokerAction::MultiplyMult(if game.most_played_hand == info.hand_type {
                1.0
            } else {
                *multiplier(state)
            })
        }
        (JokerKind::Green, JokerEvent::DiscardActionCompleted) => {
            let value = mult(state);
            *value = (*value - 1.0).max(0.0);
            JokerAction::None
        }
        (JokerKind::Popcorn, JokerEvent::RoundCompleted { .. }) => {
            let value = mult(state);
            *value = (*value - 4.0).max(0.0);
            if *value == 0.0 {
                JokerAction::RemoveSelf
            } else {
                JokerAction::None
            }
        }
        (JokerKind::Constellation, JokerEvent::PlanetCardUsed) => {
            *multiplier(state) += 0.1;
            JokerAction::None
        }
        (JokerKind::FortuneTeller, JokerEvent::Acquired(_)) => {
            *mult(state) = f64::from(game.tarot_cards_used);
            JokerAction::None
        }
        (JokerKind::FortuneTeller, JokerEvent::TarotCardUsed) => {
            let value = mult(state);
            *value += 1.0;
            JokerAction::None
        }
        (JokerKind::RedCard, JokerEvent::PackSkipped) => {
            let value = mult(state);
            *value += 3.0;
            JokerAction::None
        }
        (JokerKind::FlashCard, JokerEvent::ShopRerolled { .. }) => {
            let value = mult(state);
            *value += 2.0;
            JokerAction::None
        }
        (JokerKind::Campfire, JokerEvent::AfterCardSold) => {
            *multiplier(state) += 0.25;
            JokerAction::None
        }
        (JokerKind::Campfire, JokerEvent::BossBlindCompleted) => {
            *multiplier(state) = 1.0;
            JokerAction::None
        }
        (JokerKind::LuckyCat, JokerEvent::LuckyCardSucceeded) => {
            *multiplier(state) += 0.25;
            JokerAction::None
        }
        (JokerKind::Glass, JokerEvent::CardDestroyed { card })
            if card.enhancement() == Enhancement::Glass as u16 =>
        {
            *multiplier(state) += 0.75;
            JokerAction::None
        }
        (JokerKind::Canio, JokerEvent::CardDestroyed { card })
            if !card.is_debuffed() && game.modifiers.is_face(card) =>
        {
            *multiplier(state) += 1.0;
            JokerAction::None
        }
        (JokerKind::HitTheRoad, JokerEvent::RoundStarted) => {
            *multiplier(state) = 1.0;
            JokerAction::None
        }
        (JokerKind::HitTheRoad, JokerEvent::Discard(info)) => {
            *multiplier(state) += 0.5
                * indices(info.discarded_mask)
                    .filter(|&i| Card::get_rank(&info.hand[i]) == Rank::Jack as u16)
                    .count() as f64;
            JokerAction::None
        }
        (JokerKind::Ramen, JokerEvent::Discard(info)) => {
            let value = multiplier(state);
            *value = (*value - 0.01 * f64::from(info.discarded_mask.count_ones())).max(1.0);
            if *value <= 1.0 {
                JokerAction::RemoveSelf
            } else {
                JokerAction::None
            }
        }
        (JokerKind::Yorick, JokerEvent::Discard(info)) => {
            let JokerState::Yorick {
                discarded_cards,
                multiplier,
            } = state
            else {
                panic!("Yorick state")
            };
            let count = usize::from(*discarded_cards) + info.discarded_mask.count_ones() as usize;
            *multiplier += (count / 23) as f64;
            *discarded_cards = (count % 23) as u8;
            JokerAction::None
        }

        (JokerKind::ToDoList, JokerEvent::BeforePlay(info)) => {
            let JokerState::TargetHand { hand } = state else {
                panic!("To Do List state")
            };
            if *hand == Some(info.hand_type) {
                JokerAction::AddMoney(4)
            } else {
                JokerAction::None
            }
        }
        (JokerKind::Space, JokerEvent::BeforePlay(info))
            if roll_chance(rng, 0.25, game.modifiers.probability_multiplier) =>
        {
            JokerAction::UpgradeHand {
                hand: info.hand_type,
                levels: 1,
            }
        }
        (JokerKind::Vampire, JokerEvent::BeforePlay(info)) => {
            let changes = indices(info.scoring_mask)
                .filter(|&i| {
                    info.debuffed_mask & (1u32 << i) == 0
                        && Card::get_enhancement(&info.hand[i]) != Enhancement::None as u16
                })
                .map(|card_index| CardEnhancementChange {
                    card_index,
                    enhancement: Enhancement::None,
                })
                .collect::<Vec<_>>();
            *multiplier(state) += changes.len() as f64 * 0.1;
            if changes.is_empty() {
                JokerAction::None
            } else {
                JokerAction::ChangeEnhancements(changes)
            }
        }
        (JokerKind::MidasMask, JokerEvent::BeforePlay(info)) => {
            let changes = indices(info.scoring_mask)
                .filter(|&i| {
                    info.debuffed_mask & (1u32 << i) == 0 && game.modifiers.is_face_id(info.hand[i])
                })
                .map(|card_index| CardEnhancementChange {
                    card_index,
                    enhancement: Enhancement::Gold,
                })
                .collect::<Vec<_>>();
            if changes.is_empty() {
                JokerAction::None
            } else {
                JokerAction::ChangeEnhancements(changes)
            }
        }
        (JokerKind::SixthSense, JokerEvent::BeforePlay(info))
            if info.hands_played == 0
                && info.played_mask.count_ones() == 1
                && ranked_id(info.hand[info.played_mask.trailing_zeros() as usize], &[6]) =>
        {
            JokerAction::DestroyPlayedCardAndGenerate {
                card_index: info.played_mask.trailing_zeros() as usize,
                kind: GeneratedConsumable::Spectral,
            }
        }
        (JokerKind::Superposition, JokerEvent::AfterHand(info))
            if game.consumable_slots > 0
                && matches!(
                    info.hand_type,
                    PokerHand::Straight | PokerHand::StraightFlush
                )
                && indices(info.scoring_mask).any(|i| ranked_id(info.hand[i], &[14])) =>
        {
            JokerAction::GenerateTarot
        }
        (JokerKind::Seance, JokerEvent::AfterHand(info))
            if game.consumable_slots > 0 && info.hand_type == PokerHand::StraightFlush =>
        {
            JokerAction::GenerateConsumable {
                kind: GeneratedConsumable::Spectral,
                count: 1,
            }
        }
        (JokerKind::Vagabond, JokerEvent::AfterHand(_))
            if game.consumable_slots > 0 && game.money <= 4 =>
        {
            JokerAction::GenerateTarot
        }
        (JokerKind::Hallucination, JokerEvent::PackOpened(info))
            if info.consumable_slots > 0
                && roll_chance(rng, 0.5, game.modifiers.probability_multiplier) =>
        {
            JokerAction::GenerateTarot
        }
        (JokerKind::Marble, JokerEvent::BlindSelected { .. }) => JokerAction::GenerateStoneCard,
        (JokerKind::RiffRaff, JokerEvent::BlindSelected { .. }) => JokerAction::GenerateJokers {
            rarity: JokerRarity::Common,
            count: 2,
        },
        (JokerKind::Cartomancer, JokerEvent::BlindSelected { .. }) if game.consumable_slots > 0 => {
            JokerAction::GenerateTarot
        }
        (JokerKind::Certificate, JokerEvent::RoundStarted) => JokerAction::GenerateSealedCard,
        (JokerKind::Perkeo, JokerEvent::ShopClosed) => JokerAction::CopyNegativeConsumable,
        (JokerKind::Burglar, JokerEvent::BlindSelected { .. }) => JokerAction::AdjustBlind {
            hands: 3,
            discards: -i16::from(game.discards_remaining),
        },
        (JokerKind::CeremonialDagger, JokerEvent::BlindSelected { .. }) => {
            let index = game.joker_index + 1;
            if index < game.activation_boundary {
                if let Some(right) = game.jokers.get(index).filter(|j| !j.eternal) {
                    let value = mult(state);
                    *value += f64::from(right.sell_value) * 2.0;
                    return JokerAction::RemoveJoker { index };
                }
            }
            JokerAction::None
        }
        (JokerKind::Madness, JokerEvent::BlindSelected { is_boss: false }) => {
            *multiplier(state) += 0.5;
            game.jokers
                .iter()
                .enumerate()
                .filter(|(i, j)| *i != game.joker_index && !j.eternal)
                .map(|(i, _)| i)
                .choose(rng)
                .map_or(JokerAction::None, |index| JokerAction::RemoveJoker {
                    index,
                })
        }
        (JokerKind::MailInRebate, JokerEvent::Discard(info)) => {
            let JokerState::TargetRank { rank } = state else {
                panic!("Mail-In Rebate state")
            };
            JokerAction::AddMoney(
                indices(info.discarded_mask)
                    .filter(|&i| rank.is_some_and(|r| Card::get_rank(&info.hand[i]) == r as u16))
                    .count() as i16
                    * 5,
            )
        }
        (JokerKind::Faceless, JokerEvent::Discard(info))
            if indices(info.discarded_mask & !info.debuffed_mask)
                .filter(|&i| game.modifiers.is_face_id(info.hand[i]))
                .count()
                >= 3 =>
        {
            JokerAction::AddMoney(5)
        }
        (JokerKind::TradingCard, JokerEvent::Discard(info))
            if info.is_discard_action
                && info.discarded_mask.count_ones() == 1
                && game.discards_used == 0 =>
        {
            JokerAction::DestroyDiscardedCard {
                card_index: info.discarded_mask.trailing_zeros() as usize,
                money: 3,
            }
        }
        (JokerKind::BurntJoker, JokerEvent::Discard(info))
            if info.is_discard_action && game.discards_used == 0 =>
        {
            info.hand_type
                .map_or(JokerAction::None, |hand| JokerAction::UpgradeHand {
                    hand,
                    levels: 1,
                })
        }

        (JokerKind::Ancient, JokerEvent::Acquired(_) | JokerEvent::RoundCompleted { .. }) => {
            let JokerState::TargetSuit { suit } = state else {
                panic!("Ancient state")
            };
            *suit = ALL_SUITS.choose(rng).copied();
            JokerAction::None
        }
        (JokerKind::Castle, JokerEvent::Acquired(_) | JokerEvent::RoundCompleted { .. }) => {
            let JokerState::Castle { suit, .. } = state else {
                panic!("Castle state")
            };
            *suit = ALL_SUITS.choose(rng).copied();
            JokerAction::None
        }
        (JokerKind::Castle, JokerEvent::Discard(info)) => {
            let JokerState::Castle { chips, suit } = state else {
                panic!("Castle state")
            };
            *chips += indices(info.discarded_mask)
                .filter(|&i| {
                    info.debuffed_mask & (1 << i) == 0
                        && suit.is_some_and(|s| {
                            game.modifiers.card_has_flush_suit(info.hand[i], false, s)
                        })
                })
                .count() as f64
                * 3.0;
            JokerAction::None
        }
        (JokerKind::Idol, JokerEvent::Acquired(_) | JokerEvent::BlindCompleted { .. }) => {
            let JokerState::TargetCard { rank, suit } = state else {
                panic!("Idol state")
            };
            *rank = ALL_RANKS.choose(rng).copied();
            *suit = ALL_SUITS.choose(rng).copied();
            JokerAction::None
        }
        (JokerKind::MailInRebate, JokerEvent::Acquired(_) | JokerEvent::BlindCompleted { .. }) => {
            let JokerState::TargetRank { rank } = state else {
                panic!("Mail-In Rebate state")
            };
            *rank = ALL_RANKS.choose(rng).copied();
            JokerAction::None
        }
        (JokerKind::ToDoList, JokerEvent::Acquired(_) | JokerEvent::BlindCompleted { .. }) => {
            let JokerState::TargetHand { hand } = state else {
                panic!("To Do List state")
            };
            *hand = game.poker_table[1..].choose(rng).map(|data| data.hand_type);
            JokerAction::None
        }
        (JokerKind::DelayedGratification, JokerEvent::RoundCompleted { .. })
            if game.discards_used == 0 =>
        {
            JokerAction::AddMoney(i16::from(game.discards_remaining) * 2)
        }
        (JokerKind::Egg, JokerEvent::RoundCompleted { .. }) => JokerAction::AddSellValue(3),
        (JokerKind::GiftCard, JokerEvent::RoundCompleted { .. }) => {
            JokerAction::AddAllSellValues(1)
        }
        (JokerKind::Golden, JokerEvent::RoundCompleted { .. }) => JokerAction::AddMoney(4),
        (JokerKind::Cloud9, JokerEvent::RoundCompleted { .. }) => {
            JokerAction::AddMoney(game.nines as i16)
        }
        (JokerKind::ToTheMoon, JokerEvent::RoundCompleted { .. }) => {
            JokerAction::AddMoney(game.money.max(0) / 5)
        }
        (JokerKind::Satellite, JokerEvent::RoundCompleted { .. }) => {
            JokerAction::AddMoney(game.used_planets.count_ones() as i16)
        }
        (JokerKind::Rocket, JokerEvent::RoundCompleted { .. }) => {
            let JokerState::Money { money } = state else {
                panic!("Rocket state")
            };
            JokerAction::AddMoney(*money as i16)
        }
        (JokerKind::Rocket, JokerEvent::BossBlindCompleted) => {
            let JokerState::Money { money } = state else {
                panic!("Rocket state")
            };
            *money = money.saturating_add(2);
            JokerAction::None
        }
        (JokerKind::TurtleBean, JokerEvent::RoundCompleted { .. }) => {
            let JokerState::HandSize { modifier } = state else {
                panic!("Turtle Bean state")
            };
            *modifier = modifier.saturating_sub(1);
            if *modifier == 0 {
                JokerAction::RemoveSelf
            } else {
                JokerAction::RefreshModifiers
            }
        }
        (JokerKind::Invisible, JokerEvent::RoundCompleted { .. }) => {
            let JokerState::Invisible { rounds_completed } = state else {
                panic!("Invisible state")
            };
            *rounds_completed = rounds_completed.saturating_add(1);
            JokerAction::None
        }
        (
            JokerKind::Invisible,
            JokerEvent::JokerSold {
                kind: JokerKind::Invisible,
            },
        ) => {
            let JokerState::Invisible { rounds_completed } = state else {
                panic!("Invisible state")
            };
            if *rounds_completed >= 2 {
                JokerAction::CopyRandomJoker
            } else {
                JokerAction::None
            }
        }
        (
            JokerKind::DietCola,
            JokerEvent::JokerSold {
                kind: JokerKind::DietCola,
            },
        ) => JokerAction::AddDoubleTag,
        (
            JokerKind::Luchador,
            JokerEvent::JokerSold {
                kind: JokerKind::Luchador,
            },
        ) => JokerAction::DisableBoss,
        (
            JokerKind::MrBones,
            JokerEvent::AfterPlayerDeath {
                chips_scored,
                required_chips,
            },
        ) if *chips_scored * 4.0 >= *required_chips => JokerAction::SaveRun,
        (
            JokerKind::Matador,
            JokerEvent::BossAbility {
                boss,
                during_hand_scoring: true,
            },
        ) if matches!(
            boss,
            BossBlinds::Club
                | BossBlinds::Goad
                | BossBlinds::Window
                | BossBlinds::Head
                | BossBlinds::Plante
                | BossBlinds::Pillar
                | BossBlinds::Flint
                | BossBlinds::Eye
                | BossBlinds::Mouth
                | BossBlinds::Psychic
                | BossBlinds::Arm
                | BossBlinds::Ox
                | BossBlinds::VerdantLeaf
        ) =>
        {
            JokerAction::AddMoney(8)
        }
        (JokerKind::ChaosTheClown, JokerEvent::ShopOpened) => {
            let JokerState::Chaos { free_reroll } = state else {
                panic!("Chaos state")
            };
            *free_reroll = true;
            JokerAction::RefreshModifiers
        }
        (JokerKind::ChaosTheClown, JokerEvent::ShopRerolled { free: true })
            if !game.free_reroll_consumed =>
        {
            let JokerState::Chaos { free_reroll } = state else {
                panic!("Chaos state")
            };
            if *free_reroll {
                *free_reroll = false;
                JokerAction::UseFreeReroll
            } else {
                JokerAction::None
            }
        }
        // Passive rules are cached by passive_modifiers; copy kinds are resolved
        // before execution. Neither needs to produce an event action.
        (
            JokerKind::FourFingers
            | JokerKind::CreditCard
            | JokerKind::Pareidolia
            | JokerKind::Splash
            | JokerKind::Shortcut
            | JokerKind::Juggler
            | JokerKind::Drunkard
            | JokerKind::Troubadour
            | JokerKind::Smeared
            | JokerKind::Showman
            | JokerKind::Blueprint
            | JokerKind::MerryAndy
            | JokerKind::OopsAll6s
            | JokerKind::Brainstorm
            | JokerKind::Astronomer
            | JokerKind::Chicot,
            _,
        ) => JokerAction::None,
        _ => JokerAction::None,
    }
}

fn chips(state: &mut JokerState) -> &mut f64 {
    let JokerState::AccumulatedChips { chips } = state else {
        panic!("expected accumulated chips")
    };
    chips
}
fn mult(state: &mut JokerState) -> &mut f64 {
    let JokerState::AccumulatedMult { mult } = state else {
        panic!("expected accumulated mult")
    };
    mult
}
fn multiplier(state: &mut JokerState) -> &mut f64 {
    let JokerState::AccumulatedMultiplier { multiplier } = state else {
        panic!("expected accumulated multiplier")
    };
    multiplier
}
fn ranked(card: &Card, ranks: &[u16]) -> bool {
    ranked_id(card.id(), ranks)
}
fn ranked_id(id: u16, ranks: &[u16]) -> bool {
    Card::get_enhancement(&id) != Enhancement::Stone as u16 && ranks.contains(&Card::get_rank(&id))
}
fn roll_chance(rng: &mut ChaCha12Rng, probability: f32, multiplier: f32) -> bool {
    let probability = probability * multiplier;
    probability >= 1.0 || (probability > 0.0 && rng.random_bool(f64::from(probability)))
}

fn contains_hand(info: &AfterHandInfo<'_>, required: PokerHand, modifiers: JokerModifiers) -> bool {
    let mut ranks = [0u8; 15];
    for index in indices(info.played_mask) {
        let id = info.hand[index];
        if Card::get_enhancement(&id) != Enhancement::Stone as u16 {
            ranks[Card::get_rank(&id) as usize] += 1;
        }
    }
    match required {
        PokerHand::Pair => ranks.iter().any(|&n| n >= 2),
        PokerHand::ThreeOfAKind => ranks.iter().any(|&n| n >= 3),
        PokerHand::FourOfAKind => ranks.iter().any(|&n| n >= 4),
        PokerHand::TwoPair => ranks.iter().filter(|&&n| n >= 2).count() >= 2,
        PokerHand::Straight => {
            let required = if modifiers.four_fingers { 4 } else { 5 };
            let mut values = ranks
                .iter()
                .enumerate()
                .filter_map(|(r, &n)| (n > 0).then_some(r))
                .collect::<Vec<_>>();
            if ranks[14] > 0 {
                values.insert(0, 1);
            }
            values.windows(required).any(|window| {
                window
                    .windows(2)
                    .all(|p| p[1] - p[0] <= if modifiers.straight_gaps { 2 } else { 1 })
            })
        }
        PokerHand::Flush => ALL_SUITS.iter().copied().any(|suit| {
            indices(info.played_mask)
                .filter(|&index| {
                    modifiers.card_has_flush_suit(
                        info.hand[index],
                        info.debuffed_mask & (1u32 << index) != 0,
                        suit,
                    )
                })
                .count()
                >= if modifiers.four_fingers { 4 } else { 5 }
        }),
        _ => info.hand_type == required,
    }
}
fn covers_suits(
    info: &AfterHandInfo<'_>,
    suit: usize,
    used: u32,
    modifiers: JokerModifiers,
) -> bool {
    if suit == ALL_SUITS.len() {
        return true;
    }
    indices(info.scoring_mask & !used).any(|index| {
        modifiers.card_has_flush_suit(
            info.hand[index],
            info.debuffed_mask & (1u32 << index) != 0,
            ALL_SUITS[suit],
        ) && covers_suits(info, suit + 1, used | (1u32 << index), modifiers)
    })
}

/// Only these repeatable effects are copied during non-scoring events. Stored
/// growth and counters are updated by the native instance once per event.
pub(crate) fn copies_event(kind: JokerKind, event: &JokerEvent<'_>) -> bool {
    matches!(
        (kind, event),
        (
            JokerKind::Marble | JokerKind::RiffRaff | JokerKind::Burglar | JokerKind::Cartomancer,
            JokerEvent::BlindSelected { .. }
        ) | (JokerKind::Certificate, JokerEvent::RoundStarted)
            | (JokerKind::Hallucination, JokerEvent::PackOpened(_))
            | (JokerKind::Perkeo, JokerEvent::ShopClosed)
            | (
                JokerKind::DietCola | JokerKind::Luchador,
                JokerEvent::JokerSold { .. }
            )
            | (_, JokerEvent::BossAbility { .. })
            | (
                JokerKind::MailInRebate | JokerKind::Faceless | JokerKind::BurntJoker,
                JokerEvent::Discard(_)
            )
    )
}

impl Jokers {
    pub(crate) fn execute_played_retrigger(
        &self,
        index: usize,
        info: &PlayedRetriggerInfo<'_>,
    ) -> u8 {
        let joker = &self.jokers[index];
        if joker.is_debuffed() || info.card.is_debuffed() {
            return 0;
        }
        match joker.kind {
            JokerKind::Dusk if info.hands_remaining == 1 => 1,
            JokerKind::Hack if info.card.is_low_card() => 1,
            JokerKind::SockAndBuskin if info.modifiers.is_face(info.card) => 1,
            JokerKind::HangingChad
                if indices(info.scoring_mask).next() == Some(info.card_index) =>
            {
                2
            }
            JokerKind::Seltzer => {
                let JokerState::Seltzer { hands_remaining } = joker.state else {
                    panic!("Seltzer requires its remaining duration")
                };
                u8::from(hands_remaining > 0)
            }
            _ => 0,
        }
    }

    pub(crate) fn execute_held_retrigger(&self, index: usize, card: &Card) -> u8 {
        let joker = &self.jokers[index];
        u8::from(joker.kind == JokerKind::Mime && !joker.is_debuffed() && !card.is_debuffed())
    }

    /// The index is already resolved by the event dispatcher or scoring plan.
    pub(crate) fn execute_at(
        &mut self,
        index: usize,
        event: &mut JokerEvent<'_>,
        game: &JokerGameInfo,
        rng: &mut ChaCha12Rng,
    ) -> JokerAction {
        let joker = &mut self.jokers[index];
        let refresh_erosion = joker.kind == JokerKind::Erosion
            && matches!(event, JokerEvent::DeckChanged(_) | JokerEvent::Acquired(_));
        if joker.is_debuffed() && !refresh_erosion {
            return JokerAction::None;
        }
        super::execute_joker(joker.kind, &mut joker.state, event, game, rng)
    }
}

pub(crate) fn passive_modifiers(kind: JokerKind, state: &JokerState) -> JokerModifiers {
    let mut modifiers = JokerModifiers::default();
    match kind {
        JokerKind::FourFingers => modifiers.four_fingers = true,
        JokerKind::Pareidolia => modifiers.all_faces = true,
        JokerKind::Splash => modifiers.splash = true,
        JokerKind::Shortcut => modifiers.straight_gaps = true,
        JokerKind::Smeared => modifiers.smeared_suits = true,
        JokerKind::Showman => modifiers.showman = true,
        JokerKind::OopsAll6s => modifiers.probability_multiplier = 2.0,
        JokerKind::Astronomer => modifiers.free_planets = true,
        JokerKind::Chicot => modifiers.disable_boss = true,
        JokerKind::Juggler => modifiers.hand_size_bonus = 1,
        JokerKind::Stuntman => modifiers.hand_size_reduction = 2,
        JokerKind::TurtleBean => {
            let JokerState::HandSize { modifier } = *state else {
                panic!("Turtle Bean requires hand-size state");
            };
            modifiers.hand_size_bonus = modifier;
        }
        JokerKind::Drunkard => modifiers.discards_modifier = 1,
        JokerKind::MerryAndy => {
            modifiers.hand_size_reduction = 1;
            modifiers.discards_modifier = 3;
        }
        JokerKind::Troubadour => {
            modifiers.hand_size_bonus = 2;
            modifiers.hands_modifier = -1;
        }
        JokerKind::CreditCard => modifiers.credit_limit = 20,
        JokerKind::ChaosTheClown => {
            let JokerState::Chaos { free_reroll } = state else {
                panic!("Chaos state")
            };
            modifiers.free_rerolls = usize::from(*free_reroll);
        }
        _ => {}
    }
    modifiers
}
