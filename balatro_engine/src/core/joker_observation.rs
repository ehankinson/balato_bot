//! Tooltip parameters owned by the Joker feature; never resolve copy targets or
//! invoke scoring, updates, random rolls, or concealed Joker modifiers.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum JokerValueKey {
    Chips = 1,
    AddMult = 2,
    XMult = 3,
    Money = 4,
    RequiredCount = 5,
    HandSizeModifier = 6,
    Probability = 7,
    TargetSuit = 8,
    TargetHand = 9,
    TargetRanks = 10,
    HandsModifier = 11,
    DiscardsModifier = 12,
    RerollCostModifier = 13,
    MinMoney = 14,
    StraightFlushSize = 15,
    RetriggerCount = 16,
    GenerationCount = 17,
    RoundsCompleted = 18,
    ActiveHands = 19,
    PerishableRounds = 20,
}

impl JokerValueKey {
    pub(crate) fn is_raw(self) -> bool {
        matches!(
            self,
            Self::Probability
                | Self::TargetSuit
                | Self::TargetHand
                | Self::TargetRanks
                | Self::RoundsCompleted
                | Self::ActiveHands
                | Self::PerishableRounds
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct JokerVisibleValue {
    pub(crate) key: JokerValueKey,
    pub(crate) value: f64,
}

impl Joker {
    pub(crate) fn visible_values(
        &self,
        _blind: &crate::core::blind::Blind,
    ) -> Vec<JokerVisibleValue> {
        use JokerValueKey::*;
        if self.is_face_down() {
            return Vec::new();
        }
        let mut values = Vec::new();
        let mut add = |key, value| values.push(JokerVisibleValue { key, value });
        // Read stored state only. Observation never executes an ability or rolls RNG.
        match &self.state {
            JokerState::AccumulatedChips { chips } => add(Chips, f64::from(*chips)),
            JokerState::AccumulatedMult { mult } => add(AddMult, f64::from(*mult)),
            JokerState::AccumulatedMultiplier { multiplier } => add(XMult, f64::from(*multiplier)),
            JokerState::HandSize { modifier } => add(HandSizeModifier, f64::from(*modifier)),
            JokerState::Money { money } => add(Money, f64::from(*money)),
            JokerState::TargetSuit { suit } => {
                if let Some(suit) = suit {
                    add(TargetSuit, *suit as u8 as f64);
                }
            }
            JokerState::TargetHand { hand } => {
                if let Some(hand) = hand {
                    add(TargetHand, *hand as u8 as f64);
                }
            }
            JokerState::TargetRank { rank } => {
                if let Some(rank) = rank {
                    add(TargetRanks, rank_mask(&[*rank]));
                }
            }
            JokerState::TargetCard { rank, suit } => {
                if let Some(rank) = rank {
                    add(TargetRanks, rank_mask(&[*rank]));
                }
                if let Some(suit) = suit {
                    add(TargetSuit, *suit as u8 as f64);
                }
            }
            JokerState::Castle { chips, suit } => {
                add(Chips, f64::from(*chips));
                if let Some(suit) = suit {
                    add(TargetSuit, *suit as u8 as f64);
                }
            }
            JokerState::Seltzer { hands_remaining } => {
                add(ActiveHands, f64::from(*hands_remaining));
                add(RetriggerCount, 1.0);
            }
            JokerState::Invisible { rounds_completed } => {
                add(RoundsCompleted, f64::from(*rounds_completed))
            }
            JokerState::Yorick {
                discarded_cards,
                multiplier,
            } => {
                add(RequiredCount, f64::from(*discarded_cards));
                add(XMult, f64::from(*multiplier));
            }
            JokerState::Loyalty { hands_played } => {
                add(RequiredCount, f64::from(6 - *hands_played))
            }
            JokerState::Chaos { .. } => {}
            JokerState::None => match self.kind {
                JokerKind::Joker => {
                    add(AddMult, 4f64);
                }
                JokerKind::Greedy => {
                    add(AddMult, 3f64);
                }
                JokerKind::Lusty => {
                    add(AddMult, 3f64);
                }
                JokerKind::Wrathful => {
                    add(AddMult, 3f64);
                }
                JokerKind::Gluttonous => {
                    add(AddMult, 3f64);
                }
                JokerKind::Jolly => {
                    add(AddMult, 8f64);
                }
                JokerKind::Zany => {
                    add(AddMult, 12f64);
                }
                JokerKind::Mad => {
                    add(AddMult, 10f64);
                }
                JokerKind::Crazy => {
                    add(AddMult, 12f64);
                }
                JokerKind::Droll => {
                    add(AddMult, 10f64);
                }
                JokerKind::Sly => {
                    add(Chips, 50f64);
                }
                JokerKind::Wily => {
                    add(Chips, 100f64);
                }
                JokerKind::Clever => {
                    add(Chips, 80f64);
                }
                JokerKind::Devious => {
                    add(Chips, 100f64);
                }
                JokerKind::Crafty => {
                    add(Chips, 80f64);
                }
                JokerKind::Half => {
                    add(AddMult, 20f64);
                    add(RequiredCount, 3f64);
                }
                JokerKind::Stencil => {
                    add(XMult, 1.0f64);
                }
                JokerKind::Mime => {
                    add(RetriggerCount, 1f64);
                }
                JokerKind::Marble => {
                    add(GenerationCount, 1f64);
                }
                JokerKind::EightBall => {
                    add(Probability, 0.25f64);
                    add(GenerationCount, 1f64);
                }
                JokerKind::Misprint => {
                    add(AddMult, 23f64);
                }
                JokerKind::Dusk => {
                    add(RetriggerCount, 1f64);
                }
                JokerKind::Fibonacci => {
                    add(AddMult, 8f64);
                }
                JokerKind::ScaryFace => {
                    add(Chips, 30f64);
                }
                JokerKind::DelayedGratification => {
                    add(Money, 2f64);
                }
                JokerKind::Hack => {
                    add(RetriggerCount, 1f64);
                }
                JokerKind::GrosMichel => {
                    add(AddMult, 15f64);
                }
                JokerKind::EvenSteven => {
                    add(AddMult, 4f64);
                }
                JokerKind::OddTodd => {
                    add(Chips, 31f64);
                }
                JokerKind::Scholar => {
                    add(Chips, 20f64);
                    add(AddMult, 4f64);
                }
                JokerKind::BusinessCard => {
                    add(Money, 2f64);
                    add(Probability, 0.5f64);
                }
                JokerKind::Space => {
                    add(Probability, 0.25f64);
                }
                JokerKind::Egg => {
                    add(Money, 3f64);
                }
                JokerKind::Blackboard => {
                    add(XMult, 3.0f64);
                }
                JokerKind::DNA => {
                    add(GenerationCount, 1f64);
                }
                JokerKind::SixthSense => {
                    add(GenerationCount, 1f64);
                }
                JokerKind::Hiker => {
                    add(Chips, 5f64);
                }
                JokerKind::Faceless => {
                    add(Money, 5f64);
                    add(RequiredCount, 3f64);
                }
                JokerKind::Superposition => {
                    add(GenerationCount, 1f64);
                }
                JokerKind::Cavendish => {
                    add(XMult, 3.0f64);
                }
                JokerKind::CardSharp => {
                    add(XMult, 3.0f64);
                }
                JokerKind::Seance => {
                    add(GenerationCount, 1f64);
                }
                JokerKind::RiffRaff => {
                    add(GenerationCount, 2f64);
                }
                JokerKind::Vagabond => {
                    add(GenerationCount, 1f64);
                }
                JokerKind::Baron => {
                    add(XMult, 1.5f64);
                }
                JokerKind::Photograph => {
                    add(XMult, 2.0f64);
                }
                JokerKind::GiftCard => {
                    add(Money, 1f64);
                }
                JokerKind::ReservedParking => {
                    add(Money, 1f64);
                    add(Probability, 0.5f64);
                }
                JokerKind::Hallucination => {
                    add(Probability, 0.5f64);
                    add(GenerationCount, 1f64);
                }
                JokerKind::Golden => {
                    add(Money, 4f64);
                }
                JokerKind::TradingCard => {
                    add(Money, 3f64);
                    add(RequiredCount, 1f64);
                }
                JokerKind::WalkieTalkie => {
                    add(Chips, 10f64);
                    add(AddMult, 4f64);
                }
                JokerKind::SmileyFace => {
                    add(AddMult, 5f64);
                }
                JokerKind::GoldenTicket => {
                    add(Money, 4f64);
                }
                JokerKind::Acrobat => {
                    add(XMult, 3.0f64);
                }
                JokerKind::SockAndBuskin => {
                    add(RetriggerCount, 1f64);
                }
                JokerKind::Certificate => {
                    add(GenerationCount, 1f64);
                }
                JokerKind::HangingChad => {
                    add(RetriggerCount, 2f64);
                }
                JokerKind::RoughGem => {
                    add(Money, 1f64);
                }
                JokerKind::Bloodstone => {
                    add(XMult, 1.5f64);
                    add(Probability, 0.5f64);
                }
                JokerKind::Arrowhead => {
                    add(Chips, 50f64);
                }
                JokerKind::OnyxAgate => {
                    add(AddMult, 7f64);
                }
                JokerKind::FlowerPot => {
                    add(XMult, 3.0f64);
                }
                JokerKind::SeeingDouble => {
                    add(XMult, 2.0f64);
                }
                JokerKind::Matador => {
                    add(Money, 8f64);
                }
                JokerKind::Duo => {
                    add(XMult, 2.0f64);
                }
                JokerKind::Trio => {
                    add(XMult, 3.0f64);
                }
                JokerKind::Family => {
                    add(XMult, 4.0f64);
                }
                JokerKind::Order => {
                    add(XMult, 3.0f64);
                }
                JokerKind::Tribe => {
                    add(XMult, 2.0f64);
                }
                JokerKind::Stuntman => {
                    add(Chips, 250f64);
                }
                JokerKind::ShootTheMoon => {
                    add(AddMult, 13f64);
                }
                JokerKind::DriversLicense => {
                    add(XMult, 3.0f64);
                }
                JokerKind::Cartomancer => {
                    add(GenerationCount, 1f64);
                }
                JokerKind::BurntJoker => {
                    add(GenerationCount, 1f64);
                }
                JokerKind::Triboulet => {
                    add(XMult, 2.0f64);
                }
                JokerKind::Perkeo => {
                    add(GenerationCount, 1f64);
                }
                _ => {}
            },
        }
        match self.kind {
            JokerKind::Ancient => add(XMult, 1.5),
            JokerKind::Idol => add(XMult, 2.0),
            JokerKind::Loyalty => add(XMult, 4.0),
            JokerKind::ToDoList => add(Money, 4.0),
            JokerKind::MailInRebate => add(Money, 5.0),
            JokerKind::Invisible => add(GenerationCount, 1.0),
            _ => {}
        }
        let modifiers = self.get_modifiers();
        if matches!(self.state, JokerState::None)
            && (modifiers.hand_size_bonus != 0 || modifiers.hand_size_reduction != 0)
        {
            add(
                HandSizeModifier,
                f64::from(modifiers.hand_size_bonus) - f64::from(modifiers.hand_size_reduction),
            );
        }
        if modifiers.hands_modifier != 0 {
            add(HandsModifier, f64::from(modifiers.hands_modifier));
        }
        if modifiers.discards_modifier != 0 {
            add(DiscardsModifier, f64::from(modifiers.discards_modifier));
        }
        if modifiers.credit_limit != 0 {
            add(MinMoney, -f64::from(modifiers.credit_limit));
        }
        if modifiers.four_fingers {
            add(StraightFlushSize, 4.0);
        }
        if let Some(rounds) = self.perishable_rounds() {
            add(PerishableRounds, f64::from(rounds));
        }
        values.sort_by_key(|value| value.key as i32);
        values
    }
}
fn rank_mask(ranks: &[Rank]) -> f64 {
    ranks
        .iter()
        .fold(0u16, |mask, rank| mask | (1 << (*rank as u8 - 2))) as f64
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::game::Game;
    use crate::core::observation::ObservationError;

    #[test]
    fn concealed_nonfinite_joker_values_are_not_read_until_revealed() {
        let mut game = Game::new(601);
        let mut joker = Joker::create_joker(JokerKind::Hologram);
        joker.set_face_down(true);
        game.state.jokers.add(joker);
        let before = game.observe().unwrap();
        let joker = &mut game.state.jokers.jokers[0];
        joker.state = JokerState::AccumulatedMultiplier {
            multiplier: f64::INFINITY,
        };
        assert_eq!(game.observe().unwrap(), before);
        assert!(game.state.jokers.set_face_down_at(0, false));
        assert_eq!(game.observe(), Err(ObservationError::NonFinite));
    }

    #[test]
    fn visible_values_are_read_only_and_do_not_roll_rng() {
        let mut game = Game::new(602);
        game.state
            .acquire_joker(&mut game.blind, Joker::create_joker(JokerKind::EightBall));
        let before = game.state.rng.get_word_pos();
        let first = game.observe().unwrap();
        assert_eq!(game.observe().unwrap(), first);
        assert_eq!(game.state.rng.get_word_pos(), before);
    }
}
