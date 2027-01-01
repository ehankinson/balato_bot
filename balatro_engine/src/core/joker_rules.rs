//! Read-only ability and economic rules for the owned Joker lineup.
use super::{Joker, Jokers};
use crate::core::joker_types::{JokerEdition, JokerModifiers};

impl Jokers {
    pub(crate) fn can_duplicate_after_destroy_others(&self, index: usize) -> bool {
        if index >= self.jokers.len() {
            return false;
        }
        let survivors = self
            .jokers
            .iter()
            .enumerate()
            .filter(|(position, joker)| *position == index || joker.is_eternal())
            .map(|(_, joker)| joker)
            .collect::<Vec<_>>();
        let destroyed_negative_slots = self
            .jokers
            .iter()
            .enumerate()
            .filter(|(position, joker)| {
                *position != index
                    && !joker.is_eternal()
                    && joker.edition() == JokerEdition::Negative
            })
            .count();
        survivors.len() < self.capacity() - destroyed_negative_slots
    }

    pub(crate) fn total_sell_value(&self, discount: u8) -> u16 {
        self.jokers
            .iter()
            .map(|joker| joker.sell_value(discount))
            .sum()
    }
}

impl Joker {
    /// This instance's active passive rules. No GameState mutation or RNG use.
    pub(crate) fn get_modifiers(&self) -> JokerModifiers {
        let mut modifiers = JokerModifiers::default();
        if self.is_debuffed() {
            return modifiers;
        }
        modifiers = super::events::passive_modifiers(self.kind, &self.state);
        modifiers
    }
}

/// Rebuild only at lineup/activation changes. Starting from defaults avoids
/// losing shared effects when one of several identical Jokers is removed.
pub(crate) fn collect_modifiers(jokers: &[Joker]) -> JokerModifiers {
    let mut result = JokerModifiers::default();
    for joker in jokers {
        let contribution = joker.get_modifiers();
        result.all_faces |= contribution.all_faces;
        result.splash |= contribution.splash;
        result.straight_gaps |= contribution.straight_gaps;
        result.four_fingers |= contribution.four_fingers;
        result.smeared_suits |= contribution.smeared_suits;
        result.showman |= contribution.showman;
        result.free_planets |= contribution.free_planets;
        result.disable_boss |= contribution.disable_boss;
        result.probability_multiplier *= contribution.probability_multiplier;
        result.hand_size_bonus = result
            .hand_size_bonus
            .saturating_add(contribution.hand_size_bonus);
        result.hand_size_reduction = result
            .hand_size_reduction
            .saturating_add(contribution.hand_size_reduction);
        result.hands_modifier += contribution.hands_modifier;
        result.discards_modifier += contribution.discards_modifier;
        result.credit_limit += contribution.credit_limit;
        result.free_rerolls += contribution.free_rerolls;
    }
    result
}
