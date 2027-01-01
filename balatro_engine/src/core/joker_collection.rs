//! Owns the ordered Joker lineup, slot capacity, and prepared scoring groups.
use super::{
    Joker,
    groups::{prepare_for_scoring, prepare_native, resolve_copy_index},
};
use crate::core::joker_types::{JokerEdition, JokerExecutionPlan, JokerGroups};
use chacha20::ChaCha12Rng;
use rand::prelude::{IteratorRandom, SliceRandom};

pub struct Jokers {
    pub(super) jokers: Vec<Joker>,
    scoring_groups: JokerGroups,
    /// Total slot limit, including one slot for each owned Negative Joker.
    capacity: usize,
}

impl Jokers {
    pub fn new(capacity: usize) -> Jokers {
        Jokers {
            jokers: Vec::new(),
            scoring_groups: JokerGroups::default(),
            capacity,
        }
    }

    pub fn add(&mut self, joker: Joker) {
        self.insert(self.jokers.len(), joker);
    }

    pub(super) fn insert(&mut self, index: usize, joker: Joker) {
        let negative = joker.edition() == JokerEdition::Negative;
        self.jokers.insert(index, joker);
        if negative {
            self.capacity += 1;
        }
        self.refresh_scoring_groups();
    }

    /// Remove an owned Joker and rebuild the prepared scoring groups.
    /// Panics if index is outside the lineup.
    pub(crate) fn remove(&mut self, index: usize) -> Joker {
        let removed = self.jokers.remove(index);
        if removed.edition() == JokerEdition::Negative {
            self.capacity -= 1;
        }
        self.refresh_scoring_groups();
        removed
    }

    pub(crate) fn scoring_groups(&self) -> &JokerGroups {
        &self.scoring_groups
    }

    /// Resolve copies into an independent execution plan for one scoring pass.
    pub(crate) fn prepare_for_scoring(&self) -> JokerExecutionPlan {
        prepare_for_scoring(&self.jokers)
    }

    /// Called by event handlers after changing copy eligibility or editions.
    pub(super) fn refresh_scoring_groups(&mut self) {
        self.scoring_groups = prepare_native(&self.jokers);
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn can_add(&self, joker: &Joker) -> bool {
        self.jokers.len() < self.capacity() + usize::from(joker.edition() == JokerEdition::Negative)
    }

    pub(crate) fn get(&self, index: usize) -> Option<&Joker> {
        self.jokers.get(index)
    }

    pub fn as_slice(&self) -> &[Joker] {
        &self.jokers
    }

    pub(super) fn reorder_slots(&mut self, order: &[usize]) -> bool {
        if !crate::core::selection::valid_permutation(order, self.jokers.len()) {
            return false;
        }
        let mut old = std::mem::take(&mut self.jokers)
            .into_iter()
            .map(Some)
            .collect::<Vec<_>>();
        self.jokers = order
            .iter()
            .map(|&index| old[index].take().unwrap())
            .collect();
        self.refresh_scoring_groups();
        true
    }

    pub(crate) fn set_edition_at(&mut self, index: usize, edition: JokerEdition) -> bool {
        if index >= self.jokers.len() {
            return false;
        }
        let mut joker = self.remove(index);
        joker.set_edition(edition);
        self.insert(index, joker);
        true
    }

    pub(crate) fn set_debuffed_at(&mut self, index: usize, debuffed: bool) -> bool {
        let Some(joker) = self.jokers.get_mut(index) else {
            return false;
        };
        joker.set_debuffed(debuffed);
        self.refresh_scoring_groups();
        true
    }

    pub(crate) fn set_face_down_at(&mut self, index: usize, face_down: bool) -> bool {
        let Some(joker) = self.jokers.get_mut(index) else {
            return false;
        };
        joker.set_face_down(face_down);
        true
    }

    pub(crate) fn set_all_face_down(&mut self, face_down: bool) {
        for joker in &mut self.jokers {
            joker.set_face_down(face_down);
        }
    }

    pub(crate) fn finish_round_stickers(&mut self) -> i16 {
        let charge = self
            .jokers
            .iter_mut()
            .map(Joker::finish_round_stickers)
            .sum();
        self.refresh_scoring_groups();
        charge
    }

    pub(crate) fn destroy_other_jokers(&mut self, index: usize) -> bool {
        if index >= self.jokers.len() {
            return false;
        }

        for position in (0..self.jokers.len()).rev() {
            if position != index && !self.jokers[position].is_eternal() {
                self.remove(position);
            }
        }
        true
    }

    pub(crate) fn shuffle(&mut self, rng: &mut ChaCha12Rng) {
        self.jokers.shuffle(rng);
        self.refresh_scoring_groups();
    }

    pub(crate) fn disable_random(&mut self, rng: &mut ChaCha12Rng) -> Option<usize> {
        let index = (0..self.jokers.len())
            .filter(|&index| self.jokers.len() == 1 || !self.jokers[index].is_debuffed())
            .choose(rng)?;
        for joker in &mut self.jokers {
            joker.set_debuffed(false);
        }
        self.jokers[index].set_debuffed(true);
        self.refresh_scoring_groups();
        Some(index)
    }

    pub(crate) fn clear_blind_effects(&mut self) {
        for joker in &mut self.jokers {
            joker.set_debuffed(false);
            joker.set_face_down(false);
        }
        self.refresh_scoring_groups();
    }
    pub(crate) fn resolve_copy_index(&self, index: usize) -> Option<usize> {
        resolve_copy_index(&self.jokers, index)
    }
    pub(crate) fn add_slot(&mut self) {
        self.capacity += 1;
    }
    pub(crate) fn add_sell_value(&mut self, index: usize, amount: u16) {
        let joker = &mut self.jokers[index];
        joker.sell_value_bonus = joker.sell_value_bonus.saturating_add(amount);
    }
    pub(crate) fn add_all_sell_values(&mut self, amount: u16) {
        for joker in &mut self.jokers {
            joker.sell_value_bonus = joker.sell_value_bonus.saturating_add(amount);
        }
    }
    pub(crate) fn reorder(&mut self, order: &[usize]) -> bool {
        self.reorder_slots(order)
    }
}
