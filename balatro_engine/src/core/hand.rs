//! Lightweight hand entries and operations on `Vec<HandCard>`.
//! Full cards belong to `Deck`; use `Deck::update_card` to synchronize an entry's
//! packed information and the deck's packed-ID lookup when changing properties.

use crate::core::card::Card;
use crate::core::deck::Deck;
use std::cmp::Reverse;

/// Packed properties for hand detection, plus the stable slot of this occurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandCard {
    pub information: u16,
    pub slot: usize,
}

impl HandCard {
    pub fn id(&self) -> u16 {
        self.information
    }
    pub fn rank(&self) -> u16 {
        self.information >> 11
    }
    pub fn suit(&self) -> u16 {
        (self.information >> 9) & 3
    }
    pub fn enhancement(&self) -> u16 {
        (self.information >> 5) & 15
    }
    pub fn seal(&self) -> u16 {
        (self.information >> 2) & 7
    }
    pub fn edition(&self) -> u16 {
        self.information & 3
    }
}

/// Resolve card state only at boundaries that need full properties.
pub(crate) fn resolve(cards: &[HandCard], deck: &Deck) -> Vec<Card> {
    cards
        .iter()
        .map(|entry| deck.card(entry.slot).expect("live hand slot").clone())
        .collect()
}

pub(crate) fn update_all(
    cards: &mut [HandCard],
    deck: &mut Deck,
    mut update: impl FnMut(&mut Card),
) {
    for entry in cards {
        deck.update_card(entry, |card| update(card))
            .expect("live hand slot");
    }
}

pub(crate) fn sort(cards: &mut [HandCard]) {
    cards.sort_by_key(|card| (Reverse(card.rank()), card.suit()));
}

pub(crate) fn select(cards: &mut Vec<HandCard>, mut positions: Vec<usize>) -> Vec<HandCard> {
    positions.sort_unstable();
    if !crate::core::selection::valid_indices(&positions, cards.len()) {
        return Vec::new();
    }
    let mut selected = Vec::with_capacity(positions.len());
    for &position in positions.iter().rev() {
        selected.push(cards.remove(position));
    }
    selected.reverse();
    selected
}

pub(crate) fn reorder(cards: &mut Vec<HandCard>, order: &[usize]) -> bool {
    if !crate::core::selection::valid_permutation(order, cards.len()) {
        return false;
    }
    let old = cards.clone();
    *cards = order.iter().map(|&index| old[index]).collect();
    true
}
