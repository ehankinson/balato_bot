use crate::core::card::Card;
use std::cmp::Reverse;

pub struct Hand {
    cards: Vec<Card>,
}

impl Hand {
    pub fn new() -> Hand {
        Hand { cards: Vec::new() }
    }

    pub fn sort(&mut self) {
        self.cards.sort_by_key(|card| (Reverse(card.rank()), card.suit()));
    }

    pub fn hand_size(&self) -> usize {
        self.cards.len()
    }

    pub fn cards(&self) -> &[Card] {
        &self.cards
    }

    pub fn cards_mut(&mut self) -> &mut [Card] {
        &mut self.cards
    }

    pub fn card(&self, index: usize) -> Option<&Card> {
        self.cards.get(index)
    }

    pub fn card_mut(&mut self, index: usize) -> Option<&mut Card> {
        self.cards.get_mut(index)
    }

    pub fn remove_card_at(&mut self, index: usize) -> Option<Card> {
        (index < self.cards.len()).then(|| self.cards.remove(index))
    }

    pub fn add_card(&mut self, card: Card) {
        self.cards.push(card);
    }

    pub fn select_cards(&mut self, mut positions: Vec<usize>) -> Vec<Card> {
        positions.sort_unstable();

        if !crate::core::selection::valid_indices(&positions, self.cards.len()) {
            return Vec::new();
        }

        let mut selected = Vec::with_capacity(positions.len());
        for &position in positions.iter().rev() {
            selected.push(self.cards.remove(position));
        }
        selected.reverse();
        selected
    }

    pub fn reorder(&mut self, order: &[usize]) -> bool {
        if !crate::core::selection::valid_permutation(order, self.cards.len()) {
            return false;
        }
        let mut old = std::mem::take(&mut self.cards)
            .into_iter()
            .map(Some)
            .collect::<Vec<_>>();
        self.cards = order
            .iter()
            .map(|&index| old[index].take().unwrap())
            .collect();
        true
    }

    pub fn take_cards(&mut self) -> Vec<Card> {
        std::mem::take(&mut self.cards)
    }
}
