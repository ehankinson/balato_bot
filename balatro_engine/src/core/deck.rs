use crate::core::card::Card;
use crate::core::enums::{ALL_RANKS, ALL_SUITS, Decks, Edition, Enhancement, Rank, Seal};
use crate::core::hand::Hand;
use chacha20::ChaCha12Rng;
use rand::prelude::IndexedRandom;
use rand::seq::SliceRandom;

const DECK_SIZE: u8 = 52;
const BASE_HAND_SIZE: i8 = 8;

pub struct Deck {
    composition_uncertain: bool,
    deck_type: Decks,
    hand_size_modifier: i8,
    starting_size: u16,
    cards: Vec<Card>,
    discarded_cards: Vec<Card>,
}

impl Deck {
    pub fn new(deck_type: Decks, rng: &mut ChaCha12Rng) -> Deck {
        let cards = Deck::build_cards(&deck_type, rng);
        let hand_size_modifier = match deck_type {
            Decks::Painted => 2,
            _ => 0,
        };

        let mut deck = Deck {
            composition_uncertain: false,
            deck_type,
            hand_size_modifier,
            starting_size: cards.len() as u16,
            cards,
            discarded_cards: Vec::with_capacity(64),
        };

        deck.shuffle(rng);
        deck
    }

    pub fn add_card_to_deck(&mut self, card: Card) {
        self.cards.push(card);
    }

    pub fn shuffle(&mut self, rng: &mut ChaCha12Rng) {
        self.cards.shuffle(rng);
    }

    pub fn draw_card(&mut self) -> Option<Card> {
        self.cards.pop()
    }

    pub fn draw_cards(&mut self, amount: usize) -> Vec<Card> {
        (0..amount).filter_map(|_| self.draw_card()).collect()
    }

    pub fn deal_cards(&mut self, hand: &mut Hand, amount: usize) {
        for _ in 0..amount {
            if let Some(card) = self.draw_card() {
                hand.add_card(card);
            }
        }

        hand.sort();
    }

    pub fn discard_card(&mut self, card: Card) {
        self.discarded_cards.push(card);
    }

    pub fn discard_cards(&mut self, cards: Vec<Card>) {
        self.discarded_cards.extend(cards);
    }

    pub fn reset_deck(&mut self) {
        self.cards.append(&mut self.discarded_cards);
    }

    pub fn remove_card_at(&mut self, index: usize) -> Option<Card> {
        (index < self.cards.len()).then(|| self.cards.remove(index))
    }

    pub fn cards(&self) -> &[Card] {
        &self.cards
    }

    pub fn record_destruction(&mut self, card: &Card) {
        self.composition_uncertain |= card.is_face_down();
    }

    pub fn composition_uncertain(&self) -> bool {
        self.composition_uncertain
    }

    pub fn discarded_cards(&self) -> &[Card] {
        &self.discarded_cards
    }

    pub fn card(&self, index: usize) -> Option<&Card> {
        self.cards.get(index)
    }

    pub fn deck_type(&self) -> Decks {
        self.deck_type
    }

    pub fn card_mut(&mut self, index: usize) -> Option<&mut Card> {
        self.cards.get_mut(index)
    }

    pub fn clear_debuffs(&mut self) {
        for card in &mut self.cards {
            card.set_debuffed(false);
        }
        for card in &mut self.discarded_cards {
            card.set_debuffed(false);
        }
    }

    pub fn clear_play_history(&mut self) {
        for card in self.cards.iter_mut().chain(&mut self.discarded_cards) {
            card.clear_play_history();
        }
    }

    pub fn size(&self) -> u16 {
        self.cards.len() as u16
    }

    pub fn starting_size(&self) -> u16 {
        self.starting_size
    }

    pub fn hand_size(&self) -> i32 {
        i32::from(BASE_HAND_SIZE) + i32::from(self.hand_size_modifier)
    }

    pub fn discard_modifier(&self) -> i8 {
        match self.deck_type {
            Decks::Red => 1,
            _ => 0,
        }
    }

    pub fn adjust_hand_size(&mut self, amount: i8) {
        if amount >= 0 {
            self.hand_size_modifier = self.hand_size_modifier.saturating_add(amount);
        } else {
            self.hand_size_modifier = self
                .hand_size_modifier
                .saturating_sub(amount.unsigned_abs() as i8);
        }
    }

    pub fn consumable_slot_modifier(&self) -> i8 {
        match self.deck_type {
            Decks::Nebula => -1,
            _ => 0,
        }
    }

    pub fn remove_cards_of_rank(&mut self, rank: Rank, amount: usize) -> Vec<Card> {
        let mut remaining = amount;
        let mut removed = Vec::new();
        self.cards.retain(|card| {
            if remaining > 0 && card.rank() == rank as u16 {
                remaining -= 1;
                removed.push(card.clone());
                false
            } else {
                true
            }
        });
        removed
    }

    #[cfg(test)]
    pub fn remove_cards(&mut self, amount: usize) {
        let new_length = self.cards.len().saturating_sub(amount);
        self.cards.truncate(new_length);
    }

    fn build_cards(deck_type: &Decks, rng: &mut ChaCha12Rng) -> Vec<Card> {
        let mut vec = Vec::with_capacity(64);
        if deck_type == &Decks::Erratic {
            for _ in 0..DECK_SIZE {
                vec.push(Card::new(
                    *ALL_RANKS.choose(rng).unwrap(),
                    *ALL_SUITS.choose(rng).unwrap(),
                    Enhancement::None,
                    Edition::None,
                    Seal::None,
                ))
            }
        } else {
            for rank in ALL_RANKS {
                if deck_type == &Decks::Abandoned && Rank::is_face_card(rank as u16) {
                    continue;
                }

                for suit in ALL_SUITS {
                    let suit = if *deck_type == Decks::Checkered {
                        match suit {
                            crate::core::enums::Suit::Clubs => crate::core::enums::Suit::Spades,
                            crate::core::enums::Suit::Diamonds => crate::core::enums::Suit::Hearts,
                            _ => suit,
                        }
                    } else {
                        suit
                    };
                    vec.push(Card::new(
                        rank,
                        suit,
                        Enhancement::None,
                        Edition::None,
                        Seal::None,
                    ))
                }
            }
        }

        vec
    }
}

impl std::fmt::Display for Deck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} Deck with {} cards",
            self.deck_type,
            self.cards.len()
        )
    }
}
