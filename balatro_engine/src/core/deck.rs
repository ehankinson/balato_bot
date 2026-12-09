use std::collections::{HashMap, VecDeque};

use crate::core::card::Card;
use crate::core::enums::{ALL_RANKS, ALL_SUITS, Decks, Edition, Enhancement, Rank, Seal};
use crate::core::hand::HandCard;
use chacha20::ChaCha12Rng;
use rand::prelude::IndexedRandom;
use rand::seq::SliceRandom;

const DECK_SIZE: usize = 52;

/// Owns card storage, a packed-information lookup, and the remaining draw order.
/// Drawing moves indices, not cards. Slot indices remain stable until destruction.
pub struct Deck {
    deck_type: Decks,
    cards: Vec<Card>,
    card_id_to_card: HashMap<u16, VecDeque<usize>>,
    card_order: Vec<usize>,
}

impl Deck {
    pub fn new(deck_type: Decks, rng: &mut ChaCha12Rng) -> Deck {
        let (cards, card_id_to_card) = Self::build_cards(&deck_type, rng);
        let card_order = cards
            .iter()
            .enumerate()
            .filter_map(|(slot, card)| (card.id() != 0).then_some(slot))
            .collect();
        Deck {
            deck_type,
            cards,
            card_id_to_card,
            card_order,
        }
    }

    pub fn shuffle(&mut self, rng: &mut ChaCha12Rng) {
        self.card_order.shuffle(rng);
    }

    /// Make all surviving stored cards available for another blind.
    pub fn reset_draw_order(&mut self) {
        self.card_order = self
            .cards
            .iter()
            .enumerate()
            .filter_map(|(slot, card)| (card.id() != 0).then_some(slot))
            .collect();
    }

    /// Store a new card, returning its identity for direct addition to a hand.
    pub fn register_card(&mut self, card: Card) -> HandCard {
        assert_ne!(card.id(), 0, "empty cards cannot be added");
        let slot = self
            .cards
            .iter()
            .position(|card| card.id() == 0)
            .unwrap_or_else(|| {
                let length = self.cards.len();
                self.cards.resize_with(length + 16, Card::default);
                length
            });
        let information = card.id();
        self.card_id_to_card
            .entry(information)
            .or_default()
            .push_back(slot);
        self.cards[slot] = card;
        HandCard { information, slot }
    }

    pub fn add_card_to_deck(&mut self, card: Card) -> HandCard {
        let entry = self.register_card(card);
        self.card_order.push(entry.slot);
        entry
    }

    pub fn remove_card_from_deck(&mut self, entry: HandCard) -> Option<Card> {
        let id = self.card(entry.slot)?.id();
        let slots = self.card_id_to_card.get_mut(&id).unwrap();
        slots.retain(|&slot| slot != entry.slot);
        if slots.is_empty() {
            self.card_id_to_card.remove(&id);
        }
        self.card_order.retain(|&slot| slot != entry.slot);
        Some(std::mem::replace(
            &mut self.cards[entry.slot],
            Card::default(),
        ))
    }

    /// Apply a card change, then update its packed lookup and the caller's entry.
    pub fn update_card<R>(
        &mut self,
        entry: &mut HandCard,
        update: impl FnOnce(&mut Card) -> R,
    ) -> Option<R> {
        let card = self
            .cards
            .get_mut(entry.slot)
            .filter(|card| card.id() != 0)?;
        let old_id = card.id();
        let result = update(card);
        entry.information = card.id();
        if old_id != entry.information {
            let slots = self.card_id_to_card.get_mut(&old_id).unwrap();
            slots.retain(|&slot| slot != entry.slot);
            if slots.is_empty() {
                self.card_id_to_card.remove(&old_id);
            }
            self.card_id_to_card
                .entry(entry.information)
                .or_default()
                .push_back(entry.slot);
        }
        Some(result)
    }

    pub fn draw_cards(&mut self, amount: usize) -> Vec<HandCard> {
        (0..amount.min(self.card_order.len()))
            .map(|_| {
                let slot = self.card_order.pop().unwrap();
                HandCard {
                    information: self.cards[slot].id(),
                    slot,
                }
            })
            .collect()
    }

    /// Draw a specific position without changing any other stored card.
    pub fn take_draw_card(&mut self, position: usize) -> Option<HandCard> {
        if position >= self.card_order.len() {
            return None;
        }
        let slot = self.card_order.remove(position);
        Some(HandCard {
            information: self.cards[slot].id(),
            slot,
        })
    }

    pub fn card(&self, slot: usize) -> Option<&Card> {
        self.cards.get(slot).filter(|card| card.id() != 0)
    }

    pub fn matching_slots(&self, information: u16) -> Option<&VecDeque<usize>> {
        self.card_id_to_card.get(&information)
    }

    pub fn draw_order(&self) -> &[usize] {
        &self.card_order
    }
    pub fn cards(&self) -> Vec<&Card> {
        self.card_order
            .iter()
            .map(|&slot| &self.cards[slot])
            .collect()
    }
    pub(crate) fn card_slots(&self) -> impl Iterator<Item = (usize, &Card)> {
        self.cards
            .iter()
            .enumerate()
            .filter(|(_, card)| card.id() != 0)
    }
    pub fn owned_cards(&self) -> impl Iterator<Item = &Card> {
        self.cards.iter().filter(|card| card.id() != 0)
    }
    pub fn deck_type(&self) -> Decks {
        self.deck_type
    }
    pub fn size(&self) -> u16 {
        self.card_order.len() as u16
    }
    pub fn clear_debuffs(&mut self) {
        for card in &mut self.cards {
            card.set_debuffed(false);
        }
    }
    pub fn clear_play_history(&mut self) {
        for card in &mut self.cards {
            card.clear_play_history();
        }
    }

    fn build_cards(
        deck_type: &Decks,
        rng: &mut ChaCha12Rng,
    ) -> (Vec<Card>, HashMap<u16, VecDeque<usize>>) {
        let mut playing_cards = vec![Card::default(); 64];
        let mut card_id_to_card: HashMap<u16, VecDeque<usize>> = HashMap::new();
        let is_erratic = *deck_type == Decks::Erratic;
        let is_checkered = *deck_type == Decks::Checkered;
        let is_abandoned = *deck_type == Decks::Abandoned;
        for card_index in 0..DECK_SIZE {
            let info_mod = card_index % 13;
            let mut info_div = card_index / 13;
            let suit = if is_erratic {
                *ALL_SUITS.choose(rng).unwrap()
            } else {
                if is_checkered {
                    info_div = match info_div {
                        1 => 0,
                        2 => 3,
                        _ => info_div,
                    };
                }
                ALL_SUITS[info_div]
            };
            let rank = if is_erratic {
                *ALL_RANKS.choose(rng).unwrap()
            } else {
                ALL_RANKS[info_mod]
            };
            if is_abandoned && Rank::is_face_card(rank as u16) {
                continue;
            }
            let card = Card::new(rank, suit, Enhancement::None, Edition::None, Seal::None);
            card_id_to_card
                .entry(card.id())
                .or_default()
                .push_back(card_index);
            playing_cards[card_index] = card;
        }
        (playing_cards, card_id_to_card)
    }
}
impl std::fmt::Display for Deck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} Deck with {} cards",
            self.deck_type,
            self.owned_cards().count()
        )
    }
}
