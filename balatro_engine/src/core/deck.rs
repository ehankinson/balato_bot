use std::collections::{HashMap, VecDeque};

use crate::Suit;
use crate::core::card::Card;
use crate::core::enums::{ALL_RANKS, ALL_SUITS, Decks, Edition, Enhancement, Rank, Seal};
use crate::core::hand::HandCard;
use chacha20::ChaCha12Rng;
use rand::RngExt;
use rand::prelude::IndexedRandom;
use rand::seq::SliceRandom;

const DECK_SIZE: usize = 52;

/// Owns card storage, a packed-information lookup, and the remaining draw order.
/// Drawing moves indices, not cards. Slot indices remain stable until destruction.
pub struct Deck {
    deck_type: Decks,
    cards: Vec<Card>,
    card_id_to_card: HashMap<u16, VecDeque<usize>>,
    card_order: VecDeque<usize>,
}

impl Deck {
    pub fn new(deck_type: Decks, rng: &mut ChaCha12Rng) -> Deck {
        let (cards, card_id_to_card) = Self::build_cards(&deck_type, rng);
        let card_order = (0..DECK_SIZE).collect();

        Deck {
            deck_type,
            cards,
            card_id_to_card,
            card_order,
        }
    }

    pub fn get_borrowed_card_from_card_id(&mut self, id: &u16) -> &Card {
        let queue = self.card_id_to_card.get_mut(id).expect("Invalid Card ID");
        let card_index = queue.pop_front().expect("Card ID entry has no cards");
        queue.push_back(card_index);
        &self.cards[card_index]
    }

    fn get_card_from_card_id(&mut self, id: &u16) -> &mut Card {
        let queue = self.card_id_to_card.get_mut(id).expect("Invalid Card ID");
        let card_index = queue.pop_front().expect("Card ID entry has no cards");
        queue.push_back(card_index);
        &mut self.cards[card_index]
    }

    pub fn shuffle(&mut self, rng: &mut ChaCha12Rng) {
        self.card_order.make_contiguous().shuffle(rng);
    }

    pub fn add_card_to_deck(&mut self, card: Card) {
        let card_id = card.id();

        let index = if let Some(position) = self.cards.iter().position(|card| card.id() == 0) {
            self.cards[position] = card;
            position
        } else {
            let index = self.cards.len();
            self.cards.push(card);
            self.card_order.push_back(index);
            index
        };

        if !self.card_id_to_card.contains_key(&card_id) {
            self.card_id_to_card
                .insert(card_id, VecDeque::from([index]));
        } else {
            self.card_id_to_card
                .entry(card_id)
                .or_default()
                .push_back(index);
        }
    }

    pub fn remove_card_from_deck(&mut self, card: Card) {
        let card_id = card.id();

        let position = self
            .cards
            .iter()
            .position(|card| card.id() == card_id)
            .expect("Can't delete a card that doesn't exist");

        self.cards[position] = Card::default();

        let card_index_queue = self
            .card_id_to_card
            .get_mut(&card_id)
            .expect("There should be a card in the map");

        if card_index_queue.len() > 0 {
            card_index_queue.remove(position);
        }
    }

    pub fn draw_cards(&mut self, amount: usize) -> Vec<u16> {
        let mut hand = vec![0; amount];
        let mut count = 0;
        while count < amount {
            let index = self
                .card_order
                .pop_front()
                .expect("There are no cards in the order");

            let card = &self.cards[index];
            if card.id() == 0 {
                continue;
            }

            hand[count] = card.id();
            count += 1;
        }

        hand
    }

    pub fn update_card(
        &mut self,
        card_id: &u16,
        rank: Option<Rank>,
        suit: Option<Suit>,
        enhancement: Option<Enhancement>,
        edition: Option<Edition>,
        seal: Option<Seal>,
    ) {
        let card_index = self.pull_card_index_from_id(*card_id);
        let card = &mut self.cards[card_index];

        if let Some(rank_change) = rank {
            card.set_rank(rank_change);
        }

        if let Some(suit_change) = suit {
            card.set_suit(suit_change);
        }

        if let Some(enhancement_change) = enhancement {
            card.set_enhancement(enhancement_change);
        }

        if let Some(edition_change) = edition {
            card.set_edition(edition_change);
        }

        if let Some(seal_change) = seal {
            card.set_seal(seal_change);
        }

        let new_card_id = card.card_information;

        if new_card_id == *card_id {
            return; // Nothing has changed here
        }

        let old_queue = self
            .card_id_to_card
            .get_mut(card_id)
            .expect("Updated card must have an old lookup entry");

        old_queue.retain(|&slot| slot != card_index);

        if old_queue.is_empty() {
            self.card_id_to_card.remove(card_id);
        }

        self.card_id_to_card
            .entry(new_card_id)
            .or_default()
            .push_back(card_index);
    }

    fn pull_card_index_from_id(&mut self, card_id: u16) -> usize {
        let queue = self
            .card_id_to_card
            .get_mut(&card_id)
            .expect("We have a card ID, yet missing a queue");
        let index = queue
            .pop_front()
            .expect("We have a queue with a card, yet no index??");
        queue.push_back(index);
        index
    }

    pub fn matching_slots(&self, information: u16) -> Option<&VecDeque<usize>> {
        self.card_id_to_card.get(&information)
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
