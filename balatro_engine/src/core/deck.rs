use std::cmp::Reverse;
use std::collections::VecDeque;

use crate::core::card::Card;
use crate::core::enums::{ALL_RANKS, ALL_SUITS, Decks, Edition, Enhancement, Rank, Seal};
use chacha20::ChaCha12Rng;
use rand::prelude::IndexedRandom;
use rand::seq::SliceRandom;

const DECK_SIZE: usize = 52;

/// Owns every card copy by slot. A copy is in the draw pile, in hand, or out of play.
/// Hand positions store packed card IDs; `held` tells `hand_slots` which copy each ID refers to.
pub struct Deck {
    deck_type: Decks,
    cards: Vec<Card>,
    card_order: VecDeque<usize>,
    held: u128,
    played_cards_this_ante: u128,
}

impl Deck {
    pub fn new(deck_type: Decks, rng: &mut ChaCha12Rng) -> Deck {
        let cards = Self::build_cards(&deck_type, rng);
        let card_order = (0..DECK_SIZE).collect();

        Deck {
            deck_type,
            cards,
            card_order,
            held: 0,
            played_cards_this_ante: 0,
        }
    }

    pub fn shuffle(&mut self, rng: &mut ChaCha12Rng) {
        self.card_order.make_contiguous().shuffle(rng);
    }

    /// New copies join the draw pile. Reuses the first empty slot.
    pub fn add_card_to_deck(&mut self, card: Card) -> usize {
        let slot = match self.cards.iter().position(|card| card.id() == 0) {
            Some(slot) => {
                self.cards[slot] = card;
                slot
            }
            None => {
                self.cards.push(card);
                self.cards.len() - 1
            }
        };
        self.card_order.push_back(slot);
        slot
    }

    /// Removes a copy and clears its held and played state, since its slot can be reused.
    pub fn remove_card_from_deck(&mut self, slot: usize) -> Card {
        assert!(self.is_owned(slot), "slot {slot} holds no card");
        let card = std::mem::replace(&mut self.cards[slot], Card::default());
        self.card_order.retain(|&position| position != slot);
        let bit = Self::slot_bit(slot);
        self.held &= !bit;
        self.played_cards_this_ante &= !bit;
        card
    }

    /// Empties `hand`, then deals up to `target` cards from the draw pile and sorts by rank.
    /// Returns how many cards were dealt; an exhausted pile leaves the rest empty.
    pub fn deal_cards(&mut self, hand: &mut [u16; 32], target: usize) -> usize {
        self.clear_hand(hand);
        let dealt = self.draw_into_empty(hand, target.min(hand.len())).len();
        self.sort_hand(hand);
        dealt
    }

    /// Fills the first empty positions from the draw pile, with the drawn cards sorted by rank.
    /// Returns the positions filled.
    pub(crate) fn draw_into_empty(&mut self, hand: &mut [u16; 32], amount: usize) -> Vec<usize> {
        let empty = hand
            .iter()
            .enumerate()
            .filter_map(|(index, &id)| (id == 0).then_some(index))
            .take(amount)
            .collect::<Vec<_>>();
        let mut drawn = Vec::new();
        for _ in 0..empty.len() {
            let Some(&slot) = self.card_order.front() else {
                break;
            };
            self.hold(slot);
            drawn.push(slot);
        }
        drawn.sort_by_key(|&slot| {
            let id = self.cards[slot].id();
            (Reverse(Card::get_rank(&id)), Card::get_suit(&id))
        });
        let positions = empty[..drawn.len()].to_vec();
        for (&index, &slot) in positions.iter().zip(&drawn) {
            hand[index] = self.cards[slot].id();
        }
        positions
    }

    /// Adds a new copy straight into the first empty hand position.
    /// Panics when all 32 hand positions are occupied; the array must be enlarged instead.
    pub(crate) fn add_to_hand(&mut self, hand: &mut [u16; 32], card: Card) -> usize {
        let index = hand
            .iter()
            .position(|&id| id == 0)
            .expect("hand array is full; enlarge the hand array");
        let slot = self.add_card_to_deck(card);
        self.hold(slot);
        hand[index] = self.cards[slot].id();
        index
    }

    /// Removes the selected hand positions and returns the slots that left the hand.
    /// A selected position already emptied by a joker (for example, a destroyed card) is skipped.
    pub(crate) fn take_from_hand(&mut self, hand: &mut [u16; 32], selected: u32) -> Vec<usize> {
        let slots = self.hand_slots(hand);
        let mut taken = Vec::new();
        for index in crate::core::selection::indices(selected) {
            let Some(slot) = slots[index] else {
                continue;
            };
            self.held &= !Self::slot_bit(slot);
            hand[index] = 0;
            taken.push(slot);
        }
        taken
    }

    /// Sort a hand by rank descending, then suit, matching the deal order.
    pub fn sort_hand(&self, hand: &mut [u16; 32]) {
        hand.sort_by_key(|id| (Reverse(Card::get_rank(id)), Card::get_suit(id)));
    }

    /// Maps each occupied hand position to a distinct held copy with the same ID.
    pub(crate) fn hand_slots(&self, hand: &[u16; 32]) -> [Option<usize>; 32] {
        let mut slots = [None; 32];
        let mut used = 0u128;
        for (index, &id) in hand.iter().enumerate() {
            if id == 0 {
                continue;
            }
            let slot = (0..self.cards.len())
                .find(|&slot| {
                    let bit = Self::slot_bit(slot);
                    self.held & bit != 0 && used & bit == 0 && self.cards[slot].id() == id
                })
                .expect("hand id has a held copy");
            used |= Self::slot_bit(slot);
            slots[index] = Some(slot);
        }
        slots
    }

    pub(crate) fn hand_card(&self, hand: &[u16; 32], index: usize) -> &Card {
        let slot = self.hand_slots(hand)[index].expect("occupied hand position");
        self.card(slot)
    }

    pub(crate) fn resolve_hand(&self, hand: &[u16; 32]) -> Vec<Card> {
        self.hand_slots(hand)
            .into_iter()
            .flatten()
            .map(|slot| self.card(slot).clone())
            .collect()
    }

    /// Applies `edit` to every card in hand, then rewrites the hand's IDs.
    pub(crate) fn update_hand(&mut self, hand: &mut [u16; 32], mut edit: impl FnMut(&mut Card)) {
        let slots = self.hand_slots(hand);
        for (index, slot) in slots.into_iter().enumerate() {
            if let Some(slot) = slot {
                self.edit_card(slot, |card| edit(card));
                hand[index] = self.cards[slot].id();
            }
        }
    }

    pub(crate) fn update_hand_card<T>(
        &mut self,
        hand: &mut [u16; 32],
        index: usize,
        edit: impl FnOnce(&mut Card) -> T,
    ) -> T {
        let slot = self.hand_slots(hand)[index].expect("occupied hand position");
        let result = self.edit_card(slot, edit);
        hand[index] = self.cards[slot].id();
        result
    }

    pub(crate) fn edit_card<T>(&mut self, slot: usize, edit: impl FnOnce(&mut Card) -> T) -> T {
        assert!(self.is_owned(slot), "slot {slot} holds no card");
        edit(&mut self.cards[slot])
    }

    /// Debuff is part of the packed ID, so the hand's IDs are rewritten after changing it.
    pub(crate) fn update_debuffs(
        &mut self,
        hand: &mut [u16; 32],
        mut debuffed: impl FnMut(usize, &Card) -> bool,
    ) {
        let slots = self.hand_slots(hand);
        for slot in 0..self.cards.len() {
            if self.is_owned(slot) {
                let next = debuffed(slot, &self.cards[slot]);
                self.cards[slot].set_debuffed(next);
            }
        }
        for (index, slot) in slots.into_iter().enumerate() {
            if let Some(slot) = slot {
                hand[index] = self.cards[slot].id();
            }
        }
    }

    pub(crate) fn clear_debuffs(&mut self, hand: &mut [u16; 32]) {
        self.update_debuffs(hand, |_, _| false);
    }

    /// Returns every copy not in hand to the draw pile.
    pub(crate) fn reset_draw_order(&mut self) {
        self.card_order = (0..self.cards.len())
            .filter(|&slot| self.is_owned(slot) && self.held & Self::slot_bit(slot) == 0)
            .collect();
    }

    pub(crate) fn draw_order(&self) -> &VecDeque<usize> {
        &self.card_order
    }

    #[cfg(test)]
    pub(crate) fn held_mask(&self) -> u128 {
        self.held
    }

    /// Panics on an empty slot; callers that may see destroyed slots check `is_owned` first.
    pub fn card(&self, slot: usize) -> &Card {
        assert!(self.is_owned(slot), "slot {slot} holds no card");
        &self.cards[slot]
    }

    pub fn is_owned(&self, slot: usize) -> bool {
        self.cards.get(slot).is_some_and(|card| card.id() != 0)
    }

    pub fn owned_cards(&self) -> impl Iterator<Item = &Card> {
        self.cards.iter().filter(|card| card.id() != 0)
    }

    pub(crate) fn card_slots(&self) -> impl Iterator<Item = (usize, &Card)> {
        self.cards
            .iter()
            .enumerate()
            .filter(|(_, card)| card.id() != 0)
    }

    /// Owned copies, including drawn and held copies; excludes destroyed slots.
    pub fn full_size(&self) -> u16 {
        self.owned_cards()
            .count()
            .try_into()
            .expect("full deck exceeds u16")
    }

    /// Test setup: takes `count` copies out of the draw pile without leaving them in hand.
    #[cfg(test)]
    pub(crate) fn exhaust_draw_pile(&mut self, count: usize) {
        let mut scratch = [0; 32];
        let mut remaining = count;
        while remaining > 0 {
            remaining -= self.deal_cards(&mut scratch, remaining.min(32));
            self.clear_hand(&mut scratch);
        }
    }

    /// Copies still in the draw pile.
    pub fn size(&self) -> u16 {
        self.card_order.len() as u16
    }

    pub fn deck_type(&self) -> Decks {
        self.deck_type
    }

    pub(crate) fn mark_played_this_ante(&mut self, slot: usize) {
        self.played_cards_this_ante |= Self::slot_bit(slot);
    }

    pub(crate) fn was_played_this_ante(&self, slot: usize) -> bool {
        Self::mask_has_slot(self.played_cards_this_ante, slot)
    }

    pub(crate) fn played_this_ante_mask(&self) -> u128 {
        self.played_cards_this_ante
    }

    pub(crate) fn mask_has_slot(mask: u128, slot: usize) -> bool {
        mask & Self::slot_bit(slot) != 0
    }

    pub fn clear_play_history(&mut self) {
        self.played_cards_this_ante = 0;
    }

    pub(crate) fn hand_count(hand: &[u16; 32]) -> usize {
        hand.iter().filter(|&&id| id != 0).count()
    }

    pub(crate) fn occupied_mask(hand: &[u16; 32]) -> u32 {
        hand.iter().enumerate().fold(0, |mask, (index, &id)| {
            if id != 0 {
                mask | (1u32 << index)
            } else {
                mask
            }
        })
    }

    /// A selection is one to five occupied hand positions.
    pub(crate) fn valid_hand_selection(hand: &[u16; 32], selected: u32) -> bool {
        (1..=5).contains(&selected.count_ones()) && selected & !Self::occupied_mask(hand) == 0
    }

    pub(crate) fn reorder_hand(hand: &mut [u16; 32], order: &[usize]) -> bool {
        if order.len() != Self::hand_count(hand)
            || !crate::core::selection::valid_indices(order, hand.len())
            || order.iter().any(|&index| hand[index] == 0)
        {
            return false;
        }
        let old = *hand;
        let occupied = Self::occupied_mask(&old);
        for (position, source) in crate::core::selection::indices(occupied).zip(order) {
            hand[position] = old[*source];
        }
        true
    }

    /// Marks a copy as held. It leaves the draw pile.
    pub(crate) fn hold(&mut self, slot: usize) {
        self.card_order.retain(|&position| position != slot);
        self.held |= Self::slot_bit(slot);
    }

    /// Clears every held copy in `hand` and empties the array.
    pub(crate) fn clear_hand(&mut self, hand: &mut [u16; 32]) {
        for slot in self.hand_slots(hand).into_iter().flatten() {
            self.held &= !Self::slot_bit(slot);
        }
        hand.fill(0);
    }

    /// Panics past slot 127 because the held and played masks are `u128`.
    /// Widen them to `[u128; 2]` when a run can hold 128 or more copies.
    fn slot_bit(slot: usize) -> u128 {
        assert!(
            slot < 128,
            "deck slot {slot} exceeds the 128-slot masks; widen them to [u128; 2]"
        );
        1u128 << slot
    }

    fn build_cards(deck_type: &Decks, rng: &mut ChaCha12Rng) -> Vec<Card> {
        let mut playing_cards = vec![Card::default(); 64];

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
            playing_cards[card_index] =
                Card::new(rank, suit, Enhancement::None, Edition::None, Seal::None);
        }
        playing_cards
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Suit;
    use rand::SeedableRng;

    fn king_of_hearts() -> Card {
        Card::new(
            Rank::King,
            Suit::Hearts,
            Enhancement::None,
            Edition::None,
            Seal::None,
        )
    }

    #[test]
    fn played_card_history_sets_deck_slot_bits_and_resets_per_ante() {
        let mut rng = ChaCha12Rng::seed_from_u64(7);
        let mut deck = Deck::new(Decks::Red, &mut rng);

        deck.mark_played_this_ante(3);
        deck.mark_played_this_ante(63);

        assert!(deck.was_played_this_ante(3));
        assert!(deck.was_played_this_ante(63));
        assert!(!deck.was_played_this_ante(2));

        deck.clear_play_history();

        assert!(!deck.was_played_this_ante(3));
        assert!(!deck.was_played_this_ante(63));
    }

    #[test]
    #[should_panic(expected = "widen them to [u128; 2]")]
    fn played_card_history_panics_past_slot_127() {
        let mut rng = ChaCha12Rng::seed_from_u64(7);
        let mut deck = Deck::new(Decks::Red, &mut rng);
        for _ in 0..80 {
            deck.add_card_to_deck(king_of_hearts());
        }

        deck.mark_played_this_ante(128);
    }

    #[test]
    fn removing_a_copy_clears_its_played_state_before_its_slot_is_reused() {
        let mut rng = ChaCha12Rng::seed_from_u64(7);
        let mut deck = Deck::new(Decks::Red, &mut rng);
        let slot = deck.add_card_to_deck(king_of_hearts());
        deck.mark_played_this_ante(slot);

        deck.remove_card_from_deck(slot);
        let reused = deck.add_card_to_deck(king_of_hearts());

        assert_eq!(reused, slot);
        assert!(!deck.was_played_this_ante(reused));
    }

    #[test]
    fn played_copy_is_not_matched_to_a_held_copy_with_the_same_id() {
        let mut rng = ChaCha12Rng::seed_from_u64(7);
        let mut deck = Deck::new(Decks::Red, &mut rng);
        let mut hand = [0; 32];

        let played = deck.add_card_to_deck(king_of_hearts());
        deck.hold(played);
        hand[0] = deck.card(played).id();
        let taken = deck.take_from_hand(&mut hand, 0b1);
        deck.mark_played_this_ante(taken[0]);

        let held = deck.add_card_to_deck(king_of_hearts());
        deck.hold(held);
        hand[0] = deck.card(held).id();

        assert_eq!(deck.hand_slots(&hand)[0], Some(held));
        assert!(deck.was_played_this_ante(played));
    }

    #[test]
    fn debuff_is_part_of_identity_without_changing_card_facts() {
        let plain = Card::new(
            Rank::Queen,
            Suit::Hearts,
            Enhancement::Glass,
            Edition::Foil,
            Seal::Purple,
        );
        let mut debuffed = plain.clone();

        debuffed.set_debuffed(true);

        assert!(debuffed.is_debuffed());
        assert_ne!(debuffed.id(), plain.id());
        assert_eq!(debuffed.rank(), Rank::Queen as u16);
        assert_eq!(Card::get_rank(&debuffed.id()), Rank::Queen as u16);
        assert_eq!(debuffed.suit(), Suit::Hearts as u16);
        assert_eq!(debuffed.enhancement(), Enhancement::Glass as u16);
        assert_eq!(debuffed.edition(), Edition::Foil as u16);
        assert_eq!(debuffed.seal(), Seal::Purple as u16);

        debuffed.set_debuffed(false);

        assert!(!debuffed.is_debuffed());
        assert_eq!(debuffed.id(), plain.id());
    }

    #[test]
    fn update_debuffs_rewrites_the_hand_ids_of_held_cards() {
        let mut rng = ChaCha12Rng::seed_from_u64(11);
        let mut deck = Deck::new(Decks::Red, &mut rng);
        let mut hand = [0; 32];
        deck.deal_cards(&mut hand, 5);
        let held_slot = deck.hand_slots(&hand)[0].unwrap();
        let held_before = hand[0];
        let drawn_slot = deck.hand_slots(&hand)[4].unwrap();
        let drawn_before = hand[4];

        deck.update_debuffs(&mut hand, |slot, _| slot == held_slot || slot == drawn_slot);

        assert!(deck.card(held_slot).is_debuffed());
        assert!(deck.card(drawn_slot).is_debuffed());
        assert_ne!(hand[0], held_before);
        assert_ne!(hand[4], drawn_before);
        assert_eq!(hand[0], deck.card(held_slot).id());
        assert_eq!(deck.hand_slots(&hand)[0], Some(held_slot));
    }

    #[test]
    fn hand_selection_requires_one_to_five_occupied_positions() {
        let mut hand = [0u16; 32];
        hand[0] = 1;
        hand[1] = 2;
        hand[2] = 3;
        hand[3] = 4;
        hand[4] = 5;
        hand[5] = 6;

        assert!(Deck::valid_hand_selection(&hand, 0b1));
        assert!(Deck::valid_hand_selection(&hand, 0b11111));
        assert!(!Deck::valid_hand_selection(&hand, 0));
        assert!(!Deck::valid_hand_selection(&hand, 0b111111));
        assert!(!Deck::valid_hand_selection(&hand, 0b1000_0000));
    }

    #[test]
    fn take_from_hand_releases_selected_copies_and_returns_their_slots() {
        let mut rng = ChaCha12Rng::seed_from_u64(19);
        let mut deck = Deck::new(Decks::Red, &mut rng);
        let mut hand = [0; 32];
        deck.deal_cards(&mut hand, 3);
        let slots = deck.hand_slots(&hand);
        let second_id = hand[1];

        let taken = deck.take_from_hand(&mut hand, 0b10);

        assert_eq!(taken, vec![slots[1].unwrap()]);
        assert_eq!(hand[1], 0);
        assert_eq!(hand[0], deck.card(slots[0].unwrap()).id());
        assert_ne!(second_id, 0);
        assert_eq!(Deck::hand_count(&hand), 2);
        assert_eq!(deck.held & Deck::slot_bit(taken[0]), 0);
    }

    #[test]
    fn clear_debuffs_restores_hand_and_deck_identities() {
        let mut rng = ChaCha12Rng::seed_from_u64(13);
        let mut deck = Deck::new(Decks::Red, &mut rng);
        let mut hand = [0; 32];
        deck.deal_cards(&mut hand, 5);
        let original = hand;

        deck.update_debuffs(&mut hand, |_, _| true);

        assert!(deck.owned_cards().all(|card| card.is_debuffed()));
        assert!(
            hand.iter()
                .zip(&original)
                .filter(|(now, _)| **now != 0)
                .all(|(now, before)| now != before)
        );

        deck.clear_debuffs(&mut hand);

        assert_eq!(hand, original);
        assert!(deck.owned_cards().all(|card| !card.is_debuffed()));
        assert_eq!(deck.hand_slots(&hand).iter().flatten().count(), 5);
    }

    #[test]
    fn add_to_hand_fills_the_first_empty_position() {
        let mut rng = ChaCha12Rng::seed_from_u64(17);
        let mut deck = Deck::new(Decks::Red, &mut rng);
        let mut hand = [0; 32];
        deck.deal_cards(&mut hand, 3);
        deck.take_from_hand(&mut hand, 0b10);

        let index = deck.add_to_hand(&mut hand, king_of_hearts());

        assert_eq!(index, 1);
        assert_ne!(hand[1], 0);
        assert_eq!(deck.hand_slots(&hand).iter().flatten().count(), 3);
    }

    #[test]
    #[should_panic(expected = "enlarge the hand array")]
    fn add_to_hand_panics_when_every_position_is_occupied() {
        let mut rng = ChaCha12Rng::seed_from_u64(17);
        let mut deck = Deck::new(Decks::Red, &mut rng);
        let mut hand = [1; 32];

        deck.add_to_hand(&mut hand, king_of_hearts());
    }
}
