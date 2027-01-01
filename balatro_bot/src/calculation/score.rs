use std::collections::HashMap;

use balatro_engine::{Deck, PokerHandData};

use crate::calculation::poker::determine_poker_hand;

pub fn build_card_hand_scoring_map(
    possible_hands: Vec<[u16; 5]>,
    deck: Deck,
    poker_table: &[PokerHandData; 12],
) -> HashMap<u16, Vec<f64>> {
    let mut card_hand_scoring_map = HashMap::new();

    for hand in possible_hands {
        let hand_type = determine_poker_hand(&hand);
        let hand_score = poker_table[hand_type as usize - 1];

        let mut chips = hand_score.chips;
        let mult = hand_score.mult;

        for card in hand {
            if card == 0 {
                break;
            }
            let card_scoring_value = deck.get_borrowed_card_from_card_id(&card).scoring_values;
            chips += card_scoring_value.chips
        }

        let hand_score = chips * mult;
        for card in hand {
            if !card_hand_scoring_map.contains_key(&card) {
                card_hand_scoring_map.insert(card, vec![hand_score]);
            } else {
                card_hand_scoring_map
                    .entry(card)
                    .or_default()
                    .push(hand_score);
            }
        }
    }

    card_hand_scoring_map
}
