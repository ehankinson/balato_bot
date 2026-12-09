use std::collections::HashMap;

use balatro_engine::BASE_HAND_SCORES;

use crate::calculation::poker::determine_poker_hand;

pub fn highest_scoring_hand(possible_hands: Vec<[u16; 5]>) -> HashMap<u16, Vec<[u16; 5]>> {
    let card_to_hand_table = HashMap::new();

    for hand in possible_hands {
        let hand_type = determine_poker_hand(&hand);
        let hand_score = BASE_HAND_SCORES[hand_type as usize - 1];

        let mut chips = hand_score.chips;
        let mut mult = hand_score.mult;

        for card in hand {
            if card == 0 {
                break;
            }

            chips += card
        }

        let hand_score = chips * mult;
        hands_by_score.push()
    }

    (best_hand, highest_score)
}
