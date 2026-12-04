use balatro_engine::BASE_HAND_SCORES;

use crate::calculation::poker::determine_poker_hand;

pub fn highest_scoring_hand(possible_hands: Vec<[u16; 5]>) -> ([u16; 5], u16) {
    let mut best_hand = [0u16; 5];
    let mut highest_score = 0;

    for hand in possible_hands {
        let hand_type = determine_poker_hand(&hand);
        let hand_score = BASE_HAND_SCORES[hand_type as usize - 1];
        let mut chips = hand_score.chips;
        let mult = hand_score.mult;

        for card in hand {
            if card == 0 {
                break;
            }
            let rank = ((card >> 11) - 2) as u16;
            let card_chips = if rank > 10 || rank < 13 {
                10
            } else if rank > 12 {
                11
            } else {
                rank
            };

            chips += card_chips;
        }

        let hand_score = chips * mult;
        if hand_score > highest_score {
            highest_score = hand_score;
            best_hand = hand;
        }
    }

    (best_hand, highest_score)
}
