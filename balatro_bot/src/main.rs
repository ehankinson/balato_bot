mod calculation;

use balatro_engine::{Deck, Decks, Hand};
use chacha20::ChaCha12Rng;
use rand::SeedableRng;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::calculation::{poker::generate_possible_hands, score::build_card_hand_scoring_map};

fn main() {
    //     let seed = SystemTime::now()
    //         .duration_since(UNIX_EPOCH)
    //         .expect("Time went backwards")
    //         .as_secs();
    //     // let mut rng = ChaCha12Rng::seed_from_u64(seed);
    //     let mut rng = ChaCha12Rng::seed_from_u64(1796332301);
    //     println!("{}", seed);
    //     let mut deck = Deck::new(Decks::Red, &mut rng);
    //
    //     let hand = deck.draw_cards(8);
    //
    //     let mut possible_hands: Vec<[u16; 5]> = Vec::new();
    //     generate_possible_hands(&mut possible_hands, &hand);
    //     println!("Number of hands: {}", possible_hands.len());
    //     // let (best_hand, highest_score) = highest_scoring_hand(possible_hands);
    //     // println!("Highest score is: {}", highest_score);
    //
    let selected = [0, 2, 4, 7, 9, 12, 15, 19];
    let enhanced = [1, 2, 7, 8, 12, 16, 19];
    let face_cards = [2, 3, 7, 10, 12, 14, 18];

    let selected_u32 = 0u32;
    let enhanced_u32 = 0u32;
    let face_cards_u32 = 0u32;

    for value in selected {
        selected_u32 = selected_u32 | (0b1 << value);
        println!("{:b}", mask);
    }
}
