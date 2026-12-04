mod calculation;

use balatro_engine::{Deck, Decks, Hand, };
use chacha20::ChaCha12Rng;
use rand::SeedableRng;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::calculation::{poker::generate_possible_hands, score::highest_scoring_hand};

fn main() {
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("Time went backwards")
        .as_secs();
    // let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut rng = ChaCha12Rng::seed_from_u64(1796332301);
    println!("{}", seed);
    let mut deck = Deck::new(Decks::Red, &mut rng);

    let mut hand = Hand::new();
    deck.deal_cards(&mut hand, 8);

    let mut possible_hands: Vec<[u16; 5]> = Vec::new();
    generate_possible_hands(&mut possible_hands, &hand);
    println!("Number of hands: {}", possible_hands.len());
    let (best_hand, highest_score) = highest_scoring_hand(possible_hands);
    println!("Highest score is: {}", highest_score);
}
