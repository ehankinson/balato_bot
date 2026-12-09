use itertools::{Itertools, iproduct};

use balatro_engine::{BASE_HAND_SCORES, Deck, Hand, PokerHand, Rank, Suit};
use strum::IntoEnumIterator;

const VALID_STRAIGHTS: [Rank; 14] = [
    Rank::Ace,
    Rank::King,
    Rank::Queen,
    Rank::Jack,
    Rank::Ten,
    Rank::Nine,
    Rank::Eight,
    Rank::Seven,
    Rank::Six,
    Rank::Five,
    Rank::Four,
    Rank::Three,
    Rank::Two,
    Rank::Ace,
];

fn hand_value() -> [u32; 12] {
    let mut hand_values = [0u32; 12];
    for (index, hand) in BASE_HAND_SCORES.iter().enumerate() {
        let score = (hand.chips * hand.mult) as u32;
        hand_values[index] = score;
    }

    hand_values
}

pub fn card_probability(hand: Hand, deck: Deck) {
    // Frist lets calculate the current scoring value of the cards in hand
    for card in hand.cards() {
        println!("{card}")
    }
}

fn generate_n_of_a_kind(hand: &Vec<u16>, k: usize, possible_hands: &mut Vec<[u16; 5]>) {
    let cards = hand.cards();
    for card in cards {
        let rank = card.rank();
        let rank_cards: Vec<u16> = cards
            .iter()
            .filter(|card| card.rank() == rank)
            .map(|card| card.id())
            .collect();
        if rank_cards.len() < k {
            continue;
        }

        possible_hands.extend(rank_cards.iter().copied().combinations(k).map(|combo| {
            let mut result = [0u16; 5];
            result[..k].copy_from_slice(&combo);
            result
        }));
    }
}

fn generate_flush(hand: &Vec<u16>, possible_hands: &mut Vec<[u16; 5]>) {
    let cards = hand.cards();
    let mut suits = [0u16; 4];
    for card in cards {
        suits[card.suit() as usize] += 1;
    }

    for suit in Suit::iter() {
        if suits[suit as usize] < 5 {
            continue;
        }

        let suit_cards: Vec<u16> = cards
            .iter()
            .filter(|card| card.suit() == suit as u16)
            .map(|card| card.id())
            .collect();

        possible_hands.extend(
            suit_cards
                .iter()
                .copied()
                .combinations(5)
                .filter(|combo| {
                    let mut ranks = [0u8; 13];
                    for &id in combo {
                        let rank = (id >> 11) as usize;
                        ranks[rank] += 1;
                    }

                    if ranks.contains(&5) || ranks.contains(&4) {
                        return false;
                    }

                    if ranks.contains(&3) && ranks.contains(&2) {
                        return false;
                    }

                    let has_straight_flush = ranks.windows(5).any(|w| w == [1, 1, 1, 1, 1])
                        || (ranks[12] == 1 && ranks[..4] == [1, 1, 1, 1]);

                    !has_straight_flush
                })
                .map(|combo| {
                    let mut result = [0u16; 5];
                    result[..5].copy_from_slice(&combo);
                    result
                }),
        );
    }
}

fn generate_straights(hand: &Vec<u16>, possible_hands: &mut Vec<[u16; 5]>) {
    let cards = hand.cards();
    let mut values: Vec<Vec<u16>> = vec![Vec::<u16>::new(); 5];
    for i in 5..15 {
        for val in &mut values {
            val.clear();
        }

        let straight: &[Rank] = &VALID_STRAIGHTS[i - 5..i];
        let mut straight_count = 0;
        let mut rank_indecies = [0usize; 13];
        for (index, rank) in straight.iter().enumerate() {
            rank_indecies[*rank as usize - 2] = index + 1;
        }

        for card in cards {
            let index = rank_indecies[card.rank() as usize - 2];
            if index > 0 {
                if values[index - 1].is_empty() {
                    straight_count += 1;
                }
                values[index - 1].push(card.id());
            }
        }

        if straight_count != 5 {
            continue;
        }

        possible_hands.extend(
            iproduct!(
                values[0].iter().copied(),
                values[1].iter().copied(),
                values[2].iter().copied(),
                values[3].iter().copied(),
                values[4].iter().copied(),
            )
            .map(|(a, b, c, d, e)| [a, b, c, d, e]),
        );
    }
}

fn generate_two_pair(possible_hands: &mut Vec<[u16; 5]>, rank_count: &[Vec<u16>; 13]) {
    let pairs: Vec<Vec<[u16; 2]>> = rank_count
        .iter()
        .filter(|cards| cards.len() >= 2)
        .map(|cards| {
            cards
                .iter()
                .copied()
                .combinations(2)
                .map(|combo| [combo[0], combo[1]])
                .collect()
        })
        .collect();

    if pairs.len() < 2 {
        return;
    }

    for groups in pairs.iter().combinations(2) {
        possible_hands.extend(
            groups[0]
                .iter()
                .cartesian_product(groups[1].iter())
                .map(|(first, second)| [first[0], first[1], second[0], second[1], 0]),
        );
    }
}

fn generate_full_house(possible_hands: &mut Vec<[u16; 5]>, rank_count: &[Vec<u16>; 13]) {
    for (i, trio) in rank_count.iter().enumerate() {
        if trio.len() < 3 {
            continue;
        }

        for (j, duo) in rank_count.iter().enumerate() {
            if i == j || duo.len() < 2 {
                continue;
            }

            possible_hands.extend(
                iproduct!(
                    trio.iter().copied().array_combinations::<3>(),
                    duo.iter().copied().array_combinations::<2>()
                )
                .map(|([a, b, c], [d, e])| [a, b, c, d, e]),
            );
        }
    }
}

pub fn generate_possible_hands(possible_hands: &mut Vec<[u16; 5]>, hand: &Vec<u16>) {
    possible_hands.clear();

    // Adding N of a kind
    for n in 2..5 {
        generate_n_of_a_kind(&hand, n, possible_hands);
    }

    generate_flush(&hand, possible_hands);
    generate_straights(&hand, possible_hands);

    let mut rank_count: [Vec<u16>; 13] = Default::default();
    for card in hand.cards() {
        rank_count[card.rank() as usize - 2].push(card.id());
    }

    generate_two_pair(possible_hands, &rank_count);
    generate_full_house(possible_hands, &rank_count);
}

pub fn determine_poker_hand(hand: &[u16; 5]) -> PokerHand {
    let card_count = hand.iter().filter(|card| **card > 0).count();
    if card_count == 0 {
        panic!("This should be impossible, if the hand contains 0 cards something is wrong")
    }

    if card_count == 1 {
        return PokerHand::HighCard;
    }

    let mut rank_count = [0u8; 13];
    for card in hand {
        if *card == 0 {
            break;
        }
        let rank = ((card >> 11) - 2) as usize;
        rank_count[rank] += 1;
    }

    let hand = if card_count < 5 {
        let hand = match card_count {
            2 => PokerHand::Pair,
            3 => PokerHand::ThreeOfAKind,
            4 => {
                let poker_hand = if rank_count.contains(&4u8) {
                    PokerHand::FourOfAKind
                } else {
                    PokerHand::TwoPair
                };

                poker_hand
            }
            _ => panic!("Shouldn't be able to reach this branch"),
        };

        hand
    } else {
        // 0000 is_flush | is_straigh | is_full_house | is_five_of_a_kind
        let mut bools = 0u8;
        for rank in rank_count {
            if rank == 0 {
                continue;
            }

            let shift_amount = match rank {
                2 | 3 => 1,
                1 => 2,
                5 => 0,
                _ => panic!("This should be impossible"),
            };

            bools = bools | 0b1 << shift_amount;
            break;
        }

        let mut suit_count = [0u8; 4];
        for card in hand {
            let suit = ((card >> 9) & 0b11) as usize;
            suit_count[suit] += 1;
            if suit_count[suit] == 5 {
                bools = bools | 0b1 << 3;
                break;
            }
        }

        let hand = match bools {
            0b1000 => PokerHand::Flush,
            0b1100 => PokerHand::StraightFlush,
            0b1010 => PokerHand::FlushHouse,
            0b1001 => PokerHand::FlushFive,
            0b0100 => PokerHand::Straight,
            0b0010 => PokerHand::FullHouse,
            0b0001 => PokerHand::FiveOfAKind,
            _ => panic!("This bools shouldn't exist"),
        };

        hand
    };

    hand
}
