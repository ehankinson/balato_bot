use crate::core::enums::{Enhancement, PokerHand, Rank};
use crate::core::joker_types::JokerModifiers;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PokerHandResult {
    pub(crate) hand: PokerHand,
    pub(crate) scoring_card_indices: Vec<usize>,
}

// TODO: Need to add joker checking, for four fingers and shortcut...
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

fn full_house_indices(rank_indices: &[Vec<usize>; 15], rank_counts: &[u8; 15]) -> Vec<usize> {
    rank_indices
        .iter()
        .enumerate()
        .filter(|(rank, _)| rank_counts[*rank] >= 2)
        .flat_map(|(_, indices)| indices.iter().copied())
        .collect()
}

fn sequence_indices(
    available_indices: &[usize],
    rank_indices: &[Vec<usize>; 15],
    ranks: &[u8],
) -> Vec<usize> {
    ranks
        .iter()
        .flat_map(|rank| {
            rank_indices[*rank as usize]
                .iter()
                .copied()
                .filter(|index| available_indices.contains(index))
        })
        .collect()
}

pub(crate) fn straight_ranks(rank_mask: u16, allow_gaps: bool, required: u8) -> Option<Vec<u8>> {
    // Ace can end a high straight or start a low one, never wrap through King.
    let mut ranks = Vec::new();
    for rank in (2..=14).rev() {
        if rank_mask & (1 << rank) != 0 {
            ranks.push(rank as u8);
        }
    }
    if rank_mask & (1 << 14) != 0 {
        ranks.push(1);
    }
    let maximum_step = if allow_gaps { 2 } else { 1 };
    // Four Fingers lowers the minimum; it does not exclude a fifth card.
    for length in (required..=5).rev() {
        for window in ranks.windows(length as usize) {
            if window
                .windows(2)
                .all(|pair| pair[0] - pair[1] <= maximum_step)
            {
                return Some(
                    window
                        .iter()
                        .rev()
                        .map(|&rank| if rank == 1 { 14 } else { rank })
                        .collect(),
                );
            }
        }
    }
    None
}

fn suit_from_id(card_id: u16) -> u8 {
    ((card_id >> 9) & 0x03) as u8
}

fn enhancement_from_id(card_id: u16) -> u8 {
    ((card_id >> 5) & 0x0f) as u8
}
