use crate::{Card, Enhancement, PokerHand, core::joker_types::JokerModifiers};

#[derive(Debug, Clone, Copy)]
pub struct PokerHandResult {
    pub hand: PokerHand,
    pub scoring_mask: u32,
}

impl PokerHandResult {
    #[inline]
    pub fn is_scoring(&self, index: usize) -> bool {
        index < 32 && self.scoring_mask & (1u32 << index) != 0
    }

    #[inline]
    pub fn scoring_count(&self) -> usize {
        self.scoring_mask.count_ones() as usize
    }

    pub fn scoring_indices(&self) -> impl Iterator<Item = usize> + '_ {
        (0..32).filter(|&i| self.is_scoring(i))
    }
}

pub(crate) fn analyze_poker_hand(
    selected_indices: u32,
    hand: &[u16; 32],
    modifiers: JokerModifiers,
) -> PokerHandResult {
    assert!(
        (1..=5).contains(&selected_indices.count_ones()),
        "select one to five cards"
    );
    assert!(
        crate::core::selection::indices(selected_indices).all(|index| hand[index] != 0),
        "selected an empty hand slot"
    );
    let mut count = 0;
    let mut mask = selected_indices;
    let mut selected_cards = [0u16; 5];
    while mask != 0 {
        let index = mask.trailing_zeros() as usize;
        selected_cards[count] = hand[index];
        count += 1;

        mask &= mask - 1;
    }

    // Each bit represents a card's original index.
    let mut rank_masks = [0u8; 15];
    let mut suit_masks = [0u8; 4];

    // Each bit represents a distinct rank.
    let mut rank_mask = 0u16;

    let mut live_mask = 0u8;
    let mut stone_mask = 0u8;

    for (index, &card) in selected_cards.iter().enumerate() {
        if card == 0 {
            continue;
        }

        let rank = Card::get_rank(&card);

        let bit = 1u8 << index;
        live_mask |= bit;

        let enhancement = Card::get_enhancement(&card);

        // Stone cards always score but do not contribute
        // towards poker hand classification.
        if enhancement == Enhancement::Stone as u16 {
            stone_mask |= bit;
            continue;
        }

        rank_masks[rank as usize] |= bit;
        rank_mask |= 1u16 << rank;

        let suit = Card::get_suit(&card);
        let is_wild = enhancement == Enhancement::Wild as u16;

        for target in 0..4 {
            if is_wild || modifiers.suits_match(suit as u16, target as u16) {
                suit_masks[target] |= bit;
            }
        }
    }

    let required = if modifiers.four_fingers { 4 } else { 5 };

    let mut five = 0u8;
    let mut four = 0u8;
    let mut trio = 0u8;
    let mut first_pair = 0u8;
    let mut second_pair = 0u8;
    let mut high_card = 0u8;

    for rank in (2..=14).rev() {
        let mask = rank_masks[rank];

        if mask == 0 {
            continue;
        }

        if high_card == 0 {
            high_card = 1u8 << mask.trailing_zeros();
        }

        match mask.count_ones() {
            5 => five = mask,
            4 => four = mask,
            3 => trio = mask,
            2 => {
                if first_pair == 0 {
                    first_pair = mask;
                } else {
                    second_pair = mask;
                }
            }
            _ => {}
        }
    }

    let has_full_house = trio != 0 && first_pair != 0;

    let mut flush_mask = 0u8;
    let mut flush_count = 0u32;

    for mask in suit_masks {
        let count = mask.count_ones();

        if count > flush_count {
            flush_mask = mask;
            flush_count = count;
        }
    }

    let has_flush = flush_count >= required as u32;
    let has_five_card_flush = flush_count == 5;

    let straight = straight_ranks(rank_mask, modifiers.straight_gaps, required);

    let has_straight = straight.is_some();
    let mut straight_mask = 0u8;

    if let Some(mut sequence) = straight {
        // Visit only ranks that belong to the straight.
        while sequence != 0 {
            let rank = sequence.trailing_zeros() as usize;

            straight_mask |= rank_masks[rank];

            // Clear the lowest set bit.
            sequence &= sequence - 1;
        }
    }

    let (kind, mut scoring_mask) = if five != 0 {
        (
            if has_five_card_flush {
                PokerHand::FlushFive
            } else {
                PokerHand::FiveOfAKind
            },
            five,
        )
    } else if has_full_house && has_five_card_flush {
        (PokerHand::FlushHouse, trio | first_pair)
    } else if has_straight && has_flush {
        (PokerHand::StraightFlush, straight_mask | flush_mask)
    } else if four != 0 {
        (PokerHand::FourOfAKind, four)
    } else if has_full_house {
        (PokerHand::FullHouse, trio | first_pair)
    } else if has_flush {
        (PokerHand::Flush, flush_mask)
    } else if has_straight {
        (PokerHand::Straight, straight_mask)
    } else if trio != 0 {
        (PokerHand::ThreeOfAKind, trio)
    } else if second_pair != 0 {
        (PokerHand::TwoPair, first_pair | second_pair)
    } else if first_pair != 0 {
        (PokerHand::Pair, first_pair)
    } else {
        (PokerHand::HighCard, high_card)
    };

    // Stone cards always score.
    scoring_mask |= stone_mask;

    // Splash makes every played card score.
    if modifiers.splash {
        scoring_mask = live_mask;
    }

    let mut scoring_hand_indices = 0u32;
    let mut remaining = selected_indices;
    let mut selected_index = 0usize;

    while remaining != 0 {
        let hand_index = remaining.trailing_zeros();
        if scoring_mask & (1u8 << selected_index) != 0 {
            scoring_hand_indices |= 1u32 << hand_index;
        }

        selected_index += 1;
        remaining &= remaining - 1;
    }

    PokerHandResult {
        hand: kind,
        scoring_mask: scoring_hand_indices,
    }
}

/// Returns a bitmask containing the ranks that form
/// the best straight.
fn straight_ranks(rank_mask: u16, allow_gaps: bool, required: usize) -> Option<u16> {
    // At most five distinct ranks plus Ace-low.
    let mut ranks = [0u8; 6];
    let mut count = 0usize;

    if !(4..=5).contains(&required) || rank_mask.count_ones() > 5 || rank_mask & !0x7FFCu16 != 0 {
        return None;
    }

    if (rank_mask.count_ones() as usize) < required {
        return None;
    }

    // Populate ranks in descending order.
    for rank in (2..=14).rev() {
        if rank_mask & (1u16 << rank) != 0 {
            ranks[count] = rank as u8;
            count += 1;
        }
    }

    // Ace can also represent rank 1.
    if rank_mask & (1u16 << 14) != 0 {
        ranks[count] = 1;
        count += 1;
    }

    let max_step = if allow_gaps { 2 } else { 1 };

    // Prefer longer straights, then higher straights.
    for length in (required..=5).rev() {
        for window in ranks[..count].windows(length) {
            if !window.windows(2).all(|pair| pair[0] - pair[1] <= max_step) {
                continue;
            }

            let mut result = 0u16;

            for &rank in window {
                let rank = if rank == 1 { 14 } else { rank };
                result |= 1u16 << rank;
            }

            return Some(result);
        }
    }

    None
}
