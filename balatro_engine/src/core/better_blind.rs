use crate::{
    Card, Enhancement, PokerHand,
    calculation::{execute_hand::score_hand, poker::determine_poker_hand},
    consts::ante_scores::score_requirements,
    core::{
        blind::{BlindKind, ScoringData},
        enums::{BossBlinds, SkipTag::Boss, Stakes},
        game::{self, Game, GameState},
        hand::select,
        joker::{Jokers, UpdateEvent},
    },
};

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ScoringCardGroups {
    pub scoring_played_cards: Vec<usize>,
    pub non_scoring_played_cards: Vec<usize>,
    pub scoring_held_cards: Vec<usize>,
    pub non_scoring_held_cards: Vec<usize>,
}

impl ScoringCardGroups {
    pub fn from_hand(
        selected_cards: &[u16],
        cards_left_in_hand: &[u16],
        played_cards_indices: &[usize],
    ) -> ScoringCardGroups {
        let mut data = ScoringCardGroups::default();

        let non_scoring_played_cards = selected_cards
            .iter()
            .enumerate()
            .filter_map(|(index, _)| (!played_cards_indices.contains(&index)).then_some(index))
            .collect();

        // TODO: Will have to add a Joker function that says which held in hand cards should be scored...
        // Since currently we are just checking if they are steal
        data.scoring_held_cards = cards_left_in_hand
            .iter()
            .enumerate()
            .filter_map(|(index, card)| {
                (Card::get_enhancement(card) == Enhancement::Steel as u16).then_some(index)
            })
            .collect();

        data.non_scoring_held_cards = cards_left_in_hand
            .iter()
            .enumerate()
            .filter_map(|(index, _)| (!data.scoring_held_cards.contains(&index)).then_some(index))
            .collect();

        data.non_scoring_played_cards = non_scoring_played_cards;
        data.scoring_played_cards = played_cards_indices.to_vec();

        data
    }
}

pub struct Blind {
    hands_used: u8,
    discards_used: u8,
    current_score: f64,
    scoring_requirment: f64,
    consumed_cards: Vec<u16>,
}

// The flow that I would like the blind to follow is this...
// 1st we will have a basic function that enters the blind and sets everything up...
// 2nd then the Game will be able to call the actions that the bots/players will do,
// so it would take input to the joker linup, and then scoring of the cards and so on...
// with that it will keep track of the cards that have been discarded/played (since this isn't
// a task that the desk should be keeping track of)
// 3rd once the blind is complete it will either set the phase to the cashout/shop or death

impl Blind {
    pub fn new() -> Blind {
        Blind {
            hands_used: 0,
            discards_used: 0,
            current_score: 0.0,
            scoring_requirment: 0.0,
            consumed_cards: Vec::new(),
        }
    }

    pub fn entre_blind(&mut self, ante: u8, kind: BlindKind, stake: Stakes) {
        let mut ante_score = score_requirements(stake, ante, kind);
        if matches!(kind, BlindKind::Boss(BossBlinds::Wall)) {
            ante_score *= 4.0;
        }

        if matches!(kind, BlindKind::Boss(BossBlinds::VioletVessel)) {
            ante_score *= 6.0;
        }

        self.scoring_requirment = ante_score;
    }

    pub fn execute_hand(
        &mut self,
        kind: BlindKind,
        hand: &mut Vec<u16>,
        mut selected_positions: Vec<usize>,
        game_state: &mut GameState,
    ) -> f64 {
        if self.hands_used == game_state.hands {
            panic!("This is illegal, we have run out of hands");
        }
        self.hands_used += 1;
        let played_count = selected_positions.len();

        let mut selected_cards = [0u16; 5];
        for (placement_index, card_index) in selected_positions.iter().enumerate() {
            let id = hand[*card_index];
            selected_cards[placement_index] = id
        }

        selected_positions.sort_by(|a, b| b.cmp(a));
        for index in selected_positions {
            self.consumed_cards.push(hand.remove(index))
        }

        if matches!(kind, BlindKind::Boss(BossBlinds::Psychich)) && played_count != 5 {
            return 0.0;
        }

        let hand_type = determine_poker_hand(&selected_cards);
        let (scoring_card_indices, length) =
            self.detect_scoring_indecies(hand_type, &selected_cards);

        if matches!(kind, BlindKind::Boss(BossBlinds::Hook)) {
            BossBlinds::apply_hook_discard(hand, &mut game_state.rng);
        }

        let hand_size = game_state.hand_size as usize;
        let card_groups = ScoringCardGroups::from_hand(
            &selected_cards[..played_count],
            &hand[..(hand_size - played_count)],
            &scoring_card_indices[..length],
        );

        let score = score_hand(
            game_state,
            hand_type,
            &selected_cards[..played_count],
            card_groups,
            false,
        );
        let hands_remaining = game_state.hands - self.hands_used;

        Jokers::dispatch_updates(
            game_state,
            UpdateEvent::HandCompleted {
                played_cards: &selected_cards[..played_count],
                scoring_card_indices: &scoring_card_indices[..length],
                hand_type,
                hands_remaining,
            },
        );

        0.0
    }

    fn detect_scoring_indecies(
        &self,
        hand_type: PokerHand,
        selected_cards: &[u16; 5],
    ) -> ([usize; 5], usize) {
        let mut rank_count = [0u8; 13];
        for card_id in selected_cards {
            let rank = Card::get_rank(card_id);
            rank_count[rank as usize - 2] += 1;
        }

        let mut length = 0;
        let mut selected_indices = [0; 5];

        if matches!(
            hand_type,
            PokerHand::HighCard
                | PokerHand::Pair
                | PokerHand::ThreeOfAKind
                | PokerHand::FourOfAKind
                | PokerHand::FiveOfAKind
                | PokerHand::FlushFive
        ) {
            let count = match hand_type {
                PokerHand::HighCard => 1,
                PokerHand::Pair => 2,
                PokerHand::ThreeOfAKind => 3,
                PokerHand::FourOfAKind => 4,
                PokerHand::FiveOfAKind | PokerHand::FlushFive => 5,
                _ => panic!("Should not be able to play this type of hand here"),
            };
            let rank = rank_count
                .iter()
                .rposition(|&rank_count| rank_count == count)
                .expect("We should have a card count matching the hand")
                + 2;

            for (card_index, card_id) in selected_cards.iter().enumerate() {
                let card_rank = Card::get_rank(card_id);
                if card_rank as usize != rank {
                    continue;
                }

                selected_indices[length] = card_index;
                length += 1;
            }
        } else if hand_type == PokerHand::TwoPair {
            let ranks: Vec<u16> = rank_count
                .iter()
                .enumerate()
                .filter_map(|(index, &count)| (count == 2).then_some((index + 2) as u16))
                .collect();

            for (card_index, card_id) in selected_cards.iter().enumerate() {
                let card_rank = Card::get_rank(card_id);
                if !ranks.contains(&card_rank) {
                    continue;
                }

                selected_indices[length] = card_index;
                length += 1;
            }
        } else {
            // Since the rest are also 5 card hands, that means that every card was a scored card...
            selected_indices = [0, 1, 2, 3, 4];
            length = 5;
        }

        (selected_indices, length)
    }
}
