use crate::{
    Card, Enhancement,
    calculation::{execute_hand::score_hand, poker::analyze_poker_hand},
    consts::ante_scores::score_requirements,
    core::{
        deck::Deck,
        enums::{BossBlinds, PokerHand, Seal, Stakes, Suit},
        game_state::GameState,
        joker_types::{DiscardInfo, GeneratedConsumable, JokerEvent, JokerModifiers},
        selection::indices,
    },
};
use rand::prelude::RngExt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlindKind {
    Small,
    Big,
    Boss(BossBlinds),
}

impl BlindKind {
    pub fn is_boss(&self) -> bool {
        matches!(self, BlindKind::Boss(_))
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum BlindSkipError {
    BossBlindCannotBeSkipped,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ScoringCardGroups {
    pub scoring_played_cards: u32,
    pub non_scoring_played_cards: u32,
    pub scoring_held_cards: u32,
    pub non_scoring_held_cards: u32,
}

impl ScoringCardGroups {
    pub fn from_hand(scoring: u32, selected: u32, hand: &[u16; 32]) -> Self {
        let mut valid = 0u32;
        let mut steel = 0u32;
        for (index, &card) in hand.iter().enumerate() {
            if card == 0 {
                continue;
            }
            valid |= 1u32 << index;
            if Card::get_enhancement(&card) == Enhancement::Steel as u16 {
                steel |= 1u32 << index;
            }
        }
        let played = selected & valid;
        let held = valid & !played;
        Self {
            scoring_played_cards: scoring & played,
            non_scoring_played_cards: played & !scoring,
            scoring_held_cards: held & steel,
            non_scoring_held_cards: held & !steel,
        }
    }

    pub fn played(&self) -> u32 {
        self.scoring_played_cards | self.non_scoring_played_cards
    }

    pub fn held(&self) -> u32 {
        self.scoring_held_cards | self.non_scoring_held_cards
    }
}

pub struct Blind {
    pub(crate) hands_used: i16,
    pub(crate) discards_used: i16,
    pub(crate) played_hands: u16,
    pub(crate) current_hand: Option<PokerHand>,
    pub(crate) current_score: f64,
    pub(crate) scoring_requirment: f64,
}

impl Blind {
    pub fn new() -> Blind {
        Blind {
            hands_used: 0,
            discards_used: 0,
            played_hands: 0,
            current_hand: None,
            current_score: 0.0,
            scoring_requirment: 0.0,
        }
    }

    pub fn enter_blind(&mut self, ante: u8, kind: BlindKind, stake: Stakes) {
        self.scoring_requirment = kind.score_requirement(stake, ante, false);
        self.hands_used = 0;
        self.discards_used = 0;
        self.played_hands = 0;
        self.current_hand = None;
        self.current_score = 0.0;
    }

    pub(crate) fn has_beaten_target(&self) -> bool {
        self.current_score >= self.scoring_requirment
    }

    pub(crate) fn record_play(&mut self, hand: PokerHand) {
        self.hands_used = self.hands_used.saturating_add(1);
        self.played_hands |= 1 << (hand as u8 - 1);
        self.current_hand = Some(hand);
    }

    pub(crate) fn record_discard(&mut self) {
        self.discards_used = self.discards_used.saturating_add(1);
    }

    pub(crate) fn can_play_hand_type(&self, kind: BlindKind, hand: PokerHand) -> bool {
        let hand_bit = 1u16 << (hand as u8 - 1);
        match kind {
            BlindKind::Boss(BossBlinds::Eye) => self.played_hands & hand_bit == 0,
            BlindKind::Boss(BossBlinds::Mouth) => {
                self.played_hands == 0 || self.played_hands & hand_bit != 0
            }
            _ => true,
        }
    }

    pub(crate) fn execute_discard(
        &mut self,
        game_state: &mut GameState,
        selected: u32,
        is_player_action: bool,
    ) -> Result<(), BlindActionError> {
        if is_player_action && game_state.discards_remaining(self) == 0 {
            return Err(BlindActionError::NoDiscardsRemaining);
        }
        let hand = game_state.hand;
        if !Deck::valid_hand_selection(&hand, selected) {
            return Err(BlindActionError::InvalidSelection);
        }

        let mut debuffed_mask = 0u32;
        for index in indices(selected) {
            let id = &hand[index];
            if Card::get_debuffed(id) {
                debuffed_mask |= 1 << index;
            } else if Card::get_seal(id) == Seal::Purple as u16 {
                game_state.generate_consumable(GeneratedConsumable::Tarot);
            }
        }

        let hand_type = Some(analyze_poker_hand(selected, &hand, game_state.joker_modifiers).hand);
        game_state.emit_joker_event(
            self,
            JokerEvent::Discard(DiscardInfo {
                hand: &hand,
                discarded_mask: selected,
                debuffed_mask,
                is_discard_action: is_player_action,
                hand_type,
            }),
        );
        if is_player_action {
            game_state.emit_joker_event(self, JokerEvent::DiscardActionCompleted);
            self.record_discard();
        }
        game_state.forced_card_index = game_state
            .forced_card_index
            .filter(|&index| selected & (1u32 << index) == 0);
        game_state.notify_boss_ability(self, false);

        game_state
            .deck
            .take_from_hand(&mut game_state.hand, selected);
        Ok(())
    }

    pub fn execute_hand(
        &mut self,
        selected_indices: u32,
        game_state: &mut GameState,
    ) -> Result<f64, BlindActionError> {
        if game_state.hands_remaining(self) == 0 {
            return Err(BlindActionError::NoHandsRemaining);
        }
        if !Deck::valid_hand_selection(&game_state.hand, selected_indices) {
            return Err(BlindActionError::InvalidSelection);
        }
        let played_count = selected_indices.count_ones();

        if game_state.boss_activated(BossBlinds::Psychic) && played_count != 5 {
            return Err(BlindActionError::InvalidCardCount);
        }

        let hand_results = analyze_poker_hand(
            selected_indices,
            &game_state.hand,
            game_state.joker_modifiers,
        );
        let poker_hand = hand_results.hand;
        if !self.can_play_hand_type(game_state.active_blind, poker_hand) {
            return Err(BlindActionError::WrongHandType);
        }

        if game_state.boss_activated(BossBlinds::Ox) && game_state.most_played_hand() == poker_hand
        {
            game_state.money = 0;
        }

        if game_state.boss_activated(BossBlinds::Arm) {
            game_state.update_hand_level(poker_hand, -1);
        }

        game_state.poker_table[poker_hand as usize - 1].times_played += 1;

        if game_state.boss_activated(BossBlinds::Hook) {
            // TODO: Need to verify how tradin card and burnt joker interact with the hook...
            let hook_discards = BossBlinds::hook_discard_mask(
                &game_state.hand,
                selected_indices,
                &mut game_state.rng,
            );
            if hook_discards != 0 {
                self.execute_discard(game_state, hook_discards, false)
                    .expect("hook discards are a valid selection");
            }
        }

        let mut card_groups = ScoringCardGroups::from_hand(
            hand_results.scoring_mask,
            selected_indices,
            &game_state.hand,
        );

        let slots = game_state.deck.hand_slots(&game_state.hand);
        for scoring_index in indices(card_groups.scoring_played_cards) {
            if let Some(deck_index) = slots[scoring_index] {
                // Pillar tracks scoring cards, not every card selected for the play.
                game_state.deck.mark_played_this_ante(deck_index);
            }
        }

        let score = score_hand(game_state, self, poker_hand, &mut card_groups, false);
        if game_state.boss_activated(BossBlinds::Tooth) {
            game_state.money -= card_groups.played().count_ones() as i16;
        }
        self.record_play(poker_hand);
        game_state
            .deck
            .take_from_hand(&mut game_state.hand, selected_indices);

        let total = score.total().max(0.0);
        self.current_score += total;
        Ok(total)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RegularBossBlindHistory {
    appearances: [u16; 23],
}

impl RegularBossBlindHistory {
    pub(crate) const fn new() -> RegularBossBlindHistory {
        RegularBossBlindHistory {
            appearances: [0; 23],
        }
    }

    pub(crate) fn count(&self, boss: BossBlinds) -> u16 {
        self.appearances[boss as usize - 1]
    }

    pub(crate) fn record(&mut self, boss: BossBlinds) {
        let count = &mut self.appearances[boss as usize - 1];
        *count = count.saturating_add(1);
    }

    pub(crate) fn total(&self) -> u16 {
        self.appearances.iter().sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FinisherBossBlindHistory {
    appearances: [u16; 5],
}

impl FinisherBossBlindHistory {
    pub(crate) const fn new() -> FinisherBossBlindHistory {
        FinisherBossBlindHistory {
            appearances: [0; 5],
        }
    }

    pub(crate) fn count(&self, boss: BossBlinds) -> u16 {
        self.appearances[boss as usize - BossBlinds::AmberAcorn as usize]
    }

    pub(crate) fn record(&mut self, boss: BossBlinds) {
        let count = &mut self.appearances[boss as usize - BossBlinds::AmberAcorn as usize];
        *count = count.saturating_add(1);
    }

    pub(crate) fn total(&self) -> u16 {
        self.appearances.iter().sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BossBlindRule {
    pub(crate) minimum_ante: u8,
    pub(crate) target_multiplier: u8,
    pub(crate) reward: u8,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum BlindActionError {
    NoHandsRemaining,
    NoDiscardsRemaining,
    InvalidSelection,
    InvalidCardCount,
    ForcedCardNotSelected,
    WrongHandType,
}

impl BossBlinds {
    pub(crate) const ALL: [BossBlinds; 28] = [
        BossBlinds::Hook,
        BossBlinds::Ox,
        BossBlinds::House,
        BossBlinds::Wall,
        BossBlinds::Wheel,
        BossBlinds::Arm,
        BossBlinds::Club,
        BossBlinds::Fish,
        BossBlinds::Psychic,
        BossBlinds::Goad,
        BossBlinds::Water,
        BossBlinds::Window,
        BossBlinds::Manacle,
        BossBlinds::Eye,
        BossBlinds::Mouth,
        BossBlinds::Plante,
        BossBlinds::Serpent,
        BossBlinds::Pillar,
        BossBlinds::Needle,
        BossBlinds::Head,
        BossBlinds::Tooth,
        BossBlinds::Flint,
        BossBlinds::Mark,
        BossBlinds::AmberAcorn,
        BossBlinds::VerdantLeaf,
        BossBlinds::VioletVessel,
        BossBlinds::CrimsonHeart,
        BossBlinds::CeruleanBell,
    ];

    pub(crate) const SHOWDOWN: [BossBlinds; 5] = [
        BossBlinds::AmberAcorn,
        BossBlinds::VerdantLeaf,
        BossBlinds::VioletVessel,
        BossBlinds::CrimsonHeart,
        BossBlinds::CeruleanBell,
    ];

    pub(crate) const fn available_at_ante(self, ante: u8) -> bool {
        self.rule().minimum_ante <= ante && !self.is_showdown()
    }

    pub(crate) const fn rule(self) -> BossBlindRule {
        match self {
            BossBlinds::Hook => BossBlindRule::ordinary(1),
            BossBlinds::Ox => BossBlindRule::ordinary(6),
            BossBlinds::House
            | BossBlinds::Wheel
            | BossBlinds::Arm
            | BossBlinds::Fish
            | BossBlinds::Water
            | BossBlinds::Mouth
            | BossBlinds::Flint
            | BossBlinds::Mark => BossBlindRule::ordinary(2),
            BossBlinds::Needle => BossBlindRule {
                minimum_ante: 2,
                target_multiplier: 1,
                reward: 5,
            },
            BossBlinds::Wall => BossBlindRule {
                minimum_ante: 2,
                target_multiplier: 4,
                reward: 5,
            },
            BossBlinds::Club
            | BossBlinds::Psychic
            | BossBlinds::Goad
            | BossBlinds::Window
            | BossBlinds::Manacle
            | BossBlinds::Pillar
            | BossBlinds::Head => BossBlindRule::ordinary(1),
            BossBlinds::Eye | BossBlinds::Tooth => BossBlindRule::ordinary(3),
            BossBlinds::Plante => BossBlindRule::ordinary(4),
            BossBlinds::Serpent => BossBlindRule::ordinary(5),
            BossBlinds::AmberAcorn
            | BossBlinds::VerdantLeaf
            | BossBlinds::CrimsonHeart
            | BossBlinds::CeruleanBell => BossBlindRule::showdown(8, 2),
            BossBlinds::VioletVessel => BossBlindRule::showdown(8, 6),
        }
    }

    pub(crate) const fn is_showdown(self) -> bool {
        matches!(
            self,
            BossBlinds::AmberAcorn
                | BossBlinds::VerdantLeaf
                | BossBlinds::VioletVessel
                | BossBlinds::CrimsonHeart
                | BossBlinds::CeruleanBell
        )
    }
}

impl BossBlindRule {
    const fn ordinary(minimum_ante: u8) -> BossBlindRule {
        BossBlindRule {
            minimum_ante,
            target_multiplier: 2,
            reward: 5,
        }
    }

    const fn showdown(minimum_ante: u8, target_multiplier: u8) -> BossBlindRule {
        BossBlindRule {
            minimum_ante,
            target_multiplier,
            reward: 8,
        }
    }
}

impl GameState {
    pub(crate) fn boss_activated(&self, boss: BossBlinds) -> bool {
        !self.boss_ability_disabled
            && !self.joker_modifiers.disable_boss
            && self.active_blind == BlindKind::Boss(boss)
    }

    pub(crate) fn validate_boss_play(
        &self,
        blind: &Blind,
        selected_indices: &[usize],
    ) -> Result<(), BlindActionError> {
        let BlindKind::Boss(boss) = self.active_blind else {
            return Ok(());
        };
        if self.boss_ability_disabled || self.joker_modifiers.disable_boss {
            return Ok(());
        }

        if boss == BossBlinds::Psychic && selected_indices.len() != 5 {
            return Err(BlindActionError::InvalidCardCount);
        }

        match boss {
            BossBlinds::CeruleanBell
                if self
                    .forced_card_index
                    .is_some_and(|index| !selected_indices.contains(&index)) =>
            {
                Err(BlindActionError::ForcedCardNotSelected)
            }
            BossBlinds::Eye | BossBlinds::Mouth => {
                let selected_mask = selected_indices
                    .iter()
                    .fold(0u32, |mask, &index| mask | (1 << index));
                let hand_type = crate::calculation::poker::analyze_poker_hand(
                    selected_mask,
                    &self.hand,
                    self.joker_modifiers,
                )
                .hand;
                if blind.can_play_hand_type(self.active_blind, hand_type) {
                    Ok(())
                } else {
                    Err(BlindActionError::WrongHandType)
                }
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn on_joker_sold(&mut self) {
        if self.boss_activated(BossBlinds::VerdantLeaf) {
            self.verdant_leaf_active = false;
            self.deck.clear_debuffs(&mut self.hand);
        }
    }

    pub(crate) fn choose_forced_card(&mut self) {
        let occupied = self
            .hand
            .iter()
            .enumerate()
            .filter_map(|(index, &card)| (card != 0).then_some(index))
            .collect::<Vec<_>>();
        if self
            .forced_card_index
            .is_some_and(|index| self.hand.get(index).is_some_and(|&id| id != 0))
        {
            return;
        }
        self.forced_card_index = match self.active_blind {
            BlindKind::Boss(BossBlinds::CeruleanBell)
                if !self.boss_ability_disabled && !self.joker_modifiers.disable_boss =>
            {
                (!occupied.is_empty()).then(|| {
                    let choice = self.rng.random_range(0..occupied.len());
                    occupied[choice]
                })
            }
            _ => None,
        };
    }

    pub(crate) fn disable_boss_ability(&mut self, blind: &mut Blind) {
        if self.boss_ability_disabled || self.joker_modifiers.disable_boss {
            return;
        }
        match self.active_blind {
            BlindKind::Boss(BossBlinds::Water) => {
                blind.discards_used = blind.discards_used.saturating_sub(i16::from(self.discards));
            }
            BlindKind::Boss(BossBlinds::Needle) => {
                blind.hands_used = blind
                    .hands_used
                    .saturating_sub(i16::from(self.hands.saturating_sub(1)));
            }
            BlindKind::Boss(BossBlinds::Manacle) => {
                self.hand_size_reduction = self.hand_size_reduction.saturating_sub(1);
            }
            _ => {}
        }
        self.boss_ability_disabled = true;
        blind.scoring_requirment =
            self.active_blind
                .score_requirement(self.stake, self.counters.ante, true);
        self.forced_card_index = None;
        self.verdant_leaf_active = false;
    }
}

impl Blind {
    pub(crate) fn card_is_debuffed(
        &self,
        card: &Card,
        kind: BlindKind,
        _ante: u8,
        modifiers: JokerModifiers,
        boss_ability_disabled: bool,
        verdant_leaf_active: bool,
    ) -> bool {
        if boss_ability_disabled {
            return false;
        }

        let boss = match kind {
            BlindKind::Boss(boss) => boss,
            _ => return false,
        };
        let matches_suit = |suit| {
            card.enhancement() != Enhancement::Stone as u16
                && (card.enhancement() == Enhancement::Wild as u16
                    || modifiers.suits_match(card.suit(), suit as u16))
        };
        match boss {
            BossBlinds::Club => matches_suit(Suit::Clubs),
            BossBlinds::Goad => matches_suit(Suit::Spades),
            BossBlinds::Window => matches_suit(Suit::Diamonds),
            BossBlinds::Head => matches_suit(Suit::Hearts),
            BossBlinds::Plante => modifiers.is_face(card),
            BossBlinds::Pillar => false,
            BossBlinds::VerdantLeaf => verdant_leaf_active,
            _ => false,
        }
    }

    pub(crate) fn reward(&self, kind: BlindKind, stake: Stakes) -> u8 {
        kind.reward(stake)
    }
}

impl BlindKind {
    pub(crate) fn reward(self, stake: Stakes) -> u8 {
        match self {
            BlindKind::Small => {
                if stake == Stakes::White {
                    3
                } else {
                    0
                }
            }
            BlindKind::Big => 4,
            BlindKind::Boss(boss) => boss.rule().reward,
        }
    }

    pub(crate) fn score_requirement(self, stake: Stakes, ante: u8, disabled: bool) -> f64 {
        let base = score_requirements(stake, ante, self);
        let multiplier = match self {
            BlindKind::Boss(boss)
                if !(disabled && matches!(boss, BossBlinds::Wall | BossBlinds::VioletVessel)) =>
            {
                f64::from(boss.rule().target_multiplier) / 2.0
            }
            _ => 1.0,
        };
        base * multiplier
    }
}
