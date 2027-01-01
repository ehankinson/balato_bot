use crate::core::blind::{Blind, BlindActionError, BlindKind, BlindSkipError};
use crate::core::consumable::{ConsumableTarget, ConsumableUseError};
use crate::core::enums::{BossBlinds, Decks, Stakes};
use crate::core::game_state::GameState;
use crate::core::joker_types::JokerEvent;
use crate::core::pack::{PackError, PackOpening};
use crate::core::shop::{ShopError, ShopState};
use rand::RngExt;

#[cfg(test)]
#[path = "tests/game_dealing.rs"]
mod game_dealing_tests;

#[cfg(test)]
#[path = "tests/deck_invariants.rs"]
mod deck_invariant_tests;

/// The point where the game is waiting for the next player or model decision.
///
/// These discriminants are part of the Python control contract. Keep them
/// stable when adding a new decision point; the Python API returns the numeric
/// code instead of a phase name.
#[repr(u8)]
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum DecisionPoint {
    BlindSelection = 0,
    PlayingHand = 1,
    Shop = 2,
    PackSelection = 3,
    ConsumableSelection = 4,
    RunComplete = 5,
}

impl DecisionPoint {
    pub(crate) const fn code(self) -> u8 {
        self as u8
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DecisionError {
    InvalidPhase,
    InvalidBlindChoice,
}

/// Action names shared by the Rust flow and the Python control layer.
#[cfg_attr(feature = "python", pyo3::pyclass(name = "Action", from_py_object))]
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum ActionKind {
    SelectBlind = 0,
    SkipBlind = 1,
    PlayCards = 2,
    DiscardCards = 3,
    BuyShopItem = 4,
    BuyVoucher = 5,
    RerollShop = 6,
    BuyPack = 7,
    SelectPackOption = 8,
    UseConsumable = 9,
    SellJoker = 10,
    SellConsumable = 11,
    LeaveShop = 12,
    SkipPack = 13,
    UsePackConsumable = 14,
    ReorderJokers = 15,
    ReorderHand = 16,
    RerollBoss = 17,
}

pub(crate) enum GameAction {
    SelectBlind(BlindKind),
    SkipBlind(BlindKind),
    PlayCards(Vec<usize>),
    DiscardCards(Vec<usize>),
    BuyShopItem(usize),
    BuyVoucher(usize),
    RerollShop,
    BuyPack(usize),
    SelectPackOption(usize),
    UseConsumable {
        index: usize,
        target: ConsumableTarget,
    },
    SellJoker(usize),
    SellConsumable(usize),
    LeaveShop,
    SkipPack,
    UsePackConsumable {
        index: usize,
        target: ConsumableTarget,
    },
    ReorderJokers(Vec<usize>),
    ReorderHand(Vec<usize>),
    RerollBoss,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ActionError {
    InvalidPhase,
    InvalidAction,
    Decision(DecisionError),
    BlindSkip(BlindSkipError),
    Blind(BlindActionError),
    Shop(ShopError),
    Pack(PackError),
    Consumable(ConsumableUseError),
}

/// The runtime object that will coordinate phase transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlindStage {
    Small,
    Big,
    Boss,
}

pub(crate) const BOSS_REROLL_COST: u16 = 10;

pub struct Game {
    pub(crate) state: GameState,
    pub(crate) blind: Blind,
    decision_point: DecisionPoint,
    shop_active: bool,
    pending_pack: Option<PendingPack>,
    blind_stage: BlindStage,
}

pub(crate) struct PendingPack {
    pub(crate) opening: PackOpening,
    pub(crate) previous_state: DecisionPoint,
}

impl Game {
    pub fn new(seed: u64) -> Game {
        Self::with_rules(seed, Decks::Red, Stakes::White)
    }

    pub(crate) fn with_rules(seed: u64, deck: Decks, stake: Stakes) -> Game {
        Game {
            state: GameState::with_rules(seed, deck, stake),
            blind: Blind::new(),
            decision_point: DecisionPoint::BlindSelection,
            shop_active: false,
            pending_pack: None,
            blind_stage: BlindStage::Small,
        }
    }

    pub(crate) fn decision_point(&self) -> DecisionPoint {
        self.decision_point
    }

    pub(crate) fn state(&self) -> &GameState {
        &self.state
    }

    pub(crate) fn hand(&self) -> &[u16; 32] {
        &self.state.hand
    }

    pub(crate) fn hands_remaining(&self) -> u8 {
        self.state.hands_remaining(&self.blind)
    }

    pub(crate) fn discards_remaining(&self) -> u8 {
        self.state.discards_remaining(&self.blind)
    }

    /// Advance automatic game work until the current decision boundary.
    ///
    /// The initial setup is completed by `Game::new`, so the first call
    /// reaches the blind-selection decision immediately. Later transitions
    /// will perform their automatic work here before returning the next
    /// decision point.
    pub(crate) fn next_step(&mut self) -> DecisionPoint {
        if self.decision_point == DecisionPoint::BlindSelection {
            self.open_next_tag_pack();
        }
        self.decision_point
    }

    fn open_next_tag_pack(&mut self) {
        if self.pending_pack.is_none() && !self.state.tag_pack_openings.is_empty() {
            let opening = self.state.tag_pack_openings.remove(0);
            self.begin_pack(opening, DecisionPoint::BlindSelection);
        }

        if self.pending_pack.is_some() {
            self.decision_point = DecisionPoint::PackSelection;
        }
    }

    pub(crate) fn apply_action(
        &mut self,
        action: GameAction,
    ) -> Result<DecisionPoint, ActionError> {
        self.validate_action(&action)?;
        match action {
            GameAction::SelectBlind(kind) => {
                self.select_blind(kind).map_err(ActionError::Decision)?;
            }
            GameAction::SkipBlind(kind) => {
                if self.decision_point != DecisionPoint::BlindSelection {
                    return Err(ActionError::InvalidPhase);
                }
                if kind != self.available_blind() {
                    return Err(ActionError::Decision(DecisionError::InvalidBlindChoice));
                }
                self.state
                    .skip_blind(&mut self.blind, kind)
                    .map_err(ActionError::BlindSkip)?;
                self.advance_blind_stage();
                self.open_next_tag_pack();
            }
            GameAction::PlayCards(positions) => {
                if self.decision_point != DecisionPoint::PlayingHand {
                    return Err(ActionError::InvalidPhase);
                }
                let selected = crate::core::selection::mask_from_indices(&positions, 32)
                    .ok_or(ActionError::InvalidAction)?;
                self.blind
                    .execute_hand(selected, &mut self.state)
                    .map_err(ActionError::Blind)?;
                if self.state.boss_activated(BossBlinds::CeruleanBell) {
                    self.state.forced_card_index = None;
                }
                self.execute_blind(true);
                if self.blind.has_beaten_target() {
                    self.enter_shop().map_err(ActionError::Shop)?;
                } else if self.hands_remaining() == 0
                    || crate::core::deck::Deck::hand_count(&self.state.hand) == 0
                {
                    self.state.counters.life = 0;
                    self.decision_point = DecisionPoint::RunComplete;
                }
            }
            GameAction::DiscardCards(positions) => {
                if self.decision_point != DecisionPoint::PlayingHand {
                    return Err(ActionError::InvalidPhase);
                }
                let selected = crate::core::selection::mask_from_indices(&positions, 32)
                    .ok_or(ActionError::InvalidAction)?;
                self.blind
                    .execute_discard(&mut self.state, selected, true)
                    .map_err(ActionError::Blind)?;
                self.execute_blind(false);
                let mut hand = self.state.hand;
                self.state.resolve_blind_end(&mut self.blind, &mut hand);
                self.state.hand = hand;
                if self.blind.has_beaten_target() {
                    self.enter_shop().map_err(ActionError::Shop)?;
                } else if crate::core::deck::Deck::hand_count(&self.state.hand) == 0 {
                    self.state.counters.life = 0;
                    self.decision_point = DecisionPoint::RunComplete;
                }
            }
            GameAction::BuyShopItem(index) => {
                self.require_shop()?;
                let mut shop = std::mem::replace(&mut self.state.shop, ShopState::new());
                let result = shop.buy_item(index, &mut self.state, &mut self.blind);
                self.state.shop = shop;
                result.map_err(ActionError::Shop)?;
            }
            GameAction::BuyVoucher(index) => {
                self.require_shop()?;
                self.state.buy_voucher(index).map_err(ActionError::Shop)?;
            }
            GameAction::RerollShop => {
                self.require_shop()?;
                let reroll_cost = self.state.shop.reroll_cost;
                crate::core::shop::require_funds(&self.state, reroll_cost)
                    .map_err(ActionError::Shop)?;
                let mut shop = std::mem::replace(&mut self.state.shop, ShopState::new());
                let result = shop.reroll(&mut self.state, &mut self.blind);
                self.state.shop = shop;
                result.map_err(ActionError::Shop)?;
            }
            GameAction::BuyPack(index) => {
                self.require_shop()?;
                let mut shop = std::mem::replace(&mut self.state.shop, ShopState::new());
                let result = shop.buy_and_open_pack(index, &mut self.state, &mut self.blind);
                self.state.shop = shop;
                self.begin_pack(result.map_err(ActionError::Shop)?, DecisionPoint::Shop);
            }
            GameAction::SelectPackOption(index) => {
                self.pending_pack
                    .as_mut()
                    .unwrap()
                    .opening
                    .select(index, &mut self.state, &mut self.blind)
                    .map_err(ActionError::Pack)?;
                self.finish_pack_if_done();
            }
            GameAction::UsePackConsumable { index, target } => {
                let pending = self.pending_pack.as_mut().unwrap();
                let mut empty = [0; 32];
                let mut active_hand = self.state.hand;
                let hand = if pending.opening.has_hand() {
                    &mut active_hand
                } else {
                    &mut empty
                };
                let result = pending.opening.use_consumable(
                    index,
                    &target,
                    &mut self.state,
                    &mut self.blind,
                    hand,
                );
                if pending.opening.has_hand() {
                    self.state.hand = active_hand;
                }
                result.map_err(ActionError::Pack)?;
                self.finish_pack_if_done();
            }
            GameAction::SkipPack => {
                self.pending_pack
                    .as_mut()
                    .unwrap()
                    .opening
                    .skip(&mut self.state, &mut self.blind)
                    .map_err(ActionError::Pack)?;
                self.finish_pack_if_done();
            }
            GameAction::UseConsumable { index, target } => {
                if self.has_active_hand() {
                    let mut hand = self.state.hand;
                    let result =
                        self.state
                            .use_consumable(index, &mut self.blind, &mut hand, target);
                    self.state.hand = hand;
                    result.map_err(ActionError::Consumable)?;
                } else {
                    self.state
                        .use_consumable(index, &mut self.blind, &mut [0; 32], target)
                        .map_err(ActionError::Consumable)?;
                }
                if self.decision_point == DecisionPoint::PlayingHand {
                    if self.state.hand.iter().all(|&card| card == 0) && self.hands_remaining() > 0 {
                        self.deal_cards(false);
                    }
                    let modifiers = self.state.joker_modifiers;
                    let boss_disabled = self.state.boss_ability_disabled;
                    let verdant_leaf_active = self.state.verdant_leaf_active;
                    self.state.deck.update_hand(&mut self.state.hand, |card| {
                        card.set_debuffed(self.blind.card_is_debuffed(
                            card,
                            self.state.active_blind,
                            self.state.counters.ante,
                            modifiers,
                            boss_disabled,
                            verdant_leaf_active,
                        ));
                    });
                    self.state.choose_forced_card();
                    let mut hand = self.state.hand;
                    self.state.resolve_blind_end(&mut self.blind, &mut hand);
                    self.state.hand = hand;
                    if self.blind.has_beaten_target() {
                        self.enter_shop().map_err(ActionError::Shop)?;
                    } else if crate::core::deck::Deck::hand_count(&self.state.hand) == 0
                        || self.hands_remaining() == 0
                    {
                        self.state.counters.life = 0;
                        self.decision_point = DecisionPoint::RunComplete;
                    }
                }
            }
            GameAction::SellJoker(index) => {
                self.state
                    .sell_joker(&mut self.blind, index)
                    .ok_or(ActionError::InvalidAction)?;
                if self.decision_point == DecisionPoint::PlayingHand {
                    let modifiers = self.state.joker_modifiers;
                    let boss_disabled = self.state.boss_ability_disabled;
                    let verdant_leaf_active = self.state.verdant_leaf_active;
                    self.state.deck.update_hand(&mut self.state.hand, |card| {
                        card.set_debuffed(self.blind.card_is_debuffed(
                            card,
                            self.state.active_blind,
                            self.state.counters.ante,
                            modifiers,
                            boss_disabled,
                            verdant_leaf_active,
                        ));
                    });
                    if self.state.boss_ability_disabled
                        && self.state.hand.iter().filter(|&&card| card != 0).count()
                            < self.state.hand_size() as usize
                    {
                        self.deal_cards(false);
                    }
                }
            }
            GameAction::SellConsumable(index) => {
                self.state
                    .sell_consumable(&mut self.blind, index)
                    .ok_or(ActionError::InvalidAction)?;
            }
            GameAction::LeaveShop => {
                self.leave_shop().ok_or(ActionError::InvalidPhase)?;
            }
            GameAction::ReorderJokers(order) => {
                assert!(self.state.jokers.reorder(&order), "validated permutation");
            }
            GameAction::ReorderHand(order) => {
                let forced = self.state.forced_card_index;
                assert!(
                    crate::core::deck::Deck::reorder_hand(&mut self.state.hand, &order),
                    "validated permutation"
                );
                if self.decision_point == DecisionPoint::PlayingHand {
                    self.state.forced_card_index =
                        forced.and_then(|index| order.iter().position(|old| *old == index));
                }
            }
            GameAction::RerollBoss => {
                let boss = self.state.random_boss_blind();
                self.state.blind_selector.set_boss(boss);
                self.state.money -= BOSS_REROLL_COST as i16;
                self.state.counters.boss_rerolls_used =
                    self.state.counters.boss_rerolls_used.saturating_add(1);
            }
        }

        Ok(self.decision_point)
    }

    pub(crate) fn pending_pack(&self) -> Option<&PendingPack> {
        self.pending_pack.as_ref()
    }

    pub(crate) fn has_active_hand(&self) -> bool {
        self.decision_point == DecisionPoint::PlayingHand
            || (self.decision_point == DecisionPoint::PackSelection
                && self
                    .pending_pack
                    .as_ref()
                    .is_some_and(|pending| pending.opening.has_hand()))
    }

    pub(crate) fn active_hand(&self) -> Option<&[u16; 32]> {
        self.has_active_hand().then_some(&self.state.hand)
    }

    fn reconcile_hand(&mut self) {
        self.state.deck.update_hand(&mut self.state.hand, |card| {
            card.set_face_down(false);
            card.set_debuffed(false);
        });
        self.state.deck.reset_draw_order();
    }

    fn begin_pack(&mut self, opening: PackOpening, previous_state: DecisionPoint) {
        if opening.has_hand() {
            self.reconcile_hand();
            let size = (u32::from(self.state.hand_size)
                + u32::from(self.state.joker_modifiers.hand_size_bonus))
            .saturating_sub(u32::from(self.state.joker_modifiers.hand_size_reduction))
            .min(u32::from(u16::MAX)) as usize;
            self.state.deck.deal_cards(&mut self.state.hand, size);
        }
        self.pending_pack = Some(PendingPack {
            opening,
            previous_state,
        });
        self.decision_point = DecisionPoint::PackSelection;
    }

    fn finish_pack_if_done(&mut self) {
        let pending = self.pending_pack.as_ref().expect("active pack");
        if pending.opening.choices() != 0 {
            return;
        }
        let previous = pending.previous_state;
        if pending.opening.has_hand() {
            self.reconcile_hand();
        }
        self.pending_pack = None;
        self.decision_point = previous;
        if previous == DecisionPoint::BlindSelection {
            self.open_next_tag_pack();
        }
    }

    pub(crate) fn validate_boss_reroll(&self) -> Result<(), ActionError> {
        if self.decision_point != DecisionPoint::BlindSelection {
            return Err(ActionError::InvalidPhase);
        }
        if !self.state.boss_reroll_unlimited
            && self.state.counters.boss_rerolls_used >= u32::from(self.state.boss_rerolls_per_ante)
        {
            return Err(ActionError::InvalidAction);
        }
        crate::core::shop::require_funds(&self.state, BOSS_REROLL_COST).map_err(ActionError::Shop)
    }

    fn require_shop(&self) -> Result<(), ActionError> {
        if self.decision_point == DecisionPoint::Shop && self.shop_active {
            Ok(())
        } else {
            Err(ActionError::InvalidPhase)
        }
    }

    pub(crate) fn available_blind(&self) -> BlindKind {
        match self.blind_stage {
            BlindStage::Small => BlindKind::Small,
            BlindStage::Big => BlindKind::Big,
            BlindStage::Boss => self.state.blind_selector.boss().kind,
        }
    }

    fn advance_blind_stage(&mut self) {
        self.blind_stage = match self.blind_stage {
            BlindStage::Small => BlindStage::Big,
            BlindStage::Big => BlindStage::Boss,
            BlindStage::Boss => {
                self.state.begin_next_ante();
                BlindStage::Small
            }
        };
    }

    fn enter_blind(&mut self, kind: BlindKind) {
        self.state.deck.reset_draw_order();
        self.state.deck.shuffle(&mut self.state.rng);
        self.state.clear_joker_blind_effects();

        let ante = self.state.counters.ante;
        let stake = self.state.stake;
        self.state.active_blind = kind;
        self.blind.enter_blind(ante, kind, stake);
        self.state.hand_size_bonus = 0;
        self.state.hand_size_reduction = 0;
        self.state.boss_ability_disabled = false;
        self.state.first_action_taken = false;
        self.state.forced_card_index = None;
        self.state.verdant_leaf_active = false;

        match kind {
            BlindKind::Boss(BossBlinds::Manacle) => {
                self.state.hand_size_reduction = 1;
            }
            BlindKind::Boss(BossBlinds::VerdantLeaf) => {
                self.state.verdant_leaf_active = true;
            }
            _ => {}
        }

        if !self.state.joker_modifiers.disable_boss {
            match kind {
                BlindKind::Boss(BossBlinds::Water) => {
                    self.blind.discards_used = i16::from(self.state.discards);
                }
                BlindKind::Boss(BossBlinds::Needle) => {
                    self.blind.hands_used = i16::from(self.state.hands.saturating_sub(1));
                }
                _ => {}
            }
        }
        self.state.hand_size_bonus = self
            .state
            .hand_size_bonus
            .saturating_add(self.state.tags.take_juggle_hand_size());

        self.state
            .emit_joker_event(&mut self.blind, JokerEvent::RoundStarted);
        self.state.emit_joker_event(
            &mut self.blind,
            JokerEvent::BlindSelected {
                is_boss: kind.is_boss(),
            },
        );

        if kind.is_boss() && self.state.joker_modifiers.disable_boss {
            self.state.disable_boss_ability(&mut self.blind);
        }

        if !self.state.boss_ability_disabled && !self.state.joker_modifiers.disable_boss {
            if let BlindKind::Boss(boss) = kind {
                match boss {
                    BossBlinds::AmberAcorn => {
                        self.state.jokers.set_all_face_down(true);
                        self.state.jokers.shuffle(&mut self.state.rng);
                    }
                    BossBlinds::CrimsonHeart => {
                        self.state.disable_random_joker();
                    }
                    _ => {}
                }
            }
        }

        let modifiers = self.state.joker_modifiers;
        let boss_disabled = self.state.boss_ability_disabled || modifiers.disable_boss;
        let verdant_leaf_active = self.state.verdant_leaf_active;
        let pillar_played = if kind == BlindKind::Boss(BossBlinds::Pillar) && !boss_disabled {
            self.state.deck.played_this_ante_mask()
        } else {
            0
        };
        let blind = &self.blind;
        self.state
            .deck
            .update_debuffs(&mut self.state.hand, |slot, card| {
                blind.card_is_debuffed(
                    card,
                    kind,
                    ante,
                    modifiers,
                    boss_disabled,
                    verdant_leaf_active,
                ) || crate::core::deck::Deck::mask_has_slot(pillar_played, slot)
            });
        self.deal_cards(false);
    }

    fn execute_blind(&mut self, last_action_was_hand: bool) {
        if last_action_was_hand && self.state.boss_activated(BossBlinds::CrimsonHeart) {
            self.state.disable_random_joker();
        }
        self.state.first_action_taken = true;

        if self.blind.has_beaten_target() || self.hands_remaining() == 0 {
            return;
        }
        self.deal_cards(last_action_was_hand);
    }

    fn deal_cards(&mut self, last_action_was_hand: bool) {
        let occupied = self.state.hand.iter().filter(|&&card| card != 0).count();
        let normal_draw = (self.state.hand_size().min(32) as usize).saturating_sub(occupied);
        let requested =
            if self.state.boss_activated(BossBlinds::Serpent) && self.state.first_action_taken {
                3
            } else {
                normal_draw
            }
            .min(32usize.saturating_sub(occupied));
        let modifiers = self.state.joker_modifiers;
        let positions = self
            .state
            .deck
            .draw_into_empty(&mut self.state.hand, requested);
        let kind = self.state.active_blind;
        let ante = self.state.counters.ante;
        let boss_disabled = self.state.boss_ability_disabled || modifiers.disable_boss;
        let verdant_leaf_active = self.state.verdant_leaf_active;

        for index in positions {
            let slot = self.state.deck.hand_slots(&self.state.hand)[index]
                .expect("drawn card has a deck slot");
            let card = self.state.deck.card(slot);
            let face_down = if boss_disabled {
                false
            } else {
                match kind {
                    BlindKind::Boss(BossBlinds::House) => !self.state.first_action_taken,
                    BlindKind::Boss(BossBlinds::Wheel) => {
                        (self.state.rng.random_range(0..7u8) as f32)
                            < modifiers.probability_multiplier
                    }
                    BlindKind::Boss(BossBlinds::Fish) => last_action_was_hand,
                    BlindKind::Boss(BossBlinds::Mark) => modifiers.is_face(card),
                    _ => false,
                }
            };
            let debuffed = self.blind.card_is_debuffed(
                card,
                kind,
                ante,
                modifiers,
                boss_disabled,
                verdant_leaf_active,
            );
            self.state.deck.edit_card(slot, |card| {
                card.set_debuffed(debuffed);
                card.set_face_down(face_down);
            });
            self.state.hand[index] = self.state.deck.card(slot).id();
        }
        if self.state.boss_activated(BossBlinds::CeruleanBell) {
            self.state.choose_forced_card();
        }
    }

    pub(crate) fn select_blind(&mut self, kind: BlindKind) -> Result<(), DecisionError> {
        if self.decision_point != DecisionPoint::BlindSelection {
            return Err(DecisionError::InvalidPhase);
        }

        if kind != self.available_blind() {
            return Err(DecisionError::InvalidBlindChoice);
        }

        self.enter_blind(kind);
        let mut hand = self.state.hand;
        self.state.resolve_blind_end(&mut self.blind, &mut hand);
        self.state.hand = hand;
        self.decision_point = if (crate::core::deck::Deck::hand_count(&self.state.hand) == 0
            || self.hands_remaining() == 0)
            && !self.blind.has_beaten_target()
        {
            self.state.counters.life = 0;
            DecisionPoint::RunComplete
        } else {
            DecisionPoint::PlayingHand
        };
        Ok(())
    }

    pub(crate) fn enter_shop(&mut self) -> Result<(), ShopError> {
        if self.shop_active {
            return Err(ShopError::ShopAlreadyActive);
        }
        let mut shop = std::mem::replace(&mut self.state.shop, ShopState::new());
        shop.begin_shop();
        self.state
            .emit_joker_event(&mut self.blind, JokerEvent::ShopOpened);
        shop.apply_deck_rules(self.state.deck.deck_type());
        shop.refresh_base_items(&mut self.state);
        shop.refresh_packs(&mut self.state);
        shop.refresh_voucher(&mut self.state);
        let mut tags = std::mem::take(&mut self.state.tags);
        tags.prepare_shop(&mut self.state, &mut shop);
        self.state.tags = tags;
        self.state.shop = shop;
        self.shop_active = true;
        self.decision_point = DecisionPoint::Shop;
        Ok(())
    }

    pub(crate) fn shop(&self) -> Option<&ShopState> {
        (self.shop_active && self.decision_point == DecisionPoint::Shop).then_some(&self.state.shop)
    }

    pub(crate) fn shop_mut(&mut self) -> Option<&mut ShopState> {
        (self.shop_active && self.decision_point == DecisionPoint::Shop)
            .then_some(&mut self.state.shop)
    }

    pub(crate) fn leave_shop(&mut self) -> Option<()> {
        if !self.shop_active {
            return None;
        }
        self.state
            .emit_joker_event(&mut self.blind, JokerEvent::ShopClosed);
        self.shop_active = false;
        if self.blind.has_beaten_target()
            && matches!(
                (self.blind_stage, self.state.active_blind),
                (BlindStage::Small, BlindKind::Small)
                    | (BlindStage::Big, BlindKind::Big)
                    | (BlindStage::Boss, BlindKind::Boss(_))
            )
        {
            self.advance_blind_stage();
        }
        self.decision_point = DecisionPoint::BlindSelection;
        Some(())
    }
}
