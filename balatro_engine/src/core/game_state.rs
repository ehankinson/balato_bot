use crate::core::blind::{
    Blind, BlindKind, BlindSkipError, FinisherBossBlindHistory, RegularBossBlindHistory,
};
use crate::core::blind_selector::BlindSelector;
use crate::core::card::{Card, ScoringValues};
use crate::core::consumable::{
    ConsumableTarget, ConsumableUseError, ConsumableUseSource, DEFAULT_CONSUMABLE_PRICE,
    DEFAULT_CONSUMABLE_SLOTS, OwnedConsumable,
};
use crate::core::deck::Deck;
use crate::core::enums::{
    ALL_RANKS, ALL_SUITS, BossBlinds, Consumable, Decks, Edition, Enhancement, Planet, PokerHand,
    Rank, Seal, SkipTag, Spectral, Stakes, Tarot, Vouchers,
};
use crate::core::joker::{Joker, Jokers, collect_modifiers, copies_event};
use crate::core::joker_types::*;
use crate::core::shop::{ShopError, ShopState};
use crate::core::tag::TagState;
use crate::core::voucher::VoucherError;
use chacha20::ChaCha12Rng;
use rand::prelude::{IndexedRandom, SliceRandom};
use rand::{RngExt, SeedableRng};

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct PokerHandData {
    pub hand_type: PokerHand,
    pub priority: u8,
    pub chips: f64,
    pub mult: f64,
    pub level: u16,
    pub times_played: u32,
}

impl PokerHandData {
    const fn new(hand_type: PokerHand, chips: f64, mult: f64) -> Self {
        Self {
            hand_type,
            priority: hand_type as u8,
            chips,
            mult,
            level: 1,
            times_played: 0,
        }
    }
}

/// Starting data copied into each game's own mutable poker table.
pub const fn new_poker_table() -> [PokerHandData; 12] {
    [
        PokerHandData::new(PokerHand::HighCard, 5.0, 1.0),
        PokerHandData::new(PokerHand::Pair, 10.0, 2.0),
        PokerHandData::new(PokerHand::TwoPair, 20.0, 2.0),
        PokerHandData::new(PokerHand::ThreeOfAKind, 30.0, 3.0),
        PokerHandData::new(PokerHand::Straight, 30.0, 4.0),
        PokerHandData::new(PokerHand::Flush, 35.0, 4.0),
        PokerHandData::new(PokerHand::FullHouse, 40.0, 4.0),
        PokerHandData::new(PokerHand::FourOfAKind, 60.0, 7.0),
        PokerHandData::new(PokerHand::StraightFlush, 100.0, 8.0),
        PokerHandData::new(PokerHand::FiveOfAKind, 120.0, 12.0),
        PokerHandData::new(PokerHand::FlushHouse, 140.0, 14.0),
        PokerHandData::new(PokerHand::FlushFive, 160.0, 16.0),
    ]
}

/// Chips and mult gained per level, indexed by PokerHand - 1.
pub const HAND_UPGRADES: [(f64, f64); 12] = [
    (10.0, 1.0), // High Card
    (15.0, 1.0), // Pair
    (20.0, 1.0), // Two Pair
    (20.0, 2.0), // Three of a Kind
    (30.0, 3.0), // Straight
    (15.0, 2.0), // Flush
    (25.0, 2.0), // Full House
    (30.0, 3.0), // Four of a Kind
    (40.0, 4.0), // Straight Flush
    (35.0, 3.0), // Five of a Kind
    (40.0, 4.0), // Flush House
    (50.0, 3.0), // Flush Five
];

#[cfg(test)]
#[path = "tests/poker_table.rs"]
mod poker_table_tests;

#[cfg(test)]
#[path = "tests/dealing.rs"]
mod dealing_tests;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct BlindPayout {
    pub(crate) blind_reward: u8,
    pub(crate) interest: i16,
    pub(crate) hand_money: i16,
    pub(crate) discard_money: i16,
    pub(crate) total: i16,
}

/// Counters that persist across blind transitions and shop phases.
pub(crate) struct GameCounters {
    pub(crate) round: u32,
    pub(crate) ante: u8,
    pub(crate) life: i16,
    pub(crate) cards_sold: u16,
    pub(crate) tarot_cards_used: u32,
    pub(crate) planet_cards_used: u32,
    pub(crate) shop_rerolls: u32,
    pub(crate) boss_rerolls_used: u32,
    pub(crate) blinds_skipped: u32,
    pub(crate) used_planets: u16,
    pub(crate) sell_value_bonus: u8,
    pub(crate) ante_eight_cleared: bool,
}

impl GameCounters {
    fn new() -> GameCounters {
        GameCounters {
            round: 1,
            ante: 1,
            life: 1,
            cards_sold: 0,
            tarot_cards_used: 0,
            planet_cards_used: 0,
            shop_rerolls: 0,
            boss_rerolls_used: 0,
            blinds_skipped: 0,
            used_planets: 0,
            sell_value_bonus: 0,
            ante_eight_cleared: false,
        }
    }
}

pub struct GameState {
    pub hand: [u16; 32],
    pub hands: u8,
    pub discards: u8,
    pub(crate) active_blind: BlindKind,
    pub(crate) stake: Stakes,
    pub(crate) blind_selector: BlindSelector,
    pub(crate) deck: Deck,
    pub(crate) hand_size: u16,
    pub(crate) hand_size_bonus: u16,
    pub(crate) hand_size_reduction: u16,
    pub(crate) starting_deck_size: u16,
    pub(crate) composition_uncertain: bool,
    pub(crate) jokers: Jokers,
    pub(crate) joker_modifiers: JokerModifiers,
    pub(crate) money: i16,
    pub(crate) interest_cap: i16,
    pub(crate) consumable_capacity: usize,
    pub(crate) shop_discount_percent: u8,
    pub(crate) edition_rate_multiplier: u8,
    pub(crate) boss_rerolls_per_ante: u8,
    pub(crate) boss_reroll_unlimited: bool,
    pub(crate) boss_ability_disabled: bool,
    pub(crate) first_action_taken: bool,
    pub(crate) forced_card_index: Option<usize>,
    pub(crate) verdant_leaf_active: bool,
    pub(crate) shop: ShopState,
    pub(crate) vouchers: Vec<Vouchers>,
    pub(crate) consumables: Vec<OwnedConsumable>,
    pub(crate) last_consumable: Option<OwnedConsumable>,
    pub poker_table: [PokerHandData; 12],
    pub(crate) counters: GameCounters,
    pub(crate) ox_target_hand: PokerHand,
    pub(crate) ante_voucher: Option<Vouchers>,
    pub(crate) tags: TagState,
    pub(crate) tag_pack_openings: Vec<crate::core::pack::PackOpening>,
    regular_boss_blinds: RegularBossBlindHistory,
    finisher_boss_blinds: FinisherBossBlindHistory,
    pub(crate) rng: ChaCha12Rng,
}

impl GameState {
    pub fn new(seed: u64) -> GameState {
        GameState::with_deck(seed, Decks::Red)
    }

    pub(crate) fn with_deck(seed: u64, deck_type: Decks) -> GameState {
        Self::with_rules(seed, deck_type, Stakes::White)
    }

    pub(crate) fn with_rules(seed: u64, deck_type: Decks, stake: Stakes) -> GameState {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);

        let deck = Deck::new(deck_type, &mut rng);
        let consumable_capacity =
            DEFAULT_CONSUMABLE_SLOTS.saturating_sub(usize::from(deck_type == Decks::Nebula));
        let joker_capacity = match deck_type {
            Decks::Black => 6,
            Decks::Painted => 4,
            _ => 5,
        };

        let mut state = GameState {
            hand: [0; 32],
            hands: 4,
            discards: 3,
            active_blind: BlindKind::Small,
            stake,
            blind_selector: BlindSelector::empty(),
            hand_size: if deck_type == Decks::Painted { 10 } else { 8 },
            hand_size_bonus: 0,
            hand_size_reduction: 0,
            starting_deck_size: deck.size(),
            composition_uncertain: false,
            deck,
            jokers: Jokers::new(joker_capacity),
            joker_modifiers: JokerModifiers::default(),
            money: 4,
            interest_cap: 5,
            consumable_capacity,
            shop_discount_percent: 0,
            edition_rate_multiplier: 1,
            boss_rerolls_per_ante: 0,
            boss_reroll_unlimited: false,
            boss_ability_disabled: false,
            first_action_taken: false,
            forced_card_index: None,
            verdant_leaf_active: false,
            shop: ShopState::new(),
            vouchers: Vec::new(),
            consumables: Vec::new(),
            last_consumable: None,
            poker_table: new_poker_table(),
            counters: GameCounters::new(),
            ox_target_hand: PokerHand::HighCard,
            ante_voucher: None,
            tags: TagState::new(),
            tag_pack_openings: Vec::new(),
            regular_boss_blinds: RegularBossBlindHistory::new(),
            finisher_boss_blinds: FinisherBossBlindHistory::new(),
            rng,
        };
        state.adjust_discards_per_blind(i8::from(deck_type == Decks::Red));
        if stake as u8 >= Stakes::Blue as u8 {
            state.adjust_discards_per_blind(-1);
        }
        if deck_type == Decks::Blue {
            state.adjust_hands_per_blind(1);
        }
        if deck_type == Decks::Black {
            state.adjust_hands_per_blind(-1);
        }
        match deck_type {
            Decks::Yellow => state.money += 10,
            Decks::Magic => {
                state.redeem_voucher(Vouchers::CrystalBall).unwrap();
                state
                    .add_consumable(Consumable::Tarot(Tarot::Fool))
                    .unwrap();
                state
                    .add_consumable(Consumable::Tarot(Tarot::Fool))
                    .unwrap();
            }
            Decks::Nebula => {
                state.redeem_voucher(Vouchers::Telescope).unwrap();
            }
            Decks::Ghost => {
                state
                    .add_consumable(Consumable::Spectral(Spectral::Hex))
                    .unwrap();
            }
            Decks::Zodiac => {
                for voucher in [
                    Vouchers::TarotMerchant,
                    Vouchers::PlanetMerchant,
                    Vouchers::Overstock,
                ] {
                    state.redeem_voucher(voucher).unwrap();
                }
            }
            _ => {}
        }
        state.shop.apply_deck_rules(deck_type);
        state.regenerate_blind_selector();
        state.roll_ante_voucher();
        state
    }

    pub(crate) fn adjust_hand_size(&mut self, amount: i8) {
        if amount >= 0 {
            self.hand_size = self.hand_size.saturating_add(amount as u16);
        } else {
            self.hand_size = self
                .hand_size
                .saturating_sub(u16::from(amount.unsigned_abs()));
        }
    }

    pub(crate) fn destroy_card(&mut self, blind: &mut Blind, slot: usize) -> Card {
        let card = self.deck.remove_card_from_deck(slot);
        self.composition_uncertain |= card.is_face_down();
        self.deck_changed(blind, 0, 1);
        card
    }

    /// A view of cards already drawn and no longer held; no discard pile is stored.
    pub(crate) fn discarded_cards(&self, hand: &[u16; 32]) -> Vec<&Card> {
        let held = self.deck.hand_slots(hand);
        self.deck
            .card_slots()
            .filter(|(slot, _)| {
                !self.deck.draw_order().contains(slot)
                    && !held.iter().any(|entry| *entry == Some(*slot))
            })
            .map(|(_, card)| card)
            .collect()
    }

    pub(crate) fn hand_size(&self) -> u16 {
        (u32::from(self.hand_size)
            + u32::from(self.hand_size_bonus)
            + u32::from(self.joker_modifiers.hand_size_bonus))
        .saturating_sub(
            u32::from(self.hand_size_reduction)
                + u32::from(self.joker_modifiers.hand_size_reduction),
        )
        .min(u32::from(u16::MAX)) as u16
    }

    pub(crate) fn consumable_capacity(&self) -> usize {
        self.consumable_capacity
            + self
                .consumables
                .iter()
                .filter(|owned| owned.negative)
                .count()
    }

    pub(crate) fn joker_capacity(&self) -> usize {
        self.jokers.capacity()
    }

    pub(crate) fn empty_joker_slots(&self) -> usize {
        self.joker_capacity()
            .saturating_sub(self.jokers.as_slice().len())
    }

    /// The game owns acquisition and its immediately visible passive effects.
    pub(crate) fn acquire_joker(&mut self, blind: &mut Blind, joker: Joker) {
        assert!(self.jokers.can_add(&joker), "no Joker slot available");
        self.jokers.add(joker);
        let index = self.jokers.as_slice().len() - 1;
        let mut event = JokerEvent::Acquired(self.deck_change_info(0, 0));
        let action = self.execute_joker_at(blind, index, &mut event);
        self.apply_joker_action(blind, action, index);
        self.refresh_joker_modifiers();
    }

    fn deck_change_info(&self, cards_added: u16, cards_removed: u16) -> DeckChangedInfo {
        DeckChangedInfo {
            cards_added,
            cards_removed,
            full_deck_size: self.deck.full_size(),
            starting_deck_size: self.starting_deck_size,
        }
    }

    /// Drawing and discarding do not change ownership and never emit this event.
    pub(crate) fn deck_changed(&mut self, blind: &mut Blind, cards_added: u16, cards_removed: u16) {
        self.emit_joker_event(
            blind,
            JokerEvent::DeckChanged(self.deck_change_info(cards_added, cards_removed)),
        );
    }

    pub(crate) fn joker_game_info(
        &self,
        blind: &Blind,
        index: usize,
        boundary: usize,
        free_reroll_consumed: bool,
    ) -> JokerGameInfo {
        let mut info = JokerGameInfo {
            modifiers: self.joker_modifiers,
            money: self.money,
            consumable_slots: self
                .consumable_capacity()
                .saturating_sub(self.consumables.len()),
            discards_used: blind.discards_used.clamp(0, i16::from(u8::MAX)) as u8,
            discards_remaining: self.discards_remaining(blind),
            remaining_deck_size: self.deck.size(),
            blinds_skipped: self.counters.blinds_skipped,
            tarot_cards_used: self.counters.tarot_cards_used,
            used_planets: self.counters.used_planets,
            poker_table: self.poker_table,
            most_played_hand: self.most_played_hand(),
            joker_capacity: self.jokers.capacity(),
            joker_index: index,
            activation_boundary: boundary,
            free_reroll_consumed,
            jokers: self
                .jokers
                .as_slice()
                .iter()
                .map(|j| JokerSummary {
                    kind: j.kind(),
                    sell_value: j.sell_value(self.shop_discount_percent),
                    eternal: j.is_eternal(),
                })
                .collect(),
            ..JokerGameInfo::default()
        };
        for card in self.deck.owned_cards() {
            info.steel_cards += usize::from(card.enhancement() == Enhancement::Steel as u16);
            info.stone_cards += usize::from(card.enhancement() == Enhancement::Stone as u16);
            info.enhanced_cards += usize::from(card.enhancement() != Enhancement::None as u16);
            info.nines += usize::from(
                card.enhancement() != Enhancement::Stone as u16 && card.rank() == Rank::Nine as u16,
            );
        }
        info.played_hand_types = blind.played_hands;
        info
    }

    pub(crate) fn execute_joker_at(
        &mut self,
        blind: &Blind,
        index: usize,
        event: &mut JokerEvent<'_>,
    ) -> JokerAction {
        let info = self.joker_game_info(blind, index, self.jokers.as_slice().len(), false);
        self.jokers.execute_at(index, event, &info, &mut self.rng)
    }

    /// New appends are visible to later abilities, but do not activate in the
    /// event that created them. Removal keeps the next original Joker in order.
    pub(crate) fn emit_joker_event(&mut self, blind: &mut Blind, mut event: JokerEvent<'_>) {
        let mut cursor = 0;
        let mut boundary = self.jokers.as_slice().len();
        let mut free_reroll_consumed = false;
        while cursor < boundary {
            let source = cursor;
            cursor += 1;
            let owned = self.jokers.get(source).expect("original activation slot");
            let target = if owned.definition().copy.is_some() {
                self.jokers
                    .resolve_copy_index(source)
                    .filter(|&target| copies_event(self.jokers.get(target).unwrap().kind(), &event))
            } else {
                Some(source)
            };
            let Some(target) = target else { continue };
            let info = self.joker_game_info(blind, target, boundary, free_reroll_consumed);
            let action = self
                .jokers
                .execute_at(target, &mut event, &info, &mut self.rng);
            free_reroll_consumed |= matches!(action, JokerAction::UseFreeReroll);
            if let Some(removed) = self.apply_joker_action(blind, action, target) {
                if removed < boundary {
                    boundary -= 1;
                }
                if removed < cursor {
                    cursor -= 1;
                }
            }
        }
    }

    pub(crate) fn remove_joker(&mut self, index: usize) -> Joker {
        let removed = self.jokers.remove(index);
        self.refresh_joker_modifiers();
        removed
    }

    pub(crate) fn refresh_joker_modifiers(&mut self) {
        let updated = collect_modifiers(self.jokers.as_slice());
        self.hands = (i16::from(self.hands) + updated.hands_modifier
            - self.joker_modifiers.hands_modifier)
            .clamp(0, 255) as u8;
        self.discards = (i16::from(self.discards) + updated.discards_modifier
            - self.joker_modifiers.discards_modifier)
            .clamp(0, 255) as u8;
        self.joker_modifiers = updated;
    }

    pub(crate) fn set_joker_debuffed(&mut self, index: usize, debuffed: bool) -> bool {
        if !self.jokers.set_debuffed_at(index, debuffed) {
            return false;
        }
        self.refresh_joker_modifiers();
        true
    }

    pub(crate) fn clear_joker_blind_effects(&mut self) {
        self.jokers.clear_blind_effects();
        self.refresh_joker_modifiers();
    }

    pub(crate) fn finish_joker_round_stickers(&mut self) -> i16 {
        let charge = self.jokers.finish_round_stickers();
        self.refresh_joker_modifiers();
        charge
    }

    pub(crate) fn disable_random_joker(&mut self) -> Option<usize> {
        let index = self.jokers.disable_random(&mut self.rng)?;
        self.refresh_joker_modifiers();
        Some(index)
    }

    pub(crate) fn destroy_other_jokers(&mut self, index: usize) -> bool {
        if !self.jokers.destroy_other_jokers(index) {
            return false;
        }
        self.refresh_joker_modifiers();
        true
    }

    pub(crate) fn has_showman(&self) -> bool {
        self.joker_modifiers.showman
    }

    pub(crate) fn joker_has_room(&self) -> bool {
        self.jokers.as_slice().len() < self.joker_capacity()
    }

    pub(crate) fn hands_remaining(&self, blind: &Blind) -> u8 {
        (i16::from(self.hands) - blind.hands_used).clamp(0, 255) as u8
    }

    pub(crate) fn discards_remaining(&self, blind: &Blind) -> u8 {
        (i16::from(self.discards) - blind.discards_used).clamp(0, 255) as u8
    }

    pub(crate) fn adjust_hands_per_blind(&mut self, amount: i8) {
        self.hands = (i16::from(self.hands) + i16::from(amount)).clamp(0, 255) as u8;
    }

    pub(crate) fn adjust_discards_per_blind(&mut self, amount: i8) {
        self.discards = (i16::from(self.discards) + i16::from(amount)).clamp(0, 255) as u8;
    }

    pub(crate) fn random_boss_blind(&mut self) -> BossBlinds {
        let candidates: Vec<BossBlinds> = if self.counters.ante >= 8 && self.counters.ante % 8 == 0
        {
            BossBlinds::SHOWDOWN.to_vec()
        } else {
            BossBlinds::ALL
                .into_iter()
                .filter(|boss| boss.available_at_ante(self.counters.ante))
                .collect()
        };
        let minimum = candidates
            .iter()
            .map(|boss| self.boss_appearances(*boss))
            .min()
            .expect("the boss blind pool must not be empty");
        let least_seen = candidates
            .into_iter()
            .filter(|boss| self.boss_appearances(*boss) == minimum)
            .collect::<Vec<_>>();
        let boss = *least_seen
            .choose(&mut self.rng)
            .expect("the least-seen boss blind pool must not be empty");
        self.increment_boss_appearances(boss);
        boss
    }

    fn boss_appearances(&self, boss: BossBlinds) -> u16 {
        if boss.is_showdown() {
            self.finisher_boss_blinds.count(boss)
        } else {
            self.regular_boss_blinds.count(boss)
        }
    }

    fn increment_boss_appearances(&mut self, boss: BossBlinds) {
        if boss.is_showdown() {
            self.finisher_boss_blinds.record(boss);
        } else {
            self.regular_boss_blinds.record(boss);
        }
    }

    pub(crate) fn begin_next_ante(&mut self) {
        self.counters.ante = self.counters.ante.saturating_add(1);
        self.counters.boss_rerolls_used = 0;
        self.deck.clear_play_history();
        self.regenerate_blind_selector();
        self.roll_ante_voucher();
    }

    pub(crate) fn regenerate_blind_selector(&mut self) {
        self.blind_selector = BlindSelector::generate(self);
    }

    pub(crate) fn skip_blind(
        &mut self,
        blind: &mut Blind,
        kind: BlindKind,
    ) -> Result<crate::core::enums::SkipTag, BlindSkipError> {
        if kind.is_boss() {
            return Err(BlindSkipError::BossBlindCannotBeSkipped);
        }

        let tag = match kind {
            BlindKind::Small => self
                .blind_selector
                .small()
                .skip_tag
                .expect("small blinds have skip tags"),
            BlindKind::Big => self
                .blind_selector
                .big()
                .skip_tag
                .expect("big blinds have skip tags"),
            BlindKind::Boss(_) => unreachable!("boss blind skips are rejected above"),
        };
        self.counters.blinds_skipped = self.counters.blinds_skipped.saturating_add(1);
        let mut tags = std::mem::take(&mut self.tags);
        tags.gain(tag, self, blind);
        let openings = tags.open_free_packs(self, blind);
        self.tag_pack_openings.extend(openings);
        self.tags = tags;
        Ok(tag)
    }

    pub(crate) fn tag_pack_openings(&self) -> &[crate::core::pack::PackOpening] {
        &self.tag_pack_openings
    }

    pub(crate) fn finish_blind(
        &mut self,
        blind: &mut Blind,
        hand: &mut [u16; 32],
    ) -> Option<BlindPayout> {
        if !blind.has_beaten_target() && self.counters.life == 0 {
            return None;
        }

        let is_boss = self.active_blind.is_boss();
        self.counters.ante_eight_cleared |= is_boss && self.counters.ante == 8;
        self.emit_joker_event(blind, JokerEvent::BlindCompleted { is_boss });
        if is_boss {
            self.emit_joker_event(blind, JokerEvent::BossBlindCompleted);
        }
        self.emit_joker_event(
            blind,
            JokerEvent::RoundCompleted {
                held_cards: &self.deck.resolve_hand(hand),
            },
        );
        let sticker_charge = self.finish_joker_round_stickers();
        self.money -= sticker_charge;
        self.apply_held_round_effects(blind, hand);
        let blind_reward = blind.reward(self.active_blind, self.stake);
        let green = self.deck.deck_type() == Decks::Green;
        let interest = if green {
            0
        } else {
            (self.money.max(0) / 5).min(self.interest_cap)
        };
        let hand_money = i16::from(self.hands_remaining(blind)) * if green { 2 } else { 1 };
        let discard_money = if green {
            i16::from(self.discards_remaining(blind))
        } else {
            0
        };
        let investment = if self.active_blind.is_boss() {
            let mut tags = std::mem::take(&mut self.tags);
            let reward = i16::from(tags.take_investment()).saturating_mul(25);
            self.tags = tags;
            reward
        } else {
            0
        };
        let total = i16::from(blind_reward) + interest + investment + hand_money + discard_money;
        self.money += total;
        self.counters.round += 1;
        if is_boss && self.deck.deck_type() == Decks::Anaglyph {
            self.gain_double_tag(blind);
        }
        self.deck.clear_debuffs(hand);
        self.clear_joker_blind_effects();
        if is_boss {
            self.ox_target_hand = self.most_played_hand();
            self.deck.clear_play_history();
        }
        Some(BlindPayout {
            blind_reward,
            interest,
            hand_money,
            discard_money,
            total,
        })
    }

    fn roll_ante_voucher(&mut self) {
        let available = Vouchers::ALL
            .iter()
            .copied()
            .filter(|voucher| self.can_redeem_voucher(*voucher))
            .collect::<Vec<_>>();
        let lowest_available_tier = available.iter().map(|voucher| voucher.tier()).min();
        self.ante_voucher = available
            .into_iter()
            .filter(|voucher| Some(voucher.tier()) == lowest_available_tier)
            .collect::<Vec<_>>()
            .choose(&mut self.rng)
            .copied();
    }

    pub(crate) fn has_voucher(&self, voucher: Vouchers) -> bool {
        self.vouchers.contains(&voucher)
    }

    fn card_probability_roll(&mut self, probability: f64) -> bool {
        let probability = probability * f64::from(self.joker_modifiers.probability_multiplier);
        probability >= 1.0 || self.rng.random_bool(probability)
    }

    pub(crate) fn played_card_values(&mut self, blind: &mut Blind, slot: usize) -> ScoringValues {
        let card = self.deck.card(slot);
        let mut values = card.scoring_values;
        if card.is_debuffed() {
            return ScoringValues::default();
        }
        let enhancement = card.enhancement();
        let seal = card.seal();
        if enhancement == Enhancement::Lucky as u16 {
            let mult_success = self.card_probability_roll(1.0 / 5.0);
            let money_success = self.card_probability_roll(1.0 / 15.0);
            if mult_success {
                values.add_mult += 20.0;
            }
            if money_success {
                self.money += 20;
            }
            if mult_success || money_success {
                self.emit_joker_event(blind, JokerEvent::LuckyCardSucceeded);
            }
        }
        if seal == Seal::Gold as u16 {
            self.money += 3;
        }
        values
    }

    fn apply_held_round_effects(&mut self, blind: &Blind, hand: &[u16; 32]) {
        let held_retriggers = self
            .jokers
            .prepare_for_scoring()
            .groups
            .held_card_retriggers
            .len();
        for card in self.deck.resolve_hand(hand) {
            if card.is_debuffed() {
                continue;
            }
            let repetitions = usize::from(card.scoring_values.trigger) + held_retriggers;
            for _ in 0..repetitions {
                if card.enhancement() == Enhancement::Gold as u16 {
                    self.money += 3;
                }
                if card.seal() == Seal::Blue as u16 {
                    if let Some(last_hand) = blind.current_hand {
                        let planet = Planet::ALL
                            .into_iter()
                            .find(|&planet| {
                                crate::core::consumable::planet_hand(planet) == last_hand
                            })
                            .expect("every hand has a planet");
                        self.add_generated_consumable(Consumable::Planet(planet));
                    }
                }
            }
        }
    }

    pub(crate) fn planet_mult_multiplier(&self, hand: PokerHand) -> f64 {
        if !self.has_voucher(Vouchers::Observatory) {
            return 1.0;
        }

        let matching_planets = self
            .consumables
            .iter()
            .filter(|consumable| {
                matches!(consumable.consumable, Consumable::Planet(planet) if crate::core::consumable::planet_hand(planet) == hand)
            })
            .count() as i32;
        1.5_f64.powi(matching_planets)
    }

    pub(crate) fn shop_price(&self, base_price: u16) -> u16 {
        let remaining_percent = 100u32.saturating_sub(self.shop_discount_percent as u32);
        if base_price == 0 {
            return 0;
        }
        ((base_price as u32 * remaining_percent) / 100).max(1) as u16
    }

    pub(crate) fn redeem_voucher(&mut self, voucher: Vouchers) -> Result<(), VoucherError> {
        crate::core::voucher::redeem(self, voucher)
    }

    pub(crate) fn validate_voucher_purchase(&self, index: usize) -> Result<(), ShopError> {
        let (voucher, price) = if index == 0 {
            let offer = self.shop.voucher.as_ref().ok_or(ShopError::InvalidOffer)?;
            (offer.voucher, offer.price)
        } else {
            let offer = self
                .shop
                .extra_vouchers
                .get(index - 1)
                .ok_or(ShopError::InvalidOffer)?;
            (offer.voucher, offer.price)
        };
        if self.vouchers.contains(&voucher) {
            return Err(ShopError::VoucherAlreadyOwned);
        }
        let price = self.shop_price(price);
        crate::core::shop::require_funds(self, price)?;
        if !self.can_redeem_voucher(voucher) {
            return Err(ShopError::VoucherPrerequisiteMissing);
        }
        Ok(())
    }

    pub(crate) fn buy_voucher(&mut self, index: usize) -> Result<(), ShopError> {
        self.validate_voucher_purchase(index)?;
        let offer = if index == 0 {
            self.shop.voucher.as_ref().unwrap()
        } else {
            &self.shop.extra_vouchers[index - 1]
        };
        let voucher = offer.voucher;
        let price = self.shop_price(offer.price);

        self.redeem_voucher(voucher).map_err(|error| match error {
            VoucherError::AlreadyOwned => ShopError::VoucherAlreadyOwned,
            VoucherError::PrerequisiteMissing => ShopError::VoucherPrerequisiteMissing,
        })?;
        if index == 0 {
            self.shop.voucher.take();
        } else {
            self.shop.extra_vouchers.remove(index - 1);
        }
        self.money -= price as i16;

        if matches!(voucher, Vouchers::Overstock | Vouchers::OverstockPlus) {
            let mut shop = std::mem::replace(&mut self.shop, ShopState::new());
            shop.refill_base_items(self);
            self.shop = shop;
        }
        Ok(())
    }

    pub(crate) fn can_redeem_voucher(&self, voucher: Vouchers) -> bool {
        crate::core::voucher::can_redeem(self, voucher)
    }

    pub(crate) fn deck_size(&self) -> u16 {
        self.deck.size()
    }

    pub(crate) fn starting_deck_size(&self) -> u16 {
        self.starting_deck_size
    }

    pub(crate) fn most_played_hand(&self) -> PokerHand {
        self.poker_table
            .iter()
            .filter(|data| data.times_played > 0)
            .max_by_key(|data| (data.times_played, data.priority))
            .map_or(PokerHand::HighCard, |data| data.hand_type)
    }

    pub(crate) fn update_hand_level(&mut self, hand: PokerHand, amount: i32) {
        let score = &mut self.poker_table[hand as usize - 1];
        let level = i32::from(score.level)
            .saturating_add(amount)
            .clamp(1, i32::from(u16::MAX)) as u16;
        let change = i32::from(level) - i32::from(score.level);
        if change == 0 {
            return;
        }
        let (chips, mult) = HAND_UPGRADES[hand as usize - 1];
        score.level = level;
        score.chips += chips * f64::from(change);
        score.mult += mult * f64::from(change);
    }

    pub(crate) fn add_consumable(
        &mut self,
        consumable: Consumable,
    ) -> Result<(), ConsumableUseError> {
        self.add_owned_consumable(OwnedConsumable::new(consumable, DEFAULT_CONSUMABLE_PRICE))
    }

    pub(crate) fn add_negative_consumable(
        &mut self,
        consumable: Consumable,
    ) -> Result<(), ConsumableUseError> {
        self.add_owned_consumable(OwnedConsumable::negative(
            consumable,
            DEFAULT_CONSUMABLE_PRICE,
        ))
    }

    pub(crate) fn add_owned_consumable(
        &mut self,
        mut consumable: OwnedConsumable,
    ) -> Result<(), ConsumableUseError> {
        if !consumable.negative && self.consumables.len() >= self.consumable_capacity() {
            return Err(ConsumableUseError::NoCapacity);
        }
        consumable.apply_discount(self.shop_discount_percent);
        self.consumables.push(consumable);
        Ok(())
    }

    /// Apply one already-computed outcome. This layer knows game mutations,
    /// never the conditions under which a particular Joker should activate.
    pub(crate) fn apply_joker_action(
        &mut self,
        blind: &mut Blind,
        action: JokerAction,
        index: usize,
    ) -> Option<usize> {
        match action {
            JokerAction::None => {}
            JokerAction::AddMoney(money) => self.money += money,
            JokerAction::GenerateTarot => self.generate_consumable(GeneratedConsumable::Tarot),
            JokerAction::GenerateConsumable { kind, count } => {
                for _ in 0..count {
                    self.generate_consumable(kind);
                }
            }
            JokerAction::GenerateJokers { rarity, count } => {
                for _ in 0..count {
                    if self.joker_has_room() {
                        if let Some(joker) = Joker::random_with_rarity(rarity, &mut self.rng) {
                            self.acquire_joker(blind, joker);
                        }
                    }
                }
            }
            JokerAction::CopyRandomJoker => {
                if self.joker_has_room() {
                    if let Some(mut joker) = self.jokers.as_slice().choose(&mut self.rng).cloned() {
                        joker.clear_negative_edition();
                        self.acquire_joker(blind, joker);
                    }
                }
            }
            JokerAction::CopyNegativeConsumable => {
                if let Some(owned) = self.consumables.choose(&mut self.rng).copied() {
                    let mut copy = owned;
                    copy.negative = true;
                    self.add_owned_consumable(copy)
                        .expect("Negative consumable supplies its own slot");
                }
            }
            JokerAction::GenerateStoneCard | JokerAction::GenerateSealedCard => {
                let stone = matches!(action, JokerAction::GenerateStoneCard);
                let rank = *ALL_RANKS.choose(&mut self.rng).unwrap();
                let suit = *ALL_SUITS.choose(&mut self.rng).unwrap();
                let seal = if stone {
                    Seal::None
                } else {
                    *[Seal::Gold, Seal::Purple, Seal::Blue, Seal::Red]
                        .choose(&mut self.rng)
                        .unwrap()
                };
                self.add_generated_card(
                    blind,
                    Card::new(
                        rank,
                        suit,
                        if stone {
                            Enhancement::Stone
                        } else {
                            Enhancement::None
                        },
                        Edition::None,
                        seal,
                    ),
                );
            }
            JokerAction::CopyCard { card_index } => {
                let card = self.deck.hand_card(&self.hand, card_index).clone();
                self.deck.add_to_hand(&mut self.hand, card);
                self.deck_changed(blind, 1, 0);
            }
            JokerAction::ChangeEnhancements(changes) => {
                for change in changes {
                    self.deck
                        .update_hand_card(&mut self.hand, change.card_index, |card| {
                            card.set_enhancement(change.enhancement)
                        });
                }
            }
            JokerAction::DestroyPlayedCardAndGenerate {
                card_index: position,
                kind,
            } => {
                let slot = self.deck.hand_slots(&self.hand)[position]
                    .expect("played card has a deck slot");
                let card = self.destroy_card(blind, slot);
                self.emit_joker_event(blind, JokerEvent::CardDestroyed { card: &card });
                self.hand[position] = 0;
                self.generate_consumable(kind);
            }
            JokerAction::DestroyDiscardedCard { card_index, money } => {
                let slot = self.deck.hand_slots(&self.hand)[card_index]
                    .expect("discarded card has a deck slot");
                let card = self.destroy_card(blind, slot);
                self.hand[card_index] = 0;
                self.money += money;
                self.emit_joker_event(blind, JokerEvent::CardDestroyed { card: &card });
            }
            JokerAction::UpgradeHand { hand, levels } => {
                self.update_hand_level(hand, i32::from(levels));
            }
            JokerAction::RemoveJoker { index: target } => {
                if !self
                    .jokers
                    .get(target)
                    .expect("removal target")
                    .is_eternal()
                {
                    self.remove_joker(target);
                    return Some(target);
                }
            }
            JokerAction::RemoveSelf => {
                if !self.jokers.get(index).expect("active Joker").is_eternal() {
                    self.remove_joker(index);
                    return Some(index);
                }
            }
            JokerAction::AdjustBlind { hands, discards } => {
                blind.hands_used = blind.hands_used.saturating_sub(hands);
                blind.discards_used = blind.discards_used.saturating_sub(discards);
            }
            JokerAction::DisableBoss => {
                self.disable_boss_ability(blind);
                self.clear_joker_blind_effects();
                self.deck.clear_debuffs(&mut self.hand);
            }
            JokerAction::SaveRun => {
                self.counters.life = 1;
                if !self.jokers.get(index).unwrap().is_eternal() {
                    self.remove_joker(index);
                    return Some(index);
                }
            }
            JokerAction::AddSellValue(amount) => self.jokers.add_sell_value(index, amount),
            JokerAction::AddAllSellValues(amount) => {
                self.jokers.add_all_sell_values(amount);
                for owned in &mut self.consumables {
                    owned.sell_value_bonus = owned.sell_value_bonus.saturating_add(amount);
                }
                self.counters.sell_value_bonus = self
                    .counters
                    .sell_value_bonus
                    .saturating_add(amount.min(255) as u8);
            }
            JokerAction::AddDoubleTag => self.gain_double_tag(blind),
            JokerAction::RefreshModifiers | JokerAction::UseFreeReroll => {
                self.refresh_joker_modifiers()
            }
            JokerAction::AddChips(_)
            | JokerAction::AddMult(_)
            | JokerAction::MultiplyMult(_)
            | JokerAction::AddChipsAndMult { .. } => {
                panic!("scoring actions must be applied by the scoring phase")
            }
        }
        None
    }

    fn gain_double_tag(&mut self, blind: &mut Blind) {
        let mut tags = std::mem::take(&mut self.tags);
        tags.gain(SkipTag::Double, self, blind);
        self.tags = tags;
    }

    pub(crate) fn generate_consumable(&mut self, kind: GeneratedConsumable) {
        if !self.has_consumable_room() {
            return;
        }
        let pool: Vec<_> = match kind {
            GeneratedConsumable::Tarot => Tarot::ALL.into_iter().map(Consumable::Tarot).collect(),
            GeneratedConsumable::Planet => {
                Planet::ALL.into_iter().map(Consumable::Planet).collect()
            }
            GeneratedConsumable::Spectral => Spectral::ALL
                .into_iter()
                .map(Consumable::Spectral)
                .collect(),
        };
        let available = pool
            .into_iter()
            .filter(|candidate| {
                self.has_showman()
                    || !self
                        .consumables
                        .iter()
                        .any(|owned| owned.consumable == *candidate)
            })
            .collect::<Vec<_>>();
        let fallback = match kind {
            GeneratedConsumable::Tarot => Consumable::Tarot(Tarot::Fool),
            GeneratedConsumable::Planet => Consumable::Planet(Planet::Pluto),
            GeneratedConsumable::Spectral => Consumable::Spectral(Spectral::Familiar),
        };
        let consumable = available.choose(&mut self.rng).copied().unwrap_or(fallback);
        self.add_generated_consumable(consumable);
    }

    fn add_generated_consumable(&mut self, consumable: Consumable) {
        let _ = self.add_consumable(consumable);
    }

    fn has_consumable_room(&self) -> bool {
        self.consumables.len() < self.consumable_capacity()
    }

    fn add_generated_card(&mut self, blind: &mut Blind, card: Card) {
        self.deck.add_card_to_deck(card);
        self.deck_changed(blind, 1, 0);
    }

    pub(crate) fn sell_joker(&mut self, blind: &mut Blind, index: usize) -> Option<u16> {
        let joker = self.jokers.get(index)?;
        if joker.is_eternal() {
            return None;
        }
        let sell_value = joker.sell_value(self.shop_discount_percent);
        let target = self.jokers.resolve_copy_index(index).unwrap_or(index);
        let kind = self.jokers.get(target).unwrap().kind();
        let mut event = JokerEvent::JokerSold { kind };
        let action = if target == index || copies_event(kind, &event) {
            self.execute_joker_at(blind, target, &mut event)
        } else {
            JokerAction::None
        };
        self.remove_joker(index);
        self.on_joker_sold();
        self.counters.cards_sold = self.counters.cards_sold.saturating_add(1);
        self.apply_joker_action(blind, action, index);
        self.money = self.money.saturating_add(sell_value as i16);
        self.emit_joker_event(blind, JokerEvent::AfterCardSold);
        Some(sell_value as u16)
    }

    pub(crate) fn sell_consumable(&mut self, blind: &mut Blind, index: usize) -> Option<u16> {
        let consumable = self.consumables.get(index).copied()?;
        let sell_value = consumable.sell_value();
        self.consumables.remove(index);
        self.money = self.money.saturating_add(sell_value as i16);
        self.emit_joker_event(blind, JokerEvent::AfterCardSold);
        Some(sell_value)
    }

    pub(crate) fn use_consumable(
        &mut self,
        index: usize,
        blind: &mut Blind,
        hand: &mut [u16; 32],
        target: ConsumableTarget,
    ) -> Result<(), ConsumableUseError> {
        let owned = self
            .consumables
            .get(index)
            .copied()
            .ok_or(ConsumableUseError::ConsumableNotFound)?;
        owned.consumable.apply(
            self,
            blind,
            hand,
            &target,
            ConsumableUseSource {
                inventory_index: Some(index),
            },
        )?;

        let used = self.consumables.remove(index);
        self.record_consumable_use(blind, used);
        Ok(())
    }

    pub(crate) fn use_pack_consumable(
        &mut self,
        consumable: Consumable,
        blind: &mut Blind,
        hand: &mut [u16; 32],
        target: &ConsumableTarget,
    ) -> Result<(), ConsumableUseError> {
        consumable.apply(self, blind, hand, target, ConsumableUseSource::default())?;
        self.record_consumable_use(
            blind,
            OwnedConsumable::new(consumable, DEFAULT_CONSUMABLE_PRICE),
        );
        Ok(())
    }

    fn record_consumable_use(&mut self, blind: &mut Blind, used: OwnedConsumable) {
        match used.consumable {
            Consumable::Tarot(Tarot::Fool) => {}
            Consumable::Tarot(_) | Consumable::Planet(_) => {
                self.last_consumable = Some(used);
            }
            Consumable::Spectral(_) => {}
        }

        match used.consumable {
            Consumable::Tarot(_) => {
                self.counters.tarot_cards_used = self.counters.tarot_cards_used.saturating_add(1);
                self.emit_joker_event(blind, JokerEvent::TarotCardUsed);
            }
            Consumable::Planet(_) => {
                self.counters.planet_cards_used = self.counters.planet_cards_used.saturating_add(1);
                if let Consumable::Planet(planet) = used.consumable {
                    self.counters.used_planets |= planet.mask();
                }
                self.emit_joker_event(blind, JokerEvent::PlanetCardUsed);
            }
            Consumable::Spectral(_) => {}
        }
    }

    pub(crate) fn apply_shop_discount_to_owned_items(&mut self) {
        for consumable in &mut self.consumables {
            consumable.apply_discount(self.shop_discount_percent);
        }
    }

    pub(crate) fn notify_boss_ability(&mut self, blind: &mut Blind, during_hand_scoring: bool) {
        if self.boss_ability_disabled {
            return;
        }
        if let BlindKind::Boss(boss) = self.active_blind {
            self.emit_joker_event(
                blind,
                JokerEvent::BossAbility {
                    boss,
                    during_hand_scoring,
                },
            );
        }
    }

    pub(crate) fn resolve_blind_end(&mut self, blind: &mut Blind, hand: &mut [u16; 32]) {
        if !blind.has_beaten_target()
            && (self.hands_remaining(blind) == 0 || Deck::hand_count(hand) == 0)
        {
            self.emit_joker_event(
                blind,
                JokerEvent::AfterPlayerDeath {
                    chips_scored: blind.current_score,
                    required_chips: blind.scoring_requirment,
                },
            );
        }
        if blind.has_beaten_target() || self.counters.life > 0 {
            self.finish_blind(blind, hand);
            self.deck
                .update_hand(hand, |card| card.set_face_down(false));
        }
    }
}
