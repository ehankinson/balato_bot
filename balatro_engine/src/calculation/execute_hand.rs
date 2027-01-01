//! Scoring follows four phases: before play, played cards, held cards, then Jokers.
//! Card masks always refer to the original 32 hand positions.
use crate::core::blind::ScoringCardGroups;
use crate::core::blind::{Blind, BlindKind};
use crate::core::card::Card;
use crate::core::enums::{BossBlinds, Decks, Enhancement, PokerHand};
use crate::core::game_state::GameState;
use crate::core::joker_types::{
    AfterHandInfo, BeforePlayInfo, HeldCardInfo, JokerAction, JokerEvent, JokerExecutionPlan,
    PlayedCardInfo, PlayedRetriggerInfo,
};
use crate::core::selection::indices;

#[derive(Debug, PartialEq)]
pub(crate) struct ScoreResult {
    pub(crate) hand: PokerHand,
    pub(crate) chips: f64,
    pub(crate) mult: f64,
}

fn debuffed_mask(state: &GameState) -> u32 {
    state.hand.iter().enumerate().fold(0, |mask, (index, id)| {
        if Card::get_debuffed(id) {
            mask | (1u32 << index)
        } else {
            mask
        }
    })
}

impl ScoreResult {
    pub(crate) fn total(&self) -> f64 {
        (self.chips * self.mult).floor()
    }

    fn apply(
        &mut self,
        state: &mut GameState,
        blind: &mut Blind,
        action: JokerAction,
        joker_index: usize,
    ) {
        match action {
            JokerAction::None => {}
            JokerAction::AddChips(chips) => self.chips = (self.chips + chips).max(0.0),
            JokerAction::AddMult(mult) => self.mult += mult,
            JokerAction::MultiplyMult(mult) => self.mult *= mult,
            JokerAction::AddChipsAndMult { chips, mult } => {
                self.chips = (self.chips + chips).max(0.0);
                self.mult += mult;
            }
            action => {
                state.apply_joker_action(blind, action, joker_index);
            }
        }
    }
}

pub(crate) fn score_hand(
    state: &mut GameState,
    blind: &mut Blind,
    hand_type: PokerHand,
    groups: &mut ScoringCardGroups,
    boss_ability_triggered: bool,
) -> ScoreResult {
    let selected = groups.played();
    let plan = state.jokers.prepare_for_scoring();
    let mut result = ScoreResult {
        hand: hand_type,
        chips: 0.0,
        mult: 0.0,
    };

    before_play(state, blind, &plan.groups.before_play, groups, &mut result);
    let slots = state.deck.hand_slots(&state.hand);
    let base = state.poker_table[hand_type as usize - 1];
    result.chips = base.chips;
    result.mult = base.mult;
    if state.boss_activated(BossBlinds::Flint) {
        result.chips = (result.chips / 2.0).floor();
        result.mult = (result.mult / 2.0).floor().max(1.0);
    }
    score_played_cards(
        state,
        blind,
        groups.scoring_played_cards,
        &slots,
        &plan.groups.played_card_retriggers,
        &plan.groups.played_card_scoring,
        &mut result,
    );
    score_held_cards(
        state,
        blind,
        groups.held(),
        &slots,
        &plan.groups.held_card_retriggers,
        &plan.groups.held_card_effects,
        &mut result,
    );
    score_jokers(
        state,
        blind,
        groups,
        &plan,
        &mut result,
        boss_ability_triggered,
    );

    result.mult *= state.planet_mult_multiplier(hand_type);
    if state.deck.deck_type() == Decks::Plasma {
        let balanced = ((result.chips + result.mult) / 2.0).floor();
        result.chips = balanced;
        result.mult = balanced;
    }
    *groups = ScoringCardGroups::from_hand(groups.scoring_played_cards, selected, &state.hand);
    result
}

fn before_play(
    state: &mut GameState,
    blind: &mut Blind,
    jokers: &[usize],
    groups: &mut ScoringCardGroups,
    result: &mut ScoreResult,
) {
    let selected = groups.played();
    for &joker_index in jokers {
        let game = state.joker_game_info(blind, joker_index, state.jokers.as_slice().len(), false);
        let mut event = JokerEvent::BeforePlay(BeforePlayInfo {
            hand: &state.hand,
            played_mask: groups.played(),
            scoring_mask: groups.scoring_played_cards,
            debuffed_mask: debuffed_mask(state),
            hand_type: result.hand,
            hands_played: blind.hands_used.max(0) as u32,
        });
        let action = state
            .jokers
            .execute_at(joker_index, &mut event, &game, &mut state.rng);
        result.apply(state, blind, action, joker_index);
        *groups = ScoringCardGroups::from_hand(groups.scoring_played_cards, selected, &state.hand);
    }
}

fn score_played_cards(
    state: &mut GameState,
    blind: &mut Blind,
    scoring_mask: u32,
    slots: &[Option<usize>; 32],
    retrigger_jokers: &[usize],
    effect_jokers: &[usize],
    result: &mut ScoreResult,
) {
    for card_index in indices(scoring_mask) {
        let slot = slots[card_index].expect("scoring card has a deck slot");
        let card = state.deck.card(slot);
        if card.is_debuffed() {
            continue;
        }
        let info = PlayedRetriggerInfo {
            card,
            card_index,
            scoring_mask,
            hands_remaining: state.hands_remaining(blind),
            modifiers: state.joker_modifiers,
        };
        let mut triggers = card.scoring_values.trigger;
        for &joker_index in retrigger_jokers {
            triggers =
                triggers.saturating_add(state.jokers.execute_played_retrigger(joker_index, &info));
        }
        for _ in 0..triggers {
            let values = state.played_card_values(blind, slot);
            result.chips += values.chips;
            result.mult = (result.mult + values.add_mult) * values.x_mult;
            for &joker_index in effect_jokers {
                let action = execute_played_card_joker(
                    state,
                    blind,
                    card_index,
                    slot,
                    joker_index,
                    scoring_mask,
                );
                result.apply(state, blind, action, joker_index);
            }
        }
    }
}

fn score_held_cards(
    state: &mut GameState,
    blind: &mut Blind,
    held_mask: u32,
    slots: &[Option<usize>; 32],
    retrigger_jokers: &[usize],
    effect_jokers: &[usize],
    result: &mut ScoreResult,
) {
    for card_index in indices(held_mask) {
        let slot = slots[card_index].expect("held card has a deck slot");
        let card = state.deck.card(slot);
        if card.is_debuffed() {
            continue;
        }
        let steel = card.enhancement() == Enhancement::Steel as u16;
        let mut triggers = card.scoring_values.trigger;
        for &joker_index in retrigger_jokers {
            triggers =
                triggers.saturating_add(state.jokers.execute_held_retrigger(joker_index, card));
        }
        for _ in 0..triggers {
            if steel {
                result.mult *= 1.5;
            }
            for &joker_index in effect_jokers {
                let action =
                    execute_held_card_joker(state, blind, card_index, slot, joker_index, held_mask);
                result.apply(state, blind, action, joker_index);
            }
        }
    }
}

fn execute_played_card_joker(
    state: &mut GameState,
    blind: &Blind,
    card_index: usize,
    slot: usize,
    joker_index: usize,
    scoring_mask: u32,
) -> JokerAction {
    let game = state.joker_game_info(blind, joker_index, state.jokers.as_slice().len(), false);
    let jokers = &mut state.jokers;
    let rng = &mut state.rng;
    let action = state.deck.edit_card(slot, |card| {
        let mut event = JokerEvent::PlayedCard(PlayedCardInfo {
            card,
            card_index,
            hand: &state.hand,
            scoring_mask,
            consumable_slots: game.consumable_slots,
            modifiers: game.modifiers,
        });
        jokers.execute_at(joker_index, &mut event, &game, rng)
    });
    state.hand[card_index] = state.deck.card(slot).id();
    action
}

fn execute_held_card_joker(
    state: &mut GameState,
    blind: &Blind,
    card_index: usize,
    slot: usize,
    joker_index: usize,
    held_mask: u32,
) -> JokerAction {
    let game = state.joker_game_info(blind, joker_index, state.jokers.as_slice().len(), false);
    let mut event = JokerEvent::HeldCard(HeldCardInfo {
        card: state.deck.card(slot),
        card_index,
        hand: &state.hand,
        held_mask,
    });
    state
        .jokers
        .execute_at(joker_index, &mut event, &game, &mut state.rng)
}

fn score_jokers(
    state: &mut GameState,
    blind: &mut Blind,
    groups: &ScoringCardGroups,
    plan: &JokerExecutionPlan,
    result: &mut ScoreResult,
    boss_ability_triggered: bool,
) {
    // Keep each Joker's ability, edition, and Baseball effects together in lineup order.
    for (source, target) in plan.resolved_lineup.iter().copied().enumerate() {
        if let Some(joker_index) = target {
            if plan.groups.after_hand.contains(&joker_index) {
                let game =
                    state.joker_game_info(blind, joker_index, state.jokers.as_slice().len(), false);
                let mut event = JokerEvent::AfterHand(AfterHandInfo {
                    hand: &state.hand,
                    played_mask: groups.played(),
                    held_mask: groups.held(),
                    scoring_mask: groups.scoring_played_cards,
                    debuffed_mask: debuffed_mask(state),
                    hand_type: result.hand,
                    hands_remaining: state.hands_remaining(blind),
                    discards_remaining: state.discards_remaining(blind),
                });
                let action =
                    state
                        .jokers
                        .execute_at(joker_index, &mut event, &game, &mut state.rng);
                result.apply(state, blind, action, joker_index);
            }
            if boss_ability_triggered && !state.boss_ability_disabled {
                if let BlindKind::Boss(boss) = state.active_blind {
                    let action = state.execute_joker_at(
                        blind,
                        joker_index,
                        &mut JokerEvent::BossAbility {
                            boss,
                            during_hand_scoring: true,
                        },
                    );
                    result.apply(state, blind, action, joker_index);
                }
            }
        }
        if plan.groups.scoring_editions.contains(&source) {
            let action = state
                .jokers
                .get(source)
                .expect("edition source")
                .edition_action();
            result.apply(state, blind, action, source);
        }
        let owned = state.jokers.get(source).expect("Joker source");
        if !owned.is_debuffed() {
            let mut event = JokerEvent::JokerScored {
                rarity: owned.rarity(),
            };
            for &joker_index in &plan.groups.joker_scored {
                let action = state.execute_joker_at(blind, joker_index, &mut event);
                result.apply(state, blind, action, joker_index);
            }
        }
    }
}
