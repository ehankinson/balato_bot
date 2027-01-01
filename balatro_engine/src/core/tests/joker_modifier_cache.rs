use super::*;
use crate::core::blind::Blind;
use crate::core::game_state::GameState;
use crate::core::joker_types::JokerEvent;
use crate::core::joker_types::JokerModifiers;

fn acquire(state: &mut GameState, kind: JokerKind) {
    state.acquire_joker(&mut Blind::new(), Joker::create_joker(kind));
}

#[test]
fn duplicate_flags_remain_enabled_until_the_last_contributor_leaves() {
    let mut state = GameState::new(701);
    assert_eq!(state.joker_modifiers, JokerModifiers::default());
    acquire(&mut state, JokerKind::FourFingers);
    acquire(&mut state, JokerKind::FourFingers);
    assert!(state.joker_modifiers.four_fingers);
    state.remove_joker(0);
    assert!(state.joker_modifiers.four_fingers);
    state.remove_joker(0);
    assert!(!state.joker_modifiers.four_fingers);
}

#[test]
fn probability_multipliers_stack_and_refresh_on_debuff_and_removal() {
    let mut state = GameState::new(702);
    acquire(&mut state, JokerKind::OopsAll6s);
    acquire(&mut state, JokerKind::OopsAll6s);
    assert_eq!(state.joker_modifiers.probability_multiplier, 4.0);
    assert!(state.set_joker_debuffed(0, true));
    assert_eq!(state.joker_modifiers.probability_multiplier, 2.0);
    state.clear_joker_blind_effects();
    assert_eq!(state.joker_modifiers.probability_multiplier, 4.0);
    state.remove_joker(0);
    assert_eq!(state.joker_modifiers.probability_multiplier, 2.0);
    state.remove_joker(0);
    assert_eq!(state.joker_modifiers.probability_multiplier, 1.0);
}

#[test]
fn hand_size_bonuses_add_and_negative_modifiers_subtract() {
    let mut state = GameState::new(703);
    let base_hand_size = state.hand_size();
    acquire(&mut state, JokerKind::Juggler);
    acquire(&mut state, JokerKind::Juggler);
    assert_eq!(state.joker_modifiers.hand_size_bonus, 2);
    assert_eq!(state.joker_modifiers.hand_size_reduction, 0);
    assert_eq!(state.hand_size(), base_hand_size + 2);
    acquire(&mut state, JokerKind::Stuntman);
    assert_eq!(state.joker_modifiers.hand_size_bonus, 2);
    assert_eq!(state.joker_modifiers.hand_size_reduction, 2);
    assert_eq!(state.hand_size(), base_hand_size);
    assert!(state.set_joker_debuffed(2, true));
    assert_eq!(state.joker_modifiers.hand_size_bonus, 2);
    assert_eq!(state.joker_modifiers.hand_size_reduction, 0);
    state.remove_joker(0);
    assert_eq!(state.joker_modifiers.hand_size_bonus, 1);
    assert_eq!(state.joker_modifiers.hand_size_reduction, 0);
    assert_eq!(state.hand_size(), base_hand_size + 1);
}

#[test]
fn perishable_expiration_disables_cached_effects_and_is_not_cleared_by_blind_reset() {
    let mut state = GameState::new(704);
    let mut joker = Joker::create_joker(JokerKind::Pareidolia);
    joker.stickers.perishable_rounds = Some(1);
    state.acquire_joker(&mut Blind::new(), joker);
    assert!(state.joker_modifiers.all_faces);
    assert_eq!(state.finish_joker_round_stickers(), 0);
    assert!(!state.joker_modifiers.all_faces);
    state.clear_joker_blind_effects();
    assert!(!state.joker_modifiers.all_faces);
}

#[test]
fn turtle_bean_updates_the_cached_bonus_and_removes_it_when_exhausted() {
    let mut state = GameState::new(705);
    acquire(&mut state, JokerKind::TurtleBean);
    assert_eq!(state.joker_modifiers.hand_size_bonus, 5);
    for expected in (0..5).rev() {
        state.emit_joker_event(
            &mut Blind::new(),
            JokerEvent::RoundCompleted { held_cards: &[] },
        );
        assert_eq!(state.joker_modifiers.hand_size_bonus, expected);
    }
    assert!(state.jokers.as_slice().is_empty());
}

#[test]
fn bulk_destruction_refreshes_flags_and_probability_together() {
    let mut state = GameState::new(706);
    acquire(&mut state, JokerKind::Pareidolia);
    acquire(&mut state, JokerKind::OopsAll6s);
    acquire(&mut state, JokerKind::FourFingers);
    assert!(state.destroy_other_jokers(0));
    assert!(state.joker_modifiers.all_faces);
    assert!(!state.joker_modifiers.four_fingers);
    assert_eq!(state.joker_modifiers.probability_multiplier, 1.0);
}

#[test]
fn invalid_debuff_targets_preserve_the_cache_and_rng() {
    let mut state = GameState::new(707);
    acquire(&mut state, JokerKind::Pareidolia);
    let before = state.joker_modifiers;
    let rng = state.rng.get_word_pos();
    assert!(!state.set_joker_debuffed(1, true));
    assert_eq!(state.joker_modifiers, before);
    assert_eq!(state.rng.get_word_pos(), rng);
}

#[test]
fn copy_jokers_do_not_duplicate_passive_rules() {
    let mut state = GameState::new(708);
    acquire(&mut state, JokerKind::Blueprint);
    acquire(&mut state, JokerKind::OopsAll6s);
    assert_eq!(state.joker_modifiers.probability_multiplier, 2.0);
}
