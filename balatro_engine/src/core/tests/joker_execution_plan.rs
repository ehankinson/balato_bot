use super::*;

fn lineup(kinds: &[JokerKind]) -> Jokers {
    let mut jokers = Jokers::new(5);
    for &kind in kinds {
        jokers.add(Joker::create_joker(kind));
    }
    jokers
}

#[test]
fn copies_expand_only_in_the_temporary_plan() {
    let jokers = lineup(&[
        JokerKind::Blueprint,
        JokerKind::SmileyFace,
        JokerKind::Vampire,
    ]);
    let native = jokers.scoring_groups().clone();
    assert_eq!(native.played_card_scoring, vec![1]);

    let plan = jokers.prepare_for_scoring();
    assert_eq!(plan.groups.played_card_scoring, vec![1, 1]);
    assert_eq!(plan.groups.before_play, vec![2]);
    assert_eq!(plan.groups.after_hand, vec![2]);
    assert_eq!(plan.resolved_lineup, vec![Some(1), Some(1), Some(2)]);
    assert_eq!(jokers.get(0).unwrap().kind(), JokerKind::Blueprint);
    assert_eq!(jokers.scoring_groups(), &native);
    assert_eq!(plan, jokers.prepare_for_scoring());
    drop(plan);
    assert_eq!(jokers.scoring_groups(), &native);
}

#[test]
fn target_indices_follow_source_order_instead_of_target_order() {
    let jokers = lineup(&[
        JokerKind::SmileyFace,
        JokerKind::Bloodstone,
        JokerKind::Brainstorm,
    ]);
    assert_eq!(jokers.scoring_groups().played_card_scoring, vec![0, 1]);
    let plan = jokers.prepare_for_scoring();
    assert_eq!(plan.groups.played_card_scoring, vec![0, 1, 0]);
    assert_eq!(plan.resolved_lineup, vec![Some(0), Some(1), Some(0)]);
}

#[test]
fn copied_scalers_score_repeatedly_without_repeating_native_growth() {
    for (kind, played_growth) in [(JokerKind::Vampire, false), (JokerKind::Wee, true)] {
        let jokers = lineup(&[JokerKind::Blueprint, kind]);
        let initial_state = jokers.get(1).unwrap().state.clone();
        let plan = jokers.prepare_for_scoring();
        assert_eq!(plan.groups.after_hand, vec![1, 1]);
        if played_growth {
            assert_eq!(plan.groups.played_card_scoring, vec![1]);
            assert!(plan.groups.before_play.is_empty());
        } else {
            assert_eq!(plan.groups.before_play, vec![1]);
        }
        assert_eq!(jokers.get(1).unwrap().state, initial_state);
    }
}

#[test]
fn copy_chains_and_both_retrigger_phases_expand() {
    let mut jokers = lineup(&[
        JokerKind::Blueprint,
        JokerKind::Blueprint,
        JokerKind::SockAndBuskin,
        JokerKind::Brainstorm,
        JokerKind::Mime,
    ]);
    let plan = jokers.prepare_for_scoring();
    assert_eq!(plan.groups.played_card_retriggers, vec![2, 2, 2, 2]);
    assert_eq!(plan.groups.held_card_retriggers, vec![4]);
    assert!(jokers.reorder_slots(&[0, 1, 4, 3, 2]));
    let plan = jokers.prepare_for_scoring();
    assert_eq!(plan.groups.held_card_retriggers, vec![2, 2, 2, 2]);
    assert_eq!(plan.groups.played_card_retriggers, vec![4]);
}

#[test]
fn unavailable_copy_targets_have_no_active_ability() {
    for kinds in [
        vec![JokerKind::Blueprint],
        vec![JokerKind::Brainstorm],
        vec![JokerKind::Blueprint, JokerKind::Brainstorm],
    ] {
        let jokers = lineup(&kinds);
        let plan = jokers.prepare_for_scoring();
        assert!(plan.resolved_lineup.iter().all(Option::is_none));
        assert!(plan.groups.played_card_scoring.is_empty());
        assert!(plan.groups.after_hand.is_empty());
    }
    let jokers = lineup(&[JokerKind::Blueprint, JokerKind::FourFingers]);
    assert_eq!(
        jokers.prepare_for_scoring().resolved_lineup,
        vec![None, Some(1)]
    );
}

#[test]
fn invalid_copy_keeps_its_own_edition_and_native_lineup_slot() {
    let mut jokers = lineup(&[JokerKind::Blueprint]);
    assert!(jokers.set_edition_at(0, JokerEdition::Foil));
    let plan = jokers.prepare_for_scoring();
    assert_eq!(plan.resolved_lineup, vec![None]);
    assert_eq!(plan.groups.scoring_editions, vec![0]);
    assert!(plan.groups.after_hand.is_empty());
    assert_eq!(jokers.get(0).unwrap().edition(), JokerEdition::Foil);
}

#[test]
fn a_fresh_plan_uses_the_current_debuffs_and_lineup() {
    let mut jokers = lineup(&[JokerKind::Blueprint, JokerKind::SmileyFace]);
    assert_eq!(
        jokers.prepare_for_scoring().groups.played_card_scoring,
        vec![1, 1]
    );
    assert!(jokers.set_debuffed_at(1, true));
    assert_eq!(
        jokers.prepare_for_scoring().resolved_lineup,
        vec![None, None]
    );
    jokers.clear_blind_effects();
    assert_eq!(
        jokers.prepare_for_scoring().groups.played_card_scoring,
        vec![1, 1]
    );
    jokers.remove(1);
    assert_eq!(jokers.prepare_for_scoring().resolved_lineup, vec![None]);
}

#[test]
fn empty_lineup_produces_an_empty_plan() {
    let jokers = Jokers::new(5);
    let plan = jokers.prepare_for_scoring();
    assert!(plan.resolved_lineup.is_empty());
    assert_eq!(plan.groups, jokers.scoring_groups().clone());
}
