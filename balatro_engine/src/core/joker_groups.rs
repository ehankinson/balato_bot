//! Native subscriptions and temporary copy-expanded scoring plans.
use super::Joker;
use crate::core::joker_types::{
    CopyType, JokerExecutionPlan, JokerGroups, JokerKind, JokerScoringPhase,
};

pub(super) fn resolve_copy_index(jokers: &[Joker], index: usize) -> Option<usize> {
    if index >= jokers.len() {
        return None;
    }

    let mut current = index;
    for _ in 0..jokers.len() {
        if jokers[current].is_debuffed() {
            return None;
        }
        let next = match jokers[current].definition().copy {
            Some(CopyType::Right) => current.checked_add(1),
            Some(CopyType::LeftMost) => (current > 0).then_some(0),
            None => {
                return (current == index || jokers[current].kind.copy_compatible())
                    .then_some(current);
            }
        }?;
        if next >= jokers.len() || next == current {
            return None;
        }
        current = next;
    }
    None
}

/// Classify only the owned, non-copy abilities. Editions stay with source slots.
pub(super) fn prepare_native(jokers: &[Joker]) -> JokerGroups {
    let mut groups = JokerGroups::default();
    for (index, joker) in jokers.iter().enumerate() {
        if joker.is_debuffed() {
            continue;
        }
        if joker.has_scoring_edition() {
            groups.scoring_editions.push(index);
        }
        if joker.definition().copy.is_none() {
            add_ability_to_scoring_groups(&mut groups, index, joker, false);
        }
    }
    groups
}

/// Build a fresh plan in source-lineup order. Repeated targets are intentional:
/// Blueprint followed by Smiley Face produces [1, 1] for played-card effects.
pub(super) fn prepare_for_scoring(jokers: &[Joker]) -> JokerExecutionPlan {
    let resolved_lineup = (0..jokers.len())
        .map(|index| resolve_copy_index(jokers, index))
        .collect::<Vec<_>>();
    let mut groups = JokerGroups::default();
    for (source, ability) in resolved_lineup.iter().copied().enumerate() {
        if !jokers[source].is_debuffed() && jokers[source].has_scoring_edition() {
            groups.scoring_editions.push(source);
        }
        if let Some(target) = ability {
            add_ability_to_scoring_groups(&mut groups, target, &jokers[target], source != target);
        }
    }
    JokerExecutionPlan {
        groups,
        resolved_lineup,
    }
}

fn add_ability_to_scoring_groups(
    groups: &mut JokerGroups,
    target: usize,
    joker: &Joker,
    copied: bool,
) {
    for phase in joker.definition().scoring_phases {
        // Copies read scaler state during scoring, but do not grow the source
        // Vampire or Wee Joker a second time.
        if copied
            && matches!(
                (joker.kind(), phase),
                (JokerKind::Vampire, JokerScoringPhase::BeforePlay)
                    | (JokerKind::Wee, JokerScoringPhase::PlayedCard)
            )
        {
            continue;
        }
        let slots = match phase {
            JokerScoringPhase::None => continue,
            JokerScoringPhase::BeforePlay => &mut groups.before_play,
            JokerScoringPhase::PlayedRetrigger => &mut groups.played_card_retriggers,
            JokerScoringPhase::PlayedCard => &mut groups.played_card_scoring,
            JokerScoringPhase::HeldRetrigger => &mut groups.held_card_retriggers,
            JokerScoringPhase::HeldCard => &mut groups.held_card_effects,
            JokerScoringPhase::AfterHand => &mut groups.after_hand,
            JokerScoringPhase::JokerScored => &mut groups.joker_scored,
        };
        slots.push(target);
    }
}
