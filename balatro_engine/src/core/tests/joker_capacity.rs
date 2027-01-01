use super::*;

fn ordinary() -> Joker {
    Joker::create_joker(JokerKind::SmileyFace)
}

fn negative() -> Joker {
    let mut joker = ordinary();
    joker.set_edition(JokerEdition::Negative);
    joker
}

#[test]
fn ordinary_removal_frees_a_slot_without_changing_the_limit() {
    let mut jokers = Jokers::new(5);
    for _ in 0..5 {
        jokers.add(ordinary());
    }
    assert!(!jokers.can_add(&ordinary()));
    jokers.remove(2);
    assert_eq!(jokers.as_slice().len(), 4);
    assert_eq!(jokers.capacity(), 5);
    assert!(jokers.can_add(&ordinary()));
}

#[test]
fn negative_can_enter_a_full_lineup_and_its_slot_leaves_with_it() {
    let mut jokers = Jokers::new(5);
    for _ in 0..5 {
        jokers.add(ordinary());
    }
    assert!(jokers.can_add(&negative()));
    jokers.add(negative());
    assert_eq!(jokers.as_slice().len(), 6);
    assert_eq!(jokers.capacity(), 6);
    assert!(!jokers.can_add(&ordinary()));
    jokers.remove(5);
    assert_eq!(jokers.as_slice().len(), 5);
    assert_eq!(jokers.capacity(), 5);
}

#[test]
fn negative_is_admissible_even_with_zero_base_slots() {
    let mut jokers = Jokers::new(0);
    assert!(!jokers.can_add(&ordinary()));
    assert!(jokers.can_add(&negative()));
    jokers.add(negative());
    assert_eq!(jokers.capacity(), 1);
    jokers.remove(0);
    assert_eq!(jokers.capacity(), 0);
}

#[test]
fn edition_changes_update_the_limit_once_and_preserve_order() {
    let mut jokers = Jokers::new(5);
    jokers.add(Joker::create_joker(JokerKind::Blueprint));
    jokers.add(ordinary());
    assert!(jokers.set_edition_at(1, JokerEdition::Negative));
    assert_eq!(jokers.capacity(), 6);
    assert!(jokers.set_edition_at(1, JokerEdition::Negative));
    assert_eq!(jokers.capacity(), 6);
    assert_eq!(jokers.prepare_for_scoring().resolved_lineup[0], Some(1));
    assert!(jokers.set_edition_at(1, JokerEdition::Foil));
    assert_eq!(jokers.capacity(), 5);
    assert_eq!(jokers.get(0).unwrap().kind(), JokerKind::Blueprint);
    assert_eq!(jokers.get(1).unwrap().kind(), JokerKind::SmileyFace);
    assert!(!jokers.set_edition_at(2, JokerEdition::Negative));
    assert_eq!(jokers.capacity(), 5);
}

#[test]
fn destruction_and_permanent_additions_preserve_only_surviving_negative_slots() {
    let mut jokers = Jokers::new(5);
    let mut eternal_negative = negative();
    eternal_negative.set_eternal();
    jokers.add(eternal_negative);
    jokers.add(negative());
    jokers.add(ordinary());
    jokers.add_slot();
    assert_eq!(jokers.capacity(), 8);
    assert!(jokers.destroy_other_jokers(2));
    assert_eq!(jokers.as_slice().len(), 2);
    assert_eq!(jokers.capacity(), 7);
    jokers.remove(0);
    assert_eq!(jokers.capacity(), 6);
}

#[test]
fn duplicate_admission_uses_capacity_after_the_other_negatives_are_destroyed() {
    let mut jokers = Jokers::new(1);
    jokers.add(negative());
    jokers.add(ordinary());
    assert!(!jokers.can_duplicate_after_destroy_others(1));
    jokers.add_slot();
    assert!(jokers.can_duplicate_after_destroy_others(1));
}

#[test]
fn game_construction_chooses_the_starting_limit_from_the_deck() {
    use crate::core::enums::Decks;
    use crate::core::game_state::GameState;

    for (deck, expected) in [(Decks::Red, 5), (Decks::Black, 6), (Decks::Painted, 4)] {
        assert_eq!(GameState::with_deck(421, deck).jokers.capacity(), expected);
    }
}
