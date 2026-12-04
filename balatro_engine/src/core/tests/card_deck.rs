use crate::core::card::Card;
use crate::core::deck::Deck;
use crate::core::enums::{Decks, Edition, Enhancement, Rank, Seal, Suit};
use chacha20::ChaCha12Rng;
use rand::SeedableRng;

#[test]
fn card_mutations_update_card_identity_and_values() {
    let mut card = Card::new(
        Rank::Seven,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    let initial_id = card.id();

    card.set_rank(Rank::Ace);
    card.set_suit(Suit::Hearts);
    card.set_enhancement(Enhancement::Glass);
    card.set_edition(Edition::Polychrome);
    card.set_seal(Seal::Red);

    assert_eq!(card.rank(), Rank::Ace as u16);
    assert_eq!(card.suit(), Suit::Hearts as u16);
    assert!([Enhancement::Glass as u16].contains(&(card.enhancement())));
    assert!([Edition::Polychrome as u16].contains(&(card.edition())));
    assert!([Seal::Red as u16].contains(&(card.seal())));
    assert_ne!(card.id(), initial_id);
}

#[test]
fn deck_draw_discard_reset_and_remove_operations_mutate_the_deck() {
    let mut rng = ChaCha12Rng::seed_from_u64(1);
    let mut deck = Deck::new(Decks::Red, &mut rng);

    let drawn = deck.draw_cards(2);
    assert_eq!(drawn.len(), 2);
    assert_eq!(deck.size(), 50);

    deck.discard_cards(drawn);
    assert_eq!(deck.discarded_cards().len(), 2);

    deck.reset_deck();
    assert_eq!(deck.size(), 52);
    assert!(deck.discarded_cards().is_empty());

    assert!(deck.remove_card_at(0).is_some());
    assert_eq!(deck.size(), 51);
    assert!(deck.remove_card_at(100).is_none());
}

#[test]
fn packed_card_feature_names_match_all_variants() {
    use crate::core::enums::{ALL_RANKS, ALL_SUITS};

    for rank in ALL_RANKS {
        assert_eq!(Rank::name(rank as u16), format!("{rank:?}"));
    }
    for suit in ALL_SUITS {
        assert_eq!(Suit::name(suit as u16), format!("{suit:?}"));
    }
    for enhancement in [
        Enhancement::None,
        Enhancement::Stone,
        Enhancement::Gold,
        Enhancement::Bonus,
        Enhancement::Mult,
        Enhancement::Wild,
        Enhancement::Lucky,
        Enhancement::Glass,
        Enhancement::Steel,
    ] {
        assert_eq!(
            Enhancement::name(enhancement as u16),
            format!("{enhancement:?}")
        );
    }
    for seal in [Seal::None, Seal::Gold, Seal::Purple, Seal::Blue, Seal::Red] {
        assert_eq!(Seal::name(seal as u16), format!("{seal:?}"));
    }
    for edition in [
        Edition::None,
        Edition::Foil,
        Edition::Holographic,
        Edition::Polychrome,
    ] {
        assert_eq!(Edition::name(edition as u16), format!("{edition:?}"));
    }
}

#[test]
fn packed_card_feature_names_handle_invalid_values() {
    assert_eq!(Rank::name(0), "Unknown");
    assert_eq!(Rank::name(1), "Unknown");
    assert_eq!(Rank::name(15), "Unknown");
    assert_eq!(Suit::name(4), "Unknown");
    assert_eq!(Enhancement::name(9), "Unknown");
    assert_eq!(Seal::name(5), "Unknown");
    assert_eq!(Edition::name(4), "Unknown");
    for name in [
        Rank::name,
        Suit::name,
        Enhancement::name,
        Seal::name,
        Edition::name,
    ] {
        assert_eq!(name(u16::MAX), "Unknown");
    }
}

#[test]
fn card_display_uses_names_and_separates_features() {
    let mut card = Card::new(
        Rank::Five,
        Suit::Hearts,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    assert_eq!(card.to_string(), "Five of Hearts");

    card.set_seal(Seal::Purple);
    card.set_edition(Edition::Foil);
    card.set_enhancement(Enhancement::Glass);
    assert_eq!(card.to_string(), "Purple seal Foil Glass Five of Hearts");

    card.set_enhancement(Enhancement::Stone);
    assert_eq!(card.to_string(), "Purple seal Foil Stone");

    card.set_seal(Seal::None);
    card.set_edition(Edition::None);
    assert_eq!(card.to_string(), "Stone");
}

#[test]
fn packed_card_construction_caches_all_intrinsic_scoring_effects() {
    let card = Card::new(
        Rank::Ace,
        Suit::Spades,
        Enhancement::Bonus,
        Edition::Foil,
        Seal::Red,
    );
    assert_eq!(card.scoring_values.chips, 91.0);
    assert_eq!(card.scoring_values.add_mult, 0.0);
    assert_eq!(card.scoring_values.x_mult, 1.0);
    assert_eq!(card.scoring_values.trigger, 2);

    let stone = Card::new(
        Rank::Ace,
        Suit::Hearts,
        Enhancement::Stone,
        Edition::None,
        Seal::None,
    );
    assert_eq!(stone.scoring_values.chips, 50.0);
    assert!(!stone.is_face_card());
    assert!(!stone.is_low_card());
}

#[test]
fn packed_card_replacements_preserve_bonuses_and_other_fields() {
    let mut card = Card::new(
        Rank::Queen,
        Suit::Diamonds,
        Enhancement::Glass,
        Edition::Holographic,
        Seal::Red,
    );
    card.scoring_values_mut().chips += 7.0;
    card.set_enhancement(Enhancement::Bonus);
    assert_eq!(card.scoring_values.chips, 47.0);
    assert_eq!(card.scoring_values.x_mult, 1.0);
    card.set_edition(Edition::Polychrome);
    card.set_edition(Edition::Polychrome);
    assert_eq!(card.scoring_values.add_mult, 0.0);
    assert_eq!(card.scoring_values.x_mult, 1.5);
    card.set_seal(Seal::Blue);
    card.set_seal(Seal::Blue);
    assert_eq!(card.scoring_values.trigger, 1);
    card.set_seal(Seal::Red);
    card.set_seal(Seal::Red);
    assert_eq!(card.scoring_values.trigger, 2);

    card.set_enhancement(Enhancement::Stone);
    card.set_rank(Rank::Ace);
    assert_eq!(card.scoring_values.chips, 57.0);
    card.set_enhancement(Enhancement::None);
    assert_eq!(card.scoring_values.chips, 18.0);
    card.set_edition(Edition::None);
    assert_eq!(card.scoring_values.x_mult, 1.0);
    assert_eq!(card.rank(), Rank::Ace as u16);
    assert_eq!(card.suit(), Suit::Diamonds as u16);
    assert_eq!(card.seal(), Seal::Red as u16);
}

#[test]
fn packed_card_concealment_keeps_the_first_snapshot_until_revealed() {
    let mut card = Card::new(
        Rank::Two,
        Suit::Hearts,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    let original = card.inspectable_properties();
    card.set_face_down(true);
    card.set_rank(Rank::Ace);
    card.set_enhancement(Enhancement::Glass);
    card.set_face_down(true);
    assert_eq!(card.inspectable_properties(), original);
    card.set_face_down(false);
    let revealed = card.inspectable_properties();
    assert_eq!(revealed.card_information, card.id());
    assert_eq!(revealed.scoring_values, card.scoring_values);
    assert_ne!(revealed, original);
}

#[test]
fn packed_card_face_detection_excludes_number_and_stone_cards() {
    let mut card = Card::new(
        Rank::Two,
        Suit::Clubs,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    assert!(!card.is_face_card());
    assert!(card.is_low_card());
    card.set_rank(Rank::King);
    assert!(card.is_face_card());
    assert!(!card.is_low_card());
    card.set_enhancement(Enhancement::Stone);
    assert!(!card.is_face_card());
}

#[test]
fn packed_card_copy_transfers_cached_bonuses_without_transient_state() {
    let mut source = Card::new(
        Rank::Ace,
        Suit::Hearts,
        Enhancement::Glass,
        Edition::Polychrome,
        Seal::Red,
    );
    source.scoring_values_mut().chips += 7.0;
    source.set_debuffed(true);
    source.mark_played(2);
    let mut target = Card::new(
        Rank::Two,
        Suit::Clubs,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    target.set_face_down(true);
    let before = target.inspectable_properties();
    target.copy_properties_from(&source);
    assert_eq!(target.id(), source.id());
    assert_eq!(target.scoring_values, source.scoring_values);
    assert!(!target.is_debuffed());
    assert_eq!(target.last_played_ante, None);
    assert!(target.is_face_down());
    assert_eq!(target.inspectable_properties(), before);
    target.set_face_down(false);
    assert_eq!(
        target.inspectable_properties().card_information,
        source.id()
    );
}
