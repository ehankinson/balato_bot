//! Packed card identity with cached intrinsic scoring values and permanent bonuses.
//! Scoring applies additive mult before the combined enhancement/edition multiplier.
//! Concealment snapshots preserve the last inspectable state until revelation.

use crate::core::enums::{Edition, Enhancement, Rank, Seal, Suit};

/// Debuff is stored in the packed ID so each card's lookup key reflects it.
const DEBUFFED_BIT: u16 = 1 << 15;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoringValues {
    pub trigger: u8,
    pub chips: f64,
    pub add_mult: f64,
    pub x_mult: f64,
}

impl Default for ScoringValues {
    fn default() -> Self {
        Self {
            trigger: 1,
            chips: 0.0,
            add_mult: 0.0,
            x_mult: 1.0,
        }
    }
}

impl ScoringValues {
    fn from_rank(rank: u16) -> ScoringValues {
        ScoringValues {
            chips: Rank::base_chips(rank) as f64,
            ..Self::default()
        }
    }

    fn add_enhancement(&mut self, enhancement: u16) {
        match enhancement {
            Enhancement::BONUS => self.chips += 30.0,
            Enhancement::MULT => self.add_mult += 4.0,
            Enhancement::GLASS => self.x_mult *= 2.0,
            Enhancement::STONE => self.chips += 50.0,
            _ => {}
        }
    }

    fn remove_enhancement(&mut self, enhancement: u16) {
        match enhancement {
            Enhancement::BONUS => self.chips -= 30.0,
            Enhancement::MULT => self.add_mult -= 4.0,
            Enhancement::GLASS => self.x_mult /= 2.0,
            Enhancement::STONE => self.chips -= 50.0,
            _ => {}
        }
    }

    fn add_edition(&mut self, edition: u16) {
        match edition {
            Edition::FOIL => self.chips += 50.0,
            Edition::HOLOGRAPHIC => self.add_mult += 10.0,
            Edition::POLYCHROME => self.x_mult *= 1.5,
            _ => {}
        }
    }

    fn remove_edition(&mut self, edition: u16) {
        match edition {
            Edition::FOIL => self.chips -= 50.0,
            Edition::HOLOGRAPHIC => self.add_mult -= 10.0,
            Edition::POLYCHROME => self.x_mult /= 1.5,
            _ => {}
        }
    }

    fn add_seal(&mut self, seal: u16) {
        match seal {
            Seal::RED => self.trigger += 1,
            _ => {}
        }
    }

    fn remove_seal(&mut self, seal: u16) {
        match seal {
            Seal::RED => self.trigger -= 1,
            _ => {}
        }
    }
}

#[derive(Clone, Debug)]
pub struct Card {
    pub face_down: bool,
    /// Rank, enhancement, edition and seal effects, plus permanent bonuses.
    pub scoring_values: ScoringValues,
    pub card_information: u16,
    pub card_value: f64,
    pub concealed_properties: Option<CardProperties>,
}

/// Snapshot of packed composition and cached scores, excluding transient card state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CardProperties {
    pub card_information: u16,
    pub scoring_values: ScoringValues,
}

impl Card {
    pub fn new(
        rank: Rank,
        suit: Suit,
        enhancement: Enhancement,
        edition: Edition,
        seal: Seal,
    ) -> Card {
        let id = Card::build_id(rank, suit, enhancement, edition, seal);

        let mut scoring_values = ScoringValues::from_rank(rank as u16);
        if enhancement == Enhancement::Stone {
            scoring_values.chips = 0.0;
        }
        scoring_values.add_enhancement(enhancement as u16);
        scoring_values.add_edition(edition as u16);
        scoring_values.add_seal(seal as u16);

        let card_value = Card::calculate_card_value(&scoring_values);

        Card {
            face_down: false,
            scoring_values,
            card_information: id,
            concealed_properties: None,
            card_value,
        }
    }

    pub fn default() -> Card {
        Card {
            face_down: false,
            scoring_values: ScoringValues::default(),
            card_information: 0,
            concealed_properties: None,
            card_value: 0.0,
        }
    }

    fn build_id(
        rank: Rank,
        suit: Suit,
        enhancement: Enhancement,
        edition: Edition,
        seal: Seal,
    ) -> u16 {
        // debuffed: 1, rank: 4 bits, suit: 2, enhancement: 4, seal: 3, edition: 2.
        ((rank as u16) << 11
            | ((suit as u16) << 9)
            | ((enhancement as u16) << 5)
            | ((seal) as u16) << 2)
            | (edition as u16)
    }

    fn calculate_card_value(scoring_values: &ScoringValues) -> f64 {
        let default_score = scoring_values.chips * scoring_values.add_mult * scoring_values.x_mult;
        default_score as f64
    }

    pub fn rank(&self) -> u16 {
        (self.card_information >> 11) & 0b1111
    }

    pub fn suit(&self) -> u16 {
        (self.card_information >> 9) & 0b11
    }

    pub fn enhancement(&self) -> u16 {
        (self.card_information >> 5) & 0b1111
    }

    pub fn seal(&self) -> u16 {
        (self.card_information >> 2) & 0b111
    }

    pub fn edition(&self) -> u16 {
        self.card_information & 0b11
    }

    pub fn get_rank(id: &u16) -> u16 {
        (id >> 11) & 0b1111
    }

    pub fn get_suit(id: &u16) -> u16 {
        (id >> 9) & 0b11
    }

    pub fn get_enhancement(id: &u16) -> u16 {
        (id >> 5) & 0b1111
    }

    pub fn get_seal(id: &u16) -> u16 {
        (id >> 2) & 0b111
    }

    pub fn get_edition(id: &u16) -> u16 {
        id & 0b11
    }

    pub fn is_debuffed(&self) -> bool {
        Card::get_debuffed(&self.card_information)
    }

    pub fn get_debuffed(id: &u16) -> bool {
        id & DEBUFFED_BIT != 0
    }

    pub fn set_debuffed(&mut self, debuffed: bool) {
        if debuffed {
            self.card_information |= DEBUFFED_BIT;
        } else {
            self.card_information &= !DEBUFFED_BIT;
        }
    }

    pub fn is_face_down(&self) -> bool {
        self.face_down
    }

    pub fn set_face_down(&mut self, face_down: bool) {
        if face_down && !self.face_down {
            self.concealed_properties = Some(self.properties());
        } else if !face_down {
            self.concealed_properties = None;
        }
        self.face_down = face_down;
    }

    fn properties(&self) -> CardProperties {
        CardProperties {
            card_information: self.card_information,
            scoring_values: self.scoring_values,
        }
    }

    pub fn inspectable_properties(&self) -> CardProperties {
        self.concealed_properties
            .unwrap_or_else(|| self.properties())
    }

    pub fn scoring_values_mut(&mut self) -> &mut ScoringValues {
        &mut self.scoring_values
    }

    pub(crate) fn add_permanent_chips(&mut self, chips: f64) {
        self.scoring_values.chips += chips;
        self.card_value = Self::calculate_card_value(&self.scoring_values);
    }

    pub fn is_face_card(&self) -> bool {
        self.enhancement() != Enhancement::STONE && Rank::is_face_card(self.rank())
    }

    pub fn is_low_card(&self) -> bool {
        self.enhancement() != Enhancement::STONE && Rank::is_low_card(self.rank())
    }

    pub fn id(&self) -> u16 {
        self.card_information
    }

    pub fn set_rank(&mut self, rank: Rank) {
        if self.enhancement() != Enhancement::STONE {
            self.scoring_values.chips -= Rank::base_chips(self.rank()) as f64;
        }
        self.card_information = (self.card_information & DEBUFFED_BIT)
            | (rank as u16) << 11
            | (self.card_information << 5) >> 5;
        if self.enhancement() != Enhancement::STONE {
            self.scoring_values.chips += Rank::base_chips(self.rank()) as f64;
        }
    }

    pub fn set_suit(&mut self, suit: Suit) {
        self.card_information = ((self.card_information >> 11) << 11)
            | (suit as u16) << 9
            | (self.card_information << 7) >> 7
    }

    pub fn set_enhancement(&mut self, enhancement: Enhancement) {
        let e_u16 = enhancement as u16;
        if self.enhancement() == Enhancement::STONE {
            self.scoring_values.chips += Rank::base_chips(self.rank()) as f64;
        }
        self.scoring_values.remove_enhancement(self.enhancement());
        if enhancement == Enhancement::Stone {
            self.scoring_values.chips -= Rank::base_chips(self.rank()) as f64;
        }
        self.card_information = ((self.card_information >> 9) << 9)
            | (e_u16) << 5
            | (self.card_information << 11) >> 11;
        self.scoring_values.add_enhancement(e_u16);
    }

    pub fn set_seal(&mut self, seal: Seal) {
        let s_u16 = seal as u16;
        self.scoring_values.remove_seal(self.seal());
        self.card_information = ((self.card_information >> 5) << 5)
            | (s_u16) << 2
            | (self.card_information << 14) >> 14;
        self.scoring_values.add_seal(s_u16);
    }

    pub fn set_edition(&mut self, edition: Edition) {
        let e_u16 = edition as u16;
        self.scoring_values.remove_edition(self.edition());
        self.card_information = ((self.card_information >> 2) << 2) | (e_u16);
        self.scoring_values.add_edition(e_u16);
    }

    pub fn copy_properties_from(&mut self, other: &Card) {
        self.card_information =
            (other.card_information & !DEBUFFED_BIT) | (self.card_information & DEBUFFED_BIT);
        self.scoring_values = other.scoring_values;
    }
}

impl std::fmt::Display for Card {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut message = String::new();
        if self.seal() != Seal::None as u16 {
            message.push_str(&format!("{} seal ", Seal::name(self.seal())));
        }

        if self.edition() != Edition::None as u16 {
            message.push_str(&format!("{} ", Edition::name(self.edition())));
        }

        if self.enhancement() != Enhancement::None as u16 {
            message.push_str(&format!("{} ", Enhancement::name(self.enhancement())));
        }

        if self.enhancement() != Enhancement::Stone as u16 {
            message.push_str(&format!(
                "{} of {}",
                Rank::name(self.rank()),
                Suit::name(self.suit())
            ));
        }

        write!(f, "{}", message.trim_end())
    }
}
