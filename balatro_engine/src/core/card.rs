use crate::core::enums::{Edition, Enhancement, Rank, Seal, Suit};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ScoringValues {
    pub(crate) chips: i32,
    pub(crate) add_mult: i32,
    pub(crate) x_mult: f32,
}

impl Default for ScoringValues {
    fn default() -> ScoringValues {
        ScoringValues {
            chips: 0,
            add_mult: 0,
            x_mult: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Card {
    pub rank: Rank,
    pub suit: Suit,
    pub enhancement: Enhancement,
    pub seal: Seal,
    pub edition: Edition,
    pub debuffed: bool,
    pub face_down: bool,
    pub last_played_ante: Option<u8>,
    pub scoring_values: ScoringValues,
    pub id: u16,
    pub concealed_properties: Option<CardProperties>,
}

/// Inspectable composition without pile membership, debuffs or play history.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CardProperties {
    pub(crate) rank: Rank,
    pub(crate) suit: Suit,
    pub(crate) enhancement: Enhancement,
    pub(crate) edition: Edition,
    pub(crate) seal: Seal,
    pub(crate) bonuses: ScoringValues,
}

impl Card {
    pub fn new(
        rank: Rank,
        suit: Suit,
        enhancement: Enhancement,
        edition: Edition,
        seal: Seal,
    ) -> Card {
        let id = Card::build_id(&rank, &suit, &enhancement, &edition, &seal);

        Card {
            rank: rank,
            suit: suit,
            enhancement: enhancement,
            edition: edition,
            seal: seal,
            debuffed: false,
            face_down: false,
            last_played_ante: None,
            scoring_values: ScoringValues::default(),
            id: id,
            concealed_properties: None,
        }
    }

    fn build_id(
        rank: &Rank,
        suit: &Suit,
        enhancement: &Enhancement,
        edition: &Edition,
        seal: &Seal,
    ) -> u16 {
        // rank: 4 bits, suit: 2, enhancement: 4, seal: 3, edition: 2.
        ((*rank as u16) << 11
            | ((*suit as u16) << 9)
            | ((*enhancement as u16) << 5)
            | ((*seal) as u16) << 2)
            | (*edition as u16)
    }

    pub(crate) fn rank(&self) -> Rank {
        self.rank
    }

    pub(crate) fn suit(&self) -> Suit {
        self.suit
    }

    pub(crate) fn enhancement(&self) -> Enhancement {
        self.enhancement
    }

    pub(crate) fn seal(&self) -> Seal {
        self.seal
    }

    pub(crate) fn edition(&self) -> Edition {
        self.edition
    }

    pub(crate) fn was_played_in_ante(&self, ante: u8) -> bool {
        self.last_played_ante == Some(ante)
    }

    pub(crate) fn mark_played(&mut self, ante: u8) {
        self.last_played_ante = Some(ante);
    }

    pub(crate) fn clear_play_history(&mut self) {
        self.last_played_ante = None;
    }

    pub(crate) fn is_debuffed(&self) -> bool {
        self.debuffed
    }

    pub(crate) fn set_debuffed(&mut self, debuffed: bool) {
        self.debuffed = debuffed;
    }

    pub(crate) fn is_face_down(&self) -> bool {
        self.face_down
    }

    pub(crate) fn set_face_down(&mut self, face_down: bool) {
        if face_down && !self.face_down {
            self.concealed_properties = Some(self.properties());
        } else if !face_down {
            self.concealed_properties = None;
        }
        self.face_down = face_down;
    }

    fn properties(&self) -> CardProperties {
        CardProperties {
            rank: self.rank,
            suit: self.suit,
            enhancement: self.enhancement,
            edition: self.edition,
            seal: self.seal,
            bonuses: self.scoring_values,
        }
    }

    pub(crate) fn inspectable_properties(&self) -> CardProperties {
        self.concealed_properties
            .unwrap_or_else(|| self.properties())
    }

    pub(crate) fn scoring_values(&self) -> ScoringValues {
        if self.debuffed {
            return ScoringValues::default();
        }

        let mut values = self.scoring_values;
        if self.enhancement != Enhancement::Stone {
            values.chips += self.rank.base_chips() as i32;
        }

        match self.enhancement {
            Enhancement::Bonus => values.chips += 30,
            Enhancement::Mult => values.add_mult += 4,
            Enhancement::Glass => values.x_mult *= 2.0,
            Enhancement::Stone => values.chips += 50,
            Enhancement::None
            | Enhancement::Gold
            | Enhancement::Lucky
            | Enhancement::Steel
            | Enhancement::Wild => {}
        }

        values
    }

    pub(crate) fn edition_scoring_values(&self) -> ScoringValues {
        let mut values = ScoringValues::default();
        if !self.debuffed {
            match self.edition {
                Edition::Foil => values.chips = 50,
                Edition::Holographic => values.add_mult = 10,
                Edition::Polychrome => values.x_mult = 1.5,
                Edition::None => {}
            }
        }
        values
    }

    pub(crate) fn scoring_values_mut(&mut self) -> &mut ScoringValues {
        &mut self.scoring_values
    }

    pub(crate) fn is_face_card(&self) -> bool {
        self.rank.is_face_card()
    }

    pub(crate) fn is_low_card(&self) -> bool {
        self.enhancement != Enhancement::Stone && self.rank.is_low_card()
    }

    pub(crate) fn id(&self) -> u16 {
        self.id
    }

    pub(crate) fn set_rank(&mut self, rank: Rank) {
        self.rank = rank;
        self.refresh_id();
    }

    pub(crate) fn set_suit(&mut self, suit: Suit) {
        self.suit = suit;
        self.refresh_id();
    }

    pub(crate) fn set_enhancement(&mut self, enhancement: Enhancement) {
        self.enhancement = enhancement;
        self.refresh_id();
    }

    pub(crate) fn set_seal(&mut self, seal: Seal) {
        self.seal = seal;
        self.refresh_id();
    }

    pub(crate) fn set_edition(&mut self, edition: Edition) {
        self.edition = edition;
        self.refresh_id();
    }

    pub(crate) fn copy_properties_from(&mut self, other: &Card) {
        self.rank = other.rank;
        self.suit = other.suit;
        self.enhancement = other.enhancement;
        self.seal = other.seal;
        self.edition = other.edition;
        self.refresh_id();
    }

    fn refresh_id(&mut self) {
        self.id = Card::build_id(
            &self.rank,
            &self.suit,
            &self.enhancement,
            &self.edition,
            &self.seal,
        );
    }
}

impl std::fmt::Display for Card {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut message = String::new();
        if self.seal != Seal::None {
            message.push_str(&format!("{:?} seal", self.seal));
        }

        if self.edition != Edition::None {
            message.push_str(&format!("{:?}", self.edition));
        }

        if self.enhancement != Enhancement::None {
            message.push_str(&format!("{:?}", self.enhancement));
        }

        if self.enhancement != Enhancement::Stone {
            message.push_str(&format!("{:?} of {:?}", self.rank, self.suit));
        }
        

         write!(f, "{message}")
    }
}
