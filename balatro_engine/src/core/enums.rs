use crate::core::selection::indices;
use chacha20::ChaCha12Rng;
use rand::RngExt;
use strum_macros::EnumIter;

#[derive(Debug, Default, PartialEq, Eq, Hash, Clone, Copy, EnumIter)]
#[repr(u8)]
pub enum PokerHand {
    #[default]
    HighCard = 1,
    Pair = 2,
    TwoPair = 3,
    ThreeOfAKind = 4,
    Straight = 5,
    Flush = 6,
    FullHouse = 7,
    FourOfAKind = 8,
    StraightFlush = 9,
    FiveOfAKind = 10,
    FlushHouse = 11,
    FlushFive = 12,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy, PartialOrd, Ord)]
pub enum Rank {
    Two = 2,
    Three = 3,
    Four = 4,
    Five = 5,
    Six = 6,
    Seven = 7,
    Eight = 8,
    Nine = 9,
    Ten = 10,
    Jack = 11,
    Queen = 12,
    King = 13,
    Ace = 14,
}

impl Rank {
    /// Returns the variant name for an unpacked value, or `Unknown` if invalid.
    pub fn name(value: u16) -> &'static str {
        match value {
            x if x == Self::Two as u16 => "Two",
            x if x == Self::Three as u16 => "Three",
            x if x == Self::Four as u16 => "Four",
            x if x == Self::Five as u16 => "Five",
            x if x == Self::Six as u16 => "Six",
            x if x == Self::Seven as u16 => "Seven",
            x if x == Self::Eight as u16 => "Eight",
            x if x == Self::Nine as u16 => "Nine",
            x if x == Self::Ten as u16 => "Ten",
            x if x == Self::Jack as u16 => "Jack",
            x if x == Self::Queen as u16 => "Queen",
            x if x == Self::King as u16 => "King",
            x if x == Self::Ace as u16 => "Ace",
            _ => "Unknown",
        }
    }

    pub(crate) fn from_card_id(card_id: u16) -> Rank {
        match ((card_id >> 11) & 0x0f) as u8 {
            2 => Rank::Two,
            3 => Rank::Three,
            4 => Rank::Four,
            5 => Rank::Five,
            6 => Rank::Six,
            7 => Rank::Seven,
            8 => Rank::Eight,
            9 => Rank::Nine,
            10 => Rank::Ten,
            11 => Rank::Jack,
            12 => Rank::Queen,
            13 => Rank::King,
            14 => Rank::Ace,
            _ => unreachable!("card IDs must contain a valid rank"),
        }
    }

    pub fn base_chips(rank: u16) -> u16 {
        match rank {
            11 | 12 | 13 => 10,
            14 => 11,
            _ => rank,
        }
    }

    pub fn is_face_card(rank: u16) -> bool {
        matches!(rank, 11 | 12 | 13)
    }

    pub fn is_low_card(rank: u16) -> bool {
        matches!(rank, 2 | 3 | 4 | 5)
    }
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy, PartialOrd, Ord, EnumIter)]
pub enum Suit {
    Hearts = 0,
    Diamonds = 1,
    Clubs = 2,
    Spades = 3,
}

impl Suit {
    /// Returns the variant name for an unpacked value, or `Unknown` if invalid.
    pub fn name(value: u16) -> &'static str {
        match value {
            x if x == Self::Hearts as u16 => "Hearts",
            x if x == Self::Diamonds as u16 => "Diamonds",
            x if x == Self::Clubs as u16 => "Clubs",
            x if x == Self::Spades as u16 => "Spades",
            _ => "Unknown",
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Enhancement {
    None = 0,
    Stone = 1,
    Gold = 2,
    Bonus = 3,
    Mult = 4,
    Wild = 5,
    Lucky = 6,
    Glass = 7,
    Steel = 8,
}

impl Enhancement {
    /// Returns the variant name for an unpacked value, or `Unknown` if invalid.
    pub fn name(value: u16) -> &'static str {
        match value {
            x if x == Self::None as u16 => "None",
            x if x == Self::Stone as u16 => "Stone",
            x if x == Self::Gold as u16 => "Gold",
            x if x == Self::Bonus as u16 => "Bonus",
            x if x == Self::Mult as u16 => "Mult",
            x if x == Self::Wild as u16 => "Wild",
            x if x == Self::Lucky as u16 => "Lucky",
            x if x == Self::Glass as u16 => "Glass",
            x if x == Self::Steel as u16 => "Steel",
            _ => "Unknown",
        }
    }

    pub const BONUS: u16 = Self::Bonus as u16;
    pub const MULT: u16 = Self::Mult as u16;
    pub const GLASS: u16 = Self::Glass as u16;
    pub const STONE: u16 = Self::Stone as u16;
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Seal {
    None = 0,
    Gold = 1,
    Purple = 2,
    Blue = 3,
    Red = 4,
}

impl Seal {
    pub const RED: u16 = Seal::Red as u16;
    /// Returns the variant name for an unpacked value, or `Unknown` if invalid.
    pub fn name(value: u16) -> &'static str {
        match value {
            x if x == Self::None as u16 => "None",
            x if x == Self::Gold as u16 => "Gold",
            x if x == Self::Purple as u16 => "Purple",
            x if x == Self::Blue as u16 => "Blue",
            x if x == Self::Red as u16 => "Red",
            _ => "Unknown",
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Edition {
    None = 0,
    Foil = 1,
    Holographic = 2,
    Polychrome = 3,
}

impl Edition {
    /// Returns the variant name for an unpacked value, or `Unknown` if invalid.
    pub fn name(value: u16) -> &'static str {
        match value {
            x if x == Self::None as u16 => "None",
            x if x == Self::Foil as u16 => "Foil",
            x if x == Self::Holographic as u16 => "Holographic",
            x if x == Self::Polychrome as u16 => "Polychrome",
            _ => "Unknown",
        }
    }

    pub const FOIL: u16 = Edition::Foil as u16;
    pub const HOLOGRAPHIC: u16 = Edition::Holographic as u16;
    pub const POLYCHROME: u16 = Edition::Polychrome as u16;
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
#[cfg_attr(feature = "python", pyo3::pyclass(name = "Deck", from_py_object))]
pub enum Decks {
    Red = 1,
    Blue = 2,
    Yellow = 3,
    Green = 4,
    Black = 5,
    Magic = 6,
    Nebula = 7,
    Ghost = 8,
    Abandoned = 9,
    Checkered = 10,
    Zodiac = 11,
    Painted = 12,
    Anaglyph = 13,
    Plasma = 14,
    Erratic = 15,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
#[cfg_attr(feature = "python", pyo3::pyclass(name = "Stake", from_py_object))]
pub(crate) enum Stakes {
    White = 1,
    Red = 2,
    Green = 3,
    Black = 4,
    Blue = 5,
    Purple = 6,
    Orange = 7,
    Gold = 8,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum BossBlinds {
    Hook = 1,
    Ox = 2,
    House = 3,
    Wall = 4,
    Wheel = 5,
    Arm = 6,
    Club = 7,
    Fish = 8,
    Psychic = 9,
    Goad = 10,
    Water = 11,
    Window = 12,
    Manacle = 13,
    Eye = 14,
    Mouth = 15,
    Plante = 16,
    Serpent = 17,
    Pillar = 18,
    Needle = 19,
    Head = 20,
    Tooth = 21,
    Flint = 22,
    Mark = 23,
    AmberAcorn = 24,
    VerdantLeaf = 25,
    VioletVessel = 26,
    CrimsonHeart = 27,
    CeruleanBell = 28,
}

impl BossBlinds {
    pub fn hook_discard_mask(
        hand: &[u16; 32],
        selected_indices: u32,
        rng: &mut ChaCha12Rng,
    ) -> u32 {
        let mut held = hand.iter().enumerate().fold(0u32, |mask, (index, &id)| {
            if id != 0 && (selected_indices >> index) & 1 == 0 {
                mask | (1u32 << index)
            } else {
                mask
            }
        });
        let mut discards = 0u32;
        for _ in 0..2 {
            let count = held.count_ones();
            if count == 0 {
                break;
            }
            let picked = indices(held)
                .nth(rng.random_range(0..count) as usize)
                .expect("held position in range");
            discards |= 1 << picked;
            held &= !(1u32 << picked);
        }
        discards
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum SkipTag {
    Uncommon = 1,
    Rare = 2,
    Negative = 3,
    Foil = 4,
    Holographic = 5,
    Polychrome = 6,
    Investment = 7,
    Voucher = 8,
    Boss = 9,
    Standard = 10,
    Charm = 11,
    Meteor = 12,
    Buffoon = 13,
    Handy = 14,
    Garbage = 15,
    Ethereal = 16,
    Coupon = 17,
    Double = 18,
    Juggle = 19,
    D6 = 20,
    TopUp = 21,
    Speed = 22,
    Orbital = 23,
    Economy = 24,
}

impl SkipTag {
    pub(crate) const ALL: [SkipTag; 24] = [
        SkipTag::Uncommon,
        SkipTag::Rare,
        SkipTag::Negative,
        SkipTag::Foil,
        SkipTag::Holographic,
        SkipTag::Polychrome,
        SkipTag::Investment,
        SkipTag::Voucher,
        SkipTag::Boss,
        SkipTag::Standard,
        SkipTag::Charm,
        SkipTag::Meteor,
        SkipTag::Buffoon,
        SkipTag::Handy,
        SkipTag::Garbage,
        SkipTag::Ethereal,
        SkipTag::Coupon,
        SkipTag::Double,
        SkipTag::Juggle,
        SkipTag::D6,
        SkipTag::TopUp,
        SkipTag::Speed,
        SkipTag::Orbital,
        SkipTag::Economy,
    ];
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Vouchers {
    Overstock = 1,
    OverstockPlus = 2,
    ClearanceSale = 3,
    Liquidation = 4,
    Hone = 5,
    GlowUp = 6,
    RerollSurplus = 7,
    RerollGlut = 8,
    CrystalBall = 9,
    OmenGlobe = 10,
    Telescope = 11,
    Observatory = 12,
    Grabber = 13,
    NachoTong = 14,
    Wasteful = 15,
    Recyclomancy = 16,
    TarotMerchant = 17,
    TarotTycoon = 18,
    PlanetMerchant = 19,
    PlanetTycoon = 20,
    SeedMoney = 21,
    MoneyTree = 22,
    Blank = 23,
    Antimatter = 24,
    MagicTrick = 25,
    Illusion = 26,
    Hieroglyph = 27,
    Petroglpyh = 28,
    DirectorsCut = 29,
    Retcon = 30,
    PaintBrush = 31,
    Palette = 32,
}

impl Vouchers {
    pub(crate) const fn tier(self) -> u8 {
        if self as u8 % 2 == 1 { 1 } else { 2 }
    }

    pub(crate) const ALL: [Vouchers; 32] = [
        Vouchers::Overstock,
        Vouchers::OverstockPlus,
        Vouchers::ClearanceSale,
        Vouchers::Liquidation,
        Vouchers::Hone,
        Vouchers::GlowUp,
        Vouchers::RerollSurplus,
        Vouchers::RerollGlut,
        Vouchers::CrystalBall,
        Vouchers::OmenGlobe,
        Vouchers::Telescope,
        Vouchers::Observatory,
        Vouchers::Grabber,
        Vouchers::NachoTong,
        Vouchers::Wasteful,
        Vouchers::Recyclomancy,
        Vouchers::TarotMerchant,
        Vouchers::TarotTycoon,
        Vouchers::PlanetMerchant,
        Vouchers::PlanetTycoon,
        Vouchers::SeedMoney,
        Vouchers::MoneyTree,
        Vouchers::Blank,
        Vouchers::Antimatter,
        Vouchers::MagicTrick,
        Vouchers::Illusion,
        Vouchers::Hieroglyph,
        Vouchers::Petroglpyh,
        Vouchers::DirectorsCut,
        Vouchers::Retcon,
        Vouchers::PaintBrush,
        Vouchers::Palette,
    ];
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Tarot {
    Fool = 1,
    Magician = 2,
    HighPriestess = 3,
    Emperor = 4,
    Empress = 5,
    Hierophant = 6,
    Lovers = 7,
    Chariot = 8,
    Justice = 9,
    Hermit = 10,
    WheelOfFortune = 11,
    Strength = 12,
    HangedMan = 13,
    Death = 14,
    Temperance = 15,
    Devil = 16,
    Tower = 17,
    Star = 18,
    Moon = 19,
    Sun = 20,
    Judgement = 21,
    World = 22,
}

impl Tarot {
    pub(crate) const ALL: [Tarot; 22] = [
        Tarot::Fool,
        Tarot::Magician,
        Tarot::HighPriestess,
        Tarot::Emperor,
        Tarot::Empress,
        Tarot::Hierophant,
        Tarot::Lovers,
        Tarot::Chariot,
        Tarot::Justice,
        Tarot::Hermit,
        Tarot::WheelOfFortune,
        Tarot::Strength,
        Tarot::HangedMan,
        Tarot::Death,
        Tarot::Temperance,
        Tarot::Devil,
        Tarot::Tower,
        Tarot::Star,
        Tarot::Moon,
        Tarot::Sun,
        Tarot::Judgement,
        Tarot::World,
    ];
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Spectral {
    Familiar = 1,
    Grim = 2,
    Incantation = 3,
    Talisman = 4,
    Aura = 5,
    Wraith = 6,
    Sigil = 7,
    Ouija = 8,
    Ectoplasm = 9,
    Immolate = 10,
    Ankh = 11,
    DejaVu = 12,
    Hex = 13,
    Trance = 14,
    Medium = 15,
    Cryptid = 16,
    Soul = 17,
    BlackHole = 18,
}

impl Spectral {
    pub(crate) const ALL: [Spectral; 18] = [
        Spectral::Familiar,
        Spectral::Grim,
        Spectral::Incantation,
        Spectral::Talisman,
        Spectral::Aura,
        Spectral::Wraith,
        Spectral::Sigil,
        Spectral::Ouija,
        Spectral::Ectoplasm,
        Spectral::Immolate,
        Spectral::Ankh,
        Spectral::DejaVu,
        Spectral::Hex,
        Spectral::Trance,
        Spectral::Medium,
        Spectral::Cryptid,
        Spectral::Soul,
        Spectral::BlackHole,
    ];
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Planet {
    Pluto = 1,
    Mercury = 2,
    Uranus = 3,
    Venus = 4,
    Saturn = 5,
    Jupiter = 6,
    Earth = 7,
    Mars = 8,
    Neptune = 9,
    PlanetX = 10,
    Ceres = 11,
    Eris = 12,
}

impl Planet {
    pub(crate) const ALL: [Planet; 12] = [
        Planet::Pluto,
        Planet::Mercury,
        Planet::Uranus,
        Planet::Venus,
        Planet::Saturn,
        Planet::Jupiter,
        Planet::Earth,
        Planet::Mars,
        Planet::Neptune,
        Planet::PlanetX,
        Planet::Ceres,
        Planet::Eris,
    ];

    pub(crate) const fn mask(self) -> u16 {
        1_u16 << (self as u16 - 1)
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Consumable {
    Tarot(Tarot),
    Planet(Planet),
    Spectral(Spectral),
}

pub const ALL_RANKS: [Rank; 13] = [
    Rank::Two,
    Rank::Three,
    Rank::Four,
    Rank::Five,
    Rank::Six,
    Rank::Seven,
    Rank::Eight,
    Rank::Nine,
    Rank::Ten,
    Rank::Jack,
    Rank::Queen,
    Rank::King,
    Rank::Ace,
];

pub const ALL_SUITS: [Suit; 4] = [Suit::Hearts, Suit::Diamonds, Suit::Clubs, Suit::Spades];
