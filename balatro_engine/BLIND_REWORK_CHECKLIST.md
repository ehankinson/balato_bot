# Blind rework checklist

Use this checklist to track boss-blind behavior as it moves into the `Game` /
`Blind` flow. Update it as each behavior is implemented and tested.

## Current step

- [x] Water: mark baseline discards used on entry; undo that counter adjustment if Chicot disables the boss.
- [x] Needle: mark all but one baseline hand used on entry; undo that counter adjustment if Chicot disables the boss.
- [x] Add focused entry/Chicot tests for Water and Needle.

## Boss effects

### Entry setup and card debuffs

- [x] Manacle: reduce hand size; restore it if Chicot disables the boss.
- [x] Water: remove baseline discards using the used counter.
- [x] Needle: leave one baseline hand using the used counter.
- [x] Club, Goad, Window, Head: debuff matching suits.
- [x] The Plant (`Plante`): debuff face cards.
- [x] Pillar: debuff cards already played this ante.
- [ ] Verdant Leaf: debuff all cards, then clear the debuffs when a Joker is sold.
- [x] Amber Acorn: turn Jokers face down and shuffle them.
- [ ] Crimson Heart: disable a random Joker at each required hand cycle.
- [x] Wall and Violet Vessel: set their increased score requirements.

### Dealing

- [x] House: opening draw face down.
- [x] Wheel: chance for each drawn card to be face down.
- [ ] Fish: arm/disarm face-down draws at the correct play/discard boundaries.
- [x] Mark: face cards are drawn face down.
- [ ] Serpent: draw only three cards at the required play/discard boundaries.
- [ ] Cerulean Bell: choose a card that must be played.

### Play, discard, and scoring

- [ ] Hook: discard two random held cards after each played hand.
- [ ] Ox: take money when its target hand is played.
- [ ] Arm: lower the played poker hand's level.
- [ ] Psychic: require exactly five cards to be played.
- [ ] Eye: prevent replaying a poker hand type.
- [ ] Mouth: require the same poker hand type throughout the blind.
- [ ] Tooth: lose money for each card played.
- [ ] Flint: reduce scoring chips and mult.

## Integration and validation

- [ ] Route play/discard actions through `Game` and `Blind` rather than the old `GameState` paths.
- [ ] Resolve blind win/loss and payout transitions through the new flow.
- [ ] Run focused boss tests, then the full Rust test suite once the in-progress API migration compiles.
