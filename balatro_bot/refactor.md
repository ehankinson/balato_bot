# Joker overhaul

`core/game.rs` owns the `Game` orchestrator, actions, decision points, and phase
transitions. `core/game_state.rs` owns `GameState` and its existing state-mutating
methods, counters, poker-table data, and state tests.

`balatro_engine/src/core/joker_events.rs` is the ability hub for all 150 Joker
kinds. `execute_joker(kind, state, event, game, rng)` checks activation conditions,
updates that instance's ability state, and returns one `JokerAction`. Played-card
effects contain a live `&mut Card`; Hiker adds its permanent chips directly there
and returns `None`. Held-card effects borrow `&Card`. The read-only
`Jokers::execute_played_retrigger` and `execute_held_retrigger` functions live in
the same hub and return extra activation counts directly. The file also owns
passive-rule contributions and the policy for copying non-scoring events. It contains no borrowed mutable GameState or generic effect accumulator.

`joker_types.rs` owns `JokerEvent`, the event information structs, `JokerGameInfo`,
`JokerAction`, and instance state. `JokerGameInfo` is an immutable snapshot rebuilt
before each action-producing activation, so later Jokers see changes made by
earlier actions. Retrigger checks need neither this snapshot nor RNG. Other
abilities receive RNG explicitly and consume it only when required.

The old TriggerEvent/UpdateEvent split, JokerContext, update masks, operation
vectors, scoring/economy/retrigger result wrappers, and generic scoring payloads
have been removed. Shared definitions retain base price, rarity, scoring phases,
and copy direction. All ability conditions live in the hub rather than in a
second subscription or condition table.

`GameState::emit_joker_event` handles non-scoring dispatch. It preserves lineup
order, excludes newly appended Jokers from the current activation boundary, and
adjusts the cursor after removal. `GameState::apply_joker_action` applies domain
changes such as money, card creation/destruction, editions, tags, and removals.
The scoring accumulator applies scoring actions immediately. Compound outcomes
use named action variants; an activation still returns one action, not a vector.

`Jokers` owns the ordered lineup, total slot capacity, and native scoring groups.
Adding/removing/reordering refreshes groups. Inserting a Negative adds a slot;
removing one removes that slot. Antimatter uses the explicit add-slot operation.
The collection exposes immutable entries and generic ownership/property
operations; it contains no Joker-specific ability conditions.

`prepare_for_scoring()` produces a temporary copy-expanded execution plan.
Blueprint followed by Smiley Face turns a native `[1]` into `[1, 1]`. The native
lineup and groups stay unchanged. Stored growth updates only the native Joker;
copies read the resulting state. Each source keeps its own edition and rarity.
Baseball Card has a `JokerScored` group so it multiplies after each eligible
Uncommon Joker, preserving intervening additive effects.

Cached `joker_modifiers` belong to GameState. Acquisition, removal, debuffs,
sticker expiry, free-reroll consumption, and changing passive state refresh the
cache. Flags combine with OR, probability multipliers multiply, and hand-size,
hand/discard bonuses, credit limits, and free rerolls add. Copy abilities do not
contribute passive rules. Pareidolia changes effective face status without
rewriting printed rank.

Erosion stores its absolute deck-deficit bonus on acquisition and deck changes;
after-hand scoring reads that cache. Hologram grows per newly added owned card.
Drawing/discarding does not change owned deck size. Acquisition also initializes
changing targets and counters whose values depend on the current run.

Loyalty and Seltzer store per-instance hand counters, but their per-hand updates
are currently paused along with the removed completion event. Castle and
Yorick score their stored values once in the after-hand phase. Gift Card grows
owned Joker and consumable sell bonuses; Perkeo preserves the copied consumable's
bonus. Prices are derived from shared base price, edition and the current shop
discount; owned sell-value growth is separate.

Card properties currently remain packed into u16. Scoring reads and updates
cards by that packed ID. Lookup prefers drawn cards, then the first matching
deck slot; it cannot distinguish multiple drawn cards with the same ID and
different permanent bonuses or transient state. The rest of the existing
runtime still uses `HandCard` where it already needs deck slots. Expanding
the packed ID to include chips is deferred to a separate change.

`GameState::deal_cards()` fills zero slots in its own `[u16; 32]` hand. It counts
occupied slots, caps draws at the remaining array capacity, and leaves retained
cards at their original indices. Only a deal into an empty hand sorts the cards.
New draws receive the boss draw effects; retained cards only refresh debuffs.
Cerulean Bell chooses an occupied original hand position. The older play/discard
paths still need to be migrated from their separate `Vec<HandCard>` arguments.

`analyze_poker_hand(selected_mask, hand, modifiers)` takes 32 packed hand slots
and returns a scoring mask in those original positions. `ScoringCardGroups`
partitions occupied positions into four disjoint u32 masks; empty positions
belong to no group. Selecting zero cards, more than five cards, or an empty
position is an invariant violation.

`score_hand` uses the mutable packed `[u16; 32]` hand directly, with no entries
array or conversion in `better_blind`. Hand positions stay fixed. Its entry point runs
four named phases: before play, played cards, held cards, and Joker scoring.
Each phase uses the prepared Joker groups, including temporary copy targets.
The last phase preserves ability/edition/Baseball ordering per source Joker.
Both held groups are visited because Joker effects can score non-Steel cards.
`score_played_cards` and `score_held_cards` each calculate retriggers, apply the
card's own effect, then execute effect Jokers in lineup order for each activation.
Each takes the relevant u32 card mask and ordered retrigger/effect Joker slices.
The four activation paths are explicit:

- `Jokers::execute_played_retrigger(index, info)` reads the card, original position,
  scoring mask, remaining hands, and cached modifiers; it returns a u8 count.
- `Jokers::execute_held_retrigger(index, card)` reads the held card and returns a u8 count.
- `execute_played_card_joker` prepares the live mutable card and dispatches its effect.
- `execute_held_card_joker` prepares a read-only held-card event and dispatches its effect.

The `played`/`retrigger` switches and generic `execute_card_joker` were removed.
Retrigger checks cannot mutate Jokers or cards, do not rebuild game information,
and do not synchronize packed IDs. Their counts are local to the current scoring
pass. The `PlayedRetrigger`/`HeldRetrigger` event variants and `Retrigger` action
were removed; the scoring-group phase tags remain. All card indices and masks
still refer to the original hand positions.
Joker lists retain repeated indices for Blueprint/Brainstorm copies.
Money and Tarot actions use the card-effect loops: Golden Ticket and 8 Ball repeat
with played-card retriggers, and Reserved Parking repeats with held retriggers.
To Do List remains a before-play ability and checks the poker hand once.
`ScoreResult` contains only hand type, chips, and mult. `total()` computes the
rounded product without storing another score field. The caller owns its
`ScoringCardGroups` and passes a mutable reference to `score_hand`; groups are
refreshed after before-play effects and before returning. They are not stored
in the score result. The final Joker/edition ordering is unchanged.
After applying final score modifiers, `score_hand` records the play and returns.
`better_blind` then only consumes the played slots and adds the score.

Card masks, scoring events, and card-targeting actions use original positions
throughout. DNA, Sixth Sense, Midas, and Vampire act on `hand[card_index]`
directly. Before-play and after-hand events also receive a debuffed-position
mask because packed IDs do not encode debuff status. There are no compact
played/held card snapshots or event-local index translations.
Property changes update the packed hand ID and the deck lookup together.

Played-card effects build game facts before borrowing the live card. They borrow
deck, Jokers, and RNG separately and execute the rule inside
`Deck::update_card_from_id`. The event borrows the original hand while a single
local card ID receives any packed-ID update; that ID is written back to the
same hand position after the card borrow ends. Hiker edits the actual card.
Held-card effects read the card directly without an ID update. Money and
generation actions are applied after the event borrow ends. Intrinsic played-card scoring
copies its numeric values/flags before changing RNG or money, rather than
cloning the card.

Chips, additive mult, multiplier state, permanent chip bonuses, scoring actions,
and final hand scores use f64. Trigger counts, indices, money, timers, and
probabilities retain their existing types. Final score rounding is unchanged.
Observation reads kind and state without executing abilities or consuming RNG.

`GameState::poker_table` is the single mutable table for hand type, priority,
chips, mult, level, and times played. Its fixed 12 rows are initialized by
`new_poker_table()` for each game and indexed by `hand as usize - 1`. Scoring,
hand-level changes, boss checks, Jokers, and observation read that table. The
single `update_hand_level(hand, amount)` method applies positive or negative
level changes using `HAND_UPGRADES[hand as usize - 1]`. Chips and mult change
only for the levels actually applied, with level 1 as the minimum. Planets,
The Arm, Orbital, Black Hole, and Joker upgrades all use this method. The
separate score vector, base-score constant, persistent play-count array, and
hand-list constant have been removed. Joker event facts carry a read-only copy
of the current table for that activation. Schema v1 retains
its existing public hand IDs and observation row order independently of those
internal indices. The obsolete discard-probability calculator and its bindings,
tests, fixtures, and benchmark have been removed.

## Validation and remaining work

On this macOS environment, Python-feature test execution needs
`DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/Caskroom/miniconda/base/lib` because
PyO3 links the installed Python 3.13 shared library. No repository linker or
Python configuration was changed for that environment requirement.

The catalogue test exercises all 150 kinds through their declared phases,
passive rules, or copy direction; Loyalty is seeded at its scoring threshold
while hand-completion progression is paused. Focused tests cover conditions, seeded chance
rolls, copy growth, compound actions, native activation boundaries, expiry,
payout order, sales, pack generation, Erosion caching, free rerolls, and drawn
cards whose IDs also match undrawn cards. They do not establish exact occurrence
identity among multiple drawn cards with the same packed ID.

Mask-scoring regressions cover sparse positions and bit 31, duplicate packed
IDs, empty/oversized selections, partitioning occupied slots, non-Steel held
effects, debuffed retriggers, edition ordering, and fractional/large f64 chips.

The dedicated `better_blind.rs` shell still needs its broader blind lifecycle
work: transition/payout handling, discard actions, and complete boss adjudication.
Its hand execution now uses mask-based detection and shared scoring, records
the play, and clears played positions without compacting the array.
Its separate lifecycle state and Hook discard/event integration still need
work before replacing the existing runtime blind. The planned u32 packed-card
encoding is a separate change.

The hand-completion event and its handlers were removed for the step-by-step
scoring rework. Seltzer/Ice Cream decay, Loyalty progression, and per-hand growth
or resets for Ride the Bus, Runner, Square Joker, Green, Spare Trousers, and
Obelisk are currently inactive. Their scoring rules and other event rules remain.
