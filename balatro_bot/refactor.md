# Planned refactors

Refactor joker events to remove `JokerContext` and let joker update functions borrow `GameState` directly. Adjust joker ownership and dispatch together so updating an individual joker does not overlap with borrowing its containing state, and update the affected callers and handlers consistently.

Introduce `JokerMetadata` with ordered lists of joker positions subscribed to each event, allowing a joker to appear in multiple lists. Refresh these lists when the lineup is added to, removed from, or reordered, and resolve Blueprint/Brainstorm abilities before dispatch so the relevant event list includes the copied abilities in lineup order. Preserve each copy joker's identity and distinguish activating a copied ability from changing the source joker's stored state.

Reorganize the hand scoring function to make its responsibilities, inputs, and execution order easier to follow and integrate with the new blind implementation. Work out the revised design before implementation, preserving existing scoring behavior unless a rule change is explicitly intended.
