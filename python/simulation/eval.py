import argparse

import balatro_engine as engine
from simulation.training_evaluation import evaluate_model, load_policy


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate one paired shop/blind agent"
    )
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--boss-dataset",
        help="evaluate saved boss starts from the held-out corpus split",
    )
    parser.add_argument(
        "--boss-abilities",
        action="store_true",
        help="apply actual boss rules when using --boss-dataset",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1_000_000)
    parser.add_argument("--horizon", type=int, default=4096)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--decks", default="Red,Magic,Painted")
    parser.add_argument("--stake", default="White")
    parser.add_argument(
        "--small-blind-only",
        action="store_true",
        help="start inside the first Small Blind and finish on clear or death",
    )
    parser.add_argument(
        "--stop-after-ante",
        type=int,
        default=1,
        help="finish after this ante's boss blind; 0 continues into endless play",
    )
    args = parser.parse_args()
    model = load_policy(args.checkpoint, args.device)
    decks = tuple(getattr(engine.Deck, name.strip()) for name in args.decks.split(","))
    print(
        evaluate_model(
            model,
            args.episodes,
            args.seed,
            args.horizon,
            decks=decks,
            batch_size=args.batch_size,
            stake=getattr(engine.Stake, args.stake),
            stop_after_ante=args.stop_after_ante,
            small_blind_only=args.small_blind_only,
            boss_dataset=args.boss_dataset,
            boss_abilities=args.boss_abilities,
        )
    )


if __name__ == "__main__":
    main()
