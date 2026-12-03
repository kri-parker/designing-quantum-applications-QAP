"""Analysis: rank the final QAOA samples of the QAP.

Decodes every sampled bitstring of the final sampling into an assignment,
ranks the valid ones by cost, and prints them with the share of invalid
samples. Plots of a run are made by plot_history.py.
"""

import numpy as np
from encoding import bits_from_key, decode_ans, total_cost


def rank_ans(data: dict) -> tuple[list[dict], float]:
    """Decode the counts and rank the valid assignments.

    Args:
        data: Results from ``execution.run``.

    Returns:
        (ranked, p_invalid). ``ranked`` holds one record per distinct
        assignment, sorted by cost and then by sampling probability.
        ``p_invalid`` is the probability of a bitstring that is not a valid
        assignment.
    """
    dist = np.array(data["dists"])
    flow = np.array(data["flows"])
    encoding = data.get("encoding", "onehot")  # older files are all one-hot
    shots = sum(data["counts"].values())
    ranked, p_invalid = [], 0.0
    for key, n in data["counts"].items():
        bits = bits_from_key(key)
        assignment = decode_ans(bits, len(dist), encoding)
        if assignment is None:
            p_invalid += n / shots
        else:
            ranked.append(
                {
                    "bits": bits,
                    "assignment": assignment,
                    "probability": n / shots,
                    "cost": total_cost(assignment, dist, flow),
                }
            )
    ranked.sort(key=lambda r: (r["cost"], -r["probability"]))
    return ranked, p_invalid


def print_ranking(
    data: dict, ranked: list[dict], p_invalid: float, top: int
) -> None:
    """Print the run summary and the cheapest ``top`` assignments.

    Args:
        data: Results from ``execution.run``.
        ranked: Records from ``rank_ans``.
        p_invalid: Probability of an invalid sample.
        top: Number of rows to print.
    """
    print(
        f"\n{len(data['flows'])} facilities, {data.get('encoding', 'onehot')} "
        f"encoding, {data['backend']}, {data['shots']} shots"
    )
    print(f"Invalid samples: {p_invalid:.2%}")
    print(f"Distinct valid assignments sampled: {len(ranked)}\n")
    if not ranked:
        print("No valid assignment was sampled.")
        print("Try more --shots, --starts or --reps.")
        return
    # assignment[i] is the location of facility i.
    print(f"{'rank':>4}  {'cost':>7}  {'prob':>7}  assignment")
    for k, r in enumerate(ranked[:top], start=1):
        print(
            f"{k:>4}  {r['cost']:>7.2f}  {r['probability']:>7.2%}  "
            f"{r['assignment']}"
        )
    if len(ranked) > top:
        print(f"... {len(ranked) - top} more (use --top to show more)")


def analyze(data: dict, top: int = 10) -> None:
    """Rank the final samples and print the table.

    Args:
        data: Results from ``execution.run``.
        top: Number of rows to print.
    """
    ranked, p_invalid = rank_ans(data)
    print_ranking(data, ranked, p_invalid, top)
