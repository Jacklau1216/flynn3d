import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def print_summary(df: pd.DataFrame) -> None:
    n_ep = len(df)
    succ = df["goal_reached"] == 1
    cf = df["collisions"] == 0

    print(f"\n=== Evaluation Summary ({n_ep} episodes) ===")
    print(f"Success Rate:        {succ.mean() * 100:.1f}% ({succ.sum()}/{n_ep})")
    print(f"Mean SPL (all):      {df['SPL'].mean():.4f} ± {df['SPL'].std():.4f}")
    print(f"Mean SPL (success):  {df.loc[succ, 'SPL'].mean():.4f}")
    print(f"Collision-Free Rate: {cf.mean() * 100:.1f}% ({cf.sum()}/{n_ep})")
    print(f"Mean Collisions/ep:  {df['collisions'].mean():.2f} (total: {df['collisions'].sum()})")
    print(f"Mean Steps (all):    {df['steps'].mean():.1f} | (success): {df.loc[succ, 'steps'].mean():.1f}")
    print(f"Mean Return:         {df['return'].mean():.2f} ± {df['return'].std():.2f}")

    if "obstacle_in_line" in df.columns:
        print("\n=== Breakdown by obstacle_in_line ===")
        grp = df.groupby("obstacle_in_line").agg(
            episodes=("episode", "count"),
            success_pct=("goal_reached", lambda s: s.mean() * 100),
            mean_spl=("SPL", "mean"),
            collision_free_pct=("collisions", lambda s: (s == 0).mean() * 100),
            mean_collisions=("collisions", "mean"),
        )
        print(grp.to_string(float_format=lambda x: f"{x:.2f}"))

    failed_ids = df.loc[~succ, "episode"].tolist()
    print(f"\nFailed episodes ({len(failed_ids)}): {failed_ids}\n")


def plot_summary(df: pd.DataFrame, save_path: str | None = None, show: bool = True) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plt.rcParams.update({"font.size": 10})

    succ_mask = df["goal_reached"] == 1
    cf_mask = df["collisions"] == 0

    # 1. SPL Distribution
    ax = axes[0, 0]
    ax.hist(df["SPL"], bins=20, color="#3b82f6", alpha=0.85, edgecolor="white")
    ax.axvline(df["SPL"].mean(), color="#ef4444", ls="--", lw=2, label=f"Mean SPL: {df['SPL'].mean():.3f}")
    if succ_mask.any():
        ax.axvline(
            df.loc[succ_mask, "SPL"].mean(),
            color="#10b981",
            ls=":",
            lw=2,
            label=f"Success SPL: {df.loc[succ_mask, 'SPL'].mean():.3f}",
        )
    ax.set_title(f"SPL Distribution (n={len(df)})")
    ax.set_xlabel("SPL")
    ax.set_ylabel("Episodes")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)

    # 2. Collisions per Episode (Stacked by Outcome)
    ax = axes[0, 1]
    max_c = int(df["collisions"].max())
    bins = np.arange(0, max_c + 2) - 0.5
    ax.hist(
        [df.loc[succ_mask, "collisions"], df.loc[~succ_mask, "collisions"]],
        bins=bins,
        stacked=True,
        color=["#10b981", "#ef4444"],
        label=[f"Reached Goal ({succ_mask.sum()})", f"Failed ({(~succ_mask).sum()})"],
        edgecolor="white",
    )
    ax.set_xticks(range(0, max_c + 1))
    ax.set_title("Collisions per Episode")
    ax.set_xlabel("Collision Count")
    ax.set_ylabel("Episodes")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)

    # 3. Performance by Line-of-Sight (obstacle_in_line)
    ax = axes[1, 0]
    clear = df[~df["obstacle_in_line"]]
    blocked = df[df["obstacle_in_line"]]
    labels = [f"Clear Line\n(n={len(clear)})", f"Obstacle in Line\n(n={len(blocked)})"]
    sr = [clear["goal_reached"].mean() * 100, blocked["goal_reached"].mean() * 100]
    cf = [(clear["collisions"] == 0).mean() * 100, (blocked["collisions"] == 0).mean() * 100]

    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, sr, w, label="Success Rate (%)", color="#3b82f6")
    b2 = ax.bar(x + w / 2, cf, w, label="Collision-Free (%)", color="#10b981")
    ax.set_ylim(0, 115)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Performance by Line-of-Sight")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)

    # 4. Spatial Outcome Map by Goal Position
    ax = axes[1, 1]
    s_cf = succ_mask & cf_mask
    s_col = succ_mask & ~cf_mask
    fail = ~succ_mask

    ax.scatter(df.loc[s_cf, "goal_x"], df.loc[s_cf, "goal_y"], c="#10b981", s=45, label=f"Success, 0 coll ({s_cf.sum()})", alpha=0.85)
    ax.scatter(df.loc[s_col, "goal_x"], df.loc[s_col, "goal_y"], c="#f59e0b", s=50, marker="^", label=f"Success, ≥1 coll ({s_col.sum()})", alpha=0.9)
    ax.scatter(df.loc[fail, "goal_x"], df.loc[fail, "goal_y"], c="#ef4444", s=60, marker="x", lw=2, label=f"Failed ({fail.sum()})")
    ax.set_title("Outcome by Goal Position (goal_x, goal_y)")
    ax.set_xlabel("goal_x")
    ax.set_ylabel("goal_y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved plot to {save_path}")
    if show:
        plt.show()

def show(path):
    df = pd.read_csv(path+'/episode_summary.csv')
    print_summary(df)
    plot_summary(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize fly-gym episode_summary.csv")
    parser.add_argument("csv_path", help="Path to episode_summary.csv")
    parser.add_argument("--save", default=None, help="Optional output PNG path (e.g., results/summary.png)")
    parser.add_argument("--no-show", action="store_true", help="Do not open a plot window (useful for headless runs)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    print_summary(df)
    plot_summary(df, save_path=args.save, show=not args.no_show)
