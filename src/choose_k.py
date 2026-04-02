import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

def evaluate_k_range(scaled_data, min_k=6, max_k=15, save_dir="outputs"):
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "=" * 55)
    print(f"  PHASE 4: Finding Best K with GMM (testing {min_k} through {max_k})")
    print("=" * 55)
    
    # limit sample size for evaluation to keep execution time reasonable
    n_samples = min(30000, len(scaled_data))
    if n_samples < len(scaled_data):
        rng = np.random.default_rng(42)
        idx = rng.choice(len(scaled_data), size=n_samples, replace=False)
        test_data = scaled_data[idx]
    else:
        test_data = scaled_data
    
    k_values = list(range(min_k, max_k + 1))
    bic_scores = []
    aic_scores = []
    
    # header for the results table
    print(f"  {'K':>4}  {'BIC':>14}  {'AIC':>14}")
    print(f"  {'---':>4}  {'-'*14}  {'-'*14}")
    
    for k in k_values:
        # fit GMM with this K
        model = GaussianMixture(n_components=k, covariance_type='diag', n_init=3, random_state=42)
        model.fit(test_data)
        
        # record the metrics
        b_score = model.bic(test_data)
        a_score = model.aic(test_data)
        
        bic_scores.append(b_score)
        aic_scores.append(a_score)
        
        print(f"  {k:>4}  {b_score:>14,.1f}  {a_score:>14,.1f}")
    
    # we want to minimize BIC (Bayesian Information Criterion)
    best_idx = int(np.argmin(bic_scores))
    best_k = k_values[best_idx]
    print(f"\n  >> Recommended K = {best_k}  (lowest BIC)")
    
    # ---- make the plot ----
    _make_bic_plot(k_values, bic_scores, aic_scores, best_k, save_dir)
    
    print("=" * 55 + "\n")
    return best_k


def _make_bic_plot(k_vals, bic_scores, aic_scores, best_k, save_dir):
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # dark background
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")
    
    red = "#e94560"
    cyan = "#53d8fb"

    ax.plot(k_vals, bic_scores, color=red, linewidth=1.8,
            marker="o", markersize=6, label="BIC Score")
    ax.plot(k_vals, aic_scores, color=cyan, linewidth=1.8,
            marker="s", markersize=6, linestyle="--", label="AIC Score")
    
    ax.set_xlabel("Number of Clusters (K)", color="white", fontsize=12)
    ax.set_ylabel("Information Criterion Score (Lower is Better)", color="white", fontsize=12)
    ax.tick_params(axis="both", colors="white")
    
    # clean up the spines
    ax.spines["bottom"].set_color("#444")
    ax.spines["left"].set_color("#444")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    
    # mark the best K 
    ax.axvline(x=best_k, color="#f5a623", linestyle=":",
               linewidth=1.5, label=f"Best K = {best_k}")
    
    ax.legend(facecolor="#1a1a2e", labelcolor="white", framealpha=0.8,
              loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    
    plt.title("GMM Selection: BIC and AIC Scores",
              color="white", fontsize=15, pad=14, fontweight="bold")
    plt.tight_layout()
    
    output_path = os.path.join(save_dir, "bic_aic_chart.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Plot saved to {output_path}")
