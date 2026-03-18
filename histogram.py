import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
 
# ── 1. Generate sample data ────────────────────────────────────────────────
np.random.seed(42)
data = np.concatenate([
    np.random.normal(loc=60,  scale=10, size=200),   # Group A: avg score ~60
    np.random.normal(loc=80,  scale=7,  size=150),   # Group B: avg score ~80
])
data = np.clip(data, 0, 100)   # keep scores in [0, 100]
 
# ── 2. Descriptive statistics ──────────────────────────────────────────────
print("=" * 45)
print("        DATA ANALYSIS SUMMARY")
print("=" * 45)
print(f"  Count       : {len(data)}")
print(f"  Mean        : {np.mean(data):.2f}")
print(f"  Median      : {np.median(data):.2f}")
print(f"  Std Dev     : {np.std(data):.2f}")
print(f"  Min         : {np.min(data):.2f}")
print(f"  Max         : {np.max(data):.2f}")
print(f"  25th pct    : {np.percentile(data, 25):.2f}")
print(f"  75th pct    : {np.percentile(data, 75):.2f}")
print("=" * 45)
 
# ── 3. Plot histogram ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Histogram Analysis of Student Scores", fontsize=15, fontweight="bold")
 
# --- Left: basic histogram ---
ax1 = axes[0]
n, bins, patches = ax1.hist(data, bins=20, color="#4A90D9", edgecolor="white", linewidth=0.6)
 
# colour bars by score range
for patch, left_edge in zip(patches, bins[:-1]):
    if left_edge < 50:
        patch.set_facecolor("#E74C3C")   # red  – below 50
    elif left_edge < 70:
        patch.set_facecolor("#F39C12")   # amber – 50-70
    else:
        patch.set_facecolor("#27AE60")   # green – 70+
 
# mean & median lines
ax1.axvline(np.mean(data),   color="#2C3E50", linestyle="--", linewidth=1.8, label=f"Mean = {np.mean(data):.1f}")
ax1.axvline(np.median(data), color="#8E44AD", linestyle=":",  linewidth=1.8, label=f"Median = {np.median(data):.1f}")
 
ax1.set_xlabel("Score", fontsize=12)
ax1.set_ylabel("Frequency", fontsize=12)
ax1.set_title("Frequency Distribution", fontsize=12)
ax1.legend(fontsize=10)
 
red_patch   = mpatches.Patch(color="#E74C3C", label="Below 50")
amber_patch = mpatches.Patch(color="#F39C12", label="50 – 70")
green_patch = mpatches.Patch(color="#27AE60", label="Above 70")
ax1.legend(handles=[red_patch, amber_patch, green_patch], fontsize=9, loc="upper left")
 
# --- Right: density (KDE) overlay ---
ax2 = axes[1]
ax2.hist(data, bins=20, density=True, color="#4A90D9", alpha=0.5,
         edgecolor="white", linewidth=0.6, label="Histogram (density)")
 
from scipy.stats import gaussian_kde
kde = gaussian_kde(data, bw_method=0.3)
x_range = np.linspace(data.min() - 5, data.max() + 5, 300)
ax2.plot(x_range, kde(x_range), color="#E74C3C", linewidth=2.2, label="KDE curve")
ax2.axvline(np.mean(data), color="#2C3E50", linestyle="--", linewidth=1.5,
            label=f"Mean = {np.mean(data):.1f}")
 
ax2.set_xlabel("Score", fontsize=12)
ax2.set_ylabel("Density", fontsize=12)
ax2.set_title("Density + KDE Overlay", fontsize=12)
ax2.legend(fontsize=9)
 
plt.tight_layout()
plt.savefig("histogram_output.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nChart saved to: histogram_output.png")