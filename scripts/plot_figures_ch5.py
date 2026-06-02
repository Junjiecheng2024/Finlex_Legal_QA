#!/usr/bin/env python3
import matplotlib.pyplot as plt
import numpy as np
import os

# Set output directory
OUTPUT_DIR = 'outputs/figures/'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# Figure 5-1: Overall Metrics
# ---------------------------------------------------------
systems_1 = [
    'Base', 'Base + RAG', 'LawInstruct-SFT', 
    'LawInstruct + Finlex', 'Finlex 5k', 'Finlex 20k', 
    'Finlex 20k + RAG', 'RAG-SFT + RAG'
]
item_pass_rate = [0.0121, 0.4323, 0.0040, 0.0323, 0.0162, 0.0202, 0.2606, 0.2687]
partial_or_better = [0.0909, 0.7253, 0.1010, 0.2505, 0.1859, 0.2545, 0.7798, 0.7434]

x = np.arange(len(systems_1))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, item_pass_rate, width, label='Item Pass Rate', color='skyblue')
rects2 = ax.bar(x + width/2, partial_or_better, width, label='Partial or Better', color='steelblue')

ax.set_ylabel('Score')
ax.set_title('Figure 5-1: Overall Automated Metrics across Systems')
ax.set_xticks(x)
ax.set_xticklabels(systems_1, rotation=45, ha='right')
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'figure_5_1_overall_metrics.png'))
plt.close()

# ---------------------------------------------------------
# Figure 5-2: Pass Rate By Question Type
# ---------------------------------------------------------
systems_2 = ['Base', 'Base + RAG', 'Finlex 20k', 'Finlex 20k + RAG', 'RAG-SFT + RAG']
q_types = ['fact_def', 'statute_loc', 'grounded_ans', 'scenario_app', 'temporal_sens']

# Data transposed to plot clustered bars by question type
data = {
    'Base': [0.0000, 0.0000, 0.0404, 0.0000, 0.0202],
    'Base + RAG': [0.4141, 0.8788, 0.3535, 0.2626, 0.2525],
    'Finlex 20k': [0.0000, 0.0000, 0.0303, 0.0000, 0.0707],
    'Finlex 20k + RAG': [0.1212, 0.7374, 0.1414, 0.1111, 0.1919],
    'RAG-SFT + RAG': [0.0808, 0.8889, 0.1313, 0.1313, 0.1111]
}

x = np.arange(len(q_types))
width = 0.15
multiplier = 0

fig, ax = plt.subplots(figsize=(10, 6))

for attribute, measurement in data.items():
    offset = width * multiplier
    rects = ax.bar(x + offset, measurement, width, label=attribute)
    multiplier += 1

ax.set_ylabel('Item Pass Rate')
ax.set_title('Figure 5-2: Pass Rate by Question Type')
ax.set_xticks(x + width*2)
ax.set_xticklabels(q_types)
ax.legend(loc='upper right')
ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'figure_5_2_pass_rate_by_type.png'))
plt.close()


# ---------------------------------------------------------
# Figure 5-3: Manual Audit Best System Distribution
# ---------------------------------------------------------
systems_3 = ['Base + RAG', 'Finlex 20k + RAG', 'RAG-SFT + RAG']
counts = [12, 18, 12]

fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#FF9999', '#66B2FF', '#99FF99']

# Horizontal bar chart
y_pos = np.arange(len(systems_3))
ax.barh(y_pos, counts, color=colors, edgecolor='black', zorder=3)

# Annotate values
for i, v in enumerate(counts):
    ax.text(v + 0.5, i, str(v), color='black', va='center', fontweight='bold')

ax.set_xlabel('Number of \'Best\' Votes by Human Evaluator')
ax.set_title('Figure 5-3: Human Audit - Best System Distribution')
ax.set_yticks(y_pos)
ax.set_yticklabels(systems_3)
ax.invert_yaxis() # Highest count top
ax.grid(axis='x', linestyle='--', alpha=0.7, zorder=0)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'figure_5_3_manual_audit_best.png'))
plt.close()

print('All figures generated successfully at:', OUTPUT_DIR)
