import numpy as np 
import pandas as pd
from scipy.stats import norm
from collections import defaultdict

# Utility functions
def stem_data(data):
    stems = defaultdict(list)

    for elt in data:
        rounded = round(elt, 1)
        units = int(rounded)
        decs = round((rounded - units) * 10)
        stems[units].append(decs)

    for key in stems:
        stems[key].sort()

    return {key: stems[key] for key in sorted(stems.keys())}


def stem_graphic(data, ax):

    stems = stem_data(data)
    ax.axis('off')
    
    y_pos = 0.8 
    line_height = 0.08

    ax.text(.3, y_pos, "Stem", fontsize=14, color='green', weight='bold', ha='right')
    ax.text(0.35, y_pos, "Leaf", fontsize=14, color='green', weight='bold', ha='left')

    ax.axvline(x=0.32, ymin=0.2, ymax=0.8, color="red", linewidth=1.5)

    y_pos -= line_height
    for stem in stems.keys():
        leaves = " ".join(map(str, stems[stem]))

        ax.text(.3, y_pos, str(stem), fontsize=12, ha="right")
        ax.text(.35, y_pos, str(leaves), fontsize=12, ha='left')

        y_pos -= line_height

    ax.text(.08, 0.1, f"Key: 6 | 2 = 6.2", fontsize=10, style='italic', color='blue')
    ax.text(.08, .02, f"Range: {min(data)} - {max(data)}", fontsize=10,  color='black')
    ax.set_title(f"Stem-and-Leaf Plot [{data.name.capitalize()}]", fontsize=16, weight='bold', pad=20)

    return ax

def qq_data(data):
    n = len(data)
    ranked = sorted(data)
    prob = [i/(n+1) for i in range(1, n+1)]
    quantile = norm.ppf(prob)
    return pd.DataFrame({'sorted':ranked, 'quantile':quantile})

def linearReg(predictor, response):     
    mean_x = np.mean(predictor)
    mean_y = np.mean(response)
    m = (
        sum((x - mean_x ) * (y - mean_y) for x, y in zip(predictor, response)) 
        /
        sum((x - mean_x) **2 for x in predictor) 
    )
    b = mean_y - m * mean_x
    fitted =  b + m * predictor
    return fitted, b, m 