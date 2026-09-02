# Summary Table: Correlation (Pearson & DTW) by Ownership, Location, and Quality Rating

Comparison of within-group similarity (Pearson and DTW) for sub-groups: same ownership, same location, or same star rating.

**Ownership (Group A)**  
- Mean Pearson (Census): 0.056 · Mean Pearson (RN min/resident): 0.051  
- Mean DTW (Census): 51.1 · Mean DTW (RN min/resident): 55.9  

**Location (Group B)**  
- Mean Pearson (Census): -0.024 · Mean Pearson (RN min/resident): 0.037  
- Mean DTW (Census): 58.3 · Mean DTW (RN min/resident): 57.9  

**Quality Rating (Group D)**  
- Mean Pearson (Census): -0.007 · Mean Pearson (RN min/resident): 0.019  
- Mean DTW (Census): 57.7 · Mean DTW (RN min/resident): 59.6  

**Note:** Higher Pearson = more correlated (similar) within group. Lower DTW = more similar shape within group (after Z-score).

---

## Conclusion

For Florida PBJ data and the three features (Ownership, Location, Quality Rating), **Ownership** best explains similarity in **Census**: highest within-group Pearson (0.056) and lowest within-group DTW (51.1). For **RN** (nurse minutes per resident), **Ownership** best explains similarity: highest Pearson (0.051) and lowest DTW (55.9). **Conclusion:** Both **Census** and **RN** similarity are driven more by **Ownership** than by Location or Quality Rating.
