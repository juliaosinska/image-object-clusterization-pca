# Image Object Clusterization with PCA

A small Python desktop app (Tkinter) that describes objects (buttons) with geometric and texture descriptors, reduces the chosen descriptors to two principal components (PCA), shows the objects in the PCA space and groups them with K-means. The real categories are used only after the clustering, to check whether the groups correspond to them.

Repository: [juliaosinska/image-object-clusterization-pca](https://github.com/juliaosinska/image-object-clusterization-pca)

## Dataset

The same dataset as in task 7:

- 2 photos of buttons on a white background, **48 objects** in total, 2 categories: **smooth** (35) and **textured** (13)
- *textured* = relief or surface structure; marbling, color patterns and reflections count as *smooth*
- categories are given in `dataset/labels.csv` (`file, row, col, category`), masks are computed in the program

## Features

- Load a dataset folder (images + `labels.csv`), compute the masks and extract the objects (as in task 7)
- **11 descriptors**: area, perimeter, width, height, aspect ratio, rectangularity, circularity, contrast, homogeneity and the new **energy** and **correlation**
- **Choice of the descriptors** used in PCA (checkboxes, at least 3)
- **PCA** to two components, with the explained variance and the loadings (weight of every descriptor)
- **K-means** on PC1 and PC2 with adjustable K, centroids, cluster x category table and Adjusted Rand Index (ARI)
- **Tables**: input features and PCA results (id, file, category, PC1, PC2, cluster), sortable, export to CSV
- **Views**: images with masks, example objects, PCA plot with the real categories, K-means result, variance and loadings, comparison of feature sets
<img width="1396" height="1382" alt="image" src="https://github.com/user-attachments/assets/1269d0d2-392d-4f08-97f6-143affbfd8a2" />

## Methods

| Step | Formula / rule | Implementation |
|---|---|---|
| Energy | `√(Σ P(i, j)²)` | `texture_descriptors` |
| Correlation | `Σ P(i, j)(i − μᵢ)(j − μⱼ) / (σᵢσⱼ)` | `texture_descriptors` |
| Validation | at least 3 descriptors, only descriptor columns (no id, file, category, cluster), no NaN / infinite values, no constant columns | `prepare_features` |
| Standardization | `z = (x − μ) / σ` for every descriptor | `prepare_features` |
| PCA | `PCA(n_components=2)` on the standardized data | `perform_pca` |
| Scores | PC1, PC2 = standardized descriptors multiplied by the loadings | `perform_pca` |
| Explained variance | `explained_variance_ratio_` | `perform_pca` |
| Results table | id, file, category, PC1, PC2 | `build_pca_table` |
| K-means | `KMeans(n_clusters=K, n_init=10)` on PC1 and PC2 | `run_kmeans` |
| Comparison | cluster x category table, ARI (after the clustering) | `run_kmeans` |

The remaining descriptors and the GLCM are the same as in task 7.

Details and decisions:

- **Categories** are passed neither to PCA nor to K-means; they are only added to the results table and used for the comparison.
- **Loadings** show what the components mean: a weight far from 0 = an important descriptor. The sign of a whole component is arbitrary.
- **ARI** measures the agreement of the clusters with the categories corrected for chance: 1 = perfect, 0 = random. The share of objects in a cluster dominated by their category is also shown, but with unequal categories (35 / 13) one group for everything already gives 73 %, and this share does not penalize splitting the data into many clusters.
- **Correlation** of a uniform surface (σ = 0) is set to 0, because NaN values are not allowed in PCA.

## Project structure

- `gui.py`: Tkinter GUI, views and tables
- `pca_analysis.py`: `prepare_features`, `perform_pca`, `build_pca_table`
- `clustering.py`: `run_kmeans` in the PCA space
- `texture.py`: `glcm`, `texture_descriptors` (energy and correlation added)
- `features.py`: `build_feature_table`
- `dataset.py`: loading the images, masks and categories
- `geometry.py`, `objects_analysis.py`, `mask_preparation.py`, `image_segmentation.py`, `morphology.py`, `background_removal.py`: reused from the previous tasks
- `dataset/`: images and `labels.csv`

## Requirements and running

Python 3 with NumPy, Pillow, matplotlib, pandas and scikit-learn (Tkinter is included with the standard Windows installer):

```powershell
py -m pip install numpy Pillow matplotlib pandas scikit-learn
py gui.py
```

Click *Process dataset*, choose the descriptors, K and the view. Defaults: area, circularity, contrast and homogeneity, K = 2, fixed threshold 250, cleaning SE 3.

## Notes

- AI usage:
    - GUI implementation (`gui.py` file),
    - explanations and code review for logic behind PCA and two new texture descriptors; the code was written by me,
    - functions reused from previous tasks that were written with the help of an LLM are marked in the code.

- Observations:
    - **Feature sets** (K = 2):

      | Descriptors | PC1 | PC2 | PC1 + PC2 | ARI |
      |---|---|---|---|---|
      | default 4 (area, circularity, contrast, homogeneity) | 49.1 % | 26.3 % | 75.4 % | 0.336 |
      | geometry (5, without width and height) | 41.2 % | 40.2 % | 81.4 % | 0.019 |
      | texture (4) | 71.4 % | 22.7 % | **94.1 %** | 0.327 |
      | 8 descriptors listed in the task | 37.4 % | 26.1 % | 63.5 % | **0.366** |
      | all 11 | 37.9 % | 26.4 % | 64.3 % | 0.005 |
      <img width="1400" height="1381" alt="image" src="https://github.com/user-attachments/assets/610bac73-f12e-4112-9a16-60c5da94b346" />

    - **High variance does not mean a good separation**: geometry keeps 81 % of the variance, but its clusters are unrelated to the categories. PCA looks for the largest variability and does not know the categories.

    - **More descriptors are not always better**: area, perimeter, width and height are almost the same information (correlations of at least 0.98). With all 11 descriptors they dominate PC1, so K-means groups the buttons by size. The texture moves to PC2.
    <img width="1401" height="1376" alt="image" src="https://github.com/user-attachments/assets/831061ba-affb-4c29-b683-1484de26a80a" />

    - **Meaning of the components** (default 4): PC1 is texture (contrast 0.70, homogeneity −0.69), PC2 is size and shape (area 0.71, circularity −0.70).
    <img width="1398" height="1380" alt="image" src="https://github.com/user-attachments/assets/28f462dd-eb1f-4b8d-b0bc-cc363f611def" />

    - **Effect of K** (default 4): the agreement is the best for K = 2 (ARI 0.336) and drops for K = 3 (0.116) and K = 4 (0.189), because the larger group is split mainly by size (K = 3: mean area ≈ 5100 vs 8800 px) and for K = 4 also by smaller differences in texture.
    <img width="1402" height="1392" alt="image" src="https://github.com/user-attachments/assets/a8de6967-4b68-4815-bcbe-55c6e4a6afdd" />

- Answers to the questions:
    - *What percentage of the total variance do the two components explain?* 75.4 % for the default descriptors (PC1 49.1 %, PC2 26.3 %), from 63.5 % to 94.1 % for the tested sets.
    - *Are objects of the same category close to each other in the PCA plot?* Partly. The categories are shifted along PC1 (mean −0.49 for smooth, 1.32 for textured), but they overlap: the nearest neighbour belongs to the same category for 27 of 35 smooth and only 7 of 13 textured buttons.
    <img width="1394" height="1389" alt="image" src="https://github.com/user-attachments/assets/5041bb30-2c74-454f-b8a8-e3acbba6f2e2" />

    - *Do the K-means clusters correspond to the real categories?* Partly. For the default set the clusters contain 32 smooth + 6 textured and 3 smooth + 7 textured buttons (39 of 48 = 81 %, baseline 73 %, ARI 0.336).
    <img width="1400" height="1391" alt="image" src="https://github.com/user-attachments/assets/52656f56-1dfa-4b2d-a913-80b1082253db" />

    - *Did the reduction of the dimensions make the interpretation easier?* Yes for the visualization: many descriptors can be shown in one plot and the loadings tell what the axes mean. It did not clearly improve the clustering: for the default set the clusters are identical to those found in task 7 on contrast and homogeneity, and K-means on all standardized descriptors without PCA gives similar ARI values (0.336 vs 0.336 for the default set, 0.300 vs 0.366 for the 8 descriptors, which is a small difference for 48 objects).
