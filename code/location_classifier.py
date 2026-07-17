import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy.io import loadmat

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE
from sklearn.inspection import permutation_importance


# ============================================================
# 1. LOAD DATASET
# ============================================================

TRAIN_FILE = Path("data/train_data_split_amp.mat")
TEST_FILE = Path("data/test_data_split_amp.mat")


# Folder where all plots will be saved
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load MATLAB files
train = loadmat(TRAIN_FILE)
test = loadmat(TEST_FILE)

# CSI amplitude data
# Shape: number of samples × 52 subcarriers × 192 time points
X_train = train["train_data"]
X_test = test["test_data"]

# Location labels: 0 to 15
y_train = train["train_location_label"].ravel()
y_test = test["test_location_label"].ravel()

print("Training data:", X_train.shape)
print("Testing data :", X_test.shape)
print("Locations    :", np.unique(y_train))


# ============================================================
# 2. EXTRACT 6 FEATURES FROM EACH CSI SAMPLE
# ============================================================

feature_names = [
    "mean",
    "std",
    "min",
    "max",
    "median",
    "energy"
]


def extract_features(X):
    """
    Convert each 52 × 192 CSI sample into 6 global features.

    Features:
    1. Mean    - Average CSI amplitude
    2. STD     - Variation in CSI amplitude
    3. Min     - Minimum CSI amplitude
    4. Max     - Maximum CSI amplitude
    5. Median  - Middle CSI amplitude
    6. Energy  - Mean squared CSI amplitude
    """

    features = []

    for sample in X:

        feature_vector = [
            np.mean(sample),
            np.std(sample),
            np.min(sample),
            np.max(sample),
            np.median(sample),
            np.mean(sample ** 2)
        ]

        features.append(feature_vector)

    return np.array(features)


# Extract features from training and testing samples
X_train_feat = extract_features(X_train)
X_test_feat = extract_features(X_test)

print("\nTraining features:", X_train_feat.shape)
print("Testing features :", X_test_feat.shape)


# ============================================================
# 3. CREATE DATAFRAME FOR VISUALIZATION
# ============================================================

# Create a table containing the 6 features and location label
train_df = pd.DataFrame(
    X_train_feat,
    columns=feature_names
)

train_df["location"] = y_train

print("\nFeature Preview:")
print(train_df.head())


# ============================================================
# 4. FEATURE CORRELATION HEATMAP
# ============================================================

# Shows how strongly the 6 features are related to each other

plt.figure(figsize=(7, 5))

sns.heatmap(
    train_df[feature_names].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_correlation_heatmap.png",
    dpi=300
)

plt.show()


# ============================================================
# 5. FEATURE DISTRIBUTION FOR EACH LOCATION
# ============================================================

# Violin plots show how each feature changes
# across the 16 different locations

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for ax, feature in zip(axes.flatten(), feature_names):

    sns.violinplot(
        data=train_df,
        x="location",
        y=feature,
        hue="location",
        palette="husl",
        legend=False,
        ax=ax
    )

    ax.set_title(feature)
    ax.set_xlabel("Location")
    ax.set_ylabel(feature)

plt.suptitle(
    "Feature Distributions by Location",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_distributions_by_location.png",
    dpi=300
)

plt.show()


# ============================================================
# 6. DEFINE MACHINE LEARNING MODELS
# ============================================================

models = {

    # K-Nearest Neighbors
    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    # Support Vector Machine
    "SVM": make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10)
    ),

    # Random Forest
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}


# Add XGBoost if it is installed
try:

    from xgboost import XGBClassifier

    models["XGBoost"] = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        objective="multi:softmax",
        num_class=16,
        eval_metric="mlogloss",
        random_state=42
    )

except ImportError:

    print("\nXGBoost is not installed.")
    print("Install using: pip install xgboost")


# ============================================================
# 7. TRAIN AND TEST ALL MODELS
# ============================================================

results = {}

for name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)
    print("=" * 50)

    # Train model
    model.fit(X_train_feat, y_train)

    # Predict locations of test samples
    y_pred = model.predict(X_test_feat)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Save results
    results[name] = {
        "model": model,
        "accuracy": accuracy,
        "prediction": y_pred
    }

    print(f"Accuracy: {accuracy:.4f}")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )


# ============================================================
# 8. COMPARE MODEL ACCURACIES
# ============================================================

results_df = pd.DataFrame({

    "model": list(results.keys()),

    "accuracy": [
        results[name]["accuracy"]
        for name in results
    ]
})


plt.figure(figsize=(7, 5))

sns.barplot(
    data=results_df,
    x="model",
    y="accuracy"
)

plt.ylim(0, 1)
plt.title("Location Classification Accuracy")
plt.xlabel("Classifier")
plt.ylabel("Accuracy")


# Display accuracy value above each bar
for i, accuracy in enumerate(results_df["accuracy"]):

    plt.text(
        i,
        accuracy + 0.02,
        f"{accuracy:.3f}",
        ha="center"
    )


plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# 9. FIND THE BEST MODEL
# ============================================================

best_model_name = max(
    results,
    key=lambda name: results[name]["accuracy"]
)

best_model = results[best_model_name]["model"]

best_prediction = results[
    best_model_name
]["prediction"]

best_accuracy = results[
    best_model_name
]["accuracy"]


print("\nBest Model:", best_model_name)
print("Best Accuracy:", best_accuracy)


# ============================================================
# 10. CONFUSION MATRIX OF BEST MODEL
# ============================================================

labels = np.unique(y_test)

cm = confusion_matrix(
    y_test,
    best_prediction,
    labels=labels
)


plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title(
    f"Confusion Matrix - {best_model_name}"
)

plt.xlabel("Predicted Location")
plt.ylabel("True Location")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.show()


# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

# Permutation importance works with any classifier.
#
# Each feature is randomly shuffled.
# If model accuracy decreases a lot after shuffling,
# that feature is considered important.

importance = permutation_importance(
    best_model,
    X_test_feat,
    y_test,
    n_repeats=20,
    random_state=42
)


importance_df = pd.DataFrame({

    "feature": feature_names,

    "importance":
        importance.importances_mean

}).sort_values(
    "importance",
    ascending=False
)


print("\nFeature Importance:")
print(importance_df)


# Plot feature importance

plt.figure(figsize=(7, 5))

sns.barplot(
    data=importance_df,
    x="importance",
    y="feature"
)

plt.title(
    f"Feature Importance - {best_model_name}"
)



plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=300
)

plt.show()


# ============================================================
# 12. t-SNE VISUALIZATION
# ============================================================

# Combine training and testing features
X_all = np.vstack([
    X_train_feat,
    X_test_feat
])

y_all = np.concatenate([
    y_train,
    y_test
])


# Scale features before t-SNE
X_all_scaled = StandardScaler().fit_transform(
    X_all
)


# Convert 6 features into 2 dimensions
# only for visualization

tsne = TSNE(
    n_components=2,
    perplexity=30,
    init="pca",
    learning_rate="auto",
    random_state=42
)

X_tsne = tsne.fit_transform(
    X_all_scaled
)


# Create dataframe for plotting
tsne_df = pd.DataFrame({

    "t-SNE 1": X_tsne[:, 0],

    "t-SNE 2": X_tsne[:, 1],

    "Location": y_all
})


plt.figure(figsize=(10, 8))


# 16 different colors represent
# the 16 different locations

sns.scatterplot(
    data=tsne_df,
    x="t-SNE 1",
    y="t-SNE 2",
    hue="Location",
    palette="tab20",
    s=45,
    alpha=0.85
)


plt.title(
    "t-SNE Visualization of CSI Features"
)

plt.legend(
    title="Location",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "tsne_location_plot.png",
    dpi=300
)

plt.show()


# ============================================================
# 13. FINAL RESULTS
# ============================================================

print("\n" + "=" * 50)
print("FINAL RESULTS")
print("=" * 50)


for name in results:

    print(
        f"{name:15s}: "
        f"{results[name]['accuracy']:.4f}"
    )


print("\nBest Model:", best_model_name)

print(
    f"Best Accuracy: {best_accuracy:.4f}"
)

print(
    "\nAll plots saved in:",
    OUTPUT_DIR
)