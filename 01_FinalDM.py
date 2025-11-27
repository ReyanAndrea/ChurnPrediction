"""
FINAL PRAKTIKUM DATA MINING - KELAS B
KELOMPOK: 01

ANGGOTA KELOMPOK: 
Reyan Andrea (2208107010014)
Elsa Mardhatillah Hariska (2108107010048)	
Muhammad Al-Hadziq Tarmizi (2108107010022)	
Putri Sakinatul Maulida (2108107010062)	
Muhammad Fhonna Fhalevi (2008107010085)

METODE KLASIFIKASI: K-Nearest Neighbors (KNN)

Dataset: Bank Customer Churn Dataset
Source: https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset
"""

# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Preprocessing
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

# Classification (KNN)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, 
                              recall_score, f1_score, classification_report, 
                              ConfusionMatrixDisplay)

# Clustering
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import cdist

# Setting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("Library berhasil di impor!")

# 2. LOAD DATASET

print("\nLOADING DATASET...")

# Load dataset
df = pd.read_csv('Bank_Customer_Churn_Prediction.csv')

print(f"Dataset Shape: {df.shape}")
print(f"Total Rows: {df.shape[0]:,}")
print(f"Total Columns: {df.shape[1]}")
print("\n Dataset loaded successfully!")

# 3. EXPLORATORY DATA ANALYSIS (EDA)

print("EXPLORATORY DATA ANALYSIS (EDA)")

# 3.1 Dataset Info
print("\n--- Dataset Info ---")
print(df.info())

# 3.2 First few rows
print("\n--- First 5 Rows ---")
print(df.head())

# 3.3 Statistical Summary
print("\n--- Statistical Summary ---")
print(df.describe())

# 3.4 Check Missing Values
print("\n--- Missing Values ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing_Count': missing,
    'Percentage': missing_pct
})
print(missing_df[missing_df['Missing_Count'] > 0])

if missing.sum() == 0:
    print("No missing values found!")

# 3.5 Check Duplicates
duplicates = df.duplicated().sum()
print(f"\n--- Duplicate Rows: {duplicates} ---")

# 3.6 Check Target Variable Distribution
print("\n--- Target Variable Distribution ---")
if 'churn' in df.columns:
    target_col = 'churn'
elif 'Churn' in df.columns:
    target_col = 'Churn'
else:
    # Cari kolom yang kemungkinan target
    target_col = df.columns[-1]

print(df[target_col].value_counts())
print("\nPercentage:")
print(df[target_col].value_counts(normalize=True) * 100)

# 4. DATA VISUALIZATION

print("DATA VISUALIZATION")

# 4.1 Target Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Count Plot
df[target_col].value_counts().plot(kind='bar', ax=axes[0], color=['#2ecc71', '#e74c3c'])
axes[0].set_title('Distribution of Target Variable (Churn)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Churn', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
axes[0].tick_params(rotation=0)

# Pie Chart
df[target_col].value_counts().plot(kind='pie', ax=axes[1], autopct='%1.1f%%', 
                                    colors=['#2ecc71', '#e74c3c'], startangle=90)
axes[1].set_title('Churn Proportion', fontsize=14, fontweight='bold')
axes[1].set_ylabel('')

plt.tight_layout()
plt.show()

# 4.2 Correlation Matrix
print("\n--- Correlation Matrix ---")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

plt.figure(figsize=(12, 8))
correlation = df[numeric_cols].corr()
sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1)
plt.title('Correlation Matrix of Numerical Features', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# 4.3 Distribution of Numerical Features
print("\n--- Distribution of Numerical Features ---")
fig, axes = plt.subplots(3, 3, figsize=(18, 12))
axes = axes.ravel()

for idx, col in enumerate(numeric_cols[:9]):
    axes[idx].hist(df[col], bins=30, edgecolor='black', alpha=0.7)
    axes[idx].set_title(f'Distribution of {col}', fontweight='bold')
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel('Frequency')

plt.tight_layout()
plt.show()

# 4.4 Boxplot for Outlier Detection
print("\n--- Boxplot for Outlier Detection ---")
fig, axes = plt.subplots(3, 3, figsize=(18, 12))
axes = axes.ravel()

for idx, col in enumerate(numeric_cols[:9]):
    axes[idx].boxplot(df[col].dropna())
    axes[idx].set_title(f'Boxplot of {col}', fontweight='bold')
    axes[idx].set_ylabel(col)

plt.tight_layout()
plt.show()

# 5. DATA PREPROCESSING

print("🔧 DATA PREPROCESSING")

# Buat copy dataframe
df_processed = df.copy()

# 5.1 Handle Missing Values
print("\n--- Step 1: Handle Missing Values ---")
if df_processed.isnull().sum().sum() > 0:
    # Untuk numerical: isi dengan median
    num_cols = df_processed.select_dtypes(include=[np.number]).columns
    imputer_num = SimpleImputer(strategy='median')
    df_processed[num_cols] = imputer_num.fit_transform(df_processed[num_cols])
    
    # Untuk categorical: isi dengan modus
    cat_cols = df_processed.select_dtypes(include=['object']).columns
    imputer_cat = SimpleImputer(strategy='most_frequent')
    df_processed[cat_cols] = imputer_cat.fit_transform(df_processed[cat_cols])
    
    print("Missing values handled!")
else:
    print("No missing values to handle!")

# 5.2 Remove Duplicates
print("\n--- Step 2: Remove Duplicates ---")
before_dup = len(df_processed)
df_processed = df_processed.drop_duplicates()
after_dup = len(df_processed)
print(f"Rows removed: {before_dup - after_dup}")
print(f"Duplicates removed! New shape: {df_processed.shape}")

# 5.3 Remove Unnecessary Columns
print("\n--- Step 3: Remove Unnecessary Columns ---")
# Hapus kolom ID atau kolom yang tidak relevan
cols_to_drop = ['customer_id', 'id', 'Customer_ID', 'ID']
cols_to_drop_exist = [col for col in cols_to_drop if col in df_processed.columns]

if cols_to_drop_exist:
    df_processed = df_processed.drop(columns=cols_to_drop_exist)
    print(f"Dropped columns: {cols_to_drop_exist}")
    print(f"Unnecessary columns removed! New shape: {df_processed.shape}")
else:
    print("No unnecessary columns found!")

# 5.4 Encode Categorical Variables
print("\n--- Step 4: Encode Categorical Variables ---")
categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()

# Hapus target dari list categorical
if target_col in categorical_cols:
    categorical_cols.remove(target_col)

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_processed[col] = le.fit_transform(df_processed[col].astype(str))
    label_encoders[col] = le
    print(f"  ✓ Encoded: {col}")

print(f"{len(categorical_cols)} categorical columns encoded!")

# 5.5 Encode Target Variable
print("\n--- Step 5: Encode Target Variable ---")
if df_processed[target_col].dtype == 'object':
    le_target = LabelEncoder()
    df_processed[target_col] = le_target.fit_transform(df_processed[target_col])
    print(f"Target variable '{target_col}' encoded!")
    print(f"   Classes: {le_target.classes_}")
else:
    print(f"Target variable '{target_col}' already numeric!")

# 5.6 Handle Outliers (Optional - using IQR method)
print("\n--- Step 6: Handle Outliers (IQR Method) ---")
def remove_outliers_iqr(df, columns):
    df_clean = df.copy()
    removed_count = 0
    
    for col in columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        before = len(df_clean)
        df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
        after = len(df_clean)
        removed = before - after
        removed_count += removed
        
        if removed > 0:
            print(f"  ✓ {col}: Removed {removed} outliers")
    
    return df_clean, removed_count

# Pilih kolom numerik untuk deteksi outlier (kecuali target)
numeric_features = df_processed.select_dtypes(include=[np.number]).columns.tolist()
if target_col in numeric_features:
    numeric_features.remove(target_col)

df_processed, total_outliers = remove_outliers_iqr(df_processed, numeric_features)
print(f"\nTotal outliers removed: {total_outliers}")
print(f"   New shape: {df_processed.shape}")

# 5.7 Separate Features and Target
print("\n--- Step 7: Separate Features and Target ---")
X = df_processed.drop(columns=[target_col])
y = df_processed[target_col]

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Features and target separated!")

# 5.8 Split Data (Train-Test Split)
print("\n--- Step 8: Train-Test Split ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples ({(len(X_train)/len(X)*100):.1f}%)")
print(f"Test set: {X_test.shape[0]} samples ({(len(X_test)/len(X)*100):.1f}%)")
print("Data split successfully!")

# 5.9 Feature Scaling (VERY IMPORTANT for KNN!)
print("\n--- Step 9: Feature Scaling (Standardization) ---")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for better readability
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

print("Features scaled using StandardScaler!")
print("\nSample of scaled features:")
print(X_train_scaled.head())

print("PREPROCESSING COMPLETED!")
print(f"Final dataset shape: {X_train_scaled.shape}")

# 6. KNN CLASSIFICATION

print("🤖 K-NEAREST NEIGHBORS (KNN) CLASSIFICATION")

# 6.1 Find Optimal K
print("\n--- Step 1: Finding Optimal K ---")
print("Testing different values of K...")

k_range = range(3, 31, 2)  # Test K from 3 to 30 (odd numbers)
k_scores = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring='accuracy')
    k_scores.append(scores.mean())
    print(f"  K={k}: CV Accuracy = {scores.mean():.4f}")

# Plot K vs Accuracy
plt.figure(figsize=(12, 6))
plt.plot(k_range, k_scores, marker='o', linestyle='-', linewidth=2, markersize=8)
plt.xlabel('Value of K', fontsize=12)
plt.ylabel('Cross-Validation Accuracy', fontsize=12)
plt.title('KNN: Finding Optimal K', fontsize=14, fontweight='bold')
plt.xticks(k_range)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Select best K
best_k = k_range[np.argmax(k_scores)]
best_score = max(k_scores)
print(f"\nOptimal K = {best_k} with CV Accuracy = {best_score:.4f}")

# 6.2 Train KNN Model with Optimal K
print(f"\n--- Step 2: Training KNN Model (K={best_k}) ---")
knn_model = KNeighborsClassifier(n_neighbors=best_k)
knn_model.fit(X_train_scaled, y_train)
print("KNN Model trained successfully!")

# 6.3 Make Predictions
print("\n--- Step 3: Making Predictions ---")
y_pred_train = knn_model.predict(X_train_scaled)
y_pred_test = knn_model.predict(X_test_scaled)
print("Predictions completed!")

# 6.4 Model Evaluation
print("MODEL EVALUATION")

# Training Set Performance
print("\n--- Training Set Performance ---")
train_accuracy = accuracy_score(y_train, y_pred_train)
train_precision = precision_score(y_train, y_pred_train, average='weighted')
train_recall = recall_score(y_train, y_pred_train, average='weighted')
train_f1 = f1_score(y_train, y_pred_train, average='weighted')

print(f"Accuracy  : {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Precision : {train_precision:.4f}")
print(f"Recall    : {train_recall:.4f}")
print(f"F1-Score  : {train_f1:.4f}")

# Test Set Performance
print("\n--- Test Set Performance ---")
test_accuracy = accuracy_score(y_test, y_pred_test)
test_precision = precision_score(y_test, y_pred_test, average='weighted')
test_recall = recall_score(y_test, y_pred_test, average='weighted')
test_f1 = f1_score(y_test, y_pred_test, average='weighted')

print(f"Accuracy  : {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Precision : {test_precision:.4f}")
print(f"Recall    : {test_recall:.4f}")
print(f"F1-Score  : {test_f1:.4f}")

# Detailed Classification Report
print("\n--- Detailed Classification Report (Test Set) ---")
print(classification_report(y_test, y_pred_test))

# 6.5 Confusion Matrix
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred_test)
print(cm)

# Plot Confusion Matrix
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Not Churn', 'Churn'])
disp.plot(cmap='Blues', ax=ax, values_format='d')
ax.set_title('Confusion Matrix - KNN Model', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# 6.6 Performance Metrics Comparison
print("\n--- Performance Metrics Comparison ---")
metrics_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    'Training': [train_accuracy, train_precision, train_recall, train_f1],
    'Testing': [test_accuracy, test_precision, test_recall, test_f1]
})
print(metrics_df.to_string(index=False))

# Plot Metrics
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(metrics_df['Metric']))
width = 0.35

bars1 = ax.bar(x - width/2, metrics_df['Training'], width, label='Training', alpha=0.8)
bars2 = ax.bar(x + width/2, metrics_df['Testing'], width, label='Testing', alpha=0.8)

ax.set_xlabel('Metrics', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('KNN Model Performance: Training vs Testing', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_df['Metric'])
ax.legend()
ax.set_ylim([0, 1.1])

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()

print("\nKNN CLASSIFICATION Selesai!")

# 7. CLUSTERING

print("🎯 CLUSTERING ANALYSIS")

# 7.1 Prepare Data for Clustering (Remove Target Label)
print("\n--- Step 1: Prepare Data for Clustering ---")
X_clustering = X_train_scaled.copy()  # Use scaled training data
print(f"Data for clustering shape: {X_clustering.shape}")
print("Data prepared (target label removed)!")

# 7.2 Determine Optimal Number of Clusters

# Method 1: Elbow Method
print("\n--- Step 2: Elbow Method for Optimal K ---")
inertias = []
silhouette_scores = []
k_range_clustering = range(2, 11)

for k in k_range_clustering:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_clustering)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_clustering, kmeans.labels_))
    print(f"  K={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={silhouette_scores[-1]:.4f}")

# Plot Elbow Method
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Elbow curve
axes[0].plot(k_range_clustering, inertias, marker='o', linestyle='-', linewidth=2, markersize=8)
axes[0].set_xlabel('Number of Clusters (K)', fontsize=12)
axes[0].set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=12)
axes[0].set_title('Elbow Method For Optimal K', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)

# Silhouette scores
axes[1].plot(k_range_clustering, silhouette_scores, marker='s', linestyle='-', 
             linewidth=2, markersize=8, color='green')
axes[1].set_xlabel('Number of Clusters (K)', fontsize=12)
axes[1].set_ylabel('Silhouette Score', fontsize=12)
axes[1].set_title('Silhouette Score For Different K', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Select optimal K
optimal_k = k_range_clustering[np.argmax(silhouette_scores)]
print(f"\nOptimal number of clusters (based on Silhouette): K = {optimal_k}")

# 7.3 Apply K-Means Clustering
print(f"\n--- Step 3: Applying K-Means Clustering (K={optimal_k}) ---")
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
cluster_labels = kmeans_final.fit_predict(X_clustering)

print("K-Means clustering completed!")
print(f"\nCluster distribution:")
unique, counts = np.unique(cluster_labels, return_counts=True)
for cluster, count in zip(unique, counts):
    print(f"  Cluster {cluster}: {count} samples ({count/len(cluster_labels)*100:.2f}%)")

# 7.4 Clustering Evaluation
print("\n--- Step 4: Clustering Evaluation Metrics ---")
silhouette_avg = silhouette_score(X_clustering, cluster_labels)
davies_bouldin = davies_bouldin_score(X_clustering, cluster_labels)

print(f"Silhouette Score: {silhouette_avg:.4f}")
print(f"Davies-Bouldin Index: {davies_bouldin:.4f}")
print("\nInterpretation:")
print("  • Silhouette Score: Higher is better (range: -1 to 1)")
print("  • Davies-Bouldin Index: Lower is better (>0)")

# 7.5 Visualize Clusters (PCA for dimensionality reduction)
print("\n--- Step 5: Cluster Visualization (PCA) ---")
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_clustering)

plt.figure(figsize=(12, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, 
                     cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
plt.colorbar(scatter, label='Cluster')

# Plot cluster centers
centers_pca = pca.transform(kmeans_final.cluster_centers_)
plt.scatter(centers_pca[:, 0], centers_pca[:, 1], c='red', marker='X', 
           s=300, edgecolors='black', linewidth=2, label='Centroids')

plt.xlabel(f'First Principal Component ({pca.explained_variance_ratio_[0]*100:.2f}%)', fontsize=12)
plt.ylabel(f'Second Principal Component ({pca.explained_variance_ratio_[1]*100:.2f}%)', fontsize=12)
plt.title(f'K-Means Clustering Visualization (K={optimal_k})', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 7.6 Cluster Profiling
print("\n--- Step 6: Cluster Profiling ---")
X_clustering_with_clusters = X_clustering.copy()
X_clustering_with_clusters['Cluster'] = cluster_labels

cluster_profiles = X_clustering_with_clusters.groupby('Cluster').mean()
print("\nCluster Profiles (Mean values of each feature):")
print(cluster_profiles)

# 7.7 Hierarchical Clustering (BONUS)
print("\n--- Step 7: Hierarchical Clustering (Dendrogram) ---")
# Ambil sample untuk dendrogram (jika data terlalu besar)
sample_size = min(500, len(X_clustering))
X_sample = X_clustering.sample(n=sample_size, random_state=42)

linkage_matrix = linkage(X_sample, method='ward')

plt.figure(figsize=(14, 8))
dendrogram(linkage_matrix, 
           truncate_mode='lastp',
           p=30,
           leaf_rotation=90,
           leaf_font_size=10,
           show_contracted=True)
plt.title('Hierarchical Clustering Dendrogram', fontsize=14, fontweight='bold')
plt.xlabel('Sample Index or (Cluster Size)', fontsize=12)
plt.ylabel('Distance', fontsize=12)
plt.axhline(y=10, color='r', linestyle='--', label='Cut-off line')
plt.legend()
plt.tight_layout()
plt.show()

print("\n CLUSTERING ANALYSIS Selesai!")

# 8. SUMMARY & INSIGHTS

print("FINAL SUMMARY")

print("\nCLASSIFICATION RESULTS (KNN):")
print(f"   • Best K value: {best_k}")
print(f"   • Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"   • Test Precision: {test_precision:.4f}")
print(f"   • Test Recall: {test_recall:.4f}")
print(f"   • Test F1-Score: {test_f1:.4f}")

print("\nCLUSTERING RESULTS:")
print(f"   • Optimal number of clusters: {optimal_k}")
print(f"   • Silhouette Score: {silhouette_avg:.4f}")
print(f"   • Davies-Bouldin Index: {davies_bouldin:.4f}")

print("\nKEY INSIGHTS:")
print("   1. Model dapat memprediksi customer churn dengan akurasi yang baik")
print("   2. Clustering mengidentifikasi pola perilaku customer yang berbeda")
print("   3. Feature scaling sangat penting untuk performa KNN")
print("   4. Trade-off antara bias-variance terlihat dari training vs test performance")

print("ANALYSIS COMPLETED SUCCESSFULLY!")

# Save results summary
results_summary = {
    'Dataset': 'Bank Customer Churn',
    'Total_Samples': len(df),
    'Features': X.shape[1],
    'Classification_Method': 'K-Nearest Neighbors (KNN)',
    'Optimal_K': best_k,
    'Test_Accuracy': test_accuracy,
    'Test_Precision': test_precision,
    'Test_Recall': test_recall,
    'Test_F1_Score': test_f1,
    'Clustering_Method': 'K-Means',
    'Optimal_Clusters': optimal_k,
    'Silhouette_Score': silhouette_avg,
    'Davies_Bouldin_Index': davies_bouldin
}

summary_df = pd.DataFrame([results_summary])
print("\n Results Summary:")
print(summary_df.T)
