# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
import seaborn as sns

# Load dataset
data = pd.read_csv("Mall_Customers.csv")

# Select numerical columns
num_data = data.select_dtypes(include=np.number)

# Handle missing values
imputer = SimpleImputer(strategy='median')
filled_data = imputer.fit_transform(num_data)

# Normalize data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(filled_data)

# Apply PCA
pca_model = PCA()
pca_result = pca_model.fit_transform(scaled_data)

# Explained variance
variance_ratio = pca_model.explained_variance_ratio_

# Plot cumulative variance
plt.figure()
plt.plot(np.cumsum(variance_ratio), marker='s', color='red')
plt.title("Cumulative Explained Variance")
plt.xlabel("Number of Components")
plt.ylabel("Variance Retained")
plt.grid()
plt.show()

# Optimal components (95%)
optimal_comp = np.argmax(np.cumsum(variance_ratio) >= 0.95) + 1
print("Optimal Components:", optimal_comp)

# 2D Visualization
pca_2d = PCA(n_components=2)
data_2d = pca_2d.fit_transform(scaled_data)

plt.figure()
sns.scatterplot(x=data_2d[:,0], y=data_2d[:,1], color='green')
plt.title("2D PCA Visualization")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()

# 3D Visualization
from mpl_toolkits.mplot3d import Axes3D

pca_3d = PCA(n_components=3)
data_3d = pca_3d.fit_transform(scaled_data)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(data_3d[:,0], data_3d[:,1], data_3d[:,2], c='purple')
ax.set_title("3D PCA Plot")
plt.show()