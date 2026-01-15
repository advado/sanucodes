# ============================================
# PARALLEL ALGORITHMS DEMO - BEGINNER VERSION
# ============================================

import numpy as np
from sklearn.datasets import make_blobs, make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import time

# ============================================
# DATA GENERATION
# ============================================

def generate_clustering_data():
    """Generate sample data for clustering"""
    print("Generating clustering data...")
    # Create 3 blobs of data
    X, y = make_blobs(n_samples=300, centers=3, n_features=2, 
                      random_state=42, cluster_std=1.5)
    return X, y

def generate_classification_data():
    """Generate sample data for classification"""
    print("Generating classification data...")
    # Create classification data with 2 features
    X, y = make_classification(n_samples=200, n_features=2, 
                               n_informative=2, n_redundant=0,
                               n_classes=3, n_clusters_per_class=1,
                               random_state=42)
    return X, y

# ============================================
# K-MEANS CLUSTERING ALGORITHM
# ============================================

def simple_kmeans(X, k=3, max_iterations=100):
    """
    Simple implementation of K-means clustering
    Args:
        X: Input data
        k: Number of clusters
        max_iterations: Maximum iterations
    """
    print(f"\n{'='*50}")
    print(f"K-MEANS CLUSTERING (k={k})")
    print('='*50)
    
    # Step 1: Randomly initialize centroids
    np.random.seed(42)
    centroids = X[np.random.choice(len(X), k, replace=False)]
    
    print("Initial random centroids:")
    for i, centroid in enumerate(centroids):
        print(f"  Cluster {i}: {centroid}")
    
    for iteration in range(max_iterations):
        # Step 2: Assign points to nearest centroid
        distances = np.sqrt(((X - centroids[:, np.newaxis])**2).sum(axis=2))
        labels = np.argmin(distances, axis=0)
        
        # Step 3: Update centroids
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        
        # Step 4: Check for convergence
        if np.all(centroids == new_centroids):
            print(f"\nConverged after {iteration} iterations!")
            break
            
        centroids = new_centroids
        
        # Print progress every 10 iterations
        if iteration % 10 == 0:
            print(f"Iteration {iteration}: Centroids updated")
    
    return labels, centroids

def sklearn_kmeans(X, k=3):
    """Using scikit-learn's optimized K-means"""
    print(f"\nUsing scikit-learn's optimized K-means...")
    start_time = time.time()
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_
    elapsed_time = time.time() - start_time
    
    print(f"Time taken: {elapsed_time:.4f} seconds")
    return labels, centroids

# ============================================
# DECISION TREE ALGORITHM
# ============================================

def simple_decision_tree_concept():
    """Explain decision tree concept simply"""
    print(f"\n{'='*50}")
    print("DECISION TREE CONCEPT")
    print('='*50)
    
    print("\nHow a Decision Tree works:")
    print("1. Start with all data at root node")
    print("2. Find the best feature to split on")
    print("3. Split data into branches")
    print("4. Repeat until stopping criteria met")
    print("5. Assign class label at leaf nodes")

def train_decision_tree(X_train, y_train, X_test, y_test):
    """Train and evaluate a decision tree"""
    print(f"\nTraining Decision Tree...")
    start_time = time.time()
    
    # Create and train decision tree
    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X_train, y_train)
    
    # Calculate accuracy
    train_accuracy = tree.score(X_train, y_train) * 100
    test_accuracy = tree.score(X_test, y_test) * 100
    
    elapsed_time = time.time() - start_time
    
    print(f"Training accuracy: {train_accuracy:.2f}%")
    print(f"Testing accuracy: {test_accuracy:.2f}%")
    print(f"Time taken: {elapsed_time:.4f} seconds")
    
    return tree

# ============================================
# VISUALIZATION FUNCTIONS
# ============================================

def plot_kmeans_results(X, labels, centroids, title):
    """Plot K-means clustering results"""
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Clustered data
    plt.subplot(1, 2, 1)
    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', 
                          alpha=0.6, edgecolors='k', s=50)
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', 
                marker='X', s=200, edgecolors='k', linewidth=2)
    plt.title(f'{title}\nColored by Cluster')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.colorbar(scatter)
    
    # Plot 2: Original data if available
    plt.subplot(1, 2, 2)
    plt.scatter(X[:, 0], X[:, 1], alpha=0.6, edgecolors='k', s=50)
    plt.title('Original Data Points')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    
    plt.tight_layout()
    plt.show()

def plot_decision_boundary(X, y, tree, title):
    """Plot decision boundary of the tree"""
    plt.figure(figsize=(10, 6))
    
    # Create mesh grid
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    # Predict for each point in mesh
    Z = tree.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    
    # Plot data points
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, 
                          edgecolors='k', s=50, cmap='viridis')
    
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.colorbar(scatter)
    plt.tight_layout()
    plt.show()

def plot_decision_tree_structure(tree, feature_names):
    """Plot the structure of the decision tree"""
    plt.figure(figsize=(12, 8))
    plot_tree(tree, 
              feature_names=feature_names,
              class_names=['Class 0', 'Class 1', 'Class 2'],
              filled=True, 
              rounded=True,
              fontsize=10)
    plt.title("Decision Tree Structure")
    plt.show()

# ============================================
# PARALLELIZATION CONCEPT DEMONSTRATION
# ============================================

def demonstrate_parallel_concept():
    """Simple demonstration of parallelization concept"""
    print(f"\n{'='*50}")
    print("PARALLELIZATION CONCEPT")
    print('='*50)
    
    print("\nWhy parallelize algorithms?")
    print("1. Speed up computation")
    print("2. Handle large datasets")
    print("3. Efficient resource usage")
    
    print("\n\nParallelization in K-means:")
    print("✓ Distance calculations can be parallelized")
    print("✓ Each processor can handle different data points")
    print("✓ Centroids update in parallel")
    
    print("\n\nParallelization in Decision Trees:")
    print("✓ Different branches can be processed in parallel")
    print("✓ Feature evaluation can be parallelized")
    print("✓ Multiple splits can be tested simultaneously")

# ============================================
# MAIN PROGRAM
# ============================================

def main():
    """Main function to run the demo"""
    print("="*60)
    print("PARALLEL ALGORITHMS ACADEMIC DEMO")
    print("K-Means Clustering & Decision Tree")
    print("="*60)
    
    # Generate data
    X_cluster, y_cluster_true = generate_clustering_data()
    X_class, y_class = generate_classification_data()
    
    # Split classification data
    X_train, X_test, y_train, y_test = train_test_split(
        X_class, y_class, test_size=0.3, random_state=42
    )
    
    # ===== PART 1: K-MEANS CLUSTERING =====
    print("\n" + "="*60)
    print("PART 1: K-MEANS CLUSTERING ALGORITHM")
    print("="*60)
    
    # Run simple K-means
    labels_simple, centroids_simple = simple_kmeans(X_cluster, k=3)
    plot_kmeans_results(X_cluster, labels_simple, centroids_simple, 
                       "Simple K-means Clustering")
    
    # Run sklearn K-means (more efficient)
    labels_sklearn, centroids_sklearn = sklearn_kmeans(X_cluster, k=3)
    plot_kmeans_results(X_cluster, labels_sklearn, centroids_sklearn,
                       "Scikit-learn K-means Clustering")
    
    # ===== PART 2: DECISION TREE =====
    print("\n" + "="*60)
    print("PART 2: DECISION TREE ALGORITHM")
    print("="*60)
    
    # Explain decision tree concept
    simple_decision_tree_concept()
    
    # Train decision tree
    tree = train_decision_tree(X_train, y_train, X_test, y_test)
    
    # Visualize results
    plot_decision_boundary(np.vstack([X_train, X_test]), 
                          np.hstack([y_train, y_test]), 
                          tree, "Decision Tree Classification")
    
    # Plot tree structure
    plot_decision_tree_structure(tree, ['Feature 1', 'Feature 2'])
    
    # ===== PART 3: PARALLELIZATION CONCEPT =====
    demonstrate_parallel_concept()
    
    # ===== SUMMARY =====
    print(f"\n{'='*50}")
    print("DEMO SUMMARY")
    print('='*50)
    print("\n✓ Implemented K-means clustering algorithm")
    print("✓ Implemented Decision Tree classifier")
    print("✓ Visualized algorithm results")
    print("✓ Explained parallelization concepts")
    print("\nThis demo shows how these algorithms work and")
    print("how they can be parallelized for better performance!")

# ============================================
# RUN THE PROGRAM
# ============================================

if __name__ == "__main__":
    # Install required packages if needed
    print("Checking for required packages...")
    try:
        import sklearn
        import matplotlib
        print("All packages are available!")
    except ImportError as e:
        print(f"\nMissing package: {e}")
        print("Please install required packages:")
        print("pip install numpy scikit-learn matplotlib")
        exit(1)
    
    # Run the main program
    main()
    
    print("\n" + "="*60)
    print("Demo completed successfully!")
    print("="*60)