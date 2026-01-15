import numpy as np

def vector_addition(v1, v2):
    """
    Compute the addition of two vectors.
    
    Parameters:
    v1 (list): First vector
    v2 (list): Second vector
    
    Returns:
    list: Resultant vector after addition
    """
    # Check if vectors have the same dimension
    if len(v1) != len(v2):
        raise ValueError("Vectors must have the same dimension for addition")
    
    # Perform element-wise addition
    result = [v1[i] + v2[i] for i in range(len(v1))]
    return result

def matrix_multiplication(A, B):
    """
    Compute the multiplication of two matrices.
    
    Parameters:
    A (list of lists): First matrix
    B (list of lists): Second matrix
    
    Returns:
    list of lists: Resultant matrix after multiplication
    """
    # Check if matrices can be multiplied
    if len(A[0]) != len(B):
        raise ValueError(f"Cannot multiply matrices: A has {len(A[0])} columns but B has {len(B)} rows")
    
    # Initialize result matrix with zeros
    result = [[0 for _ in range(len(B[0]))] for _ in range(len(A))]
    
    # Perform matrix multiplication
    for i in range(len(A)):  # rows of A
        for j in range(len(B[0])):  # columns of B
            for k in range(len(B)):  # rows of B / columns of A
                result[i][j] += A[i][k] * B[k][j]
    
    return result

def display_vector(vector, name="Vector"):
    """Display a vector in a formatted way."""
    print(f"{name}: [", end="")
    for i, val in enumerate(vector):
        print(f"{val:6.2f}", end="")
        if i < len(vector) - 1:
            print(", ", end="")
    print("]")

def display_matrix(matrix, name="Matrix"):
    """Display a matrix in a formatted way."""
    print(f"{name}:")
    for row in matrix:
        print("  [", end="")
        for i, val in enumerate(row):
            print(f"{val:6.2f}", end="")
            if i < len(row) - 1:
                print(", ", end="")
        print("]")

def demo_with_numpy():
    """Demonstrate the same operations using NumPy for comparison."""
    print("\n" + "="*60)
    print("DEMONSTRATION USING NUMPY (FOR COMPARISON)")
    print("="*60)
    
    # Vectors for NumPy demonstration
    v1_np = np.array([1, 2, 3, 4])
    v2_np = np.array([5, 6, 7, 8])
    
    # Matrices for NumPy demonstration
    A_np = np.array([[1, 2, 3], [4, 5, 6]])
    B_np = np.array([[7, 8], [9, 10], [11, 12]])
    
    print("\nVector Addition with NumPy:")
    print(f"v1 = {v1_np}")
    print(f"v2 = {v2_np}")
    print(f"v1 + v2 = {v1_np + v2_np}")
    
    print("\nMatrix Multiplication with NumPy:")
    print(f"A = \n{A_np}")
    print(f"B = \n{B_np}")
    print(f"A × B = \n{np.dot(A_np, B_np)}")

def main():
    """
    Main function to demonstrate vector addition and matrix multiplication.
    """
    print("="*80)
    print("VECTOR ADDITION AND MATRIX MULTIPLICATION DEMONSTRATION CODE BY SANIKA GUNJAL")
    print("="*80)
    
    # Example 1: Vector Addition
    print("\n" + "-"*60)
    print("EXAMPLE 1: VECTOR ADDITION")
    print("-"*60)
    
    # Define vectors
    v1 = [1, 2, 3, 4, 5]
    v2 = [6, 7, 8, 9, 10]
    
    print("\nInput vectors:")
    display_vector(v1, "v1")
    display_vector(v2, "v2")
    
    # Perform vector addition
    try:
        result_vector = vector_addition(v1, v2)
        print("\nResult of vector addition (v1 + v2):")
        display_vector(result_vector, "Result")
        
        # Show the calculation steps
        print("\nStep-by-step calculation:")
        for i in range(len(v1)):
            print(f"  v1[{i}] + v2[{i}] = {v1[i]} + {v2[i]} = {v1[i] + v2[i]}")
    except ValueError as e:
        print(f"Error: {e}")
    
    # Example 2: Matrix Multiplication
    print("\n" + "-"*60)
    print("EXAMPLE 2: MATRIX MULTIPLICATION")
    print("-"*60)
    
    # Define matrices
    A = [[1, 2, 3], [4, 5, 6]]  # 2x3 matrix
    B = [[7, 8], [9, 10], [11, 12]]  # 3x2 matrix
    
    print("\nInput matrices:")
    display_matrix(A, "A (2×3)")
    display_matrix(B, "B (3×2)")
    
    # Perform matrix multiplication
    try:
        result_matrix = matrix_multiplication(A, B)
        print("\nResult of matrix multiplication (A × B):")
        display_matrix(result_matrix, "Result (2×2)")
        
        # Show the calculation steps for first element
        print("\nStep-by-step calculation for element [0][0]:")
        print(f"  A[0][0]×B[0][0] + A[0][1]×B[1][0] + A[0][2]×B[2][0]")
        print(f"  = {A[0][0]}×{B[0][0]} + {A[0][1]}×{B[1][0]} + {A[0][2]}×{B[2][0]}")
        print(f"  = {A[0][0]*B[0][0]} + {A[0][1]*B[1][0]} + {A[0][2]*B[2][0]}")
        print(f"  = {result_matrix[0][0]}")
    except ValueError as e:
        print(f"Error: {e}")
    
    # Example 3: Invalid operations
    print("\n" + "-"*60)
    print("EXAMPLE 3: ERROR HANDLING DEMONSTRATION")
    print("-"*60)
    
    # Try adding vectors of different dimensions
    v3 = [1, 2, 3]
    v4 = [4, 5]
    
    print(f"\nTrying to add vectors of different dimensions:")
    print(f"v3 = {v3} (length {len(v3)})")
    print(f"v4 = {v4} (length {len(v4)})")
    
    try:
        result = vector_addition(v3, v4)
        display_vector(result, "Result")
    except ValueError as e:
        print(f"  Error: {e}")
    
    # Try multiplying incompatible matrices
    C = [[1, 2], [3, 4]]  # 2x2 matrix
    D = [[5, 6, 7], [8, 9, 10], [11, 12, 13]]  # 3x3 matrix
    
    print(f"\nTrying to multiply incompatible matrices:")
    print(f"C is {len(C)}×{len(C[0])} matrix")
    print(f"D is {len(D)}×{len(D[0])} matrix")
    
    try:
        result = matrix_multiplication(C, D)
        display_matrix(result, "Result")
    except ValueError as e:
        print(f"  Error: {e}")
    
    # Demonstrate with NumPy
    demo_with_numpy()
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("""
    1. Vector Addition:
       - Requires vectors of the same dimension
       - Performed element-wise: result[i] = v1[i] + v2[i]
    
    2. Matrix Multiplication:
       - Requires columns of first matrix = rows of second matrix
       - If A is m×n and B is n×p, result is m×p matrix
       - Each element: result[i][j] = Σ(A[i][k] × B[k][j]) for k=1..n
    
    3. Implementation:
       - Custom implementation shows the algorithm clearly
       - NumPy provides optimized, production-ready functions
    """)

if __name__ == "__main__":
    main()
