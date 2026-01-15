import multiprocessing
import time
import random
import math
from concurrent.futures import ProcessPoolExecutor
from typing import List, Any, Tuple

class ParallelAlgorithms:
    """
    A class demonstrating parallel implementations of common algorithms
    """
    
    def __init__(self):
        self.num_processes = multiprocessing.cpu_count()
        print(f"Number of CPU cores available: {self.num_processes}")
    
    # ==================== PARALLEL QUICK SORT ====================
    
    def parallel_quick_sort(self, arr: List[Any]) -> List[Any]:
        """
        Parallel implementation of Quick Sort algorithm
        """
        if len(arr) <= 1:
            return arr
        
        # Base case for small arrays
        if len(arr) < 1000:
            return sorted(arr)
        
        pivot = arr[len(arr) // 2]
        left = [x for x in arr if x < pivot]
        middle = [x for x in arr if x == pivot]
        right = [x for x in arr if x > pivot]
        
        # Create a process pool for parallel processing
        with ProcessPoolExecutor(max_workers=self.num_processes) as executor:
            # Submit left and right partitions to be sorted in parallel
            left_future = executor.submit(self.parallel_quick_sort, left)
            right_future = executor.submit(self.parallel_quick_sort, right)
            
            # Get results
            left_sorted = left_future.result()
            right_sorted = right_future.result()
        
        return left_sorted + middle + right_sorted
    
    def sequential_quick_sort(self, arr: List[Any]) -> List[Any]:
        """
        Sequential implementation for comparison
        """
        if len(arr) <= 1:
            return arr
        
        pivot = arr[len(arr) // 2]
        left = [x for x in arr if x < pivot]
        middle = [x for x in arr if x == pivot]
        right = [x for x in arr if x > pivot]
        
        return self.sequential_quick_sort(left) + middle + self.sequential_quick_sort(right)
    
    # ==================== PARALLEL MERGE SORT ====================
    
    def parallel_merge_sort(self, arr: List[Any]) -> List[Any]:
        """
        Parallel implementation of Merge Sort algorithm
        """
        if len(arr) <= 1:
            return arr
        
        # Base case for small arrays
        if len(arr) < 1000:
            return sorted(arr)
        
        mid = len(arr) // 2
        left = arr[:mid]
        right = arr[mid:]
        
        # Create a process pool
        with ProcessPoolExecutor(max_workers=self.num_processes) as executor:
            # Submit left and right halves to be sorted in parallel
            left_future = executor.submit(self.parallel_merge_sort, left)
            right_future = executor.submit(self.parallel_merge_sort, right)
            
            # Get results
            left_sorted = left_future.result()
            right_sorted = right_future.result()
        
        # Merge the sorted halves
        return self._merge(left_sorted, right_sorted)
    
    def _merge(self, left: List[Any], right: List[Any]) -> List[Any]:
        """
        Helper function to merge two sorted lists
        """
        result = []
        i = j = 0
        
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1
        
        result.extend(left[i:])
        result.extend(right[j:])
        return result
    
    def sequential_merge_sort(self, arr: List[Any]) -> List[Any]:
        """
        Sequential implementation for comparison
        """
        if len(arr) <= 1:
            return arr
        
        mid = len(arr) // 2
        left = self.sequential_merge_sort(arr[:mid])
        right = self.sequential_merge_sort(arr[mid:])
        
        return self._merge(left, right)
    
    # ==================== PARALLEL BINARY SEARCH ====================
    
    def parallel_binary_search(self, arr: List[Any], target: Any) -> int:
        """
        Parallel implementation of Binary Search algorithm
        Returns index of target if found, -1 otherwise
        """
        if not arr:
            return -1
        
        # Ensure array is sorted for binary search
        if arr != sorted(arr):
            arr = sorted(arr)
        
        # For small arrays, use sequential search
        if len(arr) < 1000:
            return self._sequential_binary_search(arr, target, 0, len(arr) - 1)
        
        # Split array into chunks for parallel search
        chunk_size = len(arr) // self.num_processes
        chunks = []
        
        for i in range(self.num_processes):
            start = i * chunk_size
            end = start + chunk_size if i < self.num_processes - 1 else len(arr)
            chunks.append((start, end))
        
        results = []
        
        with ProcessPoolExecutor(max_workers=self.num_processes) as executor:
            # Submit each chunk for search
            futures = []
            for start, end in chunks:
                future = executor.submit(
                    self._search_chunk, arr, target, start, end - 1
                )
                futures.append(future)
            
            # Collect results
            for future in futures:
                result = future.result()
                if result != -1:
                    return result
        
        return -1
    
    def _search_chunk(self, arr: List[Any], target: Any, 
                      left: int, right: int) -> int:
        """
        Search a specific chunk of the array
        """
        while left <= right:
            mid = left + (right - left) // 2
            
            if arr[mid] == target:
                return mid
            elif arr[mid] < target:
                left = mid + 1
            else:
                right = mid - 1
        
        return -1
    
    def _sequential_binary_search(self, arr: List[Any], target: Any, 
                                  left: int, right: int) -> int:
        """
        Sequential binary search implementation
        """
        while left <= right:
            mid = left + (right - left) // 2
            
            if arr[mid] == target:
                return mid
            elif arr[mid] < target:
                left = mid + 1
            else:
                right = mid - 1
        
        return -1
    
    def sequential_binary_search(self, arr: List[Any], target: Any) -> int:
        """
        Sequential implementation for comparison
        """
        return self._sequential_binary_search(arr, target, 0, len(arr) - 1)
    
    # ==================== PERFORMANCE COMPARISON ====================
    
    def compare_performance(self, size: int = 100000):
        """
        Compare performance of parallel vs sequential implementations
        """
        print(f"\n{'='*60}")
        print(f"PERFORMANCE COMPARISON (Array size: {size:,})")
        print(f"{'='*60}")
        
        # Generate random data
        random.seed(42)  # For reproducibility
        data = [random.randint(0, size * 10) for _ in range(size)]
        
        # Test Quick Sort
        print(f"\n{'─'*60}")
        print("QUICK SORT COMPARISON")
        print(f"{'─'*60}")
        
        start_time = time.time()
        sequential_qs_result = self.sequential_quick_sort(data.copy())
        seq_qs_time = time.time() - start_time
        print(f"Sequential Quick Sort: {seq_qs_time:.4f} seconds")
        
        start_time = time.time()
        parallel_qs_result = self.parallel_quick_sort(data.copy())
        par_qs_time = time.time() - start_time
        print(f"Parallel Quick Sort:   {par_qs_time:.4f} seconds")
        
        # Verify results are the same
        assert sequential_qs_result == parallel_qs_result, "Quick Sort results don't match!"
        print(f"Speedup: {seq_qs_time/par_qs_time:.2f}x")
        
        # Test Merge Sort
        print(f"\n{'─'*60}")
        print("MERGE SORT COMPARISON")
        print(f"{'─'*60}")
        
        start_time = time.time()
        sequential_ms_result = self.sequential_merge_sort(data.copy())
        seq_ms_time = time.time() - start_time
        print(f"Sequential Merge Sort: {seq_ms_time:.4f} seconds")
        
        start_time = time.time()
        parallel_ms_result = self.parallel_merge_sort(data.copy())
        par_ms_time = time.time() - start_time
        print(f"Parallel Merge Sort:   {par_ms_time:.4f} seconds")
        
        # Verify results are the same
        assert sequential_ms_result == parallel_ms_result, "Merge Sort results don't match!"
        print(f"Speedup: {seq_ms_time/par_ms_time:.2f}x")
        
        # Test Binary Search
        print(f"\n{'─'*60}")
        print("BINARY SEARCH COMPARISON")
        print(f"{'─'*60}")
        
        # Sort data for binary search
        sorted_data = sorted(data)
        
        # Search for random elements
        test_targets = [random.choice(sorted_data) for _ in range(10)]
        
        seq_search_times = []
        par_search_times = []
        
        for target in test_targets[:3]:  # Test with 3 targets for demo
            # Sequential search
            start_time = time.time()
            seq_result = self.sequential_binary_search(sorted_data, target)
            seq_search_times.append(time.time() - start_time)
            
            # Parallel search
            start_time = time.time()
            par_result = self.parallel_binary_search(sorted_data, target)
            par_search_times.append(time.time() - start_time)
            
            # Verify results are the same
            assert seq_result == par_result, f"Binary Search results don't match for target {target}!"
            assert sorted_data[seq_result] == target, "Found wrong element!"
        
        avg_seq_time = sum(seq_search_times) / len(seq_search_times)
        avg_par_time = sum(par_search_times) / len(par_search_times)
        
        print(f"Average Sequential Binary Search: {avg_seq_time:.6f} seconds")
        print(f"Average Parallel Binary Search:   {avg_par_time:.6f} seconds")
        
        if avg_par_time > 0:
            print(f"Speedup: {avg_seq_time/avg_par_time:.2f}x")
        else:
            print("Speedup: Too fast to measure accurately")
        
        # Summary
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        print(f"Array Size: {size:,} elements")
        print(f"CPU Cores: {self.num_processes}")
        print(f"\nParallel algorithms show better performance for large datasets!")
        print("Note: For small datasets, overhead may make sequential faster.")

def main():
    """
    Main function to demonstrate parallel algorithms
    """
    print("PARALLEL ALGORITHMS DEMONSTRATION")
    print("="*60)
    print("This program demonstrates parallel implementations of:")
    print("1. Quick Sort (Divide and Conquer)")
    print("2. Merge Sort (Divide and Conquer)")
    print("3. Binary Search (Parallel chunk search)")
    print("="*60)
    
    # Initialize the parallel algorithms class
    algo = ParallelAlgorithms()
    
    # Interactive demo
    while True:
        print("\nChoose an option:")
        print("1. Run performance comparison (recommended)")
        print("2. Test with custom array")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            # Ask for array size
            try:
                size = int(input("Enter array size (default: 100000): ") or "100000")
                if size <= 0:
                    print("Size must be positive. Using default.")
                    size = 100000
            except ValueError:
                print("Invalid input. Using default size 100000.")
                size = 100000
            
            # Run performance comparison
            algo.compare_performance(size)
            
        elif choice == "2":
            # Custom array test
            custom_input = input("Enter numbers separated by spaces: ").strip()
            if not custom_input:
                print("No input provided. Using sample data.")
                custom_array = [9, 5, 7, 1, 3, 8, 2, 6, 4, 0]
            else:
                try:
                    custom_array = [int(x) for x in custom_input.split()]
                except ValueError:
                    print("Invalid input. Please enter integers only.")
                    continue
            
            print(f"\nOriginal array: {custom_array}")
            
            # Test Quick Sort
            qs_result = algo.parallel_quick_sort(custom_array.copy())
            print(f"Parallel Quick Sort result: {qs_result}")
            
            # Test Merge Sort
            ms_result = algo.parallel_merge_sort(custom_array.copy())
            print(f"Parallel Merge Sort result: {ms_result}")
            
            # Test Binary Search
            if len(custom_array) > 0:
                sorted_array = sorted(custom_array)
                target = int(input(f"Enter a number to search in the sorted array (suggest: {sorted_array[len(sorted_array)//2]}): ") or str(sorted_array[len(sorted_array)//2]))
                result = algo.parallel_binary_search(sorted_array, target)
                if result != -1:
                    print(f"Found {target} at index {result} in the sorted array")
                else:
                    print(f"{target} not found in the array")
        
        elif choice == "3":
            print("Exiting program. Goodbye!")
            break
        
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    # Important for multiprocessing on Windows
    multiprocessing.freeze_support()
    main()