import numpy as np
import matplotlib.pyplot as plt

class HeatDistributionSimulator:
    """
    Simulates static heat distribution using the finite difference method.
    This models the steady-state temperature distribution in a room or on a PCB.
    """
    
    def __init__(self, width=10, height=10, dx=1.0, dy=1.0):
        """
        Initialize the simulation grid.
        
        Parameters:
        width: Number of grid points in x-direction
        height: Number of grid points in y-direction
        dx: Grid spacing in x-direction
        dy: Grid spacing in y-direction
        """
        self.width = width
        self.height = height
        self.dx = dx
        self.dy = dy
        
        # Initialize temperature grid (room temperature ~20°C)
        self.temperature = np.ones((height, width)) * 20.0
        
        # Material properties (thermal conductivity)
        self.conductivity = np.ones((height, width))
        
        # Boundary conditions type: 'fixed', 'insulated', 'convective'
        self.boundary_conditions = {
            'top': 'fixed',
            'bottom': 'fixed',
            'left': 'fixed',
            'right': 'fixed'
        }
        
        # Fixed temperature values at boundaries
        self.fixed_temperatures = {
            'top': 15.0,    # Cold wall
            'bottom': 20.0, # Room temperature floor
            'left': 25.0,   # Warm wall
            'right': 15.0   # Cold wall
        }
        
        # Heat sources (e.g., radiators, electronic components)
        self.heat_sources = np.zeros((height, width))
        
        # For PCB applications: component positions and heat generation
        self.components = []
        
    def add_heat_source(self, x, y, radius, power):
        """
        Add a circular heat source (e.g., radiator, CPU).
        
        Parameters:
        x, y: Center coordinates
        radius: Radius of heat source
        power: Heat generation rate (W/m²)
        """
        for i in range(self.height):
            for j in range(self.width):
                distance = np.sqrt((i - y)**2 + (j - x)**2)
                if distance <= radius:
                    self.heat_sources[i, j] = power
                    
    def add_pcb_component(self, x, y, width, height, power, name=""):
        """
        Add a rectangular component for PCB simulation.
        
        Parameters:
        x, y: Bottom-left corner coordinates
        width, height: Component dimensions
        power: Heat generation rate (W)
        name: Component name (e.g., 'CPU', 'GPU')
        """
        component = {
            'x': x, 'y': y,
            'width': width, 'height': height,
            'power': power, 'name': name
        }
        self.components.append(component)
        
        # Add heat source to the grid
        for i in range(y, min(y + height, self.height)):
            for j in range(x, min(x + width, self.width)):
                if i < self.height and j < self.width:
                    self.heat_sources[i, j] = power / (width * height)
    
    def set_material_property(self, x, y, width, height, conductivity):
        """
        Set material properties for a region (e.g., insulation, copper traces).
        
        Parameters:
        x, y: Bottom-left corner coordinates
        width, height: Region dimensions
        conductivity: Thermal conductivity (W/m·K)
        """
        for i in range(y, min(y + height, self.height)):
            for j in range(x, min(x + width, self.width)):
                if i < self.height and j < self.width:
                    self.conductivity[i, j] = conductivity
    
    def apply_boundary_conditions(self):
        """Apply boundary conditions to the temperature grid."""
        # Top boundary
        if self.boundary_conditions['top'] == 'fixed':
            self.temperature[0, :] = self.fixed_temperatures['top']
        elif self.boundary_conditions['top'] == 'insulated':
            self.temperature[0, :] = self.temperature[1, :]
            
        # Bottom boundary
        if self.boundary_conditions['bottom'] == 'fixed':
            self.temperature[-1, :] = self.fixed_temperatures['bottom']
        elif self.boundary_conditions['bottom'] == 'insulated':
            self.temperature[-1, :] = self.temperature[-2, :]
            
        # Left boundary
        if self.boundary_conditions['left'] == 'fixed':
            self.temperature[:, 0] = self.fixed_temperatures['left']
        elif self.boundary_conditions['left'] == 'insulated':
            self.temperature[:, 0] = self.temperature[:, 1]
            
        # Right boundary
        if self.boundary_conditions['right'] == 'fixed':
            self.temperature[:, -1] = self.fixed_temperatures['right']
        elif self.boundary_conditions['right'] == 'insulated':
            self.temperature[:, -1] = self.temperature[:, -2]
    
    def solve(self, max_iterations=10000, tolerance=1e-6):
        """
        Solve the steady-state heat equation using finite differences.
        
        Parameters:
        max_iterations: Maximum number of iterations
        tolerance: Convergence tolerance
        
        Returns:
        iteration: Number of iterations performed
        """
        old_temp = self.temperature.copy()
        
        for iteration in range(max_iterations):
            # Apply boundary conditions
            self.apply_boundary_conditions()
            
            # Update interior points using finite differences
            for i in range(1, self.height - 1):
                for j in range(1, self.width - 1):
                    # Get conductivities (average with neighbors)
                    k_east = 0.5 * (self.conductivity[i, j] + self.conductivity[i, j + 1])
                    k_west = 0.5 * (self.conductivity[i, j] + self.conductivity[i, j - 1])
                    k_north = 0.5 * (self.conductivity[i, j] + self.conductivity[i - 1, j])
                    k_south = 0.5 * (self.conductivity[i, j] + self.conductivity[i + 1, j])
                    
                    # Finite difference update
                    self.temperature[i, j] = (
                        (k_east * old_temp[i, j + 1] + k_west * old_temp[i, j - 1]) / (self.dx**2) +
                        (k_north * old_temp[i - 1, j] + k_south * old_temp[i + 1, j]) / (self.dy**2) +
                        self.heat_sources[i, j]
                    ) / (
                        (k_east + k_west) / (self.dx**2) +
                        (k_north + k_south) / (self.dy**2)
                    )
            
            # Check for convergence
            max_change = np.max(np.abs(self.temperature - old_temp))
            if max_change < tolerance:
                print(f"Converged after {iteration + 1} iterations")
                return iteration + 1
            
            old_temp = self.temperature.copy()
            
            # Print progress every 1000 iterations
            if (iteration + 1) % 1000 == 0:
                print(f"Iteration {iteration + 1}, max change: {max_change:.6f}")
        
        print(f"Reached maximum iterations ({max_iterations})")
        return max_iterations
    
    def visualize(self, title="Heat Distribution", show_components=False):
        """
        Visualize the temperature distribution.
        
        Parameters:
        title: Plot title
        show_components: Whether to overlay component outlines
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        im = ax.imshow(self.temperature, cmap='hot', 
                      extent=[0, self.width, 0, self.height],
                      origin='lower', aspect='auto')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Temperature (°C)', rotation=270, labelpad=20)
        
        # Overlay components if requested
        if show_components and self.components:
            for comp in self.components:
                rect = plt.Rectangle((comp['x'], comp['y']), 
                                    comp['width'], comp['height'],
                                    linewidth=2, edgecolor='blue',
                                    facecolor='none', alpha=0.7)
                ax.add_patch(rect)
                # Add component label
                ax.text(comp['x'] + comp['width']/2, 
                       comp['y'] + comp['height']/2,
                       comp['name'], color='blue',
                       ha='center', va='center', fontweight='bold')
        
        # Add contour lines
        contour_levels = np.linspace(np.min(self.temperature), 
                                    np.max(self.temperature), 15)
        ax.contour(self.temperature, levels=contour_levels,
                  colors='white', alpha=0.3, linewidths=0.5,
                  extent=[0, self.width, 0, self.height])
        
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def get_statistics(self):
        """Calculate and display statistics about the temperature distribution."""
        stats = {
            'min': np.min(self.temperature),
            'max': np.max(self.temperature),
            'mean': np.mean(self.temperature),
            'std': np.std(self.temperature),
            'gradient_x': np.max(np.abs(np.gradient(self.temperature, axis=1))),
            'gradient_y': np.max(np.abs(np.gradient(self.temperature, axis=0)))
        }
        
        print("\n=== Temperature Statistics ===")
        print(f"Minimum temperature: {stats['min']:.2f}°C")
        print(f"Maximum temperature: {stats['max']:.2f}°C")
        print(f"Average temperature: {stats['mean']:.2f}°C")
        print(f"Temperature std dev: {stats['std']:.2f}°C")
        print(f"Max horizontal gradient: {stats['gradient_x']:.2f}°C/m")
        print(f"Max vertical gradient: {stats['gradient_y']:.2f}°C/m")
        
        return stats


# ============================================================================
# DEMONSTRATION EXAMPLES
# ============================================================================

def demo_room_heating():
    """Demo 1: Heat distribution in a room with radiators."""
    print("=" * 60)
    print("DEMO 1: Heat Distribution in a Room with Radiators")
    print("=" * 60)
    
    # Create simulator for a 10x10 meter room
    room = HeatDistributionSimulator(width=15, height=10, dx=0.5, dy=0.5)
    
    # Set different wall temperatures
    room.fixed_temperatures = {
        'top': 5.0,     # Cold exterior wall
        'bottom': 18.0, # Floor
        'left': 18.0,   # Interior wall
        'right': 5.0    # Cold exterior wall
    }
    
    # Add two radiators
    room.add_heat_source(x=3, y=2, radius=1.5, power=1000)
    room.add_heat_source(x=11, y=2, radius=1.5, power=800)
    
    # Add a window (poor insulator)
    room.set_material_property(x=6, y=8, width=3, height=2, conductivity=0.5)
    
    # Solve the heat distribution
    room.solve(max_iterations=5000, tolerance=1e-5)
    
    # Visualize results
    room.visualize(title="Room Heat Distribution with Radiators")
    
    # Get statistics
    stats = room.get_statistics()
    
    return room

def demo_pcb_thermal():
    """Demo 2: Thermal distribution on a PCB with components."""
    print("\n" + "=" * 60)
    print("DEMO 2: PCB Thermal Distribution")
    print("=" * 60)
    
    # Create simulator for a PCB (grid points represent mm)
    pcb = HeatDistributionSimulator(width=20, height=15, dx=1, dy=1)
    
    # Set PCB boundary conditions (mostly insulated, some cooling)
    pcb.boundary_conditions = {
        'top': 'insulated',
        'bottom': 'fixed',  # Mounted on heatsink
        'left': 'insulated',
        'right': 'insulated'
    }
    pcb.fixed_temperatures['bottom'] = 25.0  # Heatsink temperature
    
    # Add PCB components (like CPU, GPU, RAM)
    pcb.add_pcb_component(x=5, y=5, width=3, height=3, power=50, name="CPU")
    pcb.add_pcb_component(x=10, y=8, width=2, height=4, power=30, name="GPU")
    pcb.add_pcb_component(x=15, y=3, width=3, height=2, power=20, name="RAM")
    
    # Add a voltage regulator
    pcb.add_pcb_component(x=2, y=10, width=4, height=2, power=15, name="VRM")
    
    # Add copper traces (better conductivity)
    pcb.set_material_property(x=0, y=0, width=20, height=15, conductivity=1.0)
    pcb.set_material_property(x=5, y=5, width=10, height=5, conductivity=2.0)  # Power plane
    
    # Solve the heat distribution
    pcb.solve(max_iterations=5000, tolerance=1e-5)
    
    # Visualize results with component outlines
    pcb.visualize(title="PCB Thermal Distribution", show_components=True)
    
    # Get statistics
    stats = pcb.get_statistics()
    
    # Check for hot spots
    hot_spot_threshold = stats['mean'] + 2 * stats['std']
    hot_spots = np.where(pcb.temperature > hot_spot_threshold)
    print(f"\nHot spots detected (> {hot_spot_threshold:.1f}°C): {len(hot_spots[0])}")
    
    return pcb

def demo_interactive():
    """Demo 3: Simple interactive demo for classroom demonstration."""
    print("\n" + "=" * 60)
    print("DEMO 3: Interactive Classroom Example")
    print("=" * 60)
    
    # Simple 5x5 grid for easy understanding
    simple = HeatDistributionSimulator(width=5, height=5, dx=1, dy=1)
    
    # Hot left wall, cold right wall
    simple.fixed_temperatures['left'] = 80.0
    simple.fixed_temperatures['right'] = 20.0
    simple.fixed_temperatures['top'] = 50.0
    simple.fixed_temperatures['bottom'] = 50.0
    
    # Add a heat source in the middle
    simple.add_heat_source(x=2, y=2, radius=0.5, power=500)
    
    # Solve
    iterations = simple.solve(max_iterations=1000, tolerance=1e-4)
    
    # Display temperature matrix
    print("\nFinal Temperature Distribution (°C):")
    print("=" * 40)
    for i in range(simple.height):
        row = ""
        for j in range(simple.width):
            row += f"{simple.temperature[i, j]:6.1f}"
        print(row)
    
    print("\nInterpretation:")
    print("- Hot left wall (80°C) heats the left side")
    print("- Cold right wall (20°C) cools the right side")
    print("- Heat source in center creates local hot spot")
    print("- Temperature gradients show heat flow direction")
    
    return simple

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("Heat Distribution Simulator - Academic Demo")
    print("This program computes static heat distribution using finite differences.")
    print("Applications: Room heating, PCB thermal analysis, and more.\n")
    
    # Run demos
    room_sim = demo_room_heating()
    pcb_sim = demo_pcb_thermal()
    simple_sim = demo_interactive()
    
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
    print("\nKey Concepts Demonstrated:")
    print("1. Finite Difference Method for solving PDEs")
    print("2. Boundary conditions (Dirichlet/Neumann)")
    print("3. Material properties (thermal conductivity)")
    print("4. Heat sources and sinks")
    print("5. Convergence criteria and iterative solvers")
    print("\nExtensions for Further Study:")
    print("- Add convective boundary conditions")
    print("- Implement transient heat equation")
    print("- Add 3D simulation capability")
    print("- Optimize with sparse matrix solvers")
    print("- Interface with CAD software for PCB layouts")