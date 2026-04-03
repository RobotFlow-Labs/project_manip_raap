import numpy as np
from scipy.optimize import leastsq
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

def fit_theta_and_curvature(traj, n_iter=100, threshold=5):
    """
    Encode 2D trajectory into a vector [theta, kappa]
    theta: overall direction (radians)
    kappa: overall curvature (1/radius, with sign for left/right)
    """
    points = np.asarray(traj)
    
    if len(points) < 3:
        return np.array([0.0, 0.0])

    # === Direction Calculation ===
    # Method 1: Direction from start to end
    start_to_end = points[-1] - points[0]
    theta_simple = np.arctan2(start_to_end[1], start_to_end[0])
    
    # Method 2: Direction from trajectory flow (weighted average)
    directions = []
    weights = []
    
    for i in range(len(points) - 1):
        segment = points[i+1] - points[i]
        segment_length = np.linalg.norm(segment)
        if segment_length > 1e-6:
            direction = np.arctan2(segment[1], segment[0])
            directions.append(direction)
            weights.append(segment_length)
    
    if directions:
        # Handle angle wrapping for averaging
        cos_sum = np.sum([w * np.cos(d) for d, w in zip(directions, weights)])
        sin_sum = np.sum([w * np.sin(d) for d, w in zip(directions, weights)])
        theta_weighted = np.arctan2(sin_sum, cos_sum)
    else:
        theta_weighted = theta_simple
    
    # Use weighted direction as it captures the trajectory flow better
    theta = theta_weighted
    
    # === Curvature Calculation ===
    if len(points) < 4:
        kappa = 0.0
    else:
        try:
            # Fit circle to all points using least squares
            def calc_R(xc, yc):
                return np.sqrt((points[:, 0] - xc)**2 + (points[:, 1] - yc)**2)
            
            def f(c):
                Ri = calc_R(*c)
                return Ri - Ri.mean()
            
            center_est = np.mean(points, axis=0)
            center_opt, _ = leastsq(f, center_est)
            Ri = calc_R(*center_opt)
            R = Ri.mean()
            
            # Calculate curvature magnitude
            if R > 1e-3:  # Only reject very small radii
                kappa_magnitude = 1.0 / R
                
                # Determine sign using cross product method
                # Take several segments and average their cross products
                cross_products = []
                for i in range(1, len(points) - 1):
                    v1 = points[i] - points[i-1]
                    v2 = points[i+1] - points[i]
                    if np.linalg.norm(v1) > 1e-6 and np.linalg.norm(v2) > 1e-6:
                        cross = np.cross(v1, v2)
                        cross_products.append(cross)
                
                if cross_products:
                    avg_cross = np.mean(cross_products)
                    # Positive cross product = left turn, negative = right turn
                    kappa = kappa_magnitude if avg_cross > 0 else -kappa_magnitude
                else:
                    kappa = 0.0
            else:
                kappa = 0.0
                
        except Exception as e:
            print(f"Curvature calculation failed: {e}")
            kappa = 0.0
    
    return np.array([np.cos(theta), np.sin(theta),theta, kappa])


def visualize_trajectory_and_vector(traj, theta, kappa, background_img_path, save_path=None):
    """
    Visualize trajectory and single encoded vector starting from trajectory start point
    """
    points = np.asarray(traj)
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Load and display background image
    try:
        img = Image.open(background_img_path)
        img_array = np.array(img)
        ax.imshow(img_array, alpha=0.7)
        print(f"Background image size: {img_array.shape}")
    except Exception as e:
        print(f"Cannot load background image: {e}")
        ax.set_facecolor('lightgray')
    
    # Draw trajectory
    ax.plot(points[:, 0], points[:, 1], 'blue', linewidth=5, 
             label='Ground Truth Trajectory', alpha=0.8)
    
    # Draw start and end points
    ax.scatter(points[0, 0], points[0, 1], c='green', s=200, 
              marker='o', edgecolors='darkgreen', linewidth=3, 
              label='Start', zorder=6)
    ax.scatter(points[-1, 0], points[-1, 1], c='red', s=200, 
              marker='s', edgecolors='darkred', linewidth=3, 
              label='End', zorder=6)
    
    # Draw encoded vector starting from trajectory start point
    start_point = points[0]  # Vector starts from trajectory start
    trajectory_length = np.sum([np.linalg.norm(points[i+1] - points[i]) for i in range(len(points)-1)])
    vector_length = trajectory_length * 0.8  # Vector length proportional to trajectory length
    
    # If curvature exists, draw curved vector
    if abs(kappa) > 1e-6:
        # Create curved vector path
        num_points = 30
        
        # Estimate how much the vector should curve based on kappa
        total_curve_angle = kappa * vector_length  # Total angular change
        total_curve_angle = np.clip(total_curve_angle, -np.pi/2, np.pi/2)  # Limit curvature
        
        # Generate curved path
        t_values = np.linspace(0, 1, num_points)
        curve_x = []
        curve_y = []
        
        for t in t_values:
            # Current position along the curve
            current_length = t * vector_length
            current_angle = theta + kappa * current_length * t  # Gradually changing angle
            
            # Integrate to get position (approximate)
            if t == 0:
                x = start_point[0]
                y = start_point[1]
            else:
                prev_t = t_values[max(0, len(curve_x)-1)]
                dt = t - prev_t
                dx = vector_length * dt * np.cos(current_angle)
                dy = vector_length * dt * np.sin(current_angle)
                x = curve_x[-1] + dx if curve_x else start_point[0] + dx
                y = curve_y[-1] + dy if curve_y else start_point[1] + dy
            
            curve_x.append(x)
            curve_y.append(y)
        
        # Draw the curved vector
        ax.plot(curve_x, curve_y, 'orange', linewidth=6, alpha=0.9, 
                label=f'Encoded Vector (θ={theta:.2f}, κ={kappa:.4f})')
        
        # Add arrowhead at the end
        if len(curve_x) >= 2:
            ax.arrow(curve_x[-2], curve_y[-2], curve_x[-1] - curve_x[-2], curve_y[-1] - curve_y[-2],
                    head_width=vector_length*0.03, head_length=vector_length*0.03,
                    fc='red', ec='red', linewidth=3, zorder=8)
    else:
        # Draw straight vector for no curvature
        end_x = start_point[0] + vector_length * np.cos(theta)
        end_y = start_point[1] + vector_length * np.sin(theta)
        
        ax.arrow(start_point[0], start_point[1], end_x - start_point[0], end_y - start_point[1],
                head_width=vector_length*0.03, head_length=vector_length*0.03,
                fc='orange', ec='red', linewidth=6, alpha=0.9,
                label=f'Encoded Vector (θ={theta:.2f}, κ={kappa:.4f})', zorder=7)
    
    ax.set_xlabel('X Coordinate (pixels)', fontsize=12)
    ax.set_ylabel('Y Coordinate (pixels)', fontsize=12)
    ax.set_title(f'Trajectory Encoded as Vector\nDirection: {theta:.3f}rad ({np.degrees(theta):.1f}°)\nCurvature: {kappa:.6f}', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Image saved to: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    import json
    import os
    
    # Load JSON file
    dataset_root = "./datasets/droid_masked_images"
    json_path = os.path.join(dataset_root, 'all_trajectories.json')
    
    if not os.path.exists(json_path):
        print(f"Error: Cannot find trajectory file at {json_path}")
        print("Please ensure dataset is in ./datasets/droid_masked_images")
        exit(1)
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Select a trajectory for testing
    traj_key = "close_the_cabinet_RAIL_success_2023-11-14_Tue_Nov_14_18_55_12_2023_post_traj_1"
    traj = data["trajectories"][traj_key]["trajectory"]
    
    # Corresponding background image path
    img_path = os.path.join(dataset_root, "close_the_cabinet/images/RAIL_success_2023-11-14_Tue_Nov_14_18_55_12_2023_post_traj_1.png")
    
    print(f"Test trajectory: {traj_key}")
    print(f"Number of points: {len(traj)}")
    print(f"Trajectory range: X({min(p[0] for p in traj):.2f}, {max(p[0] for p in traj):.2f}), "
          f"Y({min(p[1] for p in traj):.2f}, {max(p[1] for p in traj):.2f})")
    
    # Encode trajectory as vector [theta, kappa]
    encoded_vector = fit_theta_and_curvature(traj)
    theta, kappa = encoded_vector
    
    print(f"\nTrajectory encoded as vector: [{theta:.6f}, {kappa:.6f}]")
    print(f"Direction θ: {theta:.6f} rad ({np.degrees(theta):.2f}°)")
    print(f"Curvature κ: {kappa:.6f}")
    if abs(kappa) > 1e-6:
        print(f"Curvature radius: {1/abs(kappa):.3f}")
        print(f"Turn direction: {'Left turn' if kappa > 0 else 'Right turn'}")
    else:
        print("Trajectory is approximately straight")
    
    # Visualize the encoding
    save_path = "trajectory_encoded_vector.png"
    visualize_trajectory_and_vector(traj, theta, kappa, img_path, save_path)