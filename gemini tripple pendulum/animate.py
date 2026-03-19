# animate.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import config

def animate_pendulum(time_array, states):
    """
    Animates the triple pendulum using matplotlib FuncAnimation.
    """
    L1, L2, L3 = config.L1, config.L2, config.L3
    
    # Extract angles
    theta1 = states[:, 0]
    theta2 = states[:, 1]
    theta3 = states[:, 2]
    
    # Convert polar to Cartesian coordinates
    x0 = np.zeros_like(theta1)
    y0 = np.zeros_like(theta1)
    
    x1 = L1 * np.sin(theta1)
    y1 = -L1 * np.cos(theta1)
    
    x2 = x1 + L2 * np.sin(theta2)
    y2 = y1 - L2 * np.cos(theta2)
    
    x3 = x2 + L3 * np.sin(theta3)
    y3 = y2 - L3 * np.cos(theta3)
    
    # Set up the figure
    fig, ax = plt.subplots(figsize=(6, 6))
    max_length = L1 + L2 + L3
    ax.set_xlim(-max_length - 0.5, max_length + 0.5)
    ax.set_ylim(-max_length - 0.5, max_length + 0.5)
    ax.set_aspect('equal')
    ax.grid()
    ax.set_title("Triple Pendulum Simulation")
    
    # Initialize line and scatter objects
    line, = ax.plot([], [], 'o-', lw=3, color='blue', markersize=8, markerfacecolor='red')
    time_template = 'time = %.2fs'
    time_text = ax.text(0.05, 0.9, '', transform=ax.transAxes)
    
    def init():
        line.set_data([], [])
        time_text.set_text('')
        return line, time_text

    def update(i):
        # Update rod lines and mass points
        thisx = [x0[i], x1[i], x2[i], x3[i]]
        thisy = [y0[i], y1[i], y2[i], y3[i]]
        
        line.set_data(thisx, thisy)
        time_text.set_text(time_template % (time_array[i]))
        return line, time_text

    # Compute frame interval in milliseconds
    interval = config.dt * 1000 
    
    ani = animation.FuncAnimation(
        fig, update, frames=len(time_array),
        interval=interval, blit=True, init_func=init
    )
    
    plt.show()