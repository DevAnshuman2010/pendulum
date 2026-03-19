import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from numpy.linalg import solve

L1, L2 = 1.0, 1.0
M1, M2 = 1.0, 1.0
G = 9.81
DT = 0.01
T_MAX = 20.0
TIME_STEPS = np.arange(0, T_MAX, DT)
INITIAL_STATE = np.array([np.pi/2, np.pi/2, 0.0, 0.0])

def physics_engine(state):
    t1, t2, w1, w2 = state
    
    m11 = (M1 + M2) * L1**2
    m12 = M2 * L1 * L2 * np.cos(t1 - t2)
    m21 = m12
    m22 = M2 * L2**2
    M = np.array([[m11, m12], [m21, m22]])

    f1 = -M2 * L1 * L2 * np.sin(t1 - t2) * w2**2 - (M1 + M2) * G * L1 * np.sin(t1)
    f2 =  M2 * L1 * L2 * np.sin(t1 - t2) * w1**2 - M2 * G * L2 * np.sin(t2)
    F = np.array([f1, f2])

    return solve(M, F)

def move_forward(state, dt):
    def flow(s):
        return np.concatenate([s[2:], physics_engine(s)])

    k1 = dt * flow(state)
    k2 = dt * flow(state + 0.5 * k1)
    k3 = dt * flow(state + 0.5 * k2)
    k4 = dt * flow(state + k3)
    
    return state + (k1 + 2*k2 + 2*k3 + k4) / 6

def audit_energy(states):
    T, V = [], []
    for s in states:
        t1, t2, w1, w2 = s
        ke = 0.5 * (M1 + M2) * (L1 * w1)**2 + 0.5 * M2 * (L2 * w2)**2 + M2 * L1 * L2 * w1 * w2 * np.cos(t1 - t2)
        pe = -(M1 + M2) * G * L1 * np.cos(t1) - M2 * G * L2 * np.cos(t2)
        T.append(ke); V.append(pe)
        
    return np.array(T), np.array(V), np.array(T) + np.array(V)

def run():
    history = np.zeros((len(TIME_STEPS), 4))
    history[0] = INITIAL_STATE
    
    for i in range(1, len(TIME_STEPS)):
        history[i] = move_forward(history[i-1], DT)

    x1 = L1 * np.sin(history[:, 0])
    y1 = -L1 * np.cos(history[:, 0])
    x2 = x1 + L2 * np.sin(history[:, 1])
    y2 = y1 - L2 * np.cos(history[:, 1])

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121, aspect='equal', autoscale_on=False, xlim=(-2.2, 2.2), ylim=(-2.2, 2.2))
    ax1.grid()
    
    line, = ax1.plot([], [], 'o-', lw=2, color='#2c3e50', markersize=10, markerfacecolor='#e74c3c')
    trace, = ax1.plot([], [], '-', color='#2c3e50', alpha=0.2, lw=1)
    time_label = ax1.text(0.05, 0.9, '', transform=ax1.transAxes)

    ax2 = fig.add_subplot(122)
    T, V, E = audit_energy(history)
    ax2.plot(TIME_STEPS, E, label='Total Energy', color='black', lw=2)
    ax2.plot(TIME_STEPS, T, label='Kinetic', alpha=0.6)
    ax2.plot(TIME_STEPS, V, label='Potential', alpha=0.6)
    ax2.set_title("Conservation Audit")
    ax2.legend()
    ax2.grid(True)

    def frame(i):
        line.set_data(np.array([0, x1[i], x2[i]]), np.array([0, y1[i], y2[i]]))
        trace.set_data(x2[max(0, i-60):i], y2[max(0, i-60):i])
        time_label.set_text(f"{TIME_STEPS[i]:.2f}s")
        return line, trace, time_label

    ani = animation.FuncAnimation(fig, frame, frames=len(TIME_STEPS), interval=DT*1000, blit=True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run()