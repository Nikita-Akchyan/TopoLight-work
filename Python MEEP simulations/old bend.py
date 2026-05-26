import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import math

# Parameters for bend
radius = 10
theta_start = -math.pi/2  # start angle
theta_end   = 0           # end angle
n_segments  = 50          # more segments → smoother curve

# Simulation setup
resolution = 10  # pixels/μm
sx = 32
sy = 64
cell = mp.Vector3(sx, sy, 0)
dpml = 1.0
pml_layers = [mp.PML(dpml)]
pad = 4
w = 1

wvg_xcen =  0.5*(sx - w - 2*pad)
wvg_ycen = -0.5*(sy - w - 2*pad)

fcen = 0.15
df = 0.1

sources = [mp.Source(mp.GaussianSource(fcen, fwidth=df),
                     component=mp.Ez,
                     center=mp.Vector3(-0.5*sx + dpml, wvg_ycen, 0),
                     size=mp.Vector3(0, w, 0))]

print("Center: %s", -0.5*sx + dpml)
print("Center: %s", wvg_ycen)

geometry = [
    mp.Block(mp.Vector3(sx - pad, w, mp.inf),
             center=mp.Vector3(-0.5*pad, wvg_ycen),
             material=mp.Medium(epsilon=12)),
    
    mp.Block(mp.Vector3(w, sy - pad, mp.inf),
             center=mp.Vector3(wvg_xcen, 0.5*pad),
             material=mp.Medium(epsilon=12))
]

# Create curved geometry by stacking narrow blocks
bend_blocks = []
for i in range(n_segments):
    theta = theta_start + (theta_end - theta_start) * i / n_segments
    x = radius * math.cos(theta)
    y = radius * math.sin(theta)
    angle = theta + math.pi/2   # block orientation perpendicular to curve
    bend_blocks.append(
        mp.Block(size=mp.Vector3(w, w, mp.inf),
                 center=mp.Vector3(x, y),
                 material=mp.Medium(epsilon=12),
                 e1=mp.Vector3(math.cos(angle), math.sin(angle))))

sim = mp.Simulation(cell_size=cell,
                    boundary_layers=pml_layers,
                    geometry=geometry,
                    sources=sources,
                    resolution=resolution)

# Run with field snapshots
ez_data = []

def save_field(sim):
    ez_data.append(sim.get_array(center=mp.Vector3(), size=cell, component=mp.Ez))

sim.run(mp.at_every(10, save_field), until=200)

# Plot dielectric structure (ε)
eps_data = sim.get_array(center=mp.Vector3(), size=cell, component=mp.Dielectric)

plt.figure(dpi=120)
plt.imshow(eps_data.T, interpolation='spline36', cmap='binary',
           extent=[-0.5*sx, 0.5*sx, -0.5*sy, 0.5*sy])

# Plot final Ez field
final_ez = ez_data[-1] if ez_data else sim.get_array(center=mp.Vector3(), size=cell, component=mp.Ez)

plt.figure(dpi=120)
plt.imshow(final_ez.T, interpolation='spline36', cmap='RdBu',
           extent=[-0.5*sx, 0.5*sx, -0.5*sy, 0.5*sy])

plt.show()