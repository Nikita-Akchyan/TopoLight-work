import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import math

# Parameters for bend
radius = 10
theta_start = -math.pi/2
theta_end   = 0
n_segments  = 50

# Simulation setup
resolution = 10
sx = 32
sy = 64
cell = mp.Vector3(sx, sy, 0)
dpml = 1.0
pml_layers = [mp.PML(dpml)]
pad = 4
w = 1
nfreq = 100

wvg_xcen =  0.5*(sx - w - 2*pad)
wvg_ycen = -0.5*(sy - w - 2*pad)

fcen = 0.15
df = 0.1

# Added mode source
sources = [mp.EigenModeSource(src=mp.ContinuousSource(frequency=fcen),
                              center=mp.Vector3(-0.5*sx + dpml, wvg_ycen),
                              size=mp.Vector3(0, w, 0),
                              eig_band=1,
                              eig_parity=mp.ODD_Z,
                              eig_match_freq=True)]

# Bend geometry
bend_blocks = []

# Define the center of the bend (where arc is drawn)
bend_center = mp.Vector3(wvg_xcen - radius, wvg_ycen + radius)

# Calculate arc start and end coordinates
arc_start = mp.Vector3(bend_center.x + radius * math.cos(theta_start),
                       bend_center.y + radius * math.sin(theta_start))
arc_end   = mp.Vector3(bend_center.x + radius * math.cos(theta_end),
                       bend_center.y + radius * math.sin(theta_end))

# Shorten the horizontal input waveguide: from left edge to arc_start
h_length = arc_start.x - (-0.5*sx)
geometry = [
    mp.Block(mp.Vector3(h_length, w, mp.inf),
             center=mp.Vector3(-0.5*sx + 0.5*h_length, wvg_ycen),
             material=mp.Medium(epsilon=12)),

    mp.Block(mp.Vector3(w, 0.5*sy - arc_end.y, mp.inf),
             center=mp.Vector3(arc_end.x, arc_end.y + 0.5*(0.5*sy - arc_end.y)),
             material=mp.Medium(epsilon=12))
]

for i in range(n_segments):
    theta = theta_start + (theta_end - theta_start) * i / (n_segments - 1)
    x = bend_center.x + radius * math.cos(theta)
    y = bend_center.y + radius * math.sin(theta)

    bend_blocks.append(
        mp.Cylinder(radius=w/2,
                    height=mp.inf,
                    center=mp.Vector3(x, y),
                    material=mp.Medium(epsilon=12))
    )

# Add bend blocks to the geometry
geometry.extend(bend_blocks)

# Simulation
sim = mp.Simulation(cell_size=cell,
                    boundary_layers=pml_layers,
                    geometry=geometry,
                    sources=sources,
                    resolution=resolution)

# Input flux monitor (vertical line across horizontal waveguide)
flux_in = sim.add_flux(fcen, df, nfreq,
                       mp.FluxRegion(center=mp.Vector3(-0.5*sx + dpml + 1.0, wvg_ycen),
                                     size=mp.Vector3(0, w*3, 0)))

# Output flux monitor (horizontal line across vertical waveguide)
flux_out = sim.add_flux(fcen, df, nfreq,
                        mp.FluxRegion(center=mp.Vector3(arc_end.x, 0.5*sy - dpml - 1.0),
                                      size=mp.Vector3(w*3, 0, 0)))

input_flux = mp.get_fluxes(flux_in)[0]
output_flux = mp.get_fluxes(flux_out)[0]

print("Input Flux:", input_flux)
print("Output Flux:", output_flux)

# Field snapshots
ez_data = []
def save_field(sim):
    ez_data.append(sim.get_array(center=mp.Vector3(), size=cell, component=mp.Ez))

sim.run(mp.at_every(10, save_field), until=200)

# Dielectric structure
eps_data = sim.get_array(center=mp.Vector3(), size=cell, component=mp.Dielectric)

plt.figure(dpi=120)
plt.imshow(eps_data.T, interpolation='spline36', cmap='binary',
           extent=[-0.5*sx, 0.5*sx, -0.5*sy, 0.5*sy])

# Ez field
final_ez = ez_data[-1] if ez_data else sim.get_array(center=mp.Vector3(), size=cell, component=mp.Ez)

plt.figure(dpi=120)
plt.imshow(final_ez.T, interpolation='spline36', cmap='RdBu',
           extent=[-0.5*sx, 0.5*sx, -0.5*sy, 0.5*sy])

plt.show()