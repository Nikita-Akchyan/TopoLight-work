import meep as mp
import numpy as np
import matplotlib.pyplot as plt

# Simulation parameters
resolution = 100  # pixels/um
dpml = 1.0        # PML thickness
sz = 6            # total size of cell in z
film_thickness = 0.25
cell = mp.Vector3(0, 0, sz)

# Frequencies
fmin = 0.5        # minimum frequency
fmax = 1.5        # maximum frequency
fcen = 0.5*(fmin+fmax)
df = fmax - fmin

# Materials
air = mp.Medium(index=1.0)
film = mp.Medium(index=1.5)
substrate = mp.Medium(index=3)

# Geometry
geometry = [
    mp.Block(
        center=mp.Vector3(0, 0, -0.5 * sz + dpml + 0.5 * film_thickness),
        size=mp.Vector3(mp.inf, mp.inf, film_thickness),
        material=film
    ),
    mp.Block(
        center=mp.Vector3(0, 0, -0.5 * sz + dpml + film_thickness + 0.5 * (sz - 2*dpml - film_thickness)),
        size=mp.Vector3(mp.inf, mp.inf, sz - 2*dpml - film_thickness),
        material=substrate
    )
]

# Sources
source_z = -0.5*sz + dpml + film_thickness + 2.5
sources = [
    mp.Source(
        mp.GaussianSource(fcen, fwidth=df),
        component=mp.Ex,
        center=mp.Vector3(0, 0, source_z),
        size=mp.Vector3(0, 0, 0)
    )
]

# Simulation domain
sim = mp.Simulation(
    cell_size=mp.Vector3(0, 0, sz),
    boundary_layers=[mp.PML(dpml)],
    geometry=geometry,
    sources=sources,
    resolution=resolution,
    dimensions=1
)

# Flux regions
refl_fr = mp.FluxRegion(center=mp.Vector3(0, 0, source_z - 0.2))
refl = sim.add_flux(fcen, df, 100, refl_fr)

# # Reference simulation (air only, no film or substrate)
# sim.run(until=200)
# incident_flux_data = sim.get_flux_data(refl)
# incident_flux_values = mp.get_fluxes(refl)

# Now run with film+substrate
sim.reset_meep()

sim = mp.Simulation(
    cell_size=mp.Vector3(0, 0, sz),
    boundary_layers=[mp.PML(dpml)],
    geometry=geometry,
    sources=sources,
    resolution=resolution,
    dimensions=1
)

sim.run(mp.at_beginning(mp.output_epsilon), until_after_sources=10)

# refl = sim.add_flux(fcen, df, 100, refl_fr)

# sim.run(until=200)
# sim.load_minus_flux_data(refl, incident_flux_data)

reflected_flux = mp.get_fluxes(refl)

# # Reflectance
# reflectance = np.array(reflected_flux) / np.array(incident_flux_values)
# frequencies = np.linspace(fcen - 0.5*df, fcen + 0.5*df, 100)

eps_data = sim.get_array(center=mp.Vector3(), size=cell, component=mp.Dielectric)
plt.figure()
plt.plot(eps_data)
plt.show()

# # Plot
# plt.plot(frequencies, reflectance)
# plt.xlabel("Frequency (1/um)")
# plt.ylabel("Reflectance")
# plt.title("Thin Film Reflectance")
# plt.grid(True)
# plt.show()