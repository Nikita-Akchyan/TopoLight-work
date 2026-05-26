import meep as mp

gain_medium = mp.Medium(
    epsilon=1.0,
    E_susceptibilities=[mp.LorentzianSusceptibility(frequency=1.0, gamma=-0.1, sigma=0.2)]
)

geometry = [
    mp.Block(
        material=gain_medium,
        size=mp.Vector3(2, 1, mp.inf),
        center=mp.Vector3()
    )
]

sources = [mp.Source(
    mp.ContinuousSource(frequency=1.0),
    component=mp.Ez,
    center=mp.Vector3()
)]

sim = mp.Simulation(
    cell_size=mp.Vector3(10, 1, 0),
    geometry=geometry,
    sources=sources,
    resolution=20,
    boundary_layers=[mp.PML(1.0)]
)

sim.run(until=200)

sim.run(mp.at_every(1, lambda sim: print(sim.fields.energy_in_box(mp.Volume(center=mp.Vector3(), size=mp.Vector3(10,1,0))))), until=200)
