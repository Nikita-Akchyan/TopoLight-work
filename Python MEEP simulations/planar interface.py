import meep as mp
import argparse
import math
import matplotlib.pyplot as plt


def main(args):
    resolution = args.res

    dpml = 1.0              # PML thickness
    sz = 10 + 2 * dpml      # total size of cell in z
    cell_size = mp.Vector3(0, 0, sz)
    pml_layers = [mp.PML(dpml)]

    wvl_min = 0.4           # min wavelength
    wvl_max = 0.8           # max wavelength
    fmin = 1 / wvl_max      # max frequency
    fmax = 1 / wvl_min      # min frequency
    fcen = 0.5 * (fmin + fmax)
    df = fmax - fmin
    nfreq = 50

    # Incident angle
    theta_r = math.radians(args.theta)

    # Determine dimension and k-point
    if theta_r == 0:
        dimensions = 1
        k = None
    else:
        dimensions = 3
        k = mp.Vector3(math.sin(theta_r), 0, math.cos(theta_r)).scale(fmin)

    # Source definition
    sources = [mp.Source(mp.GaussianSource(fcen, fwidth=df),
                         component=mp.Ex,
                         center=mp.Vector3(0, 0, -0.5 * sz + dpml))]

    # Setup simulation arguments
    sim_kwargs = dict(
        cell_size=cell_size,
        boundary_layers=pml_layers,
        sources=sources,
        resolution=resolution,
        dimensions=dimensions,
    )
    if k is not None:
        sim_kwargs["k_point"] = k

    sim = mp.Simulation(**sim_kwargs)

    # Add reflection monitor
    refl_fr = mp.FluxRegion(center=mp.Vector3(0, 0, -0.25 * sz))
    refl = sim.add_flux(fcen, df, nfreq, refl_fr)

    # Run simulation without structure
    sim.run(until_after_sources=mp.stop_when_fields_decayed(
        50, mp.Ex, mp.Vector3(0, 0, -0.5 * sz + dpml), 1e-9))

    empty_flux = mp.get_fluxes(refl)
    empty_data = sim.get_flux_data(refl)

    sim.reset_meep()

    # Add dielectric interface
    geometry = [mp.Block(size=mp.Vector3(mp.inf, mp.inf, 0.5 * sz),
                         center=mp.Vector3(0, 0, 0.25 * sz),
                         material=mp.Medium(index=3.5))]

    sim_kwargs["geometry"] = geometry
    sim = mp.Simulation(**sim_kwargs)

    refl = sim.add_flux(fcen, df, nfreq, refl_fr)
    sim.load_minus_flux_data(refl, empty_data)

    # Plot geometry (only if >1D)
    if dimensions > 1:
        sim.plot2D(fields=mp.Ex)
        plt.title("Simulation Geometry with Ex Component")
        plt.show()

    if dimensions > 1:
        # Get the index profile in a 2D plane (e.g., y=0 plane)
        nx = int(cell_size.x * resolution)
        nz = int(cell_size.z * resolution)

        # Get the index array at y=0 slice
        eps_data = sim.get_array(
            center=mp.Vector3(0,0,0),
            size=mp.Vector3(cell_size.x,0,cell_size.z),
            component=mp.Dielectric)

        plt.figure(figsize=(6, 4))
        plt.imshow(eps_data.transpose(), interpolation='spline36', origin='lower',
                extent=[-cell_size.x/2, cell_size.x/2, -cell_size.z/2, cell_size.z/2])
        plt.xlabel("x (μm)")
        plt.ylabel("z (μm)")
        plt.title("Material index profile (dielectric constant)")
        plt.colorbar(label="ε (permittivity)")
        plt.show()

    # Run simulation with structure
    sim.run(until_after_sources=mp.stop_when_fields_decayed(
        50, mp.Ex, mp.Vector3(0, 0, -0.5 * sz + dpml), 1e-9))

    refl_flux = mp.get_fluxes(refl)
    freqs = mp.get_flux_freqs(refl)

    # Print reflectance spectrum
    for i in range(nfreq):
        wavelength = 1 / freqs[i]
        kx = k.x if k else 0
        try:
            angle = math.degrees(math.asin(max(-1.0, min(1.0, kx / freqs[i]))))
        except:
            angle = float('nan')

        refl_ratio = -refl_flux[i] / empty_flux[i] if abs(empty_flux[i]) > 1e-10 else 0
        print(f"refl:, {kx:.4f}, {wavelength:.4f}, {angle:.2f}, {refl_ratio:.6f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-res', type=int, default=200, help='resolution (default: 200 pixels/um)')
    parser.add_argument('-theta', type=float, default=0, help='angle of incident planewave (degrees, default: 0)')
    args = parser.parse_args()
    main(args)