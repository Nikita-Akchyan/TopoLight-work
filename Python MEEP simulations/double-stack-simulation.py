import meep as mp
import argparse
import math
import numpy as np
import matplotlib.pyplot as plt


def main(args):
    resolution = args.res

    sx = 32
    sy = 64

    dpml = 1.0              # PML thickness
    sz = 10 + 2*dpml        # size of cell (without PMLs)
    cell_size = mp.Vector3(0,0,sz)
    pml_layers = [mp.PML(dpml)]

    wvl_min = 0.9           # min wavelength
    wvl_max = 1.1           # max wavelength
    fmin = 1/wvl_max        # min frequency
    fmax = 1/wvl_min        # max frequency
    fcen = 0.5*(fmin+fmax)  # center frequency
    df = fmax-fmin          # frequency width
    nfreq = 500              # number of frequency bins
    t = 0.133              # previous value
    # t = 0.117
    d_film = 0.6*sz - t  # thickness of the thin film in μm

    film = mp.Medium(index=1.57)

    # rotation angle (in degrees) of source: CCW around Y axis, 0 degrees along +Z axis
    theta_r = math.radians(args.theta)

    # plane of incidence is xz
    k = mp.Vector3(math.sin(theta_r),0,math.cos(theta_r)).scale(fmin)

    # if normal incidence, force number of dimensions to be 1
    if theta_r == 0:
        dimensions = 1
    else:
        dimensions = 2

    sources = [mp.Source(mp.GaussianSource(fcen,fwidth=df),
                        component=mp.Ex,
                        center=mp.Vector3(0,0,-0.5*sz+dpml))]

    sim = mp.Simulation(cell_size=cell_size,
                        boundary_layers=pml_layers,
                        sources=sources,
                        k_point=k,
                        dimensions=dimensions,
                        resolution=resolution)
    
    geometry = [
        mp.Block(size=mp.Vector3(mp.inf, mp.inf, sz),
                        center=mp.Vector3(0, 0, 0),
                        material=mp.Medium(index=3.5))]

    refl_fr = mp.FluxRegion(center=mp.Vector3(0,0,-0.25*sz))
    refl = sim.add_flux(fcen, df, nfreq, refl_fr)

    sim.run(until_after_sources=mp.stop_when_fields_decayed(50, mp.Ex, mp.Vector3(0,0,-0.5*sz+dpml), 1e-9))

    empty_flux = mp.get_fluxes(refl)
    empty_data = sim.get_flux_data(refl)
    sim.reset_meep()

    # add a block with n=3.5 for the air-dielectric interface
    geometry = [
        mp.Block(size=mp.Vector3(mp.inf, mp.inf, t),
                        center=mp.Vector3(0, 0, -0.1*sz + t/2),
                        material=mp.Medium(index=2)),
        mp.Block(size=mp.Vector3(mp.inf, mp.inf, d_film),
                        center=mp.Vector3(0, 0, t + -0.1*sz + d_film/2),
                        material=film)]

    sim = mp.Simulation(cell_size=cell_size,
                        geometry=geometry,
                        boundary_layers=pml_layers,
                        sources=sources,
                        k_point=k,
                        dimensions=dimensions,
                        resolution=resolution)
    

    refl = sim.add_flux(fcen, df, nfreq, refl_fr)
    sim.load_minus_flux_data(refl, empty_data)

    sim.run(until_after_sources=mp.stop_when_fields_decayed(50, mp.Ex, mp.Vector3(0,0,-0.5*sz+dpml), 1e-9))

    refl_flux = mp.get_fluxes(refl)
    freqs = mp.get_flux_freqs(refl)

    for i in range(nfreq):
        print("refl:, {}, {}, {}, {}".format(k.x,1/freqs[i],math.degrees(math.asin(k.x/freqs[i])),-refl_flux[i]/empty_flux[i]))

    reflectance = -np.array(refl_flux) / np.array(empty_flux)
    reflectance_sqrt = np.sqrt(reflectance)

    plt.figure(dpi=120)
    plt.xlabel("Wavelength (μm)")
    plt.ylabel("Reflectance")
    plt.title("Reflectance vs Wavelength")
    plt.plot(1/np.array(freqs), reflectance_sqrt)
    plt.axvline(x=1.06, color="k", linestyle="--", linewidth=1)
    plt.show()

    eps_data = sim.get_array(center=mp.Vector3(), size=cell_size, component=mp.Dielectric)

    plt.plot(np.sqrt(eps_data))
    plt.xlabel("Grid index")
    plt.ylabel("Dielectric constant (ε)")
    plt.title("Dielectric Structure")
    plt.show()

    sources = [mp.Source(mp.GaussianSource(fcen,fwidth=df),
                        component=mp.Ex,
                        center=mp.Vector3(0,0,-0.5*sz+dpml))]

    sim = mp.Simulation(cell_size=cell_size,
                        boundary_layers=pml_layers,
                        sources=sources,
                        k_point=k,
                        dimensions=dimensions,
                        resolution=resolution)

    refl_fr = mp.FluxRegion(center=mp.Vector3(0,0,-0.25*sz))
    refl = sim.add_flux(fcen, df, nfreq, refl_fr)

    sim.run(until_after_sources=mp.stop_when_fields_decayed(50, mp.Ex, mp.Vector3(0,0,-0.5*sz+dpml), 1e-9))

    empty_flux = mp.get_fluxes(refl)
    empty_data = sim.get_flux_data(refl)
    sim.reset_meep()

    # t = 0.1

    geometry = [
        mp.Block(size=mp.Vector3(mp.inf,mp.inf,0.4*sz),
                        center=mp.Vector3(0,0, -0.3*sz),
                        material=mp.Medium(index=3.5)),
        mp.Block(size=mp.Vector3(mp.inf, mp.inf, t),
                        center=mp.Vector3(0, 0, -0.1*sz + t/2),
                        material=mp.Medium(index=2)),
        mp.Block(size=mp.Vector3(mp.inf, mp.inf, d_film),
                        center=mp.Vector3(0, 0, t + -0.1*sz + d_film/2),
                        material=film)]
    
    sim = mp.Simulation(cell_size=cell_size,
                        geometry=geometry,
                        boundary_layers=pml_layers,
                        sources=sources,
                        k_point=k,
                        dimensions=dimensions,
                        resolution=resolution)
    

    refl = sim.add_flux(fcen, df, nfreq, refl_fr)
    sim.load_minus_flux_data(refl, empty_data)

    sim.run(until_after_sources=mp.stop_when_fields_decayed(50, mp.Ex, mp.Vector3(0,0,-0.5*sz+dpml), 1e-9))

    refl_flux = mp.get_fluxes(refl)
    freqs = mp.get_flux_freqs(refl)

    for i in range(nfreq):
        print("refl:, {}, {}, {}, {}".format(k.x,1/freqs[i],math.degrees(math.asin(k.x/freqs[i])),-refl_flux[i]/empty_flux[i]))

    reflectance = -np.array(refl_flux) / np.array(empty_flux)
    reflectance_sqrt = np.sqrt(reflectance)

    plt.figure(dpi=120)
    plt.xlabel("Wavelength (μm)")
    plt.ylabel("Reflectance")
    plt.title("Reflectance vs Wavelength")
    plt.plot(1/np.array(freqs), reflectance_sqrt)
    plt.axvline(x=1.06, color="k", linestyle="--", linewidth=1)
    plt.show()

    eps_data = sim.get_array(center=mp.Vector3(), size=cell_size, component=mp.Dielectric)

    plt.plot(np.sqrt(eps_data))
    plt.xlabel("Grid index")
    plt.ylabel("Dielectric constant (ε)")
    plt.title("Dielectric Structure")
    plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-res', type=int, default=200, help='resolution (default: 200 pixels/um)')
    parser.add_argument('-theta', type=float, default=0, help='angle of incident planewave (default: 0 degrees)')
    args = parser.parse_args()
    main(args)