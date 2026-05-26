import meep as mp
import argparse
import math
import numpy as np
import matplotlib.pyplot as plt


def main(args):
    resolution = args.res

    dpml = 1.0              # PML thickness
    sz = 10 + 2*dpml        # size of cell (without PMLs)
    cell_size = mp.Vector3(0,0,sz)
    pml_layers = [mp.PML(dpml)]

    wvl_min = 0.4           # min wavelength
    wvl_max = 0.8           # max wavelength
    fmin = 1/wvl_max        # min frequency
    fmax = 1/wvl_min        # max frequency
    fcen = 0.5*(fmin+fmax)  # center frequency
    df = fmax-fmin          # frequency width
    nfreq = 50              # number of frequency bins

    # rotation angle (in degrees) of source: CCW around Y axis, 0 degrees along +Z axis
    theta_r = math.radians(args.theta)

    # plane of incidence is xz
    k = mp.Vector3(math.sin(theta_r),0,math.cos(theta_r)).scale(fmin)

    # if normal incidence, force number of dimensions to be 1
    if theta_r == 0:
        dimensions = 1
    else:
        dimensions = 3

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

    # add a block with n=3.5 for the air-dielectric interface
    geometry = [mp.Block(size=mp.Vector3(mp.inf,mp.inf,0.5*sz),
                         center=mp.Vector3(0,0,0.25*sz),
                         material=mp.Medium(index=3.5))]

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

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-res', type=int, default=200, help='resolution (default: 200 pixels/um)')
    parser.add_argument('-theta', type=float, default=0, help='angle of incident planewave (default: 0 degrees)')
    args = parser.parse_args()
    main(args)

theta_in = np.arange(0,85,5)
kxs = np.empty((50,theta_in.size))
thetas = np.empty((50,theta_in.size))
Rmeep = np.empty((50,theta_in.size))

for j in range(theta_in.size):
  f = np.genfromtxt("flux_t{}.dat".format(theta_in[j]), delimiter=",")
  kxs[:,j] = f[:,0]
  thetas[:,j] = f[:,2]
  Rmeep[:,j] = f[:,3]

wvl = f[:,1]
# create a 2d matrix for the wavelength by repeating the column vector for each angle
wvls = np.matlib.repmat(np.reshape(wvl, (wvl.size,1)),1,theta_in.size)

n1=1
n2=3.5

# compute angle of refracted planewave in medium n2
# for incident planewave in medium n1 at angle theta_in
theta_out = lambda theta_in: math.asin(n1*math.sin(theta_in)/n2)

# compute Fresnel reflectance for P-polarization in medium n2
# for incident planewave in medium n1 at angle theta_in
Rfresnel = lambda theta_in: math.fabs((n1*math.cos(theta_out(theta_in)) -
                                       n2*math.cos(theta_in)) /
                                      (n1*math.cos(theta_out(theta_in)) +
                                       n2*math.cos(theta_in)))**2

Ranalytic = np.empty((50, theta_in.size))
for m in range(wvl.size):
    for n in range(theta_in.size):
        Ranalytic[m,n] = Rfresnel(math.radians(thetas[m,n]))

fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(9,6))

wvl_idx = 0
axs[0, 0].plot(theta_in,Rmeep[wvl_idx,:], 'bo-', label="meep")
axs[0, 0].plot(theta_in,Ranalytic[wvl_idx,:], 'ro-', label="analytic")
axs[0, 0].set_xlabel("angle of incident planewave (degrees)")
axs[0, 0].set_ylabel(f"reflectance at $\lambda$ = {wvl[wvl_idx]:.1f} μm")
axs[0, 0].legend()

pc = axs[0, 1].pcolormesh(kxs, wvls, Rmeep, cmap='hot_r', shading='gouraud',
                          vmin=0, vmax=Rmeep.max())
axs[0, 1].axis([kxs[0,0], kxs[0,-1], wvl[-1], wvl[0]])
axs[0, 1].set_yticks([t for t in np.arange(wvl[-1], wvl[0] + 0.1, 0.1)])
axs[0, 1].set_xlabel("Bloch-periodic wavevector ($k_x/2π$)")
axs[0, 1].set_ylabel("wavelength (μm)")
axs[0, 1].set_title("reflectance (meep)")
cbar = fig.colorbar(pc, ax=axs[0, 1])
cbar.set_ticks([t for t in np.arange(0, 0.4, 0.1)])
cbar.set_ticklabels(["{:.1f}".format(t) for t in np.arange(0, 0.4, 0.1)])

pc = axs[1, 0].pcolormesh(thetas, wvls, Rmeep, cmap='hot_r', shading='gouraud',
                          vmin=0, vmax=Rmeep.max())
axs[1, 0].axis([thetas.min(), thetas.max(), wvl[-1], wvl[0]])
axs[1, 0].set_xticks([t for t in range(0,100,20)])
axs[1, 0].set_yticks([t for t in np.arange(wvl[-1], wvl[0] + 0.1, 0.1)])
axs[1, 0].set_xlabel("angle of incident planewave (degrees)")
axs[1, 0].set_ylabel("wavelength (μm)")
axs[1, 0].set_title("reflectance (meep)")
cbar = fig.colorbar(pc, ax=axs[1, 0])
cbar.set_ticks([t for t in np.arange(0, 0.4, 0.1)])
cbar.set_ticklabels(["{:.1f}".format(t) for t in np.arange(0, 0.4, 0.1)])

pc = axs[1, 1].pcolormesh(thetas, wvls, Ranalytic, cmap='hot_r', shading='gouraud',
                          vmin=0, vmax=Ranalytic.max())
axs[1, 1].axis([thetas.min(), thetas.max(), wvl[-1], wvl[0]])
axs[1, 1].set_xticks([t for t in range(0,100,20)])
axs[1, 1].set_yticks([t for t in np.arange(wvl[-1], wvl[0] + 0.1, 0.1)])
axs[1, 1].set_xlabel("angle of incident planewave (degrees)")
axs[1, 1].set_ylabel("wavelength (μm)")
axs[1, 1].set_title("reflectance (analytic)")
cbar = fig.colorbar(pc, ax=axs[1, 1])
cbar.set_ticks([t for t in np.arange(0, 0.4, 0.1)])
cbar.set_ticklabels(["{:.1f}".format(t) for t in np.arange(0, 0.4, 0.1)])

fig.tight_layout()
fig.savefig('reflectance_angular_spectrum.png', bbox_inches='tight', dpi=150)