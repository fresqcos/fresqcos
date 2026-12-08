
from fresqcos.channels.atmosphere import Atmosphere
import fresqcos.channels.adaptive_optics as ao
from fresqcos.telescopes import Transmitter, Receiver
from fresqcos.channels.stations import TransmitterStation, ReceiverStation
from fresqcos.channels.atmosphere import Atmosphere
from fresqcos.channels.cn2 import hufnagel_valley

from functools import partial
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from numpy.typing import NDArray

matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['font.size'] = 14


if __name__ == "__main__":
    wvln = 1550e-9
    tx_waist_radius = 0.1
    tx_obscuration_ratio = 0
    tx_internal_loss = 0.1
    tx_pointing_error = 0
    tx_aperture = 0.1
    rx_aperture = 0.6
    rx_obscuration_ratio = 0.3
    rx_internal_loss = 0.1
    platform_altitude = 20*1e3
    gs_altitude = 5e2
    gnd_altitude = 0
    zenith_angle = 60
    
    wind_rms = 30
    reference_cn2 = 1.e-13
    altitude_vector = np.linspace(gs_altitude, platform_altitude, 10) #To calc profile
 #   LOS_distance = (altitude_vector2 - gs_altitude)*fac_elevation
    
    tx_telescope = Transmitter(
        wavelength=wvln,
        waist_radius=tx_waist_radius,
        obscuration_ratio=tx_obscuration_ratio,
        internal_loss=tx_internal_loss,
        pointing_error=tx_pointing_error,telescope_diam=rx_aperture
    )

    rx_telescope = Receiver(
        wavelength=wvln,
        aperture=rx_aperture,
        obscuration_ratio=rx_obscuration_ratio,
        internal_loss=rx_internal_loss,telescope_diam=rx_aperture
    )

    tx_station = TransmitterStation(
        name="Satellite",
        latitude_deg=0,
        longitude_deg=0,
        altitude_km=0,
        transmitter=tx_telescope,
    )

    rx_station = ReceiverStation(
        name="Ground Station",
        latitude_deg=0,
        longitude_deg=0,
        altitude_km=gs_altitude,
        receiver=rx_telescope,
    )

    atmosphere = Atmosphere(
        cn2_profile=partial(hufnagel_valley, wind_speed_rms=wind_rms, reference_ground=reference_cn2),
        wind_speed=wind_rms,
        visibility=10,outer_scale=100.,cn2_altitudes=altitude_vector
    )
    #Calculation at zenith 
    
    
    
    zen = 60
    nmax = 500
    jmax_OA = 136
    
    Phase_turb = ao.turbulent_phase_variance(rx_station,atmosphere,nb_rep=nmax,sum=False,zenith_angle=zen)
    fitting_error = ao.fitting_error(rx_station,atmosphere,jmax_OA,sum=False,zenith_angle=zen,nb_rep=nmax)
           


    plt.figure(figsize=(5,3.5))

    plt.plot(np.arange(2,501) ,Phase_turb,label='Turbulent phase')
    plt.plot(np.arange(137,501) ,fitting_error,'.',label='Fitting, jmax ='+str(jmax_OA))
   
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel('Zenith angle (°)')
    plt.ylabel('Turbulent phase variance (rad2)')
    plt.legend(title='Nmodes')
    
    

   

    
    

    
   
