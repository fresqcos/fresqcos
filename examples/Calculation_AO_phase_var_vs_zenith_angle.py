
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
    
    
    
    zen_angles = np.arange(0,80,1)
    modes_max = np.arange(10,500,100)
    
    Phase_turb_list = np.zeros((len(zen_angles),len(modes_max),409))
    
    for i,zen in enumerate(zen_angles):
        for j,nmax in enumerate(modes_max): 
            Phase_turb_list[i,j,:nmax-1] = ao.turbulent_phase_variance(rx_station,atmosphere,nb_rep=nmax,sum=False,zenith_angle=zen)
           


    plt.figure(figsize=(5,3.5))
    for j in range(len(modes_max)):
        plt.plot(zen_angles ,np.sum(Phase_turb_list[:,j],axis=1),label=str(modes_max[j]))
   
    plt.ylim(0)
    plt.xlabel('Zenith angle (°)')
    plt.ylabel('Turbulent phase variance (rad2)')
    plt.legend(title='Nmodes')
    
    

    
   
